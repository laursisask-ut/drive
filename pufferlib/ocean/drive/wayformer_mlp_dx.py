"""Gluon (tcgen05) input-gradient kernel of the fused Wayformer LayerNorm + MLP block; see wayformer_mlp.py."""
import torch, triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, tcgen05_mma, tcgen05_commit,
    mbarrier, tma, fence_async_shared)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# dX kernel (folded LN).  Tile = BM tokens. acc (dxhat) double-buffered over tiles, h/g double-buffered over chunks.
#   h = xhat @ W1f^T + b1f ; g = dy @ W2 ; dh = g*(h>0) ; dxhat = dh @ W1f
#   dx = rstd*(dxhat - mean(dxhat) - xhat*mean(dxhat*xhat)) + dy.   Also writes xhat (bf16) for the dW kernel.


@gluon.jit
def _wloader(w1_desc, w2_desc, w1_s, w2_s, w1_ready, w1_free, w2_ready, w2_free, n_iters,
             BH: gl.constexpr, NCH: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr):
    for i in range(n_iters):
        c = (i % NCH) * BH
        s1 = i % S1
        mbarrier.wait(w1_free.index(s1), ((i // S1) & 1) ^ 1)
        mbarrier.expect(w1_ready.index(s1), BH * 128 * 2)
        tma.async_copy_global_to_shared(w1_desc, [c, 0], w1_ready.index(s1), w1_s.index(s1))
        s2 = i % S2
        mbarrier.wait(w2_free.index(s2), ((i // S2) & 1) ^ 1)
        mbarrier.expect(w2_ready.index(s2), BH * 128 * 2)
        tma.async_copy_global_to_shared(w2_desc, [0, c], w2_ready.index(s2), w2_s.index(s2))


@gluon.jit
def _inloader(xh_desc, dy_desc, xh_s, dy_s, xh_ready, xh_free, dy_bar, dy_free, my_tiles, BM: gl.constexpr):
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    for it in range(my_tiles):
        tile = pid + it * nprog
        b = it % 2
        mbarrier.wait(xh_free.index(b), ((it // 2) & 1) ^ 1)
        mbarrier.expect(xh_ready.index(b), BM * 128 * 2)
        tma.async_copy_global_to_shared(xh_desc, [tile * BM, 0], xh_ready.index(b), xh_s.index(b))
        mbarrier.wait(dy_free.index(b), ((it // 2) & 1) ^ 1)
        mbarrier.expect(dy_bar.index(b), BM * 128 * 2)
        tma.async_copy_global_to_shared(dy_desc, [tile * BM, 0], dy_bar.index(b), dy_s.index(b))


@gluon.jit
def _mma_part(xh_s, dy_s, w1_s, w2_s, h_t, g_t, acc_t, w1_ready, w1_free, w2_ready, w2_free, xh_ready, xh_free,
              dy_bar, dy_free, hg_ready, h_free, dh_ready, acc_ready, acc_free, my_tiles,
              BM: gl.constexpr, BH: gl.constexpr, NCH: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr):
    dh_l: gl.constexpr = TensorMemoryLayout((BM, BH), col_stride=1)
    for it in range(my_tiles):
        xb = it % 2
        mbarrier.wait(xh_ready.index(xb), (it // 2) & 1)
        mbarrier.wait(dy_bar.index(xb), (it // 2) & 1)
        for c in gl.static_range(NCH + 1):
            if c < NCH:
                wi = it * NCH + c
                s1 = wi % S1
                s2 = wi % S2
                hb = c % 2
                mbarrier.wait(w1_ready.index(s1), (wi // S1) & 1)
                mbarrier.wait(w2_ready.index(s2), (wi // S2) & 1)
                mbarrier.wait(h_free.index(hb), ((wi // 2) & 1) ^ 1)
                if c == NCH - 1:
                    tcgen05_mma(xh_s.index(xb), w1_s.index(s1).permute((1, 0)), h_t.index(hb), use_acc=False,
                                mbarriers=[xh_free.index(xb)])
                    tcgen05_mma(dy_s.index(xb), w2_s.index(s2), g_t.index(hb), use_acc=False,
                                mbarriers=[hg_ready.index(hb), dy_free.index(xb), w2_free.index(s2)])
                else:
                    tcgen05_mma(xh_s.index(xb), w1_s.index(s1).permute((1, 0)), h_t.index(hb), use_acc=False)
                    tcgen05_mma(dy_s.index(xb), w2_s.index(s2), g_t.index(hb), use_acc=False,
                                mbarriers=[hg_ready.index(hb), w2_free.index(s2)])
            if c > 0:
                wp = it * NCH + c - 1
                sp = wp % S1
                hp = (c - 1) % 2
                dh = g_t.index(hp)._reinterpret(gl.bfloat16, [BM, BH], dh_l)
                mbarrier.wait(dh_ready.index(hp), (wp // 2) & 1)
                if c == 1:
                    mbarrier.wait(acc_free.index(xb), ((it // 2) & 1) ^ 1)
                if c == NCH:
                    tcgen05_mma(dh, w1_s.index(sp), acc_t.index(xb), use_acc=c > 1,
                                mbarriers=[h_free.index(hp), w1_free.index(sp), acc_ready.index(xb)])
                else:
                    tcgen05_mma(dh, w1_s.index(sp), acc_t.index(xb), use_acc=c > 1,
                                mbarriers=[h_free.index(hp), w1_free.index(sp)])


@gluon.jit
def _relu_part(nb_ptr, h_t, g_t, hg_ready, dh_ready, my_tiles, BM: gl.constexpr, BH: gl.constexpr,
               NCH: gl.constexpr, K: gl.constexpr):
    HC: gl.constexpr = 32
    t_l: gl.constexpr = TensorMemoryLayout((BM, BH), col_stride=1)
    HR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, HC), TensorMemoryLayout((BM, HC), col_stride=1),
                                           gl.num_warps())
    hcols = gl.arange(0, HC, layout=gl.SliceLayout(0, HR))
    cols2d = gl.zeros([BM, HC], gl.int32, HR) + hcols[None, :]
    for it in range(my_tiles):
        for c in gl.static_range(K, NCH, 2):
            wi = it * NCH + c
            mbarrier.wait(hg_ready.index(K), (wi // 2) & 1)
            gb = g_t.index(K)
            dst = gb._reinterpret(gl.bfloat16, [BM, BH], t_l)
            for hh in gl.static_range(BH // HC):
                nb = gl.load(nb_ptr + c * BH + hh * HC + cols2d)   # -b1, loaded directly in the TMEM reg layout
                h = h_t.index(K).slice(hh * HC, HC).load(HR)
                g = gb.slice(hh * HC, HC).load(HR)
                dst.slice(hh * HC, HC).store(gl.where(h > nb, g, 0.0).to(gl.bfloat16))
            gl.barrier()
            mbarrier.arrive(dh_ready.index(K))


@gluon.jit
def _epi_load(xe_desc, ys, ys_bar, row0, k, EC: gl.constexpr, NE: gl.constexpr, BM: gl.constexpr):
    # k-th load of this tile (0..2*NE-1) -> slot k % 2, column chunk k % NE
    mbarrier.expect(ys_bar.index(k % 2), BM * EC * 2)
    tma.async_copy_global_to_shared(xe_desc, [row0, (k % NE) * EC], ys_bar.index(k % 2), ys.index(k % 2))


@gluon.jit
def _epi_part(xe_desc, dy_ptr, dx_desc, rstd_ptr, acc_t, ys, ys_bar, acc_ready, acc_free, T, my_tiles,
              BM: gl.constexpr, EC: gl.constexpr):
    NE: gl.constexpr = 128 // EC
    NL: gl.constexpr = 2 * NE
    ER: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, EC), TensorMemoryLayout((BM, EC), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    rows0 = gl.arange(0, BM, layout=gl.SliceLayout(1, ER))
    cols0 = gl.arange(0, EC, layout=gl.SliceLayout(0, ER))
    for it in range(my_tiles):
        tile = pid + it * nprog
        ab = it % 2
        row0 = tile * BM
        tma.store_wait(0)
        gl.barrier()
        _epi_load(xe_desc, ys, ys_bar, row0, 0, EC, NE, BM)
        _epi_load(xe_desc, ys, ys_bar, row0, 1, EC, NE, BM)
        rows = row0 + rows0
        rmask = rows < T
        rs = gl.load(rstd_ptr + rows, mask=rmask, other=0.0)
        mbarrier.wait(acc_ready.index(ab), (it // 2) & 1)
        m1 = gl.zeros([BM], gl.float32, gl.SliceLayout(1, ER))
        m2 = gl.zeros([BM], gl.float32, gl.SliceLayout(1, ER))
        for e in gl.static_range(NE):
            d = acc_t.index(ab).slice(e * EC, EC).load(ER)
            mbarrier.wait(ys_bar.index(e % 2), ((it * NL + e) // 2) & 1)
            xh = ys.index(e % 2).load(ER).to(gl.float32)
            m1 += gl.sum(d, axis=1)
            m2 += gl.sum(d * xh, axis=1)
            gl.barrier()
            _epi_load(xe_desc, ys, ys_bar, row0, e + 2, EC, NE, BM)
        m1 = m1 / 128
        m2 = m2 / 128
        for e in gl.static_range(NE):
            k = NE + e
            d = acc_t.index(ab).slice(e * EC, EC).load(ER)
            mbarrier.wait(ys_bar.index(k % 2), ((it * NL + k) // 2) & 1)
            xh = ys.index(k % 2).load(ER).to(gl.float32)
            dyv = gl.load(dy_ptr + rows.to(gl.int64)[:, None] * 128 + (e * EC + cols0)[None, :],
                          mask=rmask[:, None], other=0.0).to(gl.float32)
            dx = rs[:, None] * (d - m1[:, None] - xh * m2[:, None]) + dyv
            ys.index(k % 2).store(dx.to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()
            if e == NE - 1:
                mbarrier.arrive(acc_free.index(ab))
            tma.async_copy_shared_to_global(dx_desc, [row0, e * EC], ys.index(k % 2))
            if k + 2 < NL:
                tma.store_wait(0)
                gl.barrier()
                _epi_load(xe_desc, ys, ys_bar, row0, k + 2, EC, NE, BM)
    tma.store_wait(0)


@gluon.jit
def dx_kernel(dy_ptr, rstd_ptr, b1_ptr, nb_ptr, dy_desc, xe_desc, dx_desc, xh_desc, w1_desc, w2_desc, T,
              BM: gl.constexpr, BH: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr, EC: gl.constexpr, R: gl.constexpr,
              W: gl.constexpr):
    NCH: gl.constexpr = 512 // BH
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, BM)
    my_tiles = gl.cdiv(ntiles - pid, nprog)
    xh_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], xh_desc.layout)
    dy_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], dy_desc.layout)
    w1_s = gl.allocate_shared_memory(gl.bfloat16, [S1, BH, 128], w1_desc.layout)
    w2_s = gl.allocate_shared_memory(gl.bfloat16, [S2, 128, BH], w2_desc.layout)
    ys = gl.allocate_shared_memory(gl.bfloat16, [2, BM, EC], dx_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    w1_ready = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    w1_free = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    w2_ready = gl.allocate_shared_memory(gl.int64, [S2, 1], BL)
    w2_free = gl.allocate_shared_memory(gl.int64, [S2, 1], BL)
    xh_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    xh_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    dy_bar = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    dy_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    hg_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    h_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    dh_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    acc_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    acc_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    ys_bar = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    for i in gl.static_range(S1):
        mbarrier.init(w1_ready.index(i), count=1)
        mbarrier.init(w1_free.index(i), count=1)
    for i in gl.static_range(S2):
        mbarrier.init(w2_ready.index(i), count=1)
        mbarrier.init(w2_free.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(xh_ready.index(i), count=1)
        mbarrier.init(xh_free.index(i), count=1)
        mbarrier.init(dy_bar.index(i), count=1)
        mbarrier.init(dy_free.index(i), count=1)
        mbarrier.init(hg_ready.index(i), count=1)
        mbarrier.init(h_free.index(i), count=1)
        mbarrier.init(dh_ready.index(i), count=1)
        mbarrier.init(acc_ready.index(i), count=1)
        mbarrier.init(acc_free.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(ys_bar.index(i), count=1)
    fence_async_shared()
    t_l: gl.constexpr = TensorMemoryLayout((BM, BH), col_stride=1)
    h_t = allocate_tensor_memory(gl.float32, [2, BM, BH], t_l)
    g_t = allocate_tensor_memory(gl.float32, [2, BM, BH], t_l)
    acc_t = allocate_tensor_memory(gl.float32, [2, BM, 128], TensorMemoryLayout((BM, 128), col_stride=1))
    gl.warp_specialize([
        (_relu_part, (nb_ptr, h_t, g_t, hg_ready, dh_ready, my_tiles, BM, BH, NCH, 0)),
        (_relu_part, (nb_ptr, h_t, g_t, hg_ready, dh_ready, my_tiles, BM, BH, NCH, 1)),
        (_mma_part, (xh_s, dy_s, w1_s, w2_s, h_t, g_t, acc_t, w1_ready, w1_free, w2_ready, w2_free, xh_ready, xh_free,
                     dy_bar, dy_free, hg_ready, h_free, dh_ready, acc_ready, acc_free, my_tiles, BM, BH, NCH, S1, S2)),
        (_wloader, (w1_desc, w2_desc, w1_s, w2_s, w1_ready, w1_free, w2_ready, w2_free, my_tiles * NCH, BH, NCH, S1, S2)),
        (_inloader, (xh_desc, dy_desc, xh_s, dy_s, xh_ready, xh_free, dy_bar, dy_free, my_tiles, BM)),
        (_epi_part, (xe_desc, dy_ptr, dx_desc, rstd_ptr, acc_t, ys, ys_bar, acc_ready, acc_free, T,
                     my_tiles, BM, EC)),
    ], [4, 1, 1, 1, W], [R[0], R[1], R[2], R[2], R[3]])


def _desc(t, block):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, gl.bfloat16))


def dx_bwd(xh, rstd, dy, w1f, b1f, w2b, BM=128, BH=64, S1=3, S2=1, EC=64, R=(96, 64, 32, 80), W=8, nprog=None):
    T = xh.shape[0]
    dx = torch.empty_like(xh)
    ntiles = triton.cdiv(T, BM)
    if nprog is None:
        nprog = min(ntiles, torch.cuda.get_device_properties(xh.device).multi_processor_count)
    k = dx_kernel[(nprog,)](dy, rstd, b1f, (-b1f).contiguous(), _desc(dy, [BM, 128]), _desc(xh, [BM, EC]), _desc(dx, [BM, EC]),
                            _desc(xh, [BM, 128]), _desc(w1f, [BH, 128]), _desc(w2b, [128, BH]), T,
                            BM=BM, BH=BH, S1=S1, S2=S2, EC=EC, R=R, W=W, num_warps=4)
    return dx, k
