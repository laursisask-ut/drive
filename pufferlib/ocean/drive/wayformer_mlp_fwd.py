"""Gluon (tcgen05) forward kernel of the fused Wayformer LayerNorm + MLP block; see wayformer_mlp.py."""
import torch, triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, tcgen05_mma, tcgen05_commit,
    mbarrier, tma, fence_async_shared)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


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
def _mma_part(xn_s, w1_s, w2_s, h_t, acc_t, w1_ready, w1_free, w2_ready, w2_free, xn_ready, xn_free, h_ready, h_free,
              hs_ready, acc_ready, acc_free, my_tiles,
              NCH: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr):
    HBUF: gl.constexpr = h_t.shape[0] // 2
    gl.static_assert(HBUF == 2)
    for it in range(my_tiles):
        base = it * NCH
        mbarrier.wait(xn_ready.index(0), it & 1)
        mbarrier.wait(xn_ready.index(1), it & 1)
        _issue_h2(xn_s, w1_s, h_t, w1_ready, w1_free, h_free, h_ready, xn_free, base, NCH == 1, S1, HBUF)
        for c in gl.static_range(NCH):
            wi = base + c
            if c + 1 < NCH:
                _issue_h2(xn_s, w1_s, h_t, w1_ready, w1_free, h_free, h_ready, xn_free, wi + 1, c + 1 == NCH - 1,
                          S1, HBUF)
            s2 = wi % S2
            mbarrier.wait(w2_ready.index(s2), (wi // S2) & 1)
            for sub in gl.static_range(2):
                _issue_acc(w2_s, h_t, acc_t, hs_ready, acc_free, h_free, acc_ready, w2_free, sub, s2, wi, it,
                           c, NCH, HBUF)


@gluon.jit
def _issue_h2(xn_s, w1_s, h_t, w1_ready, w1_free, h_free, h_ready, xn_free, hc, last: gl.constexpr, S1: gl.constexpr,
              HBUF: gl.constexpr):
    s1 = hc % S1
    mbarrier.wait(w1_ready.index(s1), (hc // S1) & 1)
    hb = hc % HBUF
    for sub in gl.static_range(2):
        mbarrier.wait(h_free.index(sub * HBUF + hb), ((hc // HBUF) & 1) ^ 1)
        if sub == 1:
            if last:
                tcgen05_mma(xn_s.index(sub), w1_s.index(s1).permute((1, 0)), h_t.index(sub * HBUF + hb),
                            use_acc=False, mbarriers=[h_ready.index(sub * HBUF + hb), xn_free.index(sub),
                                                      w1_free.index(s1)])
            else:
                tcgen05_mma(xn_s.index(sub), w1_s.index(s1).permute((1, 0)), h_t.index(sub * HBUF + hb),
                            use_acc=False, mbarriers=[h_ready.index(sub * HBUF + hb), w1_free.index(s1)])
        else:
            if last:
                tcgen05_mma(xn_s.index(sub), w1_s.index(s1).permute((1, 0)), h_t.index(sub * HBUF + hb),
                            use_acc=False, mbarriers=[h_ready.index(sub * HBUF + hb), xn_free.index(sub)])
            else:
                tcgen05_mma(xn_s.index(sub), w1_s.index(s1).permute((1, 0)), h_t.index(sub * HBUF + hb),
                            use_acc=False, mbarriers=[h_ready.index(sub * HBUF + hb)])


@gluon.jit
def _issue_acc(w2_s, h_t, acc_t, hs_ready, acc_free, h_free, acc_ready, w_free, sub: gl.constexpr, s, hcc, it,
               c: gl.constexpr, NCH: gl.constexpr, HBUF: gl.constexpr):
    hbc = hcc % HBUF
    hp = h_t.index(sub * HBUF + hbc)._reinterpret(gl.bfloat16, h_t.shape[1:], TensorMemoryLayout((h_t.shape[1], h_t.shape[2]), col_stride=1))
    mbarrier.wait(hs_ready.index(sub * HBUF + hbc), (hcc // HBUF) & 1)
    if c == 0:
        mbarrier.wait(acc_free.index(sub), it & 1)
    if c == NCH - 1:
        if sub == 1:
            tcgen05_mma(hp, w2_s.index(s).permute((1, 0)), acc_t.index(sub), use_acc=True,
                        mbarriers=[h_free.index(sub * HBUF + hbc), acc_ready.index(sub), w_free.index(s)])
        else:
            tcgen05_mma(hp, w2_s.index(s).permute((1, 0)), acc_t.index(sub), use_acc=True,
                        mbarriers=[h_free.index(sub * HBUF + hbc), acc_ready.index(sub)])
    else:
        if sub == 1:
            tcgen05_mma(hp, w2_s.index(s).permute((1, 0)), acc_t.index(sub), use_acc=True,
                        mbarriers=[h_free.index(sub * HBUF + hbc), w_free.index(s)])
        else:
            tcgen05_mma(hp, w2_s.index(s).permute((1, 0)), acc_t.index(sub), use_acc=True,
                        mbarriers=[h_free.index(sub * HBUF + hbc)])


@gluon.jit
def _relu_part(b1_ptr, h_t, h_ready, hs_ready, my_tiles,
               BM: gl.constexpr, BH: gl.constexpr, NCH: gl.constexpr, FL: gl.constexpr, SUBS: gl.constexpr):
    HBUF: gl.constexpr = h_t.shape[0] // 2
    HC: gl.constexpr = 32
    HR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, HC), TensorMemoryLayout((BM, HC), col_stride=1),
                                           gl.num_warps())
    bl: gl.constexpr = TensorMemoryLayout((BM, BH), col_stride=1)
    # bias loaded directly in the 2D TMEM register layout (a SliceLayout vector load is very slow here)
    cols2d = gl.zeros([BM, HC], gl.int32, HR) + gl.arange(0, HC, layout=gl.SliceLayout(0, HR))[None, :]
    for it in range(my_tiles):
        for c in gl.static_range(NCH):
            hc = it * NCH + c
            hb = hc % HBUF
            for sub in gl.static_range(SUBS[0], SUBS[1]):
                mbarrier.wait(h_ready.index(sub * HBUF + hb), (hc // HBUF) & 1)
                hp = h_t.index(sub * HBUF + hb)._reinterpret(gl.bfloat16, [BM, BH], bl)
                for hh in gl.static_range(BH // HC):
                    b = gl.load(b1_ptr + c * BH + hh * HC + cols2d)
                    h = h_t.index(sub * HBUF + hb).slice(hh * HC, HC).load(HR)
                    hp.slice(hh * HC, HC).store(gl.maximum(h + b, 0.0).to(gl.bfloat16))
                gl.barrier()
                mbarrier.arrive(hs_ready.index(sub * HBUF + hb))


@gluon.jit
def _xloader(x_desc, x_s, x_bar, x_free, my_tiles, BM: gl.constexpr):
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    for it in range(my_tiles):
        tile = pid + it * nprog
        for sub in gl.static_range(2):
            mbarrier.wait(x_free.index(sub), (it & 1) ^ 1)
            mbarrier.expect(x_bar.index(sub), BM * 128 * 2)
            tma.async_copy_global_to_shared(x_desc, [tile * (2 * BM) + sub * BM, 0], x_bar.index(sub), x_s.index(sub))


@gluon.jit
def _ln_part(xh_desc, g_ptr, beta_ptr, mean_ptr, rstd_ptr, xn_s, x_s, x_bar, x_free, xn_ready, xn_free,
             T, eps, my_tiles, BM: gl.constexpr, CW: gl.constexpr, FL: gl.constexpr, AFFINE: gl.constexpr,
             SAVE_XH: gl.constexpr):
    NC: gl.constexpr = 128 // CW
    XR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, CW), TensorMemoryLayout((BM, CW), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ccols = gl.arange(0, CW, layout=gl.SliceLayout(0, XR))
    rows0 = gl.arange(0, BM, layout=gl.SliceLayout(1, XR))
    for it in range(my_tiles):
        tile = pid + it * nprog
        for sub in gl.static_range(2):
            xb = x_s.index(sub)
            mbarrier.wait(x_bar.index(sub), it & 1)
            s1 = gl.zeros([BM], gl.float32, gl.SliceLayout(1, XR))
            s2 = gl.zeros([BM], gl.float32, gl.SliceLayout(1, XR))
            for cc in gl.static_range(NC * (1 - FL // 32 % 2)):
                xc = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32)
                s1 += gl.sum(xc, axis=1)
                s2 += gl.sum(xc * xc, axis=1)
            mean = s1 / 128
            rstd = gl.rsqrt(gl.maximum(s2 / 128 - mean * mean, 0.0) + eps)
            rows = tile * (2 * BM) + sub * BM + rows0
            rmask = rows < T
            gl.store(mean_ptr + rows, mean, mask=rmask)
            gl.store(rstd_ptr + rows, rstd, mask=rmask)
            mbarrier.wait(xn_free.index(sub), (it & 1) ^ 1)
            if SAVE_XH:
                tma.store_wait(1)
                gl.barrier()
            for cc in gl.static_range(NC * (1 - FL // 32 % 2)):
                xv = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32)
                if AFFINE:
                    gg = gl.load(g_ptr + cc * CW + ccols)
                    bb = gl.load(beta_ptr + cc * CW + ccols)
                    xn = (xv - mean[:, None]) * rstd[:, None] * gg[None, :] + bb[None, :]
                else:
                    xn = (xv - mean[:, None]) * rstd[:, None]
                xn_s.index(sub).slice(cc * CW, CW, dim=1).store(xn.to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()
            mbarrier.arrive(xn_ready.index(sub))
            mbarrier.arrive(x_free.index(sub))
            if SAVE_XH:
                tma.async_copy_shared_to_global(xh_desc, [tile * (2 * BM) + sub * BM, 0], xn_s.index(sub))
    if SAVE_XH:
        tma.store_wait(0)


@gluon.jit
def _acc_init(b2_ptr, acc, xb, EC: gl.constexpr, ER: gl.constexpr, BM: gl.constexpr):
    cols2d = gl.zeros([BM, EC], gl.int32, ER) + gl.arange(0, EC, layout=gl.SliceLayout(0, ER))[None, :]
    for e in gl.static_range(128 // EC):
        xv = xb.slice(e * EC, EC, dim=1).load(ER).to(gl.float32)
        b2 = gl.load(b2_ptr + e * EC + cols2d)
        acc.slice(e * EC, EC).store(xv + b2)


@gluon.jit
def _epi_part(y_desc, b2_ptr, acc_t, ys, x_s, x_bar, x_free, acc_ready, acc_free, my_tiles,
              BM: gl.constexpr, EC: gl.constexpr, FL: gl.constexpr):
    NE: gl.constexpr = 128 // EC
    NB: gl.constexpr = ys.shape[0]
    ER: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, EC), TensorMemoryLayout((BM, EC), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    for sub in gl.static_range(2):
        mbarrier.wait(x_bar.index(sub), 0)
        _acc_init(b2_ptr, acc_t.index(sub), x_s.index(sub), EC, ER, BM)
        gl.barrier()
        mbarrier.arrive(x_free.index(sub))
        mbarrier.arrive(acc_free.index(sub))
    for it in range(my_tiles):
        tile = pid + it * nprog
        for sub in gl.static_range(2):
            mbarrier.wait(acc_ready.index(sub), it & 1)
            for e in gl.static_range(NE * (1 - FL // 64 % 2)):
                q = (it * 2 + sub) * NE + e
                buf = q % NB
                acc = acc_t.index(sub).slice(e * EC, EC).load(ER)
                tma.store_wait(NB - 1)
                gl.barrier()
                ys.index(buf).store(acc.to(gl.bfloat16))
                fence_async_shared()
                gl.barrier()
                tma.async_copy_shared_to_global(y_desc, [tile * (2 * BM) + sub * BM, e * EC], ys.index(buf))
            if it + 1 < my_tiles:
                mbarrier.wait(x_bar.index(sub), (it + 1) & 1)
                _acc_init(b2_ptr, acc_t.index(sub), x_s.index(sub), EC, ER, BM)
                gl.barrier()
                mbarrier.arrive(x_free.index(sub))
                mbarrier.arrive(acc_free.index(sub))
    tma.store_wait(0)


@gluon.jit
def fwd_kernel(x_desc, y_desc, xh_desc, g_ptr, beta_ptr, b1_ptr, b2_ptr, mean_ptr, rstd_ptr, w1_desc, w2_desc,
               T, eps, BM: gl.constexpr, BH: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr, CW: gl.constexpr, EC: gl.constexpr,
               R: gl.constexpr, W: gl.constexpr, FL: gl.constexpr = 0, NB: gl.constexpr = 2, AFFINE: gl.constexpr = True,
               SAVE_XH: gl.constexpr = False, SPLITR: gl.constexpr = False, RR: gl.constexpr = 96):
    NCH: gl.constexpr = 512 // BH
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, 2 * BM)
    my_tiles = gl.cdiv(ntiles - pid, nprog)
    xn_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], x_desc.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], x_desc.layout)
    w1_s = gl.allocate_shared_memory(gl.bfloat16, [S1, BH, 128], w1_desc.layout)
    w2_s = gl.allocate_shared_memory(gl.bfloat16, [S2, 128, BH], w2_desc.layout)
    ys = gl.allocate_shared_memory(gl.bfloat16, [NB, BM, EC], y_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    w1_ready = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    w1_free = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    w2_ready = gl.allocate_shared_memory(gl.int64, [S2, 1], BL)
    w2_free = gl.allocate_shared_memory(gl.int64, [S2, 1], BL)
    xn_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    xn_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    h_ready = gl.allocate_shared_memory(gl.int64, [4, 1], BL)
    h_free = gl.allocate_shared_memory(gl.int64, [4, 1], BL)
    hs_ready = gl.allocate_shared_memory(gl.int64, [4, 1], BL)
    acc_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    acc_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    x_bar = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    x_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    for i in gl.static_range(S1):
        mbarrier.init(w1_ready.index(i), count=1)
        mbarrier.init(w1_free.index(i), count=1)
    for i in gl.static_range(S2):
        mbarrier.init(w2_ready.index(i), count=1)
        mbarrier.init(w2_free.index(i), count=1)
    for i in gl.static_range(4):
        mbarrier.init(h_ready.index(i), count=1)
        mbarrier.init(h_free.index(i), count=1)
        mbarrier.init(hs_ready.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(xn_ready.index(i), count=1)
        mbarrier.init(xn_free.index(i), count=1)
        mbarrier.init(acc_ready.index(i), count=1)
        mbarrier.init(acc_free.index(i), count=1)
        mbarrier.init(x_bar.index(i), count=1)
        mbarrier.init(x_free.index(i), count=2)
    fence_async_shared()
    h_t = allocate_tensor_memory(gl.float32, [2 * (128 // BH), BM, BH], TensorMemoryLayout((BM, BH), col_stride=1))
    acc_t = allocate_tensor_memory(gl.float32, [2, BM, 128], TensorMemoryLayout((BM, 128), col_stride=1))
    if SPLITR:
        gl.warp_specialize([
            (_relu_part, (b1_ptr, h_t, h_ready, hs_ready, my_tiles, BM, BH, NCH, FL, (0, 1))),
            (_mma_part, (xn_s, w1_s, w2_s, h_t, acc_t, w1_ready, w1_free, w2_ready, w2_free, xn_ready, xn_free, h_ready,
                         h_free, hs_ready, acc_ready, acc_free, my_tiles, NCH, S1, S2)),
            (_wloader, (w1_desc, w2_desc, w1_s, w2_s, w1_ready, w1_free, w2_ready, w2_free, my_tiles * NCH, BH, NCH,
                        S1, S2)),
            (_xloader, (x_desc, x_s, x_bar, x_free, my_tiles, BM)),
            (_ln_part, (xh_desc, g_ptr, beta_ptr, mean_ptr, rstd_ptr, xn_s, x_s, x_bar, x_free, xn_ready, xn_free,
                        T, eps, my_tiles, BM, CW, FL, AFFINE, SAVE_XH)),
            (_epi_part, (y_desc, b2_ptr, acc_t, ys, x_s, x_bar, x_free, acc_ready, acc_free, my_tiles, BM, EC, FL)),
            (_relu_part, (b1_ptr, h_t, h_ready, hs_ready, my_tiles, BM, BH, NCH, FL, (1, 2))),
        ], [1, 1, 1, W[0], W[1], 4], [R[0], R[1], R[1], R[2], R[3], RR])
    else:
        gl.warp_specialize([
            (_relu_part, (b1_ptr, h_t, h_ready, hs_ready, my_tiles, BM, BH, NCH, FL, (0, 2))),
            (_mma_part, (xn_s, w1_s, w2_s, h_t, acc_t, w1_ready, w1_free, w2_ready, w2_free, xn_ready, xn_free, h_ready,
                         h_free, hs_ready, acc_ready, acc_free, my_tiles, NCH, S1, S2)),
            (_wloader, (w1_desc, w2_desc, w1_s, w2_s, w1_ready, w1_free, w2_ready, w2_free, my_tiles * NCH, BH, NCH,
                        S1, S2)),
            (_xloader, (x_desc, x_s, x_bar, x_free, my_tiles, BM)),
            (_ln_part, (xh_desc, g_ptr, beta_ptr, mean_ptr, rstd_ptr, xn_s, x_s, x_bar, x_free, xn_ready, xn_free,
                        T, eps, my_tiles, BM, CW, FL, AFFINE, SAVE_XH)),
            (_epi_part, (y_desc, b2_ptr, acc_t, ys, x_s, x_bar, x_free, acc_ready, acc_free, my_tiles, BM, EC, FL)),
        ], [1, 1, 1, W[0], W[1]], [R[0], R[1], R[1], R[2], R[3]])

def _desc(t, block):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, gl.bfloat16))


def fwd(x, g, beta, w1b, b1, w2b, b2, BM=128, BH=64, S1=2, S2=3, CW=64, EC=32, R=(48, 32, 112, 96), W=(4, 4), nprog=None,
        FL=0, NB=2, AFFINE=True, SAVE_XH=False, SPLITR=True, RR=96):
    T = x.shape[0]
    y = torch.empty_like(x)
    xh = torch.empty_like(x) if SAVE_XH else y
    mean = torch.empty(T, device=x.device, dtype=torch.float32)
    rstd = torch.empty(T, device=x.device, dtype=torch.float32)
    ntiles = triton.cdiv(T, 2 * BM)
    if nprog is None:
        nprog = min(ntiles, torch.cuda.get_device_properties(x.device).multi_processor_count)
    k = fwd_kernel[(nprog,)](_desc(x, [BM, 128]), _desc(y, [BM, EC]), _desc(xh, [BM, 128]), g, beta, b1, b2, mean, rstd,
                             _desc(w1b, [BH, 128]), _desc(w2b, [128, BH]), T, 1e-5,
                             BM=BM, BH=BH, S1=S1, S2=S2, CW=CW, EC=EC, R=R, W=W, FL=FL, NB=NB, AFFINE=AFFINE, SAVE_XH=SAVE_XH, SPLITR=SPLITR, RR=RR,
                             num_warps=4)
    if SAVE_XH:
        return y, xh, mean, rstd, k
    return y, mean, rstd, k
