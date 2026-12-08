"""Fused LayerNorm + attention input projection for B200 (sm_100), Gluon/tcgen05.

    qkv = LN(x) @ Wf^T + bf            x bf16 [T,128], Wf fp32 [384,128], bf fp32 [384], qkv bf16 [T,384]

Wf/bf carry the folded LayerNorm affine (see wayformer.py). One pass over x: LN statistics and
xhat on chip, six 64-wide output chunks through TMEM, bias added in the epilogue. In grad mode
the kernel also saves xhat and rstd. The backward kernel makes one pass over dqkv: the input
gradient (through the LayerNorm, plus the residual-stream gradient handed in), the weight
gradient and the bias gradient, with fp32 accumulation per CTA.
The building blocks (x loader, LayerNorm partition, projection MMAs) are those of the fused MLP.
"""
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, mbarrier, tma, fence_async_shared,
    tcgen05_mma, tcgen05_commit)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from pufferlib.ocean.drive.wayformer_mlp_fwd import _issue_h2, _xloader

D, Q = 128, 384
_NSM = {}


@gluon.jit
def _wloader(w_desc, w_s, w_ready, w_free, n_iters, BH: gl.constexpr, NCH: gl.constexpr, S1: gl.constexpr):
    for i in range(n_iters):
        c = (i % NCH) * BH
        s = i % S1
        mbarrier.wait(w_free.index(s), ((i // S1) & 1) ^ 1)
        mbarrier.expect(w_ready.index(s), BH * 128 * 2)
        tma.async_copy_global_to_shared(w_desc, [c, 0], w_ready.index(s), w_s.index(s))


@gluon.jit
def _ln_part(xh_desc, mean_ptr, rstd_ptr, xn_s, x_s, x_bar, x_free, xn_ready, xn_free,
             T, eps, my_tiles, BM: gl.constexpr, CW: gl.constexpr, SAVE_XH: gl.constexpr):
    # As the fused MLP's LayerNorm partition, but with the variance taken about the mean
    # (third pass over the tile) like torch.layer_norm: block inputs can have a large mean.
    NC: gl.constexpr = 128 // CW
    XR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, CW), TensorMemoryLayout((BM, CW), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    rows0 = gl.arange(0, BM, layout=gl.SliceLayout(1, XR))
    for it in range(my_tiles):
        tile = pid + it * nprog
        for sub in gl.static_range(2):
            xb = x_s.index(sub)
            mbarrier.wait(x_bar.index(sub), it & 1)
            s1 = gl.zeros([BM], gl.float32, gl.SliceLayout(1, XR))
            for cc in gl.static_range(NC):
                s1 += gl.sum(xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32), axis=1)
            mean = s1 / 128
            s2 = gl.zeros([BM], gl.float32, gl.SliceLayout(1, XR))
            for cc in gl.static_range(NC):
                xc = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32) - mean[:, None]
                s2 += gl.sum(xc * xc, axis=1)
            rstd = gl.rsqrt(s2 / 128 + eps)
            rows = tile * (2 * BM) + sub * BM + rows0
            rmask = rows < T
            gl.store(mean_ptr + rows, mean, mask=rmask)
            gl.store(rstd_ptr + rows, rstd, mask=rmask)
            mbarrier.wait(xn_free.index(sub), (it & 1) ^ 1)
            if SAVE_XH:
                tma.store_wait(1)
                gl.barrier()
            for cc in gl.static_range(NC):
                xv = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32)
                xn_s.index(sub).slice(cc * CW, CW, dim=1).store(((xv - mean[:, None]) * rstd[:, None]).to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()
            mbarrier.arrive(xn_ready.index(sub))
            mbarrier.arrive(x_free.index(sub))
            if SAVE_XH:
                tma.async_copy_shared_to_global(xh_desc, [tile * (2 * BM) + sub * BM, 0], xn_s.index(sub))
    if SAVE_XH:
        tma.store_wait(0)


@gluon.jit
def _mma_part(xn_s, w_s, h_t, w_ready, w_free, xn_ready, xn_free, h_ready, h_free, my_tiles,
              NCH: gl.constexpr, S1: gl.constexpr):
    HBUF: gl.constexpr = h_t.shape[0] // 2
    for it in range(my_tiles):
        mbarrier.wait(xn_ready.index(0), it & 1)
        mbarrier.wait(xn_ready.index(1), it & 1)
        for c in gl.static_range(NCH):
            _issue_h2(xn_s, w_s, h_t, w_ready, w_free, h_free, h_ready, xn_free, it * NCH + c, c == NCH - 1, S1, HBUF)


@gluon.jit
def _epi_part(q_desc, b_ptr, h_t, ys, h_ready, h_free, my_tiles,
              BM: gl.constexpr, BH: gl.constexpr, NCH: gl.constexpr, SUB: gl.constexpr):
    HBUF: gl.constexpr = h_t.shape[0] // 2
    HC: gl.constexpr = 32
    NB: gl.constexpr = ys.shape[0]
    HR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, HC), TensorMemoryLayout((BM, HC), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    cols2d = gl.zeros([BM, HC], gl.int32, HR) + gl.arange(0, HC, layout=gl.SliceLayout(0, HR))[None, :]
    for it in range(my_tiles):
        tile = pid + it * nprog
        for c in gl.static_range(NCH):
            hc = it * NCH + c
            hb = hc % HBUF
            mbarrier.wait(h_ready.index(SUB * HBUF + hb), (hc // HBUF) & 1)
            for hh in gl.static_range(BH // HC):
                buf = (hc * (BH // HC) + hh) % NB
                b = gl.load(b_ptr + c * BH + hh * HC + cols2d)
                h = h_t.index(SUB * HBUF + hb).slice(hh * HC, HC).load(HR)
                tma.store_wait(NB - 1)
                gl.barrier()
                ys.index(buf).store((h + b).to(gl.bfloat16))
                fence_async_shared()
                gl.barrier()
                tma.async_copy_shared_to_global(q_desc, [tile * (2 * BM) + SUB * BM, c * BH + hh * HC], ys.index(buf))
            gl.barrier()
            mbarrier.arrive(h_free.index(SUB * HBUF + hb))
    tma.store_wait(0)


@gluon.jit
def qkv_kernel(x_desc, q_desc, xh_desc, b_ptr, mean_ptr, rstd_ptr, w_desc, T, eps,
               BM: gl.constexpr, BH: gl.constexpr, S1: gl.constexpr, CW: gl.constexpr, EC: gl.constexpr,
               R: gl.constexpr, NB: gl.constexpr = 2, SAVE_XH: gl.constexpr = False):
    NCH: gl.constexpr = 384 // BH
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, 2 * BM)
    my_tiles = gl.cdiv(ntiles - pid, nprog)
    xn_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], x_desc.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], x_desc.layout)
    w_s = gl.allocate_shared_memory(gl.bfloat16, [S1, BH, 128], w_desc.layout)
    ys0 = gl.allocate_shared_memory(gl.bfloat16, [NB, BM, EC], q_desc.layout)
    ys1 = gl.allocate_shared_memory(gl.bfloat16, [NB, BM, EC], q_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    w_ready = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    w_free = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    xn_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    xn_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    h_ready = gl.allocate_shared_memory(gl.int64, [4, 1], BL)
    h_free = gl.allocate_shared_memory(gl.int64, [4, 1], BL)
    x_bar = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    x_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    for i in gl.static_range(S1):
        mbarrier.init(w_ready.index(i), count=1)
        mbarrier.init(w_free.index(i), count=1)
    for i in gl.static_range(4):
        mbarrier.init(h_ready.index(i), count=1)
        mbarrier.init(h_free.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(xn_ready.index(i), count=1)
        mbarrier.init(xn_free.index(i), count=1)
        mbarrier.init(x_bar.index(i), count=1)
        mbarrier.init(x_free.index(i), count=1)
    fence_async_shared()
    h_t = allocate_tensor_memory(gl.float32, [2 * (128 // BH), BM, BH], TensorMemoryLayout((BM, BH), col_stride=1))
    gl.warp_specialize([
        (_epi_part, (q_desc, b_ptr, h_t, ys0, h_ready, h_free, my_tiles, BM, BH, NCH, 0)),
        (_mma_part, (xn_s, w_s, h_t, w_ready, w_free, xn_ready, xn_free, h_ready, h_free, my_tiles, NCH, S1)),
        (_wloader, (w_desc, w_s, w_ready, w_free, my_tiles * NCH, BH, NCH, S1)),
        (_xloader, (x_desc, x_s, x_bar, x_free, my_tiles, BM)),
        (_ln_part, (xh_desc, mean_ptr, rstd_ptr, xn_s, x_s, x_bar, x_free, xn_ready, xn_free,
                    T, eps, my_tiles, BM, CW, SAVE_XH)),
        (_epi_part, (q_desc, b_ptr, h_t, ys1, h_ready, h_free, my_tiles, BM, BH, NCH, 1)),
    ], [1, 1, 1, 4, 4], [R[0], R[1], R[1], R[2], R[3]])


def _desc(t, block):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, gl.bfloat16))


def _nsm(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]


def run(x, wb, b, save, BM=128, BH=64, S1=2, CW=64, EC=32, R=(48, 32, 112, 96), NB=2, nprog=None):
    """x bf16 [T,128] contiguous, wb bf16 [384,128], b fp32 [384] -> qkv, xhat144 (or None), rstd (or None)."""
    T = x.shape[0]
    qkv = torch.empty((T, Q), device=x.device, dtype=torch.bfloat16)
    mean = torch.empty(T, device=x.device, dtype=torch.float32)
    rstd = torch.empty(T, device=x.device, dtype=torch.float32)
    if save:
        xh = xh_view = torch.empty((T, D), device=x.device, dtype=torch.bfloat16)
    else:
        xh, xh_view = None, qkv[:, :D]
    if nprog is None:
        nprog = min(triton.cdiv(T, 2 * BM), _nsm(x.device))
    qkv_kernel[(nprog,)](_desc(x, [BM, 128]), _desc(qkv, [BM, EC]), _desc(xh_view, [BM, 128]), b, mean, rstd,
                         _desc(wb, [BH, 128]), T, 1e-5, BM=BM, BH=BH, S1=S1, CW=CW, EC=EC, R=R, NB=NB,
                         SAVE_XH=save, num_warps=4)
    return qkv, xh, (rstd if save else None)


@torch.library.custom_op("puffer_wayformer::ln_qkv_fwd", mutates_args=())
def _fwd_op(x: torch.Tensor, wf: torch.Tensor, bf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = x.shape[0]
    if T == 0:
        return (x.new_empty((0, Q)), x.new_empty((0, D)), x.new_empty((0,), dtype=torch.float32))
    qkv, xh, rstd = run(x, wf.to(torch.bfloat16).contiguous(), bf.float().contiguous(), True)
    return qkv, xh, rstd


@_fwd_op.register_fake
def _(x, wf, bf):
    T = x.shape[0]
    return x.new_empty((T, Q)), x.new_empty((T, D)), x.new_empty((T,), dtype=torch.float32)


@torch.library.custom_op("puffer_wayformer::ln_qkv_infer", mutates_args=())
def _infer_op(x: torch.Tensor, wf: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
    T = x.shape[0]
    if T == 0:
        return x.new_empty((0, Q))
    return run(x, wf.to(torch.bfloat16).contiguous(), bf.float().contiguous(), False)[0]


@_infer_op.register_fake
def _(x, wf, bf):
    return x.new_empty((x.shape[0], Q))


# ---- backward ----
@gluon.jit
def _b_loader(g_desc, xh_desc, w_desc, g_s, xh_s, w_s, in_ready, in_free, xh_ready, xh_free, n_units,
              UT: gl.constexpr):
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    for q in range(n_units):
        u = pid + q * nprog
        xs = q % 2
        mbarrier.wait(xh_free.index(xs), ((q // 2) & 1) ^ 1)
        mbarrier.expect(xh_ready.index(xs), UT * 128 * 2)
        tma.async_copy_global_to_shared(xh_desc, [u * UT, 0], xh_ready.index(xs), xh_s.index(xs))
        for c in gl.static_range(3):
            i = q * 3 + c
            s = i % 2
            mbarrier.wait(in_free.index(s), ((i // 2) & 1) ^ 1)
            mbarrier.expect(in_ready.index(s), (UT + 128) * 128 * 2)
            tma.async_copy_global_to_shared(g_desc, [u * UT, c * 128], in_ready.index(s), g_s.index(s))
            tma.async_copy_global_to_shared(w_desc, [c * 128, 0], in_ready.index(s), w_s.index(s))


@gluon.jit
def _b_mma(g_s, xh_s, w_s, dx_t, dw_t, in_ready, in_free, xh_ready, xh_free, dx_ready, dx_free, done_bar, n_units):
    for q in range(n_units):
        xs = q % 2
        mbarrier.wait(xh_ready.index(xs), (q // 2) & 1)
        for c in gl.static_range(3):
            i = q * 3 + c
            s = i % 2
            mbarrier.wait(in_ready.index(s), (i // 2) & 1)
            if c == 2:
                tcgen05_mma(g_s.index(s).permute((1, 0)), xh_s.index(xs), dw_t.index(c), use_acc=q > 0,
                            mbarriers=[xh_free.index(xs)])
            else:
                tcgen05_mma(g_s.index(s).permute((1, 0)), xh_s.index(xs), dw_t.index(c), use_acc=q > 0)
            if c == 0:
                mbarrier.wait(dx_free, (q & 1) ^ 1)
                tcgen05_mma(g_s.index(s), w_s.index(s), dx_t, use_acc=False, mbarriers=[in_free.index(s)])
            elif c == 1:
                tcgen05_mma(g_s.index(s), w_s.index(s), dx_t, use_acc=True, mbarriers=[in_free.index(s)])
            else:
                tcgen05_mma(g_s.index(s), w_s.index(s), dx_t, use_acc=True, mbarriers=[in_free.index(s), dx_ready])
    tcgen05_commit(done_bar)


@gluon.jit
def _b_epi(dx_desc, res_desc, rstd_ptr, pw_ptr, dx_t, dw_t, xh_s, ys, xh_free, dx_ready, dx_free, done_bar, res_bar,
           T, n_units, UT: gl.constexpr, ABL: gl.constexpr):
    HC: gl.constexpr = 32
    NE: gl.constexpr = 128 // HC
    gl.static_assert(ys.shape[0] == NE)
    HR: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, HC), TensorMemoryLayout((128, HC), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    rows0 = gl.arange(0, 128, layout=gl.SliceLayout(1, HR))
    cols0 = gl.arange(0, HC, layout=gl.SliceLayout(0, HR))
    for q in range(n_units):
        u = pid + q * nprog
        xs = q % 2
        # The residual-stream gradient is staged in the output buffers and overwritten in place.
        tma.store_wait(0)
        gl.barrier()
        mbarrier.expect(res_bar, NE * UT * HC * 2)
        for e in gl.static_range(NE):
            tma.async_copy_global_to_shared(res_desc, [u * UT, e * HC], res_bar, ys.index(e))
        mbarrier.wait(dx_ready, q & 1)
        s1 = gl.zeros([128], gl.float32, gl.SliceLayout(1, HR))
        s2 = gl.zeros([128], gl.float32, gl.SliceLayout(1, HR))
        for e in gl.static_range(NE * (1 - ABL // 4 % 2)):
            d = dx_t.slice(e * HC, HC).load(HR)
            xv = xh_s.index(xs).slice(e * HC, HC, dim=1).load(HR).to(gl.float32)
            s1 += gl.sum(d, axis=1)
            s2 += gl.sum(d * xv, axis=1)
        s1 = s1 / 128
        s2 = s2 / 128
        rows = u * UT + rows0
        rstd = gl.load(rstd_ptr + rows, mask=rows < T, other=0.0)
        mbarrier.wait(res_bar, q & 1)
        for e in gl.static_range(NE):
            d = dx_t.slice(e * HC, HC).load(HR)
            xv = xh_s.index(xs).slice(e * HC, HC, dim=1).load(HR).to(gl.float32)
            res = ys.index(e).load(HR).to(gl.float32)
            out = rstd[:, None] * (d - s1[:, None] - xv * s2[:, None]) + res
            gl.barrier()
            ys.index(e).store(out.to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()
            tma.async_copy_shared_to_global(dx_desc, [u * UT, e * HC], ys.index(e))
        gl.barrier()
        mbarrier.arrive(dx_free)
        mbarrier.arrive(xh_free.index(xs))
    tma.store_wait(0)
    mbarrier.wait(done_bar, 0)
    for c in gl.static_range(3):
        for e in gl.static_range(NE):
            a = dw_t.index(c).slice(e * HC, HC).load(HR)
            gl.store(pw_ptr + pid * (384 * 128) + (c * 128 + rows0)[:, None] * 128 + (e * HC + cols0)[None, :], a)


@gluon.jit
def _b_colsum(pb_ptr, g_s, in_ready, in_free, n_units, UT: gl.constexpr, ABL: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])
    RB: gl.constexpr = 8
    pid = gl.program_id(0)
    acc0 = gl.zeros([RB, 128], gl.float32, L)
    acc1 = gl.zeros([RB, 128], gl.float32, L)
    acc2 = gl.zeros([RB, 128], gl.float32, L)
    for q in range(n_units):
        for c in gl.static_range(3):
            i = q * 3 + c
            s = i % 2
            mbarrier.wait(in_ready.index(s), (i // 2) & 1)
            part = gl.zeros([RB, 128], gl.float32, L)
            for r in gl.static_range((UT // RB) * (1 - ABL % 2)):
                part += g_s.index(s).slice(r * RB, RB, dim=0).load(L).to(gl.float32)
            if c == 0:
                acc0 += part
            elif c == 1:
                acc1 += part
            else:
                acc2 += part
            gl.barrier()
            mbarrier.arrive(in_free.index(s))
    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    rr = gl.arange(0, RB, layout=gl.SliceLayout(1, L))
    base = pb_ptr + pid * (3 * RB * 128) + rr[:, None] * 128 + cols[None, :]
    gl.store(base, acc0)
    gl.store(base + RB * 128, acc1)
    gl.store(base + 2 * RB * 128, acc2)


@gluon.jit
def qkv_bwd_kernel(pw_ptr, pb_ptr, rstd_ptr, g_desc, xh_desc, dx_desc, res_desc, w_desc, T,
                   UT: gl.constexpr, R: gl.constexpr, ABL: gl.constexpr = 0):
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    nu = gl.cdiv(T, UT)
    n_units = gl.cdiv(nu - pid, nprog)
    g_s = gl.allocate_shared_memory(gl.bfloat16, [2, UT, 128], g_desc.layout)
    w_s = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 128], w_desc.layout)
    xh_s = gl.allocate_shared_memory(gl.bfloat16, [2, UT, 128], xh_desc.layout)
    ys = gl.allocate_shared_memory(gl.bfloat16, [4, UT, 32], dx_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    in_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    in_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    res_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    xh_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    xh_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    dx_ready = gl.allocate_shared_memory(gl.int64, [1], BL)
    dx_free = gl.allocate_shared_memory(gl.int64, [1], BL)
    done_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    for i in gl.static_range(2):
        mbarrier.init(in_ready.index(i), count=1)
        mbarrier.init(in_free.index(i), count=2)
        mbarrier.init(xh_ready.index(i), count=1)
        mbarrier.init(xh_free.index(i), count=2)
    mbarrier.init(dx_ready, count=1)
    mbarrier.init(dx_free, count=1)
    mbarrier.init(done_bar, count=1)
    mbarrier.init(res_bar, count=1)
    fence_async_shared()
    a_l: gl.constexpr = TensorMemoryLayout((128, 128), col_stride=1)
    dx_t = allocate_tensor_memory(gl.float32, [128, 128], a_l)
    dw_t = allocate_tensor_memory(gl.float32, [3, 128, 128], a_l)
    gl.warp_specialize([
        (_b_epi, (dx_desc, res_desc, rstd_ptr, pw_ptr, dx_t, dw_t, xh_s, ys, xh_free, dx_ready, dx_free, done_bar,
                  res_bar, T, n_units, UT, ABL)),
        (_b_mma, (g_s, xh_s, w_s, dx_t, dw_t, in_ready, in_free, xh_ready, xh_free, dx_ready, dx_free, done_bar,
                  n_units)),
        (_b_loader, (g_desc, xh_desc, w_desc, g_s, xh_s, w_s, in_ready, in_free, xh_ready, xh_free, n_units, UT)),
        (_b_colsum, (pb_ptr, g_s, in_ready, in_free, n_units, UT, ABL)),
    ], [1, 1, 4], [R[0], R[1], R[2]])


def run_bwd(g, xh, rstd, res, wb, UT=128, R=(64, 48, 96), nprog=None, ABL=0):
    """g bf16 [T,384], xh/res bf16 [T,128], rstd fp32 [T], wb bf16 [384,128] -> dx, dWf fp32, dbf fp32."""
    T = g.shape[0]
    nu = triton.cdiv(T, UT)
    if nprog is None:
        nprog = min(nu, _nsm(g.device))
    dx = torch.empty_like(xh)
    pw = torch.empty((nprog, Q, D), device=g.device, dtype=torch.float32)
    pb = torch.empty((nprog, 3, 8, D), device=g.device, dtype=torch.float32)
    qkv_bwd_kernel[(nprog,)](pw, pb, rstd, _desc(g, [UT, 128]), _desc(xh, [UT, 128]), _desc(dx, [UT, 32]),
                             _desc(res, [UT, 32]), _desc(wb, [128, 128]), T, UT=UT, R=R, ABL=ABL, num_warps=4)
    return dx, pw.sum(0), pb.sum((0, 2)).reshape(Q)


@torch.library.custom_op("puffer_wayformer::ln_qkv_bwd", mutates_args=())
def _bwd_op(dqkv: torch.Tensor, xh: torch.Tensor, rstd: torch.Tensor, res: torch.Tensor, wf: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if xh.shape[0] == 0:
        return torch.empty_like(xh), wf.new_zeros((Q, D), dtype=torch.float32), wf.new_zeros((Q,), dtype=torch.float32)
    return run_bwd(dqkv.to(torch.bfloat16).contiguous(), xh, rstd, res.to(torch.bfloat16).contiguous(),
                   wf.to(torch.bfloat16).contiguous())


@_bwd_op.register_fake
def _(dqkv, xh, rstd, res, wf):
    return torch.empty_like(xh), wf.new_empty((Q, D), dtype=torch.float32), wf.new_empty((Q,), dtype=torch.float32)


def _setup_context(ctx, inputs, output):
    x, wf, bf = inputs
    qkv, xh, rstd = output
    ctx.save_for_backward(xh, rstd, wf)
    ctx.dtypes = (x.dtype, wf.dtype, bf.dtype)
    ctx.mark_non_differentiable(rstd)


def _backward(ctx, dqkv, dxh, drstd):
    # xh doubles as the handle of the residual stream: the gradient arriving on it (from
    # out_proj_residual) is the residual-path gradient of x and is added inside the kernel.
    xh, rstd, wf = ctx.saved_tensors
    tx, tw, tb = ctx.dtypes
    if dqkv is None:
        return (None if dxh is None else dxh.to(tx)), None, None
    if dxh is None:
        dxh = torch.zeros_like(xh)
    dx, dwf, dbf = torch.ops.puffer_wayformer.ln_qkv_bwd(dqkv, xh, rstd, dxh, wf)
    return dx.to(tx), dwf.to(tw), dbf.to(tb)


torch.library.register_autograd("puffer_wayformer::ln_qkv_fwd", _backward, setup_context=_setup_context)


def ln_qkv(x, ln_weight, ln_bias, in_proj_weight, in_proj_bias):
    """(qkv, stream): qkv = Linear(LayerNorm(x)) for eps=1e-5, D=128 -> 384 (bf16 matmul, fp32 accumulation).

    `stream` stands for x on the residual path: pass it to out_proj_residual as `carrier` so that the
    residual gradient of x is added by the backward kernel instead of a separate pass."""
    with torch.autocast("cuda", enabled=False):
        w = in_proj_weight.float()
        wf = w * ln_weight.float()
        bf = in_proj_bias.float() + w @ ln_bias.float()
        x2 = x.to(torch.bfloat16).contiguous()
        if torch.is_grad_enabled():
            qkv, stream, _ = torch.ops.puffer_wayformer.ln_qkv_fwd(x2, wf, bf)
        else:
            qkv, stream = torch.ops.puffer_wayformer.ln_qkv_infer(x2, wf, bf), None
    return qkv, stream
