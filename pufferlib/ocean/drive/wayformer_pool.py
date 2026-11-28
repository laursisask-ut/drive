"""Decoder cross-attention from per-scene query vectors, as softmax pooling (B200).

pooled[b, h] = sum_n p_hn xhat_n,  p = softmax_n(xhat_n . u[b, h] + bias_n),  xhat = LayerNorm(x) (no affine, eps 1e-5)
cast to bf16; products use bf16 operands with fp32 accumulation.

Gluon kernels (general per-scene u; no special case for a shared u is needed).  Tokens are read as TMA tiles on a
fixed 128-row grid, LayerNorm'ed in place in SMEM (bf16 xhat), and each (scene, tile) pair runs small tcgen05 MMAs:
  forward  (warp-specialized, 2 CTAs/SM): scores = tile @ u^T, p = 2^(score - ref), pooled^T += tile^T @ p.
  backward (single partition, 2 CTAs/SM): [dpn | sc] = tile @ [dp | u], de += [p | ds] @ [dp; u], du^T += tile^T @ ds,
           LayerNorm backward as dx = rstd * de + b_n * xhat + c_n with per-row b_n, c_n from the small products,
           written in place and stored by TMA.  Per-scene rows of u / dp / pooled / lse and the key bias arrive by TMA.
A CTA owns a contiguous range of tiles; scenes straddling two ranges add their du with atomics (du is zero-filled).
Requires C == 128, H == 4 and bf16 tokens (what wayformer.supported() guarantees).
"""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, tcgen05_mma, tcgen05_commit,
    mbarrier, tma, fence_async_shared)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# ------------------------------------------------------------------------------- Gluon forward (tcgen05 / TMA)
LOG2E = gl.constexpr(1.4426950408889634)
EPS = gl.constexpr(1e-5)
NEG = gl.constexpr(float("-inf"))
JUMP = gl.constexpr(64.0)


@gluon.jit
def _ex2(x):
    return gl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _lower_bound(Cu, n, val):
    lo = n * 0
    hi = n + 0
    while lo < hi:
        mid = (lo + hi) // 2
        if gl.load(Cu + mid) >= val:
            hi = mid
        else:
            lo = mid + 1
    return lo


@gluon.jit
def _loader(x_desc, x_s, x_ready, x_free, tl0, ntc, BT: gl.constexpr, NS: gl.constexpr):
    for k in range(ntc):
        slot = k % NS
        mbarrier.wait(x_free.index(slot), ((k // NS) & 1) ^ 1)
        mbarrier.expect(x_ready.index(slot), BT * 128 * 2)
        tma.async_copy_global_to_shared(x_desc, [(tl0 + k) * BT, 0], x_ready.index(slot), x_s.index(slot))


@gluon.jit
def _ln(Bias, x_s, b_s, rs_s, x_ready, xn_ready, tl0, ntc, T, BT: gl.constexpr, NS: gl.constexpr, CW: gl.constexpr,
        SAVE_RS: gl.constexpr):
    """LayerNorm (no affine) of each loaded tile, in place in SMEM (bf16 xhat); stages the key bias (and rstd)."""
    XR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, CW), TensorMemoryLayout((BT, CW), col_stride=1),
                                           gl.num_warps())
    r0 = gl.arange(0, BT, layout=gl.SliceLayout(1, XR))
    for k in range(ntc):
        slot = k % NS
        rows = (tl0 + k) * BT + r0
        bias = gl.load(Bias + rows, mask=rows < T, other=NEG)
        mbarrier.wait(x_ready.index(slot), (k // NS) & 1)
        xb = x_s.index(slot)
        s1 = gl.zeros([BT], gl.float32, gl.SliceLayout(1, XR))
        s2 = gl.zeros([BT], gl.float32, gl.SliceLayout(1, XR))
        for cc in gl.static_range(128 // CW):
            xc = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32)
            s1 += gl.sum(xc, axis=1)
            s2 += gl.sum(xc * xc, axis=1)
        mean = s1 * (1.0 / 128)
        rstd = gl.rsqrt(gl.maximum(s2 * (1.0 / 128) - mean * mean, 0.0) + EPS)
        nb = -mean * rstd
        for cc in gl.static_range(128 // CW):
            xc = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32)
            xb.slice(cc * CW, CW, dim=1).store((xc * rstd[:, None] + nb[:, None]).to(gl.bfloat16))
        b_s.index(slot).store(bias)
        if SAVE_RS:
            rs_s.index(slot).store(rstd)
        fence_async_shared()
        gl.barrier()
        mbarrier.arrive(xn_ready.index(slot))


@gluon.jit
def _f_prep(U, u_s, u_ready, u_free, b0, ns, H: gl.constexpr, HC: gl.constexpr, NU: gl.constexpr):
    PL: gl.constexpr = gl.BlockedLayout([128 // (32 * gl.num_warps()), HC], [32, 1], [gl.num_warps(), 1], [1, 0])
    cc = gl.arange(0, 128, layout=gl.SliceLayout(1, PL))
    hh = gl.arange(0, HC, layout=gl.SliceLayout(0, PL))
    hm = (hh[None, :] < H) & (cc[:, None] >= 0)
    for s in range(ns):
        i = s % NU
        u = gl.load(U + ((b0 + s) * H + hh)[None, :] * 128 + cc[:, None], mask=hm, other=0.0)
        mbarrier.wait(u_free.index(i), ((s // NU) & 1) ^ 1)
        u_s.index(i).slice(0, HC, dim=1).store(u.to(gl.bfloat16))
        fence_async_shared()
        gl.barrier()
        mbarrier.arrive(u_ready.index(i))


@gluon.jit
def _f_scm(Cu, x_s, u_s, sc_t, xn_ready, u_ready, u_free, sc_ready, sc_free, b0, ns, tl0,
           BT: gl.constexpr, NS: gl.constexpr, NU: gl.constexpr, NSC: gl.constexpr):
    q = ns * 0
    for s in range(ns):
        b = b0 + s
        start = gl.load(Cu + b)
        end = gl.load(Cu + b + 1)
        lo = start // BT
        hi = gl.maximum(lo, (end - 1) // BT)
        mbarrier.wait(u_ready.index(s % NU), (s // NU) & 1)
        for t in range(lo, hi + 1):
            k = t - tl0
            slot = k % NS
            mbarrier.wait(xn_ready.index(slot), (k // NS) & 1)
            mbarrier.wait(sc_free.index(q % NSC), ((q // NSC) & 1) ^ 1)
            tcgen05_mma(x_s.index(slot), u_s.index(s % NU), sc_t.index(q % NSC), use_acc=False,
                        mbarriers=[sc_ready.index(q % NSC), u_free.index(s % NU)], mbarrier_preds=[t >= lo, t == hi])
            q += 1


@gluon.jit
def _f_accm(Cu, x_s, p_s, acc_t, p_ready, p_free, x_free, fin, b0, ns, tl0,
            BT: gl.constexpr, NS: gl.constexpr, NP: gl.constexpr):
    q = ns * 0
    for s in range(ns):
        b = b0 + s
        start = gl.load(Cu + b)
        end = gl.load(Cu + b + 1)
        lo = start // BT
        hi = gl.maximum(lo, (end - 1) // BT)
        for t in range(lo, hi + 1):
            slot = (t - tl0) % NS
            mbarrier.wait(p_ready.index(q % NP), (q // NP) & 1)
            tcgen05_mma(x_s.index(slot).permute((1, 0)), p_s.index(q % NP), acc_t.index(s % 2), use_acc=t > lo,
                        mbarriers=[p_free.index(q % NP)])
            tcgen05_commit(x_free.index(slot), pred=(t < hi) | (s == ns - 1) | ((end // BT) != t))
            tcgen05_commit(fin.index(s % 2), pred=t == hi)
            q += 1


@gluon.jit
def _f_final(P, Lse, acc_t, fin, b, s, ref, den, H: gl.constexpr, HC: gl.constexpr, LA: gl.constexpr):
    HA: gl.constexpr = gl.SliceLayout(0, LA)
    cc = gl.arange(0, 128, layout=gl.SliceLayout(1, LA))
    hh = gl.arange(0, HC, layout=HA)
    mbarrier.wait(fin.index(s % 2), (s // 2) & 1)
    acc = acc_t.index(s % 2).slice(0, HC).load(LA)
    den_a = gl.convert_layout(den, HA)
    hm = (hh[None, :] < H) & (cc[:, None] >= 0)
    gl.store(P + (b * H + hh)[None, :] * 128 + cc[:, None], acc / den_a[None, :], mask=hm)
    lse = gl.convert_layout(ref + gl.log2(den), HA)
    lse2 = lse[None, :] + gl.zeros([128, HC], gl.float32, LA)
    gl.store(Lse + (b * H + hh)[None, :] + cc[:, None] * 0, lse2, mask=(hh[None, :] < H) & (cc[:, None] == 0))


@gluon.jit
def _f_soft(Bias, Cu, P, Lse, p_s, b_s, sc_t, acc_t, sc_ready, sc_free, p_ready, p_free, fin,
            b0, ns, tl0, H: gl.constexpr, HC: gl.constexpr, BT: gl.constexpr, NS: gl.constexpr, NSC: gl.constexpr,
            NP: gl.constexpr):
    L: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, HC), TensorMemoryLayout((BT, HC), col_stride=1),
                                          gl.num_warps())
    LA: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, HC), TensorMemoryLayout((128, HC), col_stride=1),
                                           gl.num_warps())
    LF: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, 16), TensorMemoryLayout((128, 16), col_stride=1),
                                           gl.num_warps())
    RL: gl.constexpr = gl.SliceLayout(1, L)
    HL: gl.constexpr = gl.SliceLayout(0, L)
    r0 = gl.arange(0, BT, layout=RL)
    q = ns * 0
    pend = ns < 0
    pb = ns * 0
    pref = gl.zeros([HC], gl.float32, HL)
    pden = gl.zeros([HC], gl.float32, HL)
    for s in range(ns):
        b = b0 + s
        start = gl.load(Cu + b)
        end = gl.load(Cu + b + 1)
        lo = start // BT
        hi = gl.maximum(lo, (end - 1) // BT)
        ref = gl.zeros([HC], gl.float32, HL)
        den = gl.zeros([HC], gl.float32, HL)
        for t in range(lo, hi + 1):
            slot = (t - tl0) % NS
            mbarrier.wait(sc_ready.index(q % NSC), (q // NSC) & 1)
            scx = sc_t.index(q % NSC).slice(0, HC).load(L)
            bias = b_s.index(slot).load(RL)
            gl.barrier()
            mbarrier.arrive(sc_free.index(q % NSC))
            rows = t * BT + r0
            rmask = (rows >= start) & (rows < end)
            sc = gl.where(rmask[:, None], (scx + bias[:, None]) * LOG2E, NEG)
            mj = gl.max(sc, axis=0)
            mj = gl.where(mj == NEG, 0.0, mj)
            if t == lo:
                ref = mj
            else:
                if gl.max(mj - ref, axis=0) > JUMP:
                    # rare: later tile of the scene has far larger scores; re-reference the accumulators
                    nref = gl.maximum(ref, mj)
                    alpha = _ex2(ref - nref)
                    mbarrier.wait(p_free.index((q - 1) % NP), ((q - 1) // NP) & 1)
                    a = acc_t.index(s % 2).slice(0, HC).load(LA)
                    acc_t.index(s % 2).slice(0, HC).store(a * gl.convert_layout(alpha, gl.SliceLayout(0, LA))[None, :])
                    gl.barrier()
                    den = den * alpha
                    ref = nref
            p = _ex2(sc - ref[None, :]).to(gl.bfloat16)
            den += gl.sum(p.to(gl.float32), axis=0)
            mbarrier.wait(p_free.index(q % NP), ((q // NP) & 1) ^ 1)
            p_s.index(q % NP).slice(0, HC, dim=1).store(p)
            fence_async_shared()
            gl.barrier()
            mbarrier.arrive(p_ready.index(q % NP))
            if pend:
                _f_final(P, Lse, acc_t, fin, pb, s - 1, pref, pden, H, HC, LA)
                pend = ns < 0
            q += 1
        pend = ns > 0
        pb = b
        pref = ref
        pden = den
    if pend:
        _f_final(P, Lse, acc_t, fin, pb, ns - 1, pref, pden, H, HC, LA)


@gluon.jit
def pool_fwd_kernel(x_desc, U, Bias, Cu, P, Lse, T, B, H: gl.constexpr, HC: gl.constexpr, BT: gl.constexpr,
                    NS: gl.constexpr, NU: gl.constexpr, NSC: gl.constexpr, NP: gl.constexpr, CW: gl.constexpr,
                    WS: gl.constexpr, WP: gl.constexpr, R: gl.constexpr):
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, BT)
    t0 = ((pid.to(gl.int64) * ntiles) // nprog).to(gl.int32)
    t1 = (((pid + 1).to(gl.int64) * ntiles) // nprog).to(gl.int32)
    b0 = _lower_bound(Cu, B, t0 * BT)
    b1 = _lower_bound(Cu, B, t1 * BT)
    if pid == nprog - 1:
        b1 = B + 0
    ns = b1 - b0
    tl0 = ns * 0
    ntc = ns * 0
    if ns > 0:
        tl0 = gl.load(Cu + b0) // BT
        st = gl.load(Cu + b1 - 1)
        en = gl.load(Cu + b1)
        ntc = gl.maximum(st // BT, (en - 1) // BT) - tl0 + 1
    x_s = gl.allocate_shared_memory(gl.bfloat16, [NS, BT, 128], x_desc.layout)
    u_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([128, 16], gl.bfloat16)
    p_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BT, 16], gl.bfloat16)
    u_s = gl.allocate_shared_memory(gl.bfloat16, [NU, 128, 16], u_l)
    p_s = gl.allocate_shared_memory(gl.bfloat16, [NP, BT, 16], p_l)
    v1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    b_s = gl.allocate_shared_memory(gl.float32, [NS, BT], v1)
    ZL: gl.constexpr = gl.BlockedLayout([1, 16], [32, 1], [gl.num_warps(), 1], [1, 0])
    for i in gl.static_range(NU):
        u_s.index(i).store(gl.zeros([128, 16], gl.bfloat16, ZL))
    for i in gl.static_range(NP):
        p_s.index(i).store(gl.zeros([BT, 16], gl.bfloat16, ZL))
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    x_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    x_free = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    xn_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    u_ready = gl.allocate_shared_memory(gl.int64, [NU, 1], BL)
    u_free = gl.allocate_shared_memory(gl.int64, [NU, 1], BL)
    sc_ready = gl.allocate_shared_memory(gl.int64, [NSC, 1], BL)
    sc_free = gl.allocate_shared_memory(gl.int64, [NSC, 1], BL)
    p_ready = gl.allocate_shared_memory(gl.int64, [NP, 1], BL)
    p_free = gl.allocate_shared_memory(gl.int64, [NP, 1], BL)
    fin = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    for i in gl.static_range(NS):
        mbarrier.init(x_ready.index(i), count=1)
        mbarrier.init(x_free.index(i), count=1)
        mbarrier.init(xn_ready.index(i), count=1)
    for i in gl.static_range(NU):
        mbarrier.init(u_ready.index(i), count=1)
        mbarrier.init(u_free.index(i), count=1)
    for i in gl.static_range(NSC):
        mbarrier.init(sc_ready.index(i), count=1)
        mbarrier.init(sc_free.index(i), count=1)
    for i in gl.static_range(NP):
        mbarrier.init(p_ready.index(i), count=1)
        mbarrier.init(p_free.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(fin.index(i), count=1)
    fence_async_shared()
    gl.barrier()
    sc_t = allocate_tensor_memory(gl.float32, [NSC, BT, 16], TensorMemoryLayout((BT, 16), col_stride=1))
    acc_t = allocate_tensor_memory(gl.float32, [2, 128, 16], TensorMemoryLayout((128, 16), col_stride=1))
    gl.warp_specialize([
        (_f_soft, (Bias, Cu, P, Lse, p_s, b_s, sc_t, acc_t, sc_ready, sc_free, p_ready, p_free, fin, b0, ns, tl0,
                   H, HC, BT, NS, NSC, NP)),
        (_f_scm, (Cu, x_s, u_s, sc_t, xn_ready, u_ready, u_free, sc_ready, sc_free, b0, ns, tl0, BT, NS, NU, NSC)),
        (_f_accm, (Cu, x_s, p_s, acc_t, p_ready, p_free, x_free, fin, b0, ns, tl0, BT, NS, NP)),
        (_loader, (x_desc, x_s, x_ready, x_free, tl0, ntc, BT, NS)),
        (_ln, (Bias, x_s, b_s, b_s, x_ready, xn_ready, tl0, ntc, T, BT, NS, CW, False)),
        (_f_prep, (U, u_s, u_ready, u_free, b0, ns, H, HC, NU)),
    ], [1, 1, 1, WS, WP], [R[0], R[0], R[0], R[1], R[2]])


def _desc(t, block, dtype=gl.bfloat16):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, dtype))


# ------------------------------------------------------------------------------ Gluon backward (tcgen05 / TMA)
@gluon.jit
def _load_tile(x_desc, b_desc, x_s, b_s, x_ready, t, slot, BT: gl.constexpr):
    mbarrier.expect(x_ready.index(slot), BT * 128 * 2 + BT * 4)
    tma.async_copy_global_to_shared(x_desc, [t * BT, 0], x_ready.index(slot), x_s.index(slot))
    tma.async_copy_global_to_shared(b_desc, [0, t * BT], x_ready.index(slot), b_s.index(slot))


@gluon.jit
def _ln_tile(xb, BT: gl.constexpr, CW: gl.constexpr, XR: gl.constexpr):
    s1 = gl.zeros([BT], gl.float32, gl.SliceLayout(1, XR))
    s2 = gl.zeros([BT], gl.float32, gl.SliceLayout(1, XR))
    for cc in gl.static_range(128 // CW):
        xc = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32)
        s1 += gl.sum(xc, axis=1)
        s2 += gl.sum(xc * xc, axis=1)
    mean = s1 * (1.0 / 128)
    rstd = gl.rsqrt(gl.maximum(s2 * (1.0 / 128) - mean * mean, 0.0) + EPS)
    nb = -mean * rstd
    for cc in gl.static_range(128 // CW):
        xc = xb.slice(cc * CW, CW, dim=1).load(XR).to(gl.float32)
        xb.slice(cc * CW, CW, dim=1).store((xc * rstd[:, None] + nb[:, None]).to(gl.bfloat16))
    return rstd


@gluon.jit
def _stage(u_desc, dp_desc, po_desc, l_desc, uf_s, dpf_s, pof_s, lse_s, bar, b, H: gl.constexpr):
    mbarrier.expect(bar, 3 * H * 128 * 4 + H * 4)
    tma.async_copy_global_to_shared(u_desc, [b * H, 0], bar, uf_s)
    tma.async_copy_global_to_shared(dp_desc, [b * H, 0], bar, dpf_s)
    tma.async_copy_global_to_shared(po_desc, [b * H, 0], bar, pof_s)
    tma.async_copy_global_to_shared(l_desc, [b, 0], bar, lse_s)


@gluon.jit
def _b_final(DU, du_t, b, inside, H: gl.constexpr, LA: gl.constexpr):
    cc = gl.arange(0, 128, layout=gl.SliceLayout(1, LA))
    hh = gl.arange(0, H, layout=gl.SliceLayout(0, LA))
    du = du_t.slice(0, H).load(LA)
    off = (b * H + hh)[None, :] * 128 + cc[:, None]
    if inside:
        gl.store(DU + off, du)
    else:
        gl.atomic_add(DU + off, du)


@gluon.jit
def pool_bwd_gkernel(x_desc, dx_desc, b_desc, u_desc, dp_desc, po_desc, l_desc, Cu, DU, T, B,
                    H: gl.constexpr, BT: gl.constexpr, CW: gl.constexpr, EC: gl.constexpr):
    NS: gl.constexpr = 2
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw == 4)
    L: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, H), TensorMemoryLayout((BT, H), col_stride=1), nw)
    LA: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, H), TensorMemoryLayout((128, H), col_stride=1), nw)
    XR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, CW), TensorMemoryLayout((BT, CW), col_stride=1), nw)
    ER: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, EC), TensorMemoryLayout((BT, EC), col_stride=1), nw)
    RL: gl.constexpr = gl.SliceLayout(1, L)
    HL: gl.constexpr = gl.SliceLayout(0, L)
    RE: gl.constexpr = gl.SliceLayout(1, ER)
    UT: gl.constexpr = gl.BlockedLayout([H, 1], [1, 32], [1, nw], [0, 1])
    BB: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, nw], [1, 0])
    LV: gl.constexpr = gl.BlockedLayout([1, H], [32, 1], [nw, 1], [1, 0])
    ZL: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [nw, 1], [1, 0])
    r0 = gl.arange(0, BT, layout=RL)

    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, BT)
    t0 = ((pid.to(gl.int64) * ntiles) // nprog).to(gl.int32)
    t1 = (((pid + 1).to(gl.int64) * ntiles) // nprog).to(gl.int32)
    bf = _lower_bound(Cu + 1, B, t0 * BT + 1)
    b1 = _lower_bound(Cu, B, t1 * BT)
    ns = b1 - bf
    if t1 <= t0:
        ns = ns * 0

    x_s = gl.allocate_shared_memory(gl.bfloat16, [NS, BT, 128], x_desc.layout)
    b_s = gl.allocate_shared_memory(gl.float32, [NS, 1, BT], b_desc.layout)
    uf_s = gl.allocate_shared_memory(gl.float32, [H, 128], u_desc.layout)
    dpf_s = gl.allocate_shared_memory(gl.float32, [H, 128], u_desc.layout)
    pof_s = gl.allocate_shared_memory(gl.float32, [H, 128], u_desc.layout)
    lse_s = gl.allocate_shared_memory(gl.float32, [1, H], l_desc.layout)
    ud_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([128, 32], gl.bfloat16)
    pd_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BT, 32], gl.bfloat16)
    ds_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BT, 16], gl.bfloat16)
    ud_s = gl.allocate_shared_memory(gl.bfloat16, [128, 32], ud_l)      # columns [dp (16) | u (16)]
    pd_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 32], pd_l)       # columns [p (16) | ds (16)]
    ds_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 16], ds_l)
    ud_s.store(gl.zeros([128, 32], gl.bfloat16, ZL))
    pd_s.store(gl.zeros([BT, 32], gl.bfloat16, ZL))
    ds_s.store(gl.zeros([BT, 16], gl.bfloat16, ZL))
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    x_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    sf_ready = gl.allocate_shared_memory(gl.int64, [1], BL)
    sc_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    pm_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    for i in gl.static_range(NS):
        mbarrier.init(x_ready.index(i), count=1)
    mbarrier.init(sf_ready, count=1)
    mbarrier.init(sc_bar, count=1)
    mbarrier.init(pm_bar, count=1)
    fence_async_shared()
    gl.barrier()

    scd_t = allocate_tensor_memory(gl.float32, [BT, 32], TensorMemoryLayout((BT, 32), col_stride=1))
    du_t = allocate_tensor_memory(gl.float32, [128, 16], TensorMemoryLayout((128, 16), col_stride=1))
    de_t = allocate_tensor_memory(gl.float32, [BT, 128], TensorMemoryLayout((BT, 128), col_stride=1))

    if ns > 0:
        _load_tile(x_desc, b_desc, x_s, b_s, x_ready, t0, t0 % NS, BT)
        _stage(u_desc, dp_desc, po_desc, l_desc, uf_s, dpf_s, pof_s, lse_s, sf_ready, bf, H)

    tcur = ns * 0 - 1
    q = ns * 0
    pend = ns < 0
    pb = ns * 0
    pin = ns < 0
    bias = gl.zeros([BT], gl.float32, RL)
    rstd = gl.zeros([BT], gl.float32, RL)
    bc = gl.zeros([BT], gl.float32, RL)
    c0 = gl.zeros([BT], gl.float32, RL)
    for s in range(ns):
        b = bf + s
        start = gl.load(Cu + b)
        end = gl.load(Cu + b + 1)
        lo = gl.maximum(start // BT, t0)
        hi = gl.minimum(gl.maximum(start // BT, (end - 1) // BT), t1 - 1)
        # per-scene operands: fp32 rows staged by TMA -> bf16 MMA operands and small register vectors
        mbarrier.wait(sf_ready, s & 1)
        if q > 0:
            mbarrier.wait(pm_bar, (q - 1) & 1)
        uf = uf_s.load(UT).to(gl.bfloat16)
        dpf = dpf_s.load(UT)
        dpb = dpf.to(gl.bfloat16)
        pof = pof_s.load(UT)
        ud_s.slice(0, H, dim=1).store(gl.permute(dpb, (1, 0)))
        ud_s.slice(16, H, dim=1).store(gl.permute(uf, (1, 0)))
        su = gl.convert_layout(gl.sum(uf.to(gl.float32), axis=1), HL)
        sdp = gl.convert_layout(gl.sum(dpb.to(gl.float32), axis=1), HL)
        dl = gl.convert_layout(gl.sum(dpf * pof, axis=1), HL)
        lse = gl.convert_layout(gl.reshape(lse_s.load(LV), [H]), HL)
        gl.barrier()
        if s + 1 < ns:
            _stage(u_desc, dp_desc, po_desc, l_desc, uf_s, dpf_s, pof_s, lse_s, sf_ready, b + 1, H)
        for t in range(lo, hi + 1):
            slot = t % NS
            first = t != tcur
            if first:
                mbarrier.wait(x_ready.index(slot), ((t - t0) // NS) & 1)
                rstd = gl.convert_layout(_ln_tile(x_s.index(slot), BT, CW, XR), RL)
                bias = gl.convert_layout(gl.reshape(b_s.index(slot).load(BB), [BT]), RL)
                tcur = t
                if t + 1 < t1:
                    tma.store_wait(0)
                    gl.barrier()
                    _load_tile(x_desc, b_desc, x_s, b_s, x_ready, t + 1, (t + 1) % NS, BT)
            fence_async_shared()
            gl.barrier()
            tcgen05_mma(x_s.index(slot), ud_s, scd_t, use_acc=False, mbarriers=[sc_bar])
            if q > 0:
                mbarrier.wait(pm_bar, (q - 1) & 1)
            if pend:
                _b_final(DU, du_t, pb, pin, H, LA)
                pend = ns < 0
            mbarrier.wait(sc_bar, q & 1)
            dpn = scd_t.slice(0, H).load(L)
            sc0 = scd_t.slice(16, H).load(L)
            rows = t * BT + r0
            rmask = (rows >= start) & (rows < end)
            p = _ex2((sc0 + bias[:, None]) * LOG2E - lse[None, :])
            p = gl.where(rmask[:, None], p, 0.0)
            ds = p * (dpn - dl[None, :])
            pb16 = p.to(gl.bfloat16)
            ds16 = ds.to(gl.bfloat16)
            pf = pb16.to(gl.float32)
            dsf = ds16.to(gl.float32)
            m1 = gl.sum(pf * sdp[None, :] + dsf * su[None, :], axis=1) * (1.0 / 128)
            m2 = gl.sum(pf * dpn + dsf * sc0, axis=1) * (1.0 / 128)
            bc = gl.where(rmask, -rstd * m2, bc)
            c0 = gl.where(rmask, -rstd * m1, c0)
            pd_s.slice(0, H, dim=1).store(pb16)
            pd_s.slice(16, H, dim=1).store(ds16)
            ds_s.slice(0, H, dim=1).store(ds16)
            fence_async_shared()
            gl.barrier()
            tcgen05_mma(pd_s, ud_s.permute((1, 0)), de_t, use_acc=first == False)
            tcgen05_mma(x_s.index(slot).permute((1, 0)), ds_s, du_t, use_acc=t > lo, mbarriers=[pm_bar])
            if (t < hi) | (s == ns - 1) | ((end // BT) != t):
                # tile complete: LayerNorm backward, in place, then TMA store
                mbarrier.wait(pm_bar, q & 1)
                a_e = gl.convert_layout(rstd, RE)
                b_e = gl.convert_layout(bc, RE)
                c_e = gl.convert_layout(c0, RE)
                xb = x_s.index(slot)
                for e in gl.static_range(128 // EC):
                    de = de_t.slice(e * EC, EC).load(ER)
                    xh = xb.slice(e * EC, EC, dim=1).load(ER).to(gl.float32)
                    dx = a_e[:, None] * de + (b_e[:, None] * xh + c_e[:, None])
                    xb.slice(e * EC, EC, dim=1).store(dx.to(gl.bfloat16))
                fence_async_shared()
                gl.barrier()
                tma.async_copy_shared_to_global(dx_desc, [t * BT, 0], xb)
            q += 1
        pend = ns > 0
        pb = b
        pin = (start >= t0 * BT) & (end <= t1 * BT)
    if pend:
        mbarrier.wait(pm_bar, (q - 1) & 1)
        _b_final(DU, du_t, pb, pin, H, LA)
    tma.store_wait(0)


# ---------------------------------------------------------------------------------------------------- host side
GCFG = dict(BT=128, NS=2, NU=2, NSC=4, NP=2, CW=32, WS=4, WP=1, R=(32, 64, 48), ctas=2, maxnreg=64)   # Gluon fwd
GBCFG = dict(BT=128, CW=64, EC=64, ctas=2)                                                     # Gluon bwd
_NSM = {}


def _nsm(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]


def _check(e, u):
    B, H, C = u.shape
    if C != 128 or H != 4 or e.dtype != torch.bfloat16:
        raise ValueError(f"attn_pool needs bf16 tokens with C=128 and H=4, got {e.dtype}, C={C}, H={H}")


def _gluon_fwd(e, u, bias, cu, pooled, lse):
    c = GCFG
    T = e.shape[0]
    B, H, C = u.shape
    BT = c["BT"]
    nprog = max(1, min(_nsm(e.device) * c["ctas"], triton.cdiv(T, BT)))
    pool_fwd_kernel[(nprog,)](_desc(e, [BT, 128]), u, bias, cu, pooled, lse, T, B, H=H, HC=4, BT=BT, NS=c["NS"],
                              NU=c["NU"], NSC=c["NSC"], NP=c["NP"], CW=c["CW"], WS=c["WS"], WP=c["WP"], R=c["R"],
                              num_warps=4, maxnreg=c["maxnreg"])


@torch.library.custom_op("puffer_wayformer::attn_pool_fwd", mutates_args=())
def attn_pool_fwd(e: torch.Tensor, u: torch.Tensor, bias: torch.Tensor, cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, C = u.shape
    _check(e, u)
    T = e.shape[0]
    pooled = torch.empty((B, H, C), dtype=torch.float32, device=e.device)
    lse = torch.empty((B, H), dtype=torch.float32, device=e.device)
    if B == 0:
        return pooled, lse
    if T == 0:
        return pooled.fill_(float("nan")), lse.fill_(float("-inf"))
    e = e.contiguous()
    u = u.float().contiguous()
    bias = bias.float().contiguous()
    cu = cu.to(torch.int32).contiguous()
    _gluon_fwd(e, u, bias, cu, pooled, lse)
    return pooled, lse


@attn_pool_fwd.register_fake
def _(e, u, bias, cu):
    B, H, C = u.shape
    return u.new_empty((B, H, C), dtype=torch.float32), u.new_empty((B, H), dtype=torch.float32)


@torch.library.custom_op("puffer_wayformer::attn_pool_bwd", mutates_args=())
def attn_pool_bwd(e: torch.Tensor, u: torch.Tensor, bias: torch.Tensor, cu: torch.Tensor, pooled: torch.Tensor,
                  lse: torch.Tensor, dp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, C = u.shape
    _check(e, u)
    de = torch.empty_like(e)
    T = e.shape[0]
    if B == 0 or T == 0:
        return de, torch.zeros((B, H, C), dtype=torch.float32, device=e.device)
    e = e.contiguous()
    u = u.float().contiguous()
    bias = bias.float().contiguous()
    cu = cu.to(torch.int32).contiguous()
    pooled = pooled.contiguous()
    lse = lse.contiguous()
    dp = dp.float().contiguous()
    c = GBCFG
    BT = c["BT"]
    # scenes that straddle two CTAs' tile ranges accumulate du with atomics
    du = torch.zeros((B, H, C), dtype=torch.float32, device=e.device)
    nprog = max(1, min(_nsm(e.device) * c["ctas"], triton.cdiv(T, BT)))
    f32 = gl.float32
    pool_bwd_gkernel[(nprog,)](
        _desc(e, [BT, 128]), _desc(de, [BT, 128]), _desc(torch.as_strided(bias, (1, T), (4, 1)), [1, BT], f32),
        _desc(u.view(B * H, C), [H, 128], f32), _desc(dp.view(B * H, C), [H, 128], f32),
        _desc(pooled.view(B * H, C), [H, 128], f32), _desc(lse, [1, H], f32), cu, du, T, B,
        H=H, BT=BT, CW=c["CW"], EC=c["EC"], num_warps=4)
    return de, du


@attn_pool_bwd.register_fake
def _(e, u, bias, cu, pooled, lse, dp):
    B, H, C = u.shape
    return torch.empty_like(e), u.new_empty((B, H, C), dtype=torch.float32)


def _setup(ctx, inputs, output):
    e, u, bias, cu = inputs
    pooled, lse = output
    ctx.save_for_backward(e, u, bias, cu, pooled, lse)
    ctx.mark_non_differentiable(lse)


def _backward(ctx, dp, dlse):
    e, u, bias, cu, pooled, lse = ctx.saved_tensors
    de, du = attn_pool_bwd(e, u, bias, cu, pooled, lse, dp)
    return de, du, None, None


attn_pool_fwd.register_autograd(_backward, setup_context=_setup)


def attn_pool(e, u, bias, cu):
    """e [T,C] bf16 pre-final-LayerNorm (no affine, eps 1e-5) residual stream, u [B,H,C] fp32 (log-scale query directions), bias [T] fp32, cu [B+1] int32."""
    return attn_pool_fwd(e, u.float().contiguous(), bias, cu)[0]
