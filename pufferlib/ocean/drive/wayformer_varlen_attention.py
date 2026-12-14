"""Variable-length self-attention with per-key additive bias for B200 (sm_100), v3.

    out = varlen_attention(qkv, bias, cu_seqlens, max_seqlen)

  qkv bf16 [T, 3, 4, 32] contiguous, bias fp32 [T], cu_seqlens int32 [B+1], max_seqlen python int (or None).
  out bf16 [T, 4, 32];  out[i,h] = sum_j softmax_j(q_i.k_j/sqrt(32) + bias_j) v_j over j in i's sequence.

Sequences are sorted by length (descending) on device and split into buckets of 32 key positions
(L in (32(n-1), 32n], n=1..8). Short scenes use Triton. Longer ones run persistent Gluon/tcgen05 kernels specialised for N=32n
keys (tight tiles: N split into power-of-two MMA pieces, warps whose 32 query rows are all past the
sequence end skip the softmax). Forward: q tiles of 128 rows, S = QK^T (+bias folded in as an extra K=16
MMA, hi/lo bf16 split) in TMEM, softmax in 1 thread/row, P aliased into TMEM as the PV MMA operand.
Backward: S^T = K Q^T orientation (P^T, dS^T stay in TMEM as MMA operands), delta computed in-kernel,
no atomics. Sequences longer than 256 use Triton fallback kernels (only launched if max_seqlen > 256).
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, tma, mbarrier, tcgen05_mma, tcgen05_commit,
    fence_async_shared)

LOG2E = 1.4426950408889634


@gluon.jit
def _warp_id(x):
    t = gl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r,r", [x], dtype=gl.int32, is_pure=True, pack=1)
    return t // 32


@gluon.constexpr_function
def _p2(x, k):
    parts = []
    while x > 0:
        p = 1
        while p * 2 <= x:
            p *= 2
        p = min(p, 128)
        parts.append(p)
        x -= p
    return parts[k] if k < len(parts) else 0


@gluon.jit
def _part_max(s_tmem, OFF: gl.constexpr, SZ: gl.constexpr, m, row_l: gl.constexpr, num_warps: gl.constexpr):
    tl_: gl.constexpr = TensorMemoryLayout((128, SZ), col_stride=1)
    rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, SZ), tl_, num_warps)
    x = s_tmem.slice(OFF, SZ).load(rl)
    return gl.maximum(m, gl.convert_layout(gl.max(x, axis=1), row_l))


@gluon.jit
def _part_exp(s_tmem, p_tmem, OFF: gl.constexpr, SZ: gl.constexpr, m, l, C: gl.constexpr, active,
              row_l: gl.constexpr, num_warps: gl.constexpr):
    tl_: gl.constexpr = TensorMemoryLayout((128, SZ), col_stride=1)
    rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, SZ), tl_, num_warps)
    if active:
        mm = gl.convert_layout(m, gl.SliceLayout(1, rl))
        p = _ex2(s_tmem.slice(OFF, SZ).load(rl) * C - mm[:, None])
        l = l + gl.convert_layout(gl.sum(p, axis=1), row_l)
    else:
        p = gl.zeros([128, SZ], gl.float32, rl)
    p_tmem.slice(OFF, SZ).store(p.to(gl.bfloat16))
    return l


@gluon.jit
def _ex2(x):
    return gl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _tma_rows(d32, d64, d128, d256, SZ: gl.constexpr, r, c, bar, dst):
    if SZ == 32:
        tma.async_copy_global_to_shared(d32, [r, c], bar, dst)
    elif SZ == 64:
        tma.async_copy_global_to_shared(d64, [r, c], bar, dst)
    elif SZ == 128:
        tma.async_copy_global_to_shared(d128, [r, c], bar, dst)
    elif SZ == 256:
        tma.async_copy_global_to_shared(d256, [r, c], bar, dst)


@gluon.jit
def _meta(SS, SLn, lo, w, H: gl.constexpr, NQT: gl.constexpr):
    si = w // (H * NQT)
    return gl.load(SS + lo + si), gl.load(SLn + lo + si)


@gluon.jit
def _issue_load_n(d32, d64, d128, d256, start, L, Bias, w, q_s, k_s, v_s, bar,
                  H: gl.constexpr, D: gl.constexpr, NQT: gl.constexpr, NA: gl.constexpr,
                  CA: gl.constexpr, CB: gl.constexpr, CC: gl.constexpr, bl1: gl.constexpr, BSCALE: gl.constexpr):
    r = w % (H * NQT)
    h = r % H
    qt = r // H
    cols = gl.arange(0, NA, bl1)
    b = gl.load(Bias + start + cols, mask=cols < L, other=float("-inf")) * BSCALE
    mbarrier.expect(bar, (128 + 2 * (CA + CB + CC)) * D * 2)
    tma.async_copy_global_to_shared(d128, [start + qt * 128, h * D], bar, q_s)
    for t in gl.static_range(2):
        dst = k_s if t == 0 else v_s
        col = (1 + t) * H * D + h * D
        _tma_rows(d32, d64, d128, d256, CA, start, col, bar, dst.slice(0, CA))
        if CB > 0:
            _tma_rows(d32, d64, d128, d256, CB, start + CA, col, bar, dst.slice(CA, CB))
        if CC > 0:
            _tma_rows(d32, d64, d128, d256, CC, start + CA + CB, col, bar, dst.slice(CA + CB, CC))
    return start, L, h, qt, b


@gluon.jit
def _fwdn_kernel(d32, d64, d128, d256, Bias, SS, SLn, Cnt, Out, Lse, T,
                 H: gl.constexpr, D: gl.constexpr, N: gl.constexpr, NA: gl.constexpr, TA: gl.constexpr,
                 CA: gl.constexpr, CB: gl.constexpr, CC: gl.constexpr, NQT: gl.constexpr,
                 BUCKET: gl.constexpr, C: gl.constexpr, SL: gl.constexpr, BSCALE: gl.constexpr,
                 WSKIP: gl.constexpr, num_warps: gl.constexpr):
    BM: gl.constexpr = 128
    lo = gl.load(Cnt + BUCKET)
    hi = gl.load(Cnt + BUCKET - 1)
    n_units = (hi - lo) * (H * NQT)
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)

    lay: gl.constexpr = d128.layout
    q_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, D], lay)
    k_s = gl.allocate_shared_memory(gl.bfloat16, [2, NA, D], lay)
    v_s = gl.allocate_shared_memory(gl.bfloat16, [2, NA, D], lay)
    e_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([NA, 16], gl.bfloat16)
    eq_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 16], gl.bfloat16)
    bb_s = gl.allocate_shared_memory(gl.bfloat16, [NA, 16], e_l)
    one_s = gl.allocate_shared_memory(gl.bfloat16, [BM, 16], eq_l)
    ex_l: gl.constexpr = gl.BlockedLayout([1, 16], [32, 1], [num_warps, 1], [1, 0])
    ec = gl.arange(0, 16, gl.SliceLayout(0, ex_l))
    ones_t = gl.where(ec[None, :] < 2, 1.0, 0.0) + gl.zeros([BM, 16], gl.float32, ex_l)
    one_s.store(ones_t.to(gl.bfloat16))
    ld_bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    s_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    o_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(ld_bar.index(0), count=1)
    mbarrier.init(ld_bar.index(1), count=1)
    mbarrier.init(s_bar, count=1)
    mbarrier.init(o_bar, count=1)

    s_tl: gl.constexpr = TensorMemoryLayout((BM, TA), col_stride=1)
    o_tl: gl.constexpr = TensorMemoryLayout((BM, D), col_stride=1)
    s_tmem = allocate_tensor_memory(gl.float32, [BM, TA], s_tl)
    p_tmem = s_tmem.slice(0, TA // 2)._reinterpret(gl.bfloat16, [BM, TA], s_tl)
    o_tmem = s_tmem.slice(N // 2, D)._reinterpret(gl.float32, [BM, D], o_tl)
    sl_tl: gl.constexpr = TensorMemoryLayout((BM, SL), col_stride=1)
    sl_rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, SL), sl_tl, num_warps)
    o_rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, D), o_tl, num_warps)
    srow_l: gl.constexpr = gl.SliceLayout(1, sl_rl)
    orow_l: gl.constexpr = gl.SliceLayout(1, o_rl)
    bl1: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    st_bl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [num_warps, 1], [1, 0])
    wid = _warp_id(pid)

    w0 = gl.maximum(gl.minimum(pid, n_units - 1), 0)
    st0, L0 = _meta(SS, SLn, lo, w0, H, NQT)
    w1 = gl.maximum(gl.minimum(pid + nprog, n_units - 1), 0)
    stn, Ln = _meta(SS, SLn, lo, w1, H, NQT)
    start, L, h, qt, b = _issue_load_n(d32, d64, d128, d256, st0, L0, Bias, w0, q_s.index(0), k_s.index(0), v_s.index(0),
                                       ld_bar.index(0), H, D, NQT, NA, CA, CB, CC, bl1, BSCALE)
    i = 0
    for w in range(pid, n_units, nprog):
        buf = i % 2
        bx = gl.convert_layout(b, gl.SliceLayout(1, ex_l))
        bhi = bx.to(gl.bfloat16).to(gl.float32)
        blo = gl.where(bhi == float("-inf"), 0.0, bx - bhi)
        et = gl.where(ec[None, :] == 0, bhi[:, None], gl.where(ec[None, :] == 1, blo[:, None], 0.0))
        bb_s.store(et.to(gl.bfloat16))
        fence_async_shared()
        gl.barrier()
        mbarrier.wait(ld_bar.index(buf), (i // 2) & 1)
        qb = q_s.index(buf)
        kb = k_s.index(buf)
        tcgen05_mma(qb, kb.slice(0, CA).permute((1, 0)), s_tmem.slice(0, CA), use_acc=False)
        tcgen05_mma(one_s, bb_s.slice(0, CA).permute((1, 0)), s_tmem.slice(0, CA), use_acc=True)
        if CB > 0:
            tcgen05_mma(qb, kb.slice(CA, CB).permute((1, 0)), s_tmem.slice(CA, CB), use_acc=False)
            tcgen05_mma(one_s, bb_s.slice(CA, CB).permute((1, 0)), s_tmem.slice(CA, CB), use_acc=True)
        if CC > 0:
            tcgen05_mma(qb, kb.slice(CA + CB, CC).permute((1, 0)), s_tmem.slice(CA + CB, CC), use_acc=False)
            tcgen05_mma(one_s, bb_s.slice(CA + CB, CC).permute((1, 0)), s_tmem.slice(CA + CB, CC), use_acc=True)
        tcgen05_commit(s_bar)
        cur_start = start
        cur_L = L
        cur_h = h
        cur_qt = qt
        if w + nprog < n_units:
            start, L, h, qt, b = _issue_load_n(d32, d64, d128, d256, stn, Ln, Bias, w + nprog, q_s.index(1 - buf),
                                               k_s.index(1 - buf), v_s.index(1 - buf), ld_bar.index(1 - buf),
                                               H, D, NQT, NA, CA, CB, CC, bl1, BSCALE)
            w2 = gl.minimum(w + 2 * nprog, n_units - 1)
            stn, Ln = _meta(SS, SLn, lo, w2, H, NQT)
        mbarrier.wait(s_bar, i & 1)
        m = gl.full([BM], 0.0, gl.float32, srow_l)
        l = gl.full([BM], 1.0, gl.float32, srow_l)
        active = (cur_qt * BM + (wid % 4) * 32 < cur_L) or (not WSKIP)
        P0: gl.constexpr = _p2(N, 0)
        P1: gl.constexpr = _p2(N, 1)
        P2: gl.constexpr = _p2(N, 2)
        m = gl.full([BM], float("-inf"), gl.float32, srow_l)
        if active:
            m = _part_max(s_tmem, 0, P0, m, srow_l, num_warps)
            if P1 > 0:
                m = _part_max(s_tmem, P0, P1, m, srow_l, num_warps)
            if P2 > 0:
                m = _part_max(s_tmem, P0 + P1, P2, m, srow_l, num_warps)
        m = m * C
        l = gl.zeros([BM], gl.float32, srow_l)
        l = _part_exp(s_tmem, p_tmem, 0, P0, m, l, C, active, srow_l, num_warps)
        if P1 > 0:
            l = _part_exp(s_tmem, p_tmem, P0, P1, m, l, C, active, srow_l, num_warps)
        if P2 > 0:
            l = _part_exp(s_tmem, p_tmem, P0 + P1, P2, m, l, C, active, srow_l, num_warps)
        gl.barrier()
        vb = v_s.index(buf)
        tcgen05_mma(p_tmem.slice(0, CA), vb.slice(0, CA), o_tmem, use_acc=False)
        if CB > 0:
            tcgen05_mma(p_tmem.slice(CA, CB), vb.slice(CA, CB), o_tmem, use_acc=True)
        if CC > 0:
            tcgen05_mma(p_tmem.slice(CA + CB, CC), vb.slice(CA + CB, CC), o_tmem, use_acc=True)
        tcgen05_commit(o_bar)
        mbarrier.wait(o_bar, i & 1)
        o = o_tmem.load(o_rl)
        o = gl.convert_layout((o / gl.convert_layout(l, orow_l)[:, None]).to(gl.bfloat16), st_bl)
        rows = cur_qt * BM + gl.arange(0, BM, gl.SliceLayout(1, st_bl))
        dcol = gl.arange(0, D, gl.SliceLayout(0, st_bl))
        gl.store(Out + (cur_start + rows).to(gl.int64)[:, None] * (H * D) + cur_h * D + dcol[None, :], o, mask=(rows < cur_L)[:, None])
        rows1 = cur_qt * BM + gl.arange(0, BM, bl1)
        lse = gl.convert_layout(m + gl.log2(l), bl1)
        gl.store(Lse + cur_h * T + cur_start + rows1, lse, mask=rows1 < cur_L)
        i += 1
    if pid >= n_units:
        mbarrier.wait(ld_bar.index(0), 0)
    mbarrier.invalidate(ld_bar.index(0))
    mbarrier.invalidate(ld_bar.index(1))
    mbarrier.invalidate(s_bar)
    mbarrier.invalidate(o_bar)



@gluon.constexpr_function
def _seg(N, i):
    return N if N <= 128 else (128 if i == 0 else N - 128)


@gluon.jit
def _tma_span(d32, d64, d128, d256, X: gl.constexpr, r, c, bar, dst, off: gl.constexpr):
    # load X rows (multiple of 32) starting at global row r into dst rows [off, off+X)
    A: gl.constexpr = _p2(X, 0)
    B: gl.constexpr = _p2(X, 1)
    C: gl.constexpr = _p2(X, 2)
    _tma_rows(d32, d64, d128, d256, A, r, c, bar, dst.slice(off, A))
    if B > 0:
        _tma_rows(d32, d64, d128, d256, B, r + A, c, bar, dst.slice(off + A, B))
    if C > 0:
        _tma_rows(d32, d64, d128, d256, C, r + A + B, c, bar, dst.slice(off + A + B, C))


@gluon.jit
def _mma_qcols(a, b_s, boff: gl.constexpr, acc_tmem, X: gl.constexpr):
    # acc[:, 0:X] = a @ b_s[boff:boff+X]^T   (N split into pow2 parts)
    A: gl.constexpr = _p2(X, 0)
    B: gl.constexpr = _p2(X, 1)
    C: gl.constexpr = _p2(X, 2)
    tcgen05_mma(a, b_s.slice(boff, A).permute((1, 0)), acc_tmem.slice(0, A), use_acc=False)
    if B > 0:
        tcgen05_mma(a, b_s.slice(boff + A, B).permute((1, 0)), acc_tmem.slice(A, B), use_acc=False)
    if C > 0:
        tcgen05_mma(a, b_s.slice(boff + A + B, C).permute((1, 0)), acc_tmem.slice(A + B, C), use_acc=False)


@gluon.jit
def _mma_kred_tmem(a_tmem, b_s, boff: gl.constexpr, acc_tmem, X: gl.constexpr):
    # acc = a_tmem[:, 0:X] @ b_s[boff:boff+X]   (K split)
    A: gl.constexpr = _p2(X, 0)
    B: gl.constexpr = _p2(X, 1)
    C: gl.constexpr = _p2(X, 2)
    tcgen05_mma(a_tmem.slice(0, A), b_s.slice(boff, A), acc_tmem, use_acc=False)
    if B > 0:
        tcgen05_mma(a_tmem.slice(A, B), b_s.slice(boff + A, B), acc_tmem, use_acc=True)
    if C > 0:
        tcgen05_mma(a_tmem.slice(A + B, C), b_s.slice(boff + A + B, C), acc_tmem, use_acc=True)


@gluon.jit
def _mma_dq(ds_s, k_s, acc_tmem, X: gl.constexpr):
    # acc[q, :] = sum_{kv < X} ds_s[kv, q] * k_s[kv, :]
    A: gl.constexpr = _p2(X, 0)
    B: gl.constexpr = _p2(X, 1)
    C: gl.constexpr = _p2(X, 2)
    tcgen05_mma(ds_s.slice(0, A).permute((1, 0)), k_s.slice(0, A), acc_tmem, use_acc=False)
    if B > 0:
        tcgen05_mma(ds_s.slice(A, B).permute((1, 0)), k_s.slice(A, B), acc_tmem, use_acc=True)
    if C > 0:
        tcgen05_mma(ds_s.slice(A + B, C).permute((1, 0)), k_s.slice(A + B, C), acc_tmem, use_acc=True)



@gluon.jit
def _bwdn_kernel(dq32, dq64, dq128, dq256, do32, do64, do128, do256, Bias, SS, SLn, Cnt, Out, DOut, Lse, DQKV, T,
                 H: gl.constexpr, D: gl.constexpr, N: gl.constexpr, NA: gl.constexpr, BUCKET: gl.constexpr,
                 C: gl.constexpr, SCALE: gl.constexpr, SL: gl.constexpr, num_warps: gl.constexpr):
    B_: gl.constexpr = 128
    NKV: gl.constexpr = 1 if N <= 128 else 2
    lo = gl.load(Cnt + BUCKET)
    hi = gl.load(Cnt + BUCKET - 1)
    n_units = (hi - lo) * H
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    wid = _warp_id(pid)

    lay: gl.constexpr = dq128.layout
    q_s = gl.allocate_shared_memory(gl.bfloat16, [NA, D], lay)
    do_s = gl.allocate_shared_memory(gl.bfloat16, [NA, D], lay)
    k_s = gl.allocate_shared_memory(gl.bfloat16, [NKV, B_, D], lay)
    v_s = gl.allocate_shared_memory(gl.bfloat16, [NKV, B_, D], lay)
    pp_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([B_, B_], gl.bfloat16)
    ds_s = gl.allocate_shared_memory(gl.bfloat16, [B_, B_], pp_l)
    v1_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    lse_s = gl.allocate_shared_memory(gl.float32, [NKV * B_], v1_l)
    del_s = gl.allocate_shared_memory(gl.float32, [NKV * B_], v1_l)
    ld_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    s_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    g_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(ld_bar, count=1)
    mbarrier.init(s_bar, count=1)
    mbarrier.init(g_bar, count=1)

    s_tl: gl.constexpr = TensorMemoryLayout((B_, B_), col_stride=1)
    a_tl: gl.constexpr = TensorMemoryLayout((B_, D), col_stride=1)
    st = allocate_tensor_memory(gl.float32, [2, B_, B_], s_tl)
    s_tmem = st.index(0)
    dp_tmem = st.index(1)
    pT_tmem = s_tmem.slice(0, B_ // 2)._reinterpret(gl.bfloat16, [B_, B_], s_tl)
    dsT_tmem = dp_tmem.slice(0, B_ // 2)._reinterpret(gl.bfloat16, [B_, B_], s_tl)
    dv_tmem = s_tmem.slice(B_ // 2, D)._reinterpret(gl.float32, [B_, D], a_tl)
    dk_tmem = s_tmem.slice(B_ // 2 + D, D)._reinterpret(gl.float32, [B_, D], a_tl)
    dq_tmem = dp_tmem.slice(B_ // 2, D)._reinterpret(gl.float32, [B_, D], a_tl)
    sl_tl: gl.constexpr = TensorMemoryLayout((B_, SL), col_stride=1)
    sl_rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (B_, SL), sl_tl, num_warps)
    a_rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (B_, D), a_tl, num_warps)
    srow_l: gl.constexpr = gl.SliceLayout(1, sl_rl)
    scol_l: gl.constexpr = gl.SliceLayout(0, sl_rl)
    o_bl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [num_warps, 1], [1, 0])
    bl1: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    r_o = gl.arange(0, B_, gl.SliceLayout(1, o_bl))
    c_o = gl.arange(0, D, gl.SliceLayout(0, o_bl))
    rr = gl.arange(0, B_, bl1)

    ph = 0
    lph = 0
    for w in range(pid, n_units, nprog):
        si = w // H
        h = w % H
        start = gl.load(SS + lo + si)
        L = gl.load(SLn + lo + si)
        RK1: gl.constexpr = N - B_
        mbarrier.expect(ld_bar, (2 * N + 2 * (N if NKV == 1 else 128 + RK1)) * D * 2)
        _tma_span(dq32, dq64, dq128, dq256, N, start, h * D, ld_bar, q_s, 0)
        _tma_span(do32, do64, do128, do256, N, start, h * D, ld_bar, do_s, 0)
        if NKV == 1:
            _tma_span(dq32, dq64, dq128, dq256, N, start, H * D + h * D, ld_bar, k_s.index(0), 0)
            _tma_span(dq32, dq64, dq128, dq256, N, start, 2 * H * D + h * D, ld_bar, v_s.index(0), 0)
        else:
            _tma_span(dq32, dq64, dq128, dq256, 128, start, H * D + h * D, ld_bar, k_s.index(0), 0)
            _tma_span(dq32, dq64, dq128, dq256, 128, start, 2 * H * D + h * D, ld_bar, v_s.index(0), 0)
            _tma_span(dq32, dq64, dq128, dq256, RK1, start + 128, H * D + h * D, ld_bar, k_s.index(1), 0)
            _tma_span(dq32, dq64, dq128, dq256, RK1, start + 128, 2 * H * D + h * D, ld_bar, v_s.index(1), 0)
        for t in gl.static_range(NKV):
            rows = t * B_ + r_o
            om = (rows < L)[:, None]
            ooff = (start + rows).to(gl.int64)[:, None] * (H * D) + h * D + c_o[None, :]
            o_t = gl.load(Out + ooff, mask=om, other=0.0).to(gl.float32)
            do_t = gl.load(DOut + ooff, mask=om, other=0.0).to(gl.float32)
            del_s.slice(t * B_, B_).store(gl.convert_layout(gl.sum(o_t * do_t, axis=1), bl1))
            r1 = t * B_ + rr
            lse_s.slice(t * B_, B_).store(gl.load(Lse + h * T + start + r1, mask=r1 < L, other=float("inf")))
        gl.barrier()
        mbarrier.wait(ld_bar, lph)
        lph ^= 1
        dq0 = gl.zeros([B_, D], gl.float32, a_rl)
        dq1 = gl.zeros([B_, D], gl.float32, a_rl)
        for j in gl.static_range(NKV):
            kr = j * B_ + gl.arange(0, B_, srow_l)
            b_row = gl.load(Bias + start + kr, mask=kr < L, other=float("-inf")) * 1.4426950408889634
            dk = gl.zeros([B_, D], gl.float32, a_rl)
            dv = gl.zeros([B_, D], gl.float32, a_rl)
            active = wid * 32 < _seg(N, j)
            for i in gl.static_range(NKV):
                _mma_qcols(k_s.index(j), q_s, i * B_, s_tmem, _seg(N, i))
                _mma_qcols(v_s.index(j), do_s, i * B_, dp_tmem, _seg(N, i))
                tcgen05_commit(s_bar)
                mbarrier.wait(s_bar, ph)
                for c in gl.static_range(_seg(N, i) // SL):
                    if active:
                        lse_c = lse_s.slice(i * B_ + c * SL, SL).load(scol_l)
                        del_c = del_s.slice(i * B_ + c * SL, SL).load(scol_l)
                        pt = gl.exp2(s_tmem.slice(c * SL, SL).load(sl_rl) * C + (b_row[:, None] - lse_c[None, :]))
                        dst = pt * (dp_tmem.slice(c * SL, SL).load(sl_rl) - del_c[None, :])
                    else:
                        pt = gl.zeros([B_, SL], gl.float32, sl_rl)
                        dst = gl.zeros([B_, SL], gl.float32, sl_rl)
                    pT_tmem.slice(c * SL, SL).store(pt.to(gl.bfloat16))
                    dsb = dst.to(gl.bfloat16)
                    dsT_tmem.slice(c * SL, SL).store(dsb)
                    ds_s.slice(c * SL, SL, dim=1).store(dsb)
                fence_async_shared()
                gl.barrier()
                _mma_kred_tmem(pT_tmem, do_s, i * B_, dv_tmem, _seg(N, i))
                _mma_kred_tmem(dsT_tmem, q_s, i * B_, dk_tmem, _seg(N, i))
                _mma_dq(ds_s, k_s.index(j), dq_tmem, _seg(N, j))
                tcgen05_commit(g_bar)
                mbarrier.wait(g_bar, ph)
                ph ^= 1
                dv += dv_tmem.load(a_rl)
                dk += dk_tmem.load(a_rl)
                if i == 0:
                    dq0 += dq_tmem.load(a_rl)
                else:
                    dq1 += dq_tmem.load(a_rl)
                gl.barrier()
            rows = j * B_ + r_o
            rm = (rows < L)[:, None]
            gptr = DQKV + (start + rows).to(gl.int64)[:, None] * (3 * H * D) + h * D + c_o[None, :]
            gl.store(gptr + H * D, gl.convert_layout((dk * SCALE).to(gl.bfloat16), o_bl), mask=rm)
            gl.store(gptr + 2 * H * D, gl.convert_layout(dv.to(gl.bfloat16), o_bl), mask=rm)
        for i in gl.static_range(NKV):
            rows = i * B_ + r_o
            rm = (rows < L)[:, None]
            gptr = DQKV + (start + rows).to(gl.int64)[:, None] * (3 * H * D) + h * D + c_o[None, :]
            if i == 0:
                gl.store(gptr, gl.convert_layout((dq0 * SCALE).to(gl.bfloat16), o_bl), mask=rm)
            else:
                gl.store(gptr, gl.convert_layout((dq1 * SCALE).to(gl.bfloat16), o_bl), mask=rm)
    mbarrier.invalidate(ld_bar)
    mbarrier.invalidate(s_bar)
    mbarrier.invalidate(g_bar)



@gluon.jit
def _bload_n(dq32, dq64, dq128, dq256, do32, do64, do128, do256, o32, o64, o128, o256, start, h, bar, q_s, do_s, o_s, k_s, v_s,
             H: gl.constexpr, D: gl.constexpr, N: gl.constexpr, NKV: gl.constexpr):
    RK1: gl.constexpr = N - 128
    mbarrier.expect(bar, (3 * N + 2 * (N if NKV == 1 else 128 + RK1)) * D * 2)
    _tma_span(dq32, dq64, dq128, dq256, N, start, h * D, bar, q_s, 0)
    _tma_span(do32, do64, do128, do256, N, start, h * D, bar, do_s, 0)
    _tma_span(o32, o64, o128, o256, N, start, h * D, bar, o_s, 0)
    if NKV == 1:
        _tma_span(dq32, dq64, dq128, dq256, N, start, H * D + h * D, bar, k_s.index(0), 0)
        _tma_span(dq32, dq64, dq128, dq256, N, start, 2 * H * D + h * D, bar, v_s.index(0), 0)
    else:
        _tma_span(dq32, dq64, dq128, dq256, 128, start, H * D + h * D, bar, k_s.index(0), 0)
        _tma_span(dq32, dq64, dq128, dq256, 128, start, 2 * H * D + h * D, bar, v_s.index(0), 0)
        _tma_span(dq32, dq64, dq128, dq256, RK1, start + 128, H * D + h * D, bar, k_s.index(1), 0)
        _tma_span(dq32, dq64, dq128, dq256, RK1, start + 128, 2 * H * D + h * D, bar, v_s.index(1), 0)


@gluon.jit
def _lse_load(Lse, T, start, L, h, rr, NKV: gl.constexpr):
    l0 = gl.load(Lse + h * T + start + rr, mask=rr < L, other=float("inf"))
    l1 = l0
    if NKV == 2:
        l1 = gl.load(Lse + h * T + start + 128 + rr, mask=(128 + rr) < L, other=float("inf"))
    return l0, l1


@gluon.jit
def _bwdn2_kernel(dq32, dq64, dq128, dq256, do32, do64, do128, do256, o32, o64, o128, o256, Bias, SS, SLn, Cnt, Lse, DQKV, Scr, T,
                  H: gl.constexpr, D: gl.constexpr, N: gl.constexpr, NA: gl.constexpr, BUCKET: gl.constexpr,
                  C: gl.constexpr, SCALE: gl.constexpr, SL: gl.constexpr, num_warps: gl.constexpr, V: gl.constexpr = 0):
    B_: gl.constexpr = 128
    NKV: gl.constexpr = 1 if N <= 128 else 2
    lo = gl.load(Cnt + BUCKET)
    hi = gl.load(Cnt + BUCKET - 1)
    n_units = (hi - lo) * H
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    wid = _warp_id(pid)

    lay: gl.constexpr = dq128.layout
    NA2: gl.constexpr = NA if NA >= 128 else 128
    q_s = gl.allocate_shared_memory(gl.bfloat16, [NA, D], lay)
    do_s = gl.allocate_shared_memory(gl.bfloat16, [NA2, D], lay)
    k_s = gl.allocate_shared_memory(gl.bfloat16, [NKV, B_, D], lay)
    v_s = gl.allocate_shared_memory(gl.bfloat16, [NKV, B_, D], lay)
    pp_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([B_, B_], gl.bfloat16)
    ds_s = gl.allocate_shared_memory(gl.bfloat16, [B_, B_], pp_l)
    o_s = ds_s._reinterpret(gl.bfloat16, [4 * B_, D], lay).slice(0, NA2)
    v1_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    lse_s = gl.allocate_shared_memory(gl.float32, [NKV * B_], v1_l)
    del_s = gl.allocate_shared_memory(gl.float32, [NKV * B_], v1_l)
    ld_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    s_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    g_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(ld_bar, count=1)
    mbarrier.init(s_bar, count=1)
    mbarrier.init(g_bar, count=1)

    s_tl: gl.constexpr = TensorMemoryLayout((B_, B_), col_stride=1)
    a_tl: gl.constexpr = TensorMemoryLayout((B_, D), col_stride=1)
    st = allocate_tensor_memory(gl.float32, [2, B_, B_], s_tl)
    s_tmem = st.index(0)
    dp_tmem = st.index(1)
    pT_tmem = s_tmem.slice(0, B_ // 2)._reinterpret(gl.bfloat16, [B_, B_], s_tl)
    dsT_tmem = dp_tmem.slice(0, B_ // 2)._reinterpret(gl.bfloat16, [B_, B_], s_tl)
    dv_tmem = s_tmem.slice(B_ // 2, D)._reinterpret(gl.float32, [B_, D], a_tl)
    dk_tmem = s_tmem.slice(B_ // 2 + D, D)._reinterpret(gl.float32, [B_, D], a_tl)
    dq_tmem = dp_tmem.slice(B_ // 2, D)._reinterpret(gl.float32, [B_, D], a_tl)
    sl_tl: gl.constexpr = TensorMemoryLayout((B_, SL), col_stride=1)
    sl_rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (B_, SL), sl_tl, num_warps)
    a_rl: gl.constexpr = get_tmem_reg_layout(gl.float32, (B_, D), a_tl, num_warps)
    srow_l: gl.constexpr = gl.SliceLayout(1, sl_rl)
    scol_l: gl.constexpr = gl.SliceLayout(0, sl_rl)
    o_bl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [num_warps, 1], [1, 0])
    bl1: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    r_o = gl.arange(0, B_, gl.SliceLayout(1, o_bl))
    c_o = gl.arange(0, D, gl.SliceLayout(0, o_bl))
    rr = gl.arange(0, B_, bl1)
    ar = gl.arange(0, B_, gl.SliceLayout(1, a_rl))
    ac = gl.arange(0, D, gl.SliceLayout(0, a_rl))
    scr_off = (pid * 4 * B_ + ar[:, None]) * D + ac[None, :]   # slot s at + s * B_ * D

    w0 = gl.maximum(gl.minimum(pid, n_units - 1), 0)
    c_start = gl.load(SS + lo + w0 // H)
    c_L = gl.load(SLn + lo + w0 // H)
    c_h = w0 % H
    w1 = gl.maximum(gl.minimum(pid + nprog, n_units - 1), 0)
    n_start = gl.load(SS + lo + w1 // H)
    n_L = gl.load(SLn + lo + w1 // H)
    _bload_n(dq32, dq64, dq128, dq256, do32, do64, do128, do256, o32, o64, o128, o256, c_start, c_h, ld_bar, q_s, do_s, o_s, k_s, v_s, H, D, N, NKV)
    lse0, lse1 = _lse_load(Lse, T, c_start, c_L, c_h, rr, NKV)

    ph = 0
    lph = 0
    for w in range(pid, n_units, nprog):
        start = c_start
        L = c_L
        h = c_h
        if V == 3:
            if w != pid:
                _bload_n(dq32, dq64, dq128, dq256, do32, do64, do128, do256, o32, o64, o128, o256, start, h, ld_bar, q_s, do_s, o_s, k_s, v_s, H, D, N, NKV)
                lse0, lse1 = _lse_load(Lse, T, start, L, h, rr, NKV)
        mbarrier.wait(ld_bar, lph)
        lph ^= 1
        for t in gl.static_range(NKV if V != 2 else 0):
            o_t = o_s.slice(t * B_, B_).load(o_bl).to(gl.float32)
            do_t = do_s.slice(t * B_, B_).load(o_bl).to(gl.float32)
            del_s.slice(t * B_, B_).store(gl.convert_layout(gl.sum(o_t * do_t, axis=1), bl1))
        lse_s.slice(0, B_).store(lse0)
        if NKV == 2:
            lse_s.slice(B_, B_).store(lse1)
        gl.barrier()
        for j in gl.static_range(NKV):
            kr = j * B_ + gl.arange(0, B_, srow_l)
            b_row = gl.load(Bias + start + kr, mask=kr < L, other=float("-inf")) * 1.4426950408889634
            active = wid * 32 < _seg(N, j)
            for i in gl.static_range(NKV):
                _mma_qcols(k_s.index(j), q_s, i * B_, s_tmem, _seg(N, i))
                _mma_qcols(v_s.index(j), do_s, i * B_, dp_tmem, _seg(N, i))
                tcgen05_commit(s_bar)
                mbarrier.wait(s_bar, ph)
                for c in gl.static_range(_seg(N, i) // SL):
                    if active:
                        lse_c = lse_s.slice(i * B_ + c * SL, SL).load(scol_l)
                        del_c = del_s.slice(i * B_ + c * SL, SL).load(scol_l)
                        pt = gl.exp2(s_tmem.slice(c * SL, SL).load(sl_rl) * C + (b_row[:, None] - lse_c[None, :]))
                        dst = pt * (dp_tmem.slice(c * SL, SL).load(sl_rl) - del_c[None, :])
                    else:
                        pt = gl.zeros([B_, SL], gl.float32, sl_rl)
                        dst = gl.zeros([B_, SL], gl.float32, sl_rl)
                    pT_tmem.slice(c * SL, SL).store(pt.to(gl.bfloat16))
                    dsb = dst.to(gl.bfloat16)
                    dsT_tmem.slice(c * SL, SL).store(dsb)
                    ds_s.slice(c * SL, SL, dim=1).store(dsb)
                fence_async_shared()
                gl.barrier()
                _mma_kred_tmem(pT_tmem, do_s, i * B_, dv_tmem, _seg(N, i))
                _mma_kred_tmem(dsT_tmem, q_s, i * B_, dk_tmem, _seg(N, i))
                _mma_dq(ds_s, k_s.index(j), dq_tmem, _seg(N, j))
                tcgen05_commit(g_bar)
                if NKV == 2 and j == 1:
                    if V == 1:
                        dq_prev = gl.zeros([B_, D], gl.float32, a_rl)
                    else:
                        dq_prev = gl.load(Scr + scr_off + i * B_ * D)
                mbarrier.wait(g_bar, ph)
                ph ^= 1
                if (j == NKV - 1) and (i == NKV - 1) and V != 3:
                    # all smem inputs consumed: prefetch next unit
                    if w + nprog < n_units:
                        _bload_n(dq32, dq64, dq128, dq256, do32, do64, do128, do256, o32, o64, o128, o256, n_start, (w + nprog) % H, ld_bar,
                                 q_s, do_s, o_s, k_s, v_s, H, D, N, NKV)
                        lse0, lse1 = _lse_load(Lse, T, n_start, n_L, (w + nprog) % H, rr, NKV)
                dvp = dv_tmem.load(a_rl)
                dkp = dk_tmem.load(a_rl)
                dqp = dq_tmem.load(a_rl)
                gl.barrier()
                if NKV == 1:
                    dv = dvp
                    dk = dkp
                    dq = dqp
                else:
                    if i == 0:
                        dk = dkp
                        dv = dvp
                    else:
                        dk += dkp
                        dv += dvp
                    if j == 0:
                        if V != 1:
                            gl.store(Scr + scr_off + i * B_ * D, dqp)
                    else:
                        dq = dqp + dq_prev
                if i == NKV - 1:
                    rows = j * B_ + r_o
                    gptr = DQKV + (start + rows).to(gl.int64)[:, None] * (3 * H * D) + h * D + c_o[None, :]
                    gl.store(gptr + H * D, gl.convert_layout((dk * SCALE).to(gl.bfloat16), o_bl), mask=(rows < L)[:, None])
                    gl.store(gptr + 2 * H * D, gl.convert_layout(dv.to(gl.bfloat16), o_bl), mask=(rows < L)[:, None])
                if j == NKV - 1:
                    rows = i * B_ + r_o
                    gptr = DQKV + (start + rows).to(gl.int64)[:, None] * (3 * H * D) + h * D + c_o[None, :]
                    gl.store(gptr, gl.convert_layout((dq * SCALE).to(gl.bfloat16), o_bl), mask=(rows < L)[:, None])
        c_start = n_start
        c_L = n_L
        c_h = (w + nprog) % H
        w2 = gl.minimum(w + 2 * nprog, n_units - 1)
        n_start = gl.load(SS + lo + w2 // H)
        n_L = gl.load(SLn + lo + w2 // H)
    if pid >= n_units:
        mbarrier.wait(ld_bar, 0)
    mbarrier.invalidate(ld_bar)
    mbarrier.invalidate(s_bar)
    mbarrier.invalidate(g_bar)



@triton.jit
def _fwd_tail_kernel(QKV, Bias, CU, Perm, Cnt, Out, Lse, T, H: tl.constexpr, D: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, C: tl.constexpr):
    # fallback for sequences longer than 256 (bucket 3); online softmax, mma.sync
    RS: tl.constexpr = 3 * H * D
    lo = tl.load(Cnt + 9)
    hi = tl.load(Cnt + 8)
    d = tl.arange(0, D)
    for w in range(tl.program_id(0), (hi - lo) * H, tl.num_programs(0)):
        s = tl.load(Perm + lo + w // H)
        h = w % H
        start = tl.load(CU + s)
        L = tl.load(CU + s + 1) - start
        start64 = start.to(tl.int64)
        base = QKV + start64 * RS + h * D
        for qb in range(0, L, BM):
            rm = qb + tl.arange(0, BM)
            mm = rm < L
            q = tl.load(base + rm[:, None] * RS + d[None, :], mm[:, None], 0.0)
            m_i = tl.full((BM,), float("-inf"), tl.float32)
            l_i = tl.zeros((BM,), tl.float32)
            acc = tl.zeros((BM, D), tl.float32)
            for kb in range(0, L, BN):
                rn = kb + tl.arange(0, BN)
                mn = rn < L
                k = tl.load(base + H * D + rn[:, None] * RS + d[None, :], mn[:, None], 0.0)
                v = tl.load(base + 2 * H * D + rn[:, None] * RS + d[None, :], mn[:, None], 0.0)
                b = tl.load(Bias + start64 + rn, mn, float("-inf")) * (1.4426950408889634 / C)
                sc = tl.dot(q, tl.trans(k), tl.broadcast_to(b[None, :], (BM, BN)))
                m_new = tl.maximum(m_i, tl.max(sc, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.exp2((m_i - m_safe) * C)
                p = tl.exp2(sc * C - (m_safe * C)[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
                m_i = m_new
            o = acc / l_i[:, None]
            tl.store(Out + (start64 + rm[:, None]) * (H * D) + h * D + d[None, :], o.to(tl.bfloat16), mm[:, None])
            tl.store(Lse + h * T + start64 + rm, m_i * C + tl.log2(l_i), mm)

@triton.jit
def _bwd_dq_kernel(QKV, Bias, CU, Perm, Cnt, NB, SKIP1: tl.constexpr, Out, DO, Lse, Delta, DQKV, T, H: tl.constexpr, D: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, C: tl.constexpr, SM_SCALE: tl.constexpr, NS: tl.constexpr):
    RS: tl.constexpr = 3 * H * D
    for w in range(tl.program_id(0), tl.load(Cnt + 8) * H, tl.num_programs(0)):
        idx = w // H
        if SKIP1:  # only sequences with L > 256 (sorted first); the rest use the gluon kernels
            valid = idx < tl.load(Cnt + 8)
        else:
            valid = idx < NB
        s = tl.load(Perm + tl.minimum(idx, NB))
        h = w % H
        start = tl.load(CU + s)
        L = tl.where(valid, tl.load(CU + s + 1) - start, 0)
        start64 = start.to(tl.int64)
        base = QKV + start64 * RS + h * D
        d = tl.arange(0, D)
        for qb in range(0, L, BM):
            rm = qb + tl.arange(0, BM)
            mm = rm < L
            q = tl.load(base + rm[:, None] * RS + d[None, :], mm[:, None], 0.0)
            ooff = (start64 + rm[:, None]) * (H * D) + h * D + d[None, :]
            do = tl.load(DO + ooff, mm[:, None], 0.0)
            o = tl.load(Out + ooff, mm[:, None], 0.0)
            delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
            tl.store(Delta + h * T + start64 + rm, delta, mm)
            lse = tl.load(Lse + h * T + start64 + rm, mm, float("inf"))
            dq = tl.zeros((BM, D), tl.float32)
            for kb in tl.range(0, L, BN, num_stages=NS):
                rn = kb + tl.arange(0, BN)
                mn = rn < L
                k = tl.load(base + H * D + rn[:, None] * RS + d[None, :], mn[:, None], 0.0)
                v = tl.load(base + 2 * H * D + rn[:, None] * RS + d[None, :], mn[:, None], 0.0)
                b = tl.load(Bias + start64 + rn, mn, float("-inf")) * (1.4426950408889634 / C)
                sc = tl.dot(q, tl.trans(k), tl.broadcast_to(b[None, :], (BM, BN)))
                p = tl.exp2(sc * C - lse[:, None])
                dp = tl.dot(do, tl.trans(v))
                ds = (p * (dp - delta[:, None])).to(q.dtype)
                dq = tl.dot(ds, k, dq)
            tl.store(DQKV + (start64 + rm[:, None]) * RS + h * D + d[None, :], (dq * SM_SCALE).to(DQKV.dtype.element_ty), mm[:, None])


@triton.jit
def _bwd_dkdv_kernel(QKV, Bias, CU, Perm, Cnt, NB, SKIP1: tl.constexpr, DO, Lse, Delta, DQKV, T, H: tl.constexpr, D: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, C: tl.constexpr, SM_SCALE: tl.constexpr, NS: tl.constexpr):
    # BN: kv rows per block (outer), BM: q rows per inner step
    RS: tl.constexpr = 3 * H * D
    for w in range(tl.program_id(0), tl.load(Cnt + 8) * H, tl.num_programs(0)):
        idx = w // H
        if SKIP1:  # only sequences with L > 256 (sorted first); the rest use the gluon kernels
            valid = idx < tl.load(Cnt + 8)
        else:
            valid = idx < NB
        s = tl.load(Perm + tl.minimum(idx, NB))
        h = w % H
        start = tl.load(CU + s)
        L = tl.where(valid, tl.load(CU + s + 1) - start, 0)
        start64 = start.to(tl.int64)
        base = QKV + start64 * RS + h * D
        d = tl.arange(0, D)
        for kb in range(0, L, BN):
            rn = kb + tl.arange(0, BN)
            mn = rn < L
            k = tl.load(base + H * D + rn[:, None] * RS + d[None, :], mn[:, None], 0.0)
            v = tl.load(base + 2 * H * D + rn[:, None] * RS + d[None, :], mn[:, None], 0.0)
            b = tl.load(Bias + start64 + rn, mn, float("-inf")) * (1.4426950408889634 / C)
            dk = tl.zeros((BN, D), tl.float32)
            dv = tl.zeros((BN, D), tl.float32)
            for qb in tl.range(0, L, BM, num_stages=NS):
                rm = qb + tl.arange(0, BM)
                mm = rm < L
                q = tl.load(base + rm[:, None] * RS + d[None, :], mm[:, None], 0.0)
                do = tl.load(DO + (start64 + rm[:, None]) * (H * D) + h * D + d[None, :], mm[:, None], 0.0)
                lse = tl.load(Lse + h * T + start64 + rm, mm, float("inf"))
                delta = tl.load(Delta + h * T + start64 + rm, mm, 0.0)
                st = tl.dot(k, tl.trans(q), tl.broadcast_to(b[:, None], (BN, BM)))
                pt = tl.exp2(st * C - lse[None, :])
                dv = tl.dot(pt.to(do.dtype), do, dv)
                dpt = tl.dot(v, tl.trans(do))
                dst = (pt * (dpt - delta[None, :])).to(q.dtype)
                dk = tl.dot(dst, q, dk)
            optr = DQKV + (start64 + rn[:, None]) * RS + h * D + d[None, :]
            tl.store(optr + H * D, (dk * SM_SCALE).to(DQKV.dtype.element_ty), mn[:, None])
            tl.store(optr + 2 * H * D, dv.to(DQKV.dtype.element_ty), mn[:, None])


# Short scenes fit in registers. In backward recompute their probabilities
# and softmax reduction, saving the reads of Out and Lse.
@triton.jit
def _short_attention(QKV, Bias, SS, SLn, Count, Out, DOut, DQKV,
                     SCALE: tl.constexpr, BWD: tl.constexpr):
    pid = tl.program_id(0)
    lo = tl.load(Count + 1)
    hi = tl.load(Count)
    scene = lo + pid // 4
    if scene >= hi:
        return
    head = pid % 4
    start = tl.load(SS + scene)
    length = tl.load(SLn + scene)
    r = tl.arange(0, 32)
    keep = r < length
    col = head * 32 + tl.arange(0, 32)
    row = start + r
    src = start.to(tl.int64) * 384 + (r[:, None] * 384 + col[None, :])
    dst = start.to(tl.int64) * 128 + (r[:, None] * 128 + col[None, :])
    q = tl.load(QKV + src, keep[:, None], 0.)
    k = tl.load(QKV + src + 128, keep[:, None], 0.)
    v = tl.load(QKV + src + 256, keep[:, None], 0.)
    bias = tl.load(Bias + row, keep, -float("inf"))
    s = tl.dot(q, tl.trans(k)) * SCALE + bias[None, :] * 1.4426950408889634
    numer = tl.exp2(s - tl.max(s, 1)[:, None])
    p = numer * (1. / tl.sum(numer, 1))[:, None]
    if BWD:
        dy = tl.load(DOut + dst, keep[:, None], 0.)
        dp = tl.dot(dy, tl.trans(v))
        delta = tl.sum(dp * p, 1)
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), dy)
        tl.store(DQKV + src + 256, dv, keep[:, None])
        dk = tl.dot(tl.trans(ds), q)
        tl.store(DQKV + src + 128, dk * 0.1767766952966369, keep[:, None])
        dq = tl.dot(ds, k)
        tl.store(DQKV + src, dq * 0.1767766952966369, keep[:, None])
    else:
        out = tl.dot(p.to(tl.bfloat16), v)
        tl.store(Out + dst, out, keep[:, None])


# ----------------------------------------------------------------------------- host side
H_, D_ = 4, 32
_C = D_ ** -0.5 * LOG2E
NB_ = 8  # buckets of 32 keys, L <= 256
# forward: bucket -> ctas per SM ; backward: bucket -> (ctas per SM, softmax column slice)
FWD_CTAS = {1: 3, 2: 4, 3: 3, 4: 4, 5: 4, 6: 4, 7: 4, 8: 2}
BWD_CFG = {1: (2, 32), 2: (2, 32), 3: (2, 32), 4: (2, 32), 5: (2, 16), 6: (2, 16), 7: (2, 16), 8: (2, 16)}
BWD_DQ_CFG = dict(BM=32, BN=32, num_warps=2, NS=2)
BWD_DKDV_CFG = dict(BM=32, BN=64, num_warps=2, NS=2)
_NSM = {}
_LAY = None


def _num_sms(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]


def _p2floor(x):
    p = 1
    while p * 2 <= x:
        p *= 2
    return p


def _fwd_params(n):
    N = 32 * n
    CA = min(_p2floor(N), 128)
    CB = min(_p2floor(N - CA), 128) if N > CA else 0
    CC = N - CA - CB
    NA = 32
    while NA < N:
        NA *= 2
    TA = 32
    while TA < max(N, N // 2 + 32):
        TA *= 2
    return dict(N=N, NA=NA, TA=TA, CA=CA, CB=CB, CC=CC, NQT=1 if N <= 128 else 2)


def _na(N):
    NA = 32
    while NA < N:
        NA *= 2
    return NA


def _descs(t2d):
    global _LAY
    if _LAY is None:
        _LAY = gl.NVMMASharedLayout.get_default_for([128, D_], gl.bfloat16)
    return [TensorDescriptor.from_tensor(t2d, [r, D_], _LAY) for r in (32, 64, 128, 256)]


def attention_schedule(cu_seqlens):
    """Shared length buckets for all self-attention layers in a packed batch."""
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    perm = torch.argsort(lens, descending=True)
    thr = torch.arange(0, NB_ + 1, device=lens.device, dtype=lens.dtype) * 32
    cnt = (lens[:, None] > thr[None, :]).sum(0).to(torch.int32)          # cnt[t] = #(L > 32 t)
    cnt = torch.cat([cnt, cnt.new_zeros(1)])
    pad = cu_seqlens[:1]
    ss = torch.cat([cu_seqlens[perm], pad]).to(torch.int32)            # sorted starts (+pad)
    sl = torch.cat([lens[perm], pad]).to(torch.int32)                  # sorted lengths (+pad)
    perm32 = torch.cat([perm.to(torch.int32), perm.new_zeros(1, dtype=torch.int32)])
    return torch.stack([ss, sl, perm32]).contiguous(), cnt.contiguous()


@torch.library.custom_op("puffer_wayformer::varlen_attention_fwd", mutates_args=())
def _fwd_op(qkv: torch.Tensor, bias: torch.Tensor, cu_seqlens: torch.Tensor, sched: torch.Tensor, cnt: torch.Tensor,
            max_seqlen: int) -> tuple[torch.Tensor, torch.Tensor]:
    T = qkv.shape[0]
    dev = qkv.device
    out = torch.empty((T, H_, D_), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((H_, T), dtype=torch.float32, device=dev)
    if T == 0:
        return out, lse
    nsm = _num_sms(dev)
    ds = _descs(qkv.view(T, 3 * H_ * D_))
    ss, sl = sched[0], sched[1]
    for n in range(1, NB_ + 1):
        if max_seqlen >= 0 and 32 * (n - 1) >= max_seqlen:
            break
        if n == 1:
            _short_attention[((cu_seqlens.numel() - 1) * H_,)](
                qkv, bias, ss, sl, cnt, out, None, None, _C, False, num_warps=1)
            continue
        _fwdn_kernel[(nsm * FWD_CTAS[n],)](*ds, bias, ss, sl, cnt, out, lse, T, H=H_, D=D_, BUCKET=n, C=_C, SL=32,
                                            BSCALE=D_ ** 0.5, WSKIP=True, num_warps=4, **_fwd_params(n))
    if max_seqlen < 0 or max_seqlen > 32 * NB_:
        _fwd_tail_kernel[(nsm * 2,)](qkv, bias, cu_seqlens, sched[2], cnt, out, lse, T, H=H_, D=D_, BM=64, BN=64, C=_C,
                                     num_warps=4, num_stages=1)
    return out, lse


@_fwd_op.register_fake
def _(qkv, bias, cu_seqlens, sched, cnt, max_seqlen):
    T = qkv.shape[0]
    return qkv.new_empty((T, H_, D_)), qkv.new_empty((H_, T), dtype=torch.float32)


@torch.library.custom_op("puffer_wayformer::varlen_attention_bwd", mutates_args=())
def _bwd_op(qkv: torch.Tensor, bias: torch.Tensor, cu_seqlens: torch.Tensor, sched: torch.Tensor, cnt: torch.Tensor,
            out: torch.Tensor, lse: torch.Tensor, dout: torch.Tensor, max_seqlen: int) -> torch.Tensor:
    T = qkv.shape[0]
    dout = dout.contiguous()
    dqkv = torch.empty_like(qkv)
    if T == 0:
        return dqkv
    dev = qkv.device
    nsm = _num_sms(dev)
    B = cu_seqlens.shape[0] - 1
    dqs = _descs(qkv.view(T, 3 * H_ * D_))
    dos = _descs(dout.view(T, H_ * D_))
    ss, sl, perm = sched[0], sched[1], sched[2]
    for n in range(1, NB_ + 1):
        if max_seqlen >= 0 and 32 * (n - 1) >= max_seqlen:
            break
        if n == 1:
            _short_attention[(B * H_,)](
                qkv, bias, ss, sl, cnt, None, dout, dqkv, _C, True, num_warps=1)
            continue
        ctas, SL = BWD_CFG[n]
        N = 32 * n
        if N <= 128:
            ods = _descs(out.view(T, H_ * D_))
            _bwdn2_kernel[(nsm * ctas,)](*dqs, *dos, *ods, bias, ss, sl, cnt, lse, dqkv, dqkv, T, H=H_, D=D_, N=N, NA=_na(N),
                                         BUCKET=n, C=_C, SCALE=D_ ** -0.5, SL=SL, num_warps=4)
        else:
            _bwdn_kernel[(nsm * ctas,)](*dqs, *dos, bias, ss, sl, cnt, out, dout, lse, dqkv, T, H=H_, D=D_, N=N,
                                        NA=_na(N), BUCKET=n, C=_C, SCALE=D_ ** -0.5, SL=SL, num_warps=4)
    if max_seqlen < 0 or max_seqlen > 32 * NB_:
        delta = torch.empty((H_, T), dtype=torch.float32, device=dev)
        c = BWD_DQ_CFG
        _bwd_dq_kernel[(nsm * 4,)](qkv, bias, cu_seqlens, perm, cnt, B, True, out, dout, lse, delta, dqkv, T, H=H_, D=D_,
                                  BM=c["BM"], BN=c["BN"], C=_C, SM_SCALE=D_ ** -0.5, NS=c["NS"], num_warps=c["num_warps"])
        c = BWD_DKDV_CFG
        _bwd_dkdv_kernel[(nsm * 4,)](qkv, bias, cu_seqlens, perm, cnt, B, True, dout, lse, delta, dqkv, T, H=H_, D=D_,
                                    BM=c["BM"], BN=c["BN"], C=_C, SM_SCALE=D_ ** -0.5, NS=c["NS"], num_warps=c["num_warps"])
    return dqkv


@_bwd_op.register_fake
def _(qkv, bias, cu_seqlens, sched, cnt, out, lse, dout, max_seqlen):
    return torch.empty_like(qkv)


def _setup_context(ctx, inputs, output):
    qkv, bias, cu_seqlens, sched, cnt, max_seqlen = inputs
    out, lse = output
    ctx.save_for_backward(qkv, bias, cu_seqlens, sched, cnt, out, lse)
    ctx.max_seqlen = max_seqlen
    ctx.mark_non_differentiable(lse)


def _backward(ctx, dout, dlse):
    qkv, bias, cu_seqlens, sched, cnt, out, lse = ctx.saved_tensors
    return _bwd_op(qkv, bias, cu_seqlens, sched, cnt, out, lse, dout, ctx.max_seqlen), None, None, None, None, None


_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def varlen_attention(qkv, bias, cu_seqlens, max_seqlen=None, schedule=None):
    """qkv [T,3,4,32] bf16, bias [T] fp32, cu_seqlens [B+1] int32 -> out [T,4,32] bf16.
    max_seqlen: python int upper bound on sequence length (None = unknown; enables the >256 fallback)."""
    assert qkv.dtype == torch.bfloat16 and qkv.shape[1:] == (3, H_, D_)
    ms = -1 if max_seqlen is None else int(max_seqlen)
    cu = cu_seqlens.to(torch.int32).contiguous()
    if schedule is None:
        schedule = attention_schedule(cu)
    return _fwd_op(qkv.contiguous(), bias.float().contiguous(), cu, *schedule, ms)[0]
