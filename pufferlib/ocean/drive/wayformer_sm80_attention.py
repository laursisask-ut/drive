"""Variable-length self-attention with a per-key additive bias for sm_80+ GPUs (tuned on an RTX 3090).

    schedule = attention_schedule(cu)                                  # once per forward (nothing to precompute here)
    out = varlen_attention(qkv, bias, cu, max_seqlen, schedule)

  qkv  bf16 [T, 3, 4, 32] contiguous (q, k, v per token; 4 heads; head dim 32), the only differentiable input
  bias fp32 [T]   per-KEY additive bias (0 or log(n))
  cu   int32 [B+1] scene boundaries of the packed token axis
  out  bf16 [T, 4, 32];  out[i, h] = sum_j softmax_j(q_i.k_j / sqrt(32) + bias_j) v_j over the tokens j of i's scene.

All dot products, softmax statistics and gradient sums are accumulated in fp32; the tensor-core operands are bf16
(mma.sync m16n8k16). Both kernels are Gluon kernels with one CTA per (scene, head), grid 4B: CTA pid -> scene pid // 4,
head pid % 4. They read the scene extent from cu, so the launch grid depends on shapes only. Short scenes pack 4 or 2
heads into the CTA of head 0 (heads 0 and 2); the other CTAs of the scene exit at once.

Forward (_fwd_kernel; the rollout and train variants differ only by the lse store)
  A scene of nst = ceil(L / 32) key tiles packs 4 heads per CTA when 4 nst <= NST and 2 heads when 2 nst <= NST.
  K and V of the first NST = 6 key tiles (192 keys) are copied once per CTA with cp.async into shared memory
  (k_s, v_s [NST, 32, 32] bf16, swizzled, tile hh * nst + st = keys 32 st.. of head h + hh; 24.6 KB, so four 4-warp CTAs
  share an SM). Key tiles beyond NST (scenes longer than 192 tokens) are read from global memory per task; they stay
  in L2. A task is 16 query rows of one head; warp w runs tasks w, w + 4, ... and loads its query rows straight into
  MMA operand registers one iteration ahead. Per task and key tile: s = q k^T + bias sqrt(32) (first MMA, the bias is
  the accumulator init), online softmax in the log2 domain (running max m, sum l), acc = acc alpha + p v (second MMA).
  The train variant also stores lse = log2(sum_j 2^(s_ij C)) with C = log2(e) / sqrt(32), layout [4, T] fp32.

Backward (_bwd_kernel), one launch for dq, dk and dv of every scene length
  With P = softmax and dP_ij = dO_i.v_j, delta_i = dO_i.O_i:  dS = P o (dP - delta),  dV = P^T dO,
  dK = dS^T Q / sqrt(32),  dQ = dS K / sqrt(32). The kernel works on transposed tiles (keys along M, query rows
  along N), so the sums over query rows for dV and dK stay in registers. With nk = ceil(L / 16) blocks of 16 tokens:
    8 warps; warp w owns key block w of the current key pass (of head h + w // nk when heads are packed: 4 heads if
    4 nk <= 8, 2 heads if 2 nk <= 8): K and V rows as MMA operand A, bias sqrt(32) (-inf for padding keys) and the
    fp32 accumulators dK, dV [16, 32];
    phase 1, per query tile of 16 rows:  S^T = K Q^T + bias,  dP^T = V dO^T - delta,  P^T = exp2(S^T C - lse),
      dS^T = P^T o dP^T,  dV += P^T dO,  dK += dS^T Q,  and dS^T (bf16) goes to a shared-memory scratch;
    phase 2, after every 2 query tiles (QT = 32 rows), per head:
      dQ [QT, 32] = sum over key blocks of dS [QT, 16] K [16, 32] with a second MMA layout (2 x 4 warps, each
      16 rows x 8 dims) reading the scratch transposed.
  A scene of more than 128 tokens does not fit: it takes npass = ceil(nk / 8) key passes, and within a pass its query
  rows come in npass chunks of 128. Per (pass, chunk) the kernel loads Q, dO and lse of the chunk (in the first pass
  also Out; delta stays in shared memory for the later passes) and, at the first chunk of a pass, K, V and the bias of
  its keys. dK and dV of the pass are complete at its end. Phase 2 only sees the keys of the pass, so between passes
  the fp32 partial dQ rests in a scratch tensor (stash [T, 4, 32] fp32, allocated per call when max_seqlen > 128);
  the last pass adds its part and writes bf16.
  Shared memory: q_s, k_s, do_s [8, 16, 32] bf16 tiles (slot = head-in-CTA * blocks + block), vo_s [256, 32]
  (V and Out while loading: V moves to registers, Out only yields delta; afterwards the dS^T scratch
  [key block, 16 keys, QT query rows] with a swizzle that keeps the transposed ldmatrix free of bank conflicts),
  lse_s [8, 16], del_s [8 NPASS, 16] and b_s [128] fp32. 45.6 KB and 117 registers (maxnreg=128): two CTAs per SM,
  so the memory waits of one CTA overlap with the tensor-core work of the other.

Measured on an RTX 3090 (a plain Triton kernel without resident key tiles in parentheses): rollout forward, 5120 scenes / 487k tokens: 0.86 ms
(1.82); train, 4096 scenes / 395k tokens: forward 0.74 ms (1.55), forward + backward 2.56 ms (4.71). Kernels alone:
forward 0.83 ms at 5120 scenes (71% of the memory bandwidth), backward 1.76 ms at 4096 scenes. Backward on batches
of equal-length scenes, in TFLOPS of its five MMA products (the card peaks at 72): L = 32: 16, 64: 31, 128: 51,
144: 34, 160: 38, 192: 46, 256: 54. Host time per call: 44 us rollout, 77 us train forward, 50 us backward.
"""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core as gl_core
from triton.experimental.gluon.language.nvidia.ampere import async_copy

HEADS, DIM = 4, 32
MAX_SEQLEN = 267
LOG2E = 1.4426950408889634
_C = DIM ** -0.5 * LOG2E   # raw score (q.k + bias * sqrt(DIM)) -> log2 domain
_BSC = DIM ** 0.5
_SCALE = DIM ** -0.5
_FWD_WARPS = 4
_FWD_TILES = 6             # key tiles (32 keys) resident in shared memory per CTA


@gl_core.builtin
def _mma(a, b, acc, _semantic=None):
    """acc + a @ b as mma.sync m16n8k16 (bf16 operands, fp32 accumulator); Gluon 3.5 exposes no Ampere MMA builtin."""
    handle = _semantic.dot(a, b, acc, input_precision=None, max_num_imprecise_acc=None, out_dtype=acc.dtype).handle
    return gl_core.tensor(handle, acc.type)


@gluon.constexpr_function
def _replicated(num_warps):
    """Warp bases of a layout that every warp holds in full."""
    return [[0, 0] for _ in range(num_warps.bit_length() - 1)]


@gluon.constexpr_function
def _row_bases(num_warps):
    """Warp bases of a [16, QT] tile whose second dimension is split in 16-row slices over warp id // 4."""
    return [[0, 0], [0, 0]] + [[0, 16 << i] for i in range(num_warps.bit_length() - 3)]


@gluon.jit
def _warp_id(x):
    tid = gl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r,r", [x], dtype=gl.int32, is_pure=True, pack=1)
    return tid // 32


@gluon.jit
def _load_q(QKV, start, L, h, nq, tasks, t, lrow, col):
    """Query rows of row task t (head h + t // nq, 16 rows) as MMA operand A; reads nothing when t >= tasks."""
    hr = t // nq
    rows = (t - hr * nq) * 16 + lrow
    ptr = QKV + ((start + rows).to(gl.int64)[:, None] * 384 + ((h + hr) * 32 + col)[None, :])
    return gl.load(ptr, mask=((rows < L) & (t < tasks))[:, None], other=0.0)


@gluon.jit
def _softmax_step(q, kt, vb, b, m, l, acc, C: gl.constexpr, la: gl.constexpr):
    """One online-softmax step of 16 query rows against a tile of 32 keys (kt = K^T, vb = V, b = bias * sqrt(DIM))."""
    s0, _ = gl.broadcast(b[None, :], acc)
    sc = _mma(q, kt, s0)
    m_new = gl.maximum(m, gl.max(sc, axis=1))
    m_fin = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2((m - m_fin) * C)
    p = gl.exp2(sc * C - (m_fin * C)[:, None])
    l = l * alpha + gl.sum(p, axis=1)
    acc = _mma(gl.convert_layout(p.to(gl.bfloat16), la, assert_trivial=True), vb, acc * alpha[:, None])
    return m_new, l, acc


# T only offsets the lse rows: one binary for every token count (Triton would specialize on T % 16 and T == 1).
@gluon.jit(do_not_specialize=["T"])
def _fwd_kernel(QKV, Bias, CU, Out, Lse, T, NST: gl.constexpr, NTAIL: gl.constexpr, TRAIN: gl.constexpr,
                C: gl.constexpr, BSC: gl.constexpr, num_warps: gl.constexpr):
    BMT: gl.constexpr = 16 * num_warps
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 8])
    la: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    lb: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
    row_l: gl.constexpr = gl.SliceLayout(1, mma)
    col_l: gl.constexpr = gl.SliceLayout(0, mma)
    sh: gl.constexpr = gl.SwizzledSharedLayout(8, 2, 4, [1, 0])
    cp_l: gl.constexpr = gl.BlockedLayout([1, 32 // num_warps], [32 // num_warps, num_warps], [num_warps, 1], [1, 0])
    # [32 keys, 32 dims] tile read so that its transpose is MMA operand B (memdesc transposes crash Gluon 3.5).
    kt_l: gl.constexpr = gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 8], [0, 16], [8, 0], [16, 0]],
                                                    lane_bases=[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
                                                    warp_bases=_replicated(num_warps), block_bases=[], shape=[32, 32])

    pid = gl.program_id(0)
    h = pid % 4
    start = gl.load(CU + pid // 4)
    L = gl.minimum(gl.load(CU + pid // 4 + 1) - start, (NST + NTAIL) * 32)
    nst = (L + 31) // 32
    nsm = gl.minimum(nst, NST)
    nh = 1
    if nst * 4 <= NST:
        nh = 4
    elif nst * 2 <= NST:
        nh = 2
    if h % nh != 0:
        return
    nq = (L + 15) // 16
    tasks = nh * nq
    wid = _warp_id(pid)

    k_s = gl.allocate_shared_memory(gl.bfloat16, [NST, 32, 32], sh)
    v_s = gl.allocate_shared_memory(gl.bfloat16, [NST, 32, 32], sh)
    cr = gl.arange(0, 32, gl.SliceLayout(1, cp_l))
    cc = gl.arange(0, 32, gl.SliceLayout(0, cp_l))
    kbase = QKV + start.to(gl.int64) * 384 + (h * 32 + 128)
    for hh in range(nh):
        for st in range(nsm):
            rows = st * 32 + cr
            ptr = kbase + (rows[:, None] * 384 + (hh * 32 + cc)[None, :])
            msk = (rows < L)[:, None]
            async_copy.async_copy_global_to_shared(k_s.index(hh * nst + st), ptr, mask=msk)
            async_copy.async_copy_global_to_shared(v_s.index(hh * nst + st), ptr + 128, mask=msk)
    async_copy.commit_group()

    lrow = gl.arange(0, BMT, gl.SliceLayout(1, la)) % 16
    acol = gl.arange(0, 32, gl.SliceLayout(0, la))
    orow = gl.arange(0, BMT, row_l) % 16
    ocol = gl.arange(0, 32, col_l)
    brow = gl.arange(0, 32, gl.SliceLayout(1, lb))
    bcol = gl.arange(0, 32, gl.SliceLayout(0, lb))
    q_next = _load_q(QKV, start, L, h, nq, tasks, wid, lrow, acol)
    async_copy.wait_group(0)
    gl.thread_barrier()

    for it in range((tasks + num_warps - 1) // num_warps):
        t = it * num_warps + wid
        q = q_next
        q_next = _load_q(QKV, start, L, h, nq, tasks, t + num_warps, lrow, acol)
        if t < tasks:
            hr = t // nq
            m = gl.full([BMT], float("-inf"), gl.float32, row_l)
            l = gl.zeros([BMT], gl.float32, row_l)
            acc = gl.zeros([BMT, 32], gl.float32, mma)
            for st in range(nsm):
                keys = st * 32 + ocol
                b = gl.load(Bias + start + keys, mask=keys < L, other=float("-inf")) * BSC
                kt = gl.convert_layout(gl.permute(k_s.index(hr * nst + st).load(kt_l), (1, 0)), lb, assert_trivial=True)
                m, l, acc = _softmax_step(q, kt, v_s.index(hr * nst + st).load(lb), b, m, l, acc, C, la)
            if NTAIL > 0:
                # Key tiles that do not fit in shared memory (never packed, so the head is h).
                for st in range(NST, nst):
                    keys = st * 32 + ocol
                    b = gl.load(Bias + start + keys, mask=keys < L, other=float("-inf")) * BSC
                    kt = gl.load(kbase + ((st * 32 + bcol) * 384)[None, :] + brow[:, None],
                                 mask=(st * 32 + bcol < L)[None, :], other=0.0)
                    vb = gl.load(kbase + 128 + ((st * 32 + brow) * 384)[:, None] + bcol[None, :],
                                 mask=(st * 32 + brow < L)[:, None], other=0.0)
                    m, l, acc = _softmax_step(q, kt, vb, b, m, l, acc, C, la)
            orows = (t - hr * nq) * 16 + orow
            rowp = (start + orows).to(gl.int64)
            o = (acc * (1.0 / l)[:, None]).to(gl.bfloat16)
            gl.store(Out + (rowp[:, None] * 128 + ((h + hr) * 32 + ocol)[None, :]), o, mask=(orows < L)[:, None])
            if TRAIN:
                gl.store(Lse + ((h + hr) * T + rowp), m * C + gl.log2(l), mask=orows < L)


@gluon.jit(do_not_specialize=["T"])
def _bwd_kernel(QKV, Bias, CU, Out, DOut, Lse, DQKV, Stash, T, NPASS: gl.constexpr, C: gl.constexpr, BSC: gl.constexpr,
                SCALE: gl.constexpr, num_warps: gl.constexpr):
    """dq, dk, dv of scenes of up to NPASS * 16 * num_warps tokens; Stash is only used when NPASS > 1."""
    WM: gl.constexpr = num_warps // 4
    KT: gl.constexpr = 16 * num_warps
    QT: gl.constexpr = 16 * WM
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 8])
    la: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    lb: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
    row_l: gl.constexpr = gl.SliceLayout(1, mma)
    col_l: gl.constexpr = gl.SliceLayout(0, mma)
    mma2: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, 4], instr_shape=[16, 8])
    la2: gl.constexpr = gl.DotOperandLayout(0, mma2, 2)
    lb2: gl.constexpr = gl.DotOperandLayout(1, mma2, 2)
    sh: gl.constexpr = gl.SwizzledSharedLayout(8, 2, 4, [1, 0])
    shd: gl.constexpr = gl.SwizzledSharedLayout(8, 64 // QT, QT // 8, [1, 0])
    sh1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # Tensors that are copied or stored to global memory must be distributed over the warps (row i belongs to warp
    # i // 16): Triton executes global stores and cp.async of warp-replicated tensors in warp 0 only.
    cp_l: gl.constexpr = gl.BlockedLayout([2, 8], [8, 4], [num_warps, 1], [1, 0])
    cpr_l: gl.constexpr = gl.SliceLayout(1, cp_l)
    dq_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [num_warps, 1], [1, 0])
    # [16 rows, 32 dims] tile whose transpose is MMA operand B, and [16 keys, QT rows] scratch tile whose transpose
    # is operand A of the phase-2 layout.
    bt_l: gl.constexpr = gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 8], [0, 16], [8, 0]],
                                                    lane_bases=[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
                                                    warp_bases=_replicated(num_warps), block_bases=[], shape=[16, 32])
    at_l: gl.constexpr = gl.DistributedLinearLayout(reg_bases=[[1, 0], [0, 8], [8, 0]],
                                                    lane_bases=[[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]],
                                                    warp_bases=_row_bases(num_warps), block_bases=[], shape=[16, QT])

    pid = gl.program_id(0)
    h = pid % 4
    start = gl.load(CU + pid // 4)
    L = gl.minimum(gl.load(CU + pid // 4 + 1) - start, NPASS * KT)
    nk = (L + 15) // 16
    nh = 1
    if nk * 4 <= num_warps:
        nh = 4
    elif nk * 2 <= num_warps:
        nh = 2
    if h % nh != 0:
        return
    npass = (nk + num_warps - 1) // num_warps
    wid = _warp_id(pid)
    wm = wid // 4

    q_s = gl.allocate_shared_memory(gl.bfloat16, [num_warps, 16, 32], sh)
    k_s = gl.allocate_shared_memory(gl.bfloat16, [num_warps, 16, 32], sh)
    do_s = gl.allocate_shared_memory(gl.bfloat16, [num_warps, 16, 32], sh)
    vo_s = gl.allocate_shared_memory(gl.bfloat16, [2 * KT, 32], sh)
    lse_s = gl.allocate_shared_memory(gl.float32, [num_warps, 16], sh1)
    del_s = gl.allocate_shared_memory(gl.float32, [NPASS * num_warps, 16], sh1)
    b_s = gl.allocate_shared_memory(gl.float32, [KT], sh1)
    ds_s = vo_s._reinterpret(gl.bfloat16, [64 * num_warps // QT, 16, QT], shd)
    ds2 = vo_s._reinterpret(gl.bfloat16, [64 * KT // QT, QT], shd).slice(0, KT)

    # Row i of the [KT, .] tensors is row i % 16 of block i // 16; a block is head-in-CTA * blocks + 16-token block
    # of the key pass (key side) or of the query chunk (query side).
    ar = gl.arange(0, KT, cpr_l)
    task = ar // 16
    cc = gl.arange(0, 32, gl.SliceLayout(0, cp_l))
    ark = gl.arange(0, KT, row_l)
    ktask = ark // 16
    ccol = gl.arange(0, 16, col_l)
    tmpl = gl.zeros([KT, 16], gl.float32, mma)
    for kp in range(npass):
        nkp = gl.minimum(nk - kp * num_warps, num_warps)
        ntk = nh * nkp
        active = wid < ntk
        hk = wid // nkp
        k_w = gl.zeros([KT, 32], gl.bfloat16, la)
        v_w = gl.zeros([KT, 32], gl.bfloat16, la)
        b_w = gl.zeros([KT], gl.float32, row_l)
        dv = gl.zeros([KT, 32], gl.float32, mma)
        dk = gl.zeros([KT, 32], gl.float32, mma)
        for qc in range(npass):
            nqc = gl.minimum(nk - qc * num_warps, num_warps)
            qhead = task // nqc
            qrow = (qc * num_warps + task - qhead * nqc) * 16 + ar % 16
            qvalid = (task < nh * nqc) & (qrow < L)
            qmask = qvalid[:, None]
            tok = (start + qrow).to(gl.int64)
            qoff = (tok * 384 + (h + qhead) * 32)[:, None] + cc[None, :]
            ooff = (tok * 128 + (h + qhead) * 32)[:, None] + cc[None, :]
            q2 = q_s._reinterpret(gl.bfloat16, [KT, 32], sh)
            d2 = do_s._reinterpret(gl.bfloat16, [KT, 32], sh)
            async_copy.async_copy_global_to_shared(q2, QKV + qoff, mask=qmask)
            async_copy.async_copy_global_to_shared(d2, DOut + ooff, mask=qmask)
            async_copy.async_copy_global_to_shared(lse_s._reinterpret(gl.float32, [KT], sh1),
                                                   Lse + ((h + qhead) * T + start + qrow), mask=qvalid)
            if kp == 0:
                async_copy.async_copy_global_to_shared(vo_s.slice(KT, KT), Out + ooff, mask=qmask)
            if qc == 0:
                khead = task // nkp
                krow = (kp * num_warps + task - khead * nkp) * 16 + ar % 16
                kvalid = (task < ntk) & (krow < L)
                koff = ((start + krow).to(gl.int64) * 384 + (h + khead) * 32)[:, None] + cc[None, :]
                async_copy.async_copy_global_to_shared(k_s._reinterpret(gl.bfloat16, [KT, 32], sh), QKV + koff + 128,
                                                       mask=kvalid[:, None])
                async_copy.async_copy_global_to_shared(vo_s.slice(0, KT), QKV + koff + 256, mask=kvalid[:, None])
                async_copy.async_copy_global_to_shared(b_s, Bias + (start + krow), mask=kvalid)
            async_copy.commit_group()
            async_copy.wait_group(0)
            gl.thread_barrier()
            if qc == 0:
                kkrow = (kp * num_warps + ktask - (ktask // nkp) * nkp) * 16 + ark % 16
                k_w = k_s._reinterpret(gl.bfloat16, [KT, 32], sh).load(la)
                v_w = vo_s.slice(0, KT).load(la)
                b_w = gl.where((ktask < ntk) & (kkrow < L), b_s.load(row_l) * BSC, float("-inf"))
            if kp == 0:
                o = vo_s.slice(KT, KT).load(cp_l).to(gl.float32)
                do = d2.load(cp_l).to(gl.float32)
                del_s._reinterpret(gl.float32, [NPASS, KT], sh1).index(qc).store(gl.sum(o * do, axis=1))
            gl.thread_barrier()

            for t in range((nqc + WM - 1) // WM):
                for sub in gl.static_range(WM):
                    rb = t * WM + sub
                    if active & (rb < nqc):
                        slot = hk * nqc + rb
                        lse_c = lse_s.index(slot).load(col_l)
                        lse_c = gl.where((qc * num_warps + rb) * 16 + ccol < L, lse_c, float("inf"))
                        del_c = del_s.index(qc * num_warps + slot).load(col_l)
                        s0, _ = gl.broadcast(b_w[:, None], tmpl)
                        qt = gl.permute(q_s.index(slot).load(bt_l), (1, 0))
                        st = _mma(k_w, gl.convert_layout(qt, lb, assert_trivial=True), s0)
                        d0, _ = gl.broadcast((-del_c)[None, :], tmpl)
                        dot = gl.permute(do_s.index(slot).load(bt_l), (1, 0))
                        dpt = _mma(v_w, gl.convert_layout(dot, lb, assert_trivial=True), d0)
                        pt = gl.exp2(st * C - lse_c[None, :])
                        dst = (pt * dpt).to(gl.bfloat16)
                        pa = gl.convert_layout(pt.to(gl.bfloat16), la, assert_trivial=True)
                        dv = _mma(pa, do_s.index(slot).load(lb), dv)
                        dk = _mma(gl.convert_layout(dst, la, assert_trivial=True), q_s.index(slot).load(lb), dk)
                        ds2.slice(sub * 16, 16, dim=1).store(dst)
                    # Unconditional: otherwise Triton puts its own shared-memory barrier inside the per-warp branch.
                    gl.thread_barrier()
                for hh in range(nh):
                    r0 = (qc * num_warps + t * WM) * 16
                    acc = gl.zeros([QT, 32], gl.float32, mma2)
                    if NPASS > 1:
                        srow = r0 + gl.arange(0, QT, gl.SliceLayout(1, mma2))
                        sptr = Stash + (((start + srow).to(gl.int64) * 128 + (h + hh) * 32)[:, None]
                                        + gl.arange(0, 32, gl.SliceLayout(0, mma2))[None, :])
                        if kp > 0:
                            acc = gl.load(sptr, mask=(srow < L)[:, None], other=0.0)
                    if qc * num_warps + t * WM + wm < nk:
                        for ks in range(nkp):
                            kt = hh * nkp + ks
                            a = gl.permute(ds_s.index(kt).load(at_l), (1, 0))
                            acc = _mma(gl.convert_layout(a, la2, assert_trivial=True), k_s.index(kt).load(lb2), acc)
                    if kp == npass - 1:
                        dq = gl.convert_layout((acc * SCALE).to(gl.bfloat16), dq_l)
                        rows2 = r0 + gl.arange(0, QT, gl.SliceLayout(1, dq_l))
                        ptr = DQKV + (((start + rows2).to(gl.int64) * 384 + (h + hh) * 32)[:, None]
                                      + gl.arange(0, 32, gl.SliceLayout(0, dq_l))[None, :])
                        gl.store(ptr, dq, mask=(rows2 < L)[:, None])
                    elif NPASS > 1:
                        gl.store(sptr, acc, mask=(srow < L)[:, None])
                gl.thread_barrier()
        # dK and dV of the pass leave through the query tile buffers, which are dead here (row-contiguous stores).
        q2 = q_s._reinterpret(gl.bfloat16, [KT, 32], sh)
        d2 = do_s._reinterpret(gl.bfloat16, [KT, 32], sh)
        q2.store((dk * SCALE).to(gl.bfloat16))
        d2.store(dv.to(gl.bfloat16))
        gl.thread_barrier()
        ehead = task // nkp
        erow = (kp * num_warps + task - ehead * nkp) * 16 + ar % 16
        emask = ((task < ntk) & (erow < L))[:, None]
        eoff = ((start + erow).to(gl.int64) * 384 + (h + ehead) * 32)[:, None] + cc[None, :]
        gl.store(DQKV + eoff + 128, q2.load(cp_l), mask=emask)
        gl.store(DQKV + eoff + 256, d2.load(cp_l), mask=emask)
        gl.thread_barrier()


def attention_schedule(cu):
    """Nothing to precompute: every kernel reads its scene extent from cu, and launch grids depend on shapes only."""
    return ()


def _launch_fwd(qkv, bias, cu, max_seqlen, out, lse):
    T = qkv.shape[0]
    B = cu.shape[0] - 1
    if T > 0 and B > 0:
        tiles = (max_seqlen + 31) // 32
        _fwd_kernel[(B * HEADS,)](qkv, bias, cu, out, lse, T, NST=min(tiles, _FWD_TILES),
                                  NTAIL=max(tiles - _FWD_TILES, 0), TRAIN=lse is not None, C=_C, BSC=_BSC,
                                  num_warps=_FWD_WARPS)


@torch.library.custom_op("wayformer_sm80::varlen_attention_rollout", mutates_args=())
def _rollout_op(qkv: torch.Tensor, bias: torch.Tensor, cu: torch.Tensor, max_seqlen: int) -> torch.Tensor:
    out = torch.empty((qkv.shape[0], HEADS, DIM), dtype=torch.bfloat16, device=qkv.device)
    _launch_fwd(qkv, bias, cu, max_seqlen, out, None)
    return out


@_rollout_op.register_fake
def _(qkv, bias, cu, max_seqlen):
    return qkv.new_empty((qkv.shape[0], HEADS, DIM))


@torch.library.custom_op("wayformer_sm80::varlen_attention_train", mutates_args=())
def _train_op(qkv: torch.Tensor, bias: torch.Tensor, cu: torch.Tensor,
              max_seqlen: int) -> tuple[torch.Tensor, torch.Tensor]:
    T = qkv.shape[0]
    out = torch.empty((T, HEADS, DIM), dtype=torch.bfloat16, device=qkv.device)
    lse = torch.empty((HEADS, T), dtype=torch.float32, device=qkv.device)
    _launch_fwd(qkv, bias, cu, max_seqlen, out, lse)
    return out, lse


@_train_op.register_fake
def _(qkv, bias, cu, max_seqlen):
    T = qkv.shape[0]
    return qkv.new_empty((T, HEADS, DIM)), qkv.new_empty((HEADS, T), dtype=torch.float32)


@torch.library.custom_op("wayformer_sm80::varlen_attention_bwd", mutates_args=())
def _bwd_op(qkv: torch.Tensor, bias: torch.Tensor, cu: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
            dout: torch.Tensor, max_seqlen: int) -> torch.Tensor:
    T = qkv.shape[0]
    B = cu.shape[0] - 1
    dqkv = torch.empty_like(qkv)
    if T > 0 and B > 0:
        dout = dout.to(torch.bfloat16).contiguous()
        npass = max((max_seqlen + 127) // 128, 1)
        stash = torch.empty((T, HEADS, DIM), dtype=torch.float32, device=qkv.device) if npass > 1 else None
        # maxnreg: 8 warps x 128 registers (and 45.6 KB of shared memory) let two CTAs share an SM.
        _bwd_kernel[(B * HEADS,)](qkv, bias, cu, out, dout, lse, dqkv, stash, T, NPASS=npass, C=_C, BSC=_BSC,
                                  SCALE=_SCALE, num_warps=8, maxnreg=128)
    return dqkv


@_bwd_op.register_fake
def _(qkv, bias, cu, out, lse, dout, max_seqlen):
    return torch.empty_like(qkv)


def _setup_context(ctx, inputs, output):
    qkv, bias, cu, max_seqlen = inputs
    out, lse = output
    ctx.save_for_backward(qkv, bias, cu, out, lse)
    ctx.max_seqlen = max_seqlen
    ctx.mark_non_differentiable(lse)


def _backward(ctx, dout, dlse):
    qkv, bias, cu, out, lse = ctx.saved_tensors
    return _bwd_op(qkv, bias, cu, out, lse, dout, ctx.max_seqlen), None, None, None


_train_op.register_autograd(_backward, setup_context=_setup_context)


def varlen_attention(qkv, bias, cu, max_seqlen=None, schedule=None):
    """qkv [T,3,4,32] bf16, bias [T] fp32, cu [B+1] int32 -> out [T,4,32] bf16; scenes are at most max_seqlen long."""
    assert qkv.dtype == torch.bfloat16 and qkv.shape[1:] == (3, HEADS, DIM)
    max_seqlen = MAX_SEQLEN if max_seqlen is None else int(max_seqlen)
    args = (qkv.contiguous(), bias.float().contiguous(), cu.to(torch.int32).contiguous(), max_seqlen)
    if torch.is_grad_enabled():
        return _train_op(*args)[0]
    return _rollout_op(*args)
