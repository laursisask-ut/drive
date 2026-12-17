"""Fused pre-LayerNorm MLP block of the packed Wayformer for sm_80+ (Triton, mma.sync, fp32 accumulation).

    y = fused_ln_mlp(x, ln_weight, ln_bias, w1, b1, w2, b2)
      = x + Linear2(relu(Linear1(LayerNorm(x))))          LayerNorm eps 1e-5, width 128, hidden 512

  x bf16 [T, 128]; ln_weight, ln_bias fp32 [128]; w1 fp32 [512, 128]; b1 fp32 [512]; w2 fp32 [128, 512];
  b2 fp32 [128]; y bf16 [T, 128].  Differentiable in every argument.

The LayerNorm affine is folded into the first linear layer, so the tensor cores see the normalized
tokens z = (x - mean) * rstd directly:
    W1f = w1 * ln_weight            b1f = b1 + w1 @ ln_bias            h = relu(z @ W1f^T + b1f)
    y   = x + h @ w2^T + b2
Backward, with dpre = (dy @ w2) * (h > 0), G = dpre^T @ z and s = colsum(dpre):
    d w2 = dy^T @ h                 d b2 = colsum(dy)                 d b1 = s
    d w1 = G * ln_weight + s (x) ln_bias
    d ln_weight = colsum(G * w1)    d ln_bias = s @ w1
    dx = rstd * (dz - mean(dz) - z * mean(dz * z)) + dy               dz = dpre @ W1f

Kernels (bf16 mma.sync operands, fp32 accumulators, every result rounded to bf16 once)
  _fold_kernel      W1f bf16 [512, 128], b1f fp32 [512] and w2^T bf16 [512, 128], once per call.
  _forward_kernel   one program per 64 tokens.  LayerNorm statistics in fp32, then 32 steps of 16 hidden
                    units: h = relu(z @ W1f_step + b1f_step) leaves the tensor cores in registers and is
                    the left operand of the second product, accumulated into y in two 64-column halves
                    (two [64, 64] accumulators make Triton give each warp 16 token rows, which keeps h out
                    of shared memory).  With grad it also stores z, rstd, h and the relu mask.
  _dx_kernel        one program per 64 tokens, the mirror image: g = dy @ w2_step, masked to dpre and
                    stored, then dz += dpre @ W1f_step; the LayerNorm backward and the residual dy are
                    applied in fp32.  It also writes the column sums of its dy rows.
  _dw_kernel        split-K weight gradient A^T @ B for A [T, 512], B [T, 128].  Program (stripe, chunk)
                    owns 128 hidden units and every stripes-th block of 32 tokens, so the four chunk
                    programs of a stripe read the same rows of B side by side and all programs (two per
                    SM, as many as fit) sweep the token range together.  The column sums of A come from a
                    second product with a block of ones.  Used for G and s (A = dpre, B = z) and for
                    d w2^T (A = h, B = dy); the partial results [stripes, 2 * 512 * 128 + 512] are summed.
  _finish_kernel    assembles the parameter gradients from the summed partial results.

Saved for the backward pass: z bf16 [T, 128], rstd fp32 [T], h bf16 [T, 512], the folded weights, and
the relu mask as int32 [T, 16]: bit 31 - c of word j of a token says whether hidden unit 16 * c + j is
active.  The forward kernel collects those bits in registers across its 32 steps (word j belongs to
the thread that owns column j of every step), and the dx kernel tests them without touching h again.

Measured on an RTX 3090 (82 SMs, bf16 mma.sync saturates near 70 TFLOPS), captured stage inputs:
  rollout, 5120 scenes (487K tokens): forward kernel 1.86 ms (68 TFLOPS), whole call 1.93 ms;
  PyTorch ops 5.80 ms.
  train, 4096 scenes (395K tokens): forward 1.73 ms, dx 1.80 ms, dW 0.82 ms (with column sums) and
  0.77 ms (cuBLAS: 0.85 ms each), partial sums and assembly 0.06 ms; whole calls 1.83 ms forward,
  5.2 ms forward + backward; PyTorch ops 4.72 ms and 12.74 ms.
Block sizes follow from sweeps.  The forward and dx kernels need 16 KB of shared memory for their
[64, 128] left operand and 8 KB per prefetched step of weights; with two steps in flight the forward
without grad still fits three programs per SM (158 registers, 32.9 KB), the two kernels that store a
[64, 16] tile per step are 0.7 KB over that limit and run two per SM, which is still faster than a
shallower prefetch.  ptxas allocates registers for the whole kernel at once: reordering statements
in the epilogues moved the forward kernel by 3 percent, so re-measure after touching them.
"""

import torch
import triton
import triton.language as tl

WIDTH, HIDDEN = 128, 512
ROWS = 64  # tokens per program of the forward and dx kernels
STEP = 16  # hidden units per step of their inner loops; the 512 / STEP mask bits of a word fill an int32
BLOCK = 32  # tokens per step of the dW kernel
PARTIAL = 2 * HIDDEN * WIDTH + HIDDEN  # a row of dW partial results: G [512, 128], d w2^T [512, 128], s [512]
_STRIPES = {}  # device index -> token stripes of the dW kernel


@triton.jit
def _fold_kernel(W1, B1, W2, LNW, LNB, W1F, B1F, W2T, BJ: tl.constexpr):
    hid = tl.program_id(0) * BJ + tl.arange(0, BJ)
    cols = tl.arange(0, 128)
    at = hid[:, None] * 128 + cols[None, :]
    w1 = tl.load(W1 + at)
    tl.store(W1F + at, (w1 * tl.load(LNW + cols)[None, :]).to(tl.bfloat16))
    tl.store(B1F + hid, tl.load(B1 + hid) + tl.sum(w1 * tl.load(LNB + cols)[None, :], axis=1))
    tl.store(W2T + at, tl.load(W2 + cols[None, :] * 512 + hid[:, None]).to(tl.bfloat16))


# T, P: one binary for every token count (Triton would otherwise specialize on T % 16 == 0 and T == 1).
@triton.jit(do_not_specialize=["T"])
def _forward_kernel(X, W1F, B1F, W2T, B2, Y, Z, RSTD, HID, MASK, T, SAVE: tl.constexpr, BM: tl.constexpr,
                    BH: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    keep = rows < T
    row = rows[:, None].to(tl.int64)
    cols = tl.arange(0, 128)
    left = tl.arange(0, 64)
    right = 64 + tl.arange(0, 64)
    x = tl.load(X + row * 128 + cols[None, :], mask=keep[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) * (1.0 / 128)
    centered = x - mean[:, None]
    rstd = tl.rsqrt(tl.sum(centered * centered, axis=1) * (1.0 / 128) + 1e-5)
    z = (centered * rstd[:, None]).to(tl.bfloat16)
    if SAVE:
        tl.store(Z + row * 128 + cols[None, :], z, mask=keep[:, None])
        tl.store(RSTD + rows, rstd, mask=keep)
    acc_left = tl.zeros((BM, 64), dtype=tl.float32)
    acc_right = tl.zeros((BM, 64), dtype=tl.float32)
    active = tl.zeros((BM, BH), dtype=tl.int32)
    for start in tl.range(0, 512, BH, num_stages=3):
        hid = start + tl.arange(0, BH)
        w1 = tl.load(W1F + hid[None, :] * 128 + cols[:, None])  # [128, BH]
        h = tl.maximum(tl.dot(z, w1) + tl.load(B1F + hid)[None, :], 0.0)
        if SAVE:
            active = active | tl.where(h > 0.0, 1 << (31 - start // BH), 0)
        h = h.to(tl.bfloat16)
        if SAVE:
            tl.store(HID + row * 512 + hid[None, :], h, mask=keep[:, None])
        acc_left = tl.dot(h, tl.load(W2T + hid[:, None] * 128 + left[None, :]), acc_left)
        acc_right = tl.dot(h, tl.load(W2T + hid[:, None] * 128 + right[None, :]), acc_right)
    if SAVE:
        tl.store(MASK + row * BH + tl.arange(0, BH)[None, :], active, mask=keep[:, None])
    # x is read again here instead of being kept in registers across the loop.
    at_left = row * 128 + left[None, :]
    at_right = row * 128 + right[None, :]
    y_left = tl.load(X + at_left, mask=keep[:, None], other=0.0).to(tl.float32) + acc_left
    y_left += tl.load(B2 + left)[None, :]
    y_right = tl.load(X + at_right, mask=keep[:, None], other=0.0).to(tl.float32) + acc_right
    y_right += tl.load(B2 + right)[None, :]
    tl.store(Y + at_left, y_left.to(tl.bfloat16), mask=keep[:, None])
    tl.store(Y + at_right, y_right.to(tl.bfloat16), mask=keep[:, None])


@triton.jit(do_not_specialize=["T"])
def _dx_kernel(DY, Z, RSTD, MASK, W1F, W2T, DX, DPRE, DYSUM, T, BM: tl.constexpr, BH: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    keep = rows < T
    row = rows[:, None].to(tl.int64)
    cols = tl.arange(0, 128)
    left = tl.arange(0, 64)
    right = 64 + tl.arange(0, 64)
    dy = tl.load(DY + row * 128 + cols[None, :], mask=keep[:, None], other=0.0)
    active = tl.load(MASK + row * BH + tl.arange(0, BH)[None, :], mask=keep[:, None], other=0)
    acc_left = tl.zeros((BM, 64), dtype=tl.float32)
    acc_right = tl.zeros((BM, 64), dtype=tl.float32)
    for start in tl.range(0, 512, BH, num_stages=3):
        hid = start + tl.arange(0, BH)
        g = tl.dot(dy, tl.load(W2T + hid[None, :] * 128 + cols[:, None]))  # [BM, BH]
        dpre = tl.where(active < 0, g, 0.0).to(tl.bfloat16)  # the sign bit is the mask of this step
        active = active << 1
        tl.store(DPRE + row * 512 + hid[None, :], dpre, mask=keep[:, None])
        acc_left = tl.dot(dpre, tl.load(W1F + hid[:, None] * 128 + left[None, :]), acc_left)
        acc_right = tl.dot(dpre, tl.load(W1F + hid[:, None] * 128 + right[None, :]), acc_right)
    at_left = row * 128 + left[None, :]
    at_right = row * 128 + right[None, :]
    z_left = tl.load(Z + at_left, mask=keep[:, None], other=0.0).to(tl.float32)
    z_right = tl.load(Z + at_right, mask=keep[:, None], other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=keep, other=0.0)
    mean_dz = (tl.sum(acc_left, axis=1) + tl.sum(acc_right, axis=1)) * (1.0 / 128)
    mean_dzz = (tl.sum(acc_left * z_left, axis=1) + tl.sum(acc_right * z_right, axis=1)) * (1.0 / 128)
    dy_left = tl.load(DY + at_left, mask=keep[:, None], other=0.0).to(tl.float32)
    dy_right = tl.load(DY + at_right, mask=keep[:, None], other=0.0).to(tl.float32)
    dx_left = rstd[:, None] * (acc_left - mean_dz[:, None] - z_left * mean_dzz[:, None]) + dy_left
    dx_right = rstd[:, None] * (acc_right - mean_dz[:, None] - z_right * mean_dzz[:, None]) + dy_right
    tl.store(DX + at_left, dx_left.to(tl.bfloat16), mask=keep[:, None])
    tl.store(DX + at_right, dx_right.to(tl.bfloat16), mask=keep[:, None])
    tl.store(DYSUM + pid * 128 + left, tl.sum(dy_left, axis=0))
    tl.store(DYSUM + pid * 128 + right, tl.sum(dy_right, axis=0))


@triton.jit(do_not_specialize=["T"])
def _dw_kernel(A, B, OUT, AT, T, STRIPES, SUMS: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    stripe = pid // 4
    units = (pid % 4) * 128 + tl.arange(0, 128)
    cols = tl.arange(0, 128)
    acc = tl.zeros((128, 128), dtype=tl.float32)
    acc_sum = tl.zeros((128, 8), dtype=tl.float32)
    ones = tl.full((BK, 8), 1.0, dtype=tl.bfloat16)
    for block in tl.range(stripe, tl.cdiv(T, BK), STRIPES, num_stages=3):
        rows = block * BK + tl.arange(0, BK)
        keep = rows < T
        row = rows.to(tl.int64)
        a = tl.load(A + row[None, :] * 512 + units[:, None], mask=keep[None, :], other=0.0)  # [128, BK]
        b = tl.load(B + row[:, None] * 128 + cols[None, :], mask=keep[:, None], other=0.0)  # [BK, 128]
        acc = tl.dot(a, b, acc)
        if SUMS:
            acc_sum = tl.dot(a, ones, acc_sum)
    # One row of OUT per stripe: the product at element AT, the column sums of A after both products.
    out = OUT + stripe.to(tl.int64) * 131584
    tl.store(out + AT + units[:, None] * 128 + cols[None, :], acc)
    if SUMS:
        tl.store(out + 131072 + units, tl.sum(acc_sum, axis=1) * 0.125)


@triton.jit(do_not_specialize=["P"])
def _finish_kernel(TOTAL, DYSUM, W1, LNW, LNB, DW1, DB1, DW2, DLNW, DLNB, DB2, P, BP: tl.constexpr):
    k = tl.program_id(0)  # input feature
    hid = tl.arange(0, 512)
    g = tl.load(TOTAL + hid * 128 + k)
    s = tl.load(TOTAL + 131072 + hid)
    w1 = tl.load(W1 + hid * 128 + k)
    tl.store(DW1 + hid * 128 + k, g * tl.load(LNW + k) + s * tl.load(LNB + k))
    tl.store(DW2 + k * 512 + hid, tl.load(TOTAL + 65536 + hid * 128 + k))
    own = k * 4 + tl.arange(0, 4)  # the 128 programs copy s four units each
    tl.store(DB1 + own, tl.load(TOTAL + 131072 + own))
    tl.store(DLNW + k, tl.sum(g * w1))
    tl.store(DLNB + k, tl.sum(w1 * s))
    acc = tl.zeros((BP,), dtype=tl.float32)
    for start in range(0, P, BP):
        p = start + tl.arange(0, BP)
        acc += tl.load(DYSUM + p.to(tl.int64) * 128 + k, mask=p < P, other=0.0)
    tl.store(DB2 + k, tl.sum(acc))


def _stripes(device):
    """Token stripes of the dW kernel: its 4 * stripes programs fill every SM twice, the most that fit."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _STRIPES:
        _STRIPES[index] = max(torch.cuda.get_device_properties(index).multi_processor_count // 2, 1)
    return _STRIPES[index]


def _fold(ln_weight, ln_bias, w1, b1, w2):
    w1f = torch.empty((HIDDEN, WIDTH), dtype=torch.bfloat16, device=w1.device)
    w2t = torch.empty((HIDDEN, WIDTH), dtype=torch.bfloat16, device=w1.device)
    b1f = torch.empty((HIDDEN,), dtype=torch.float32, device=w1.device)
    _fold_kernel[(HIDDEN // 16,)](w1, b1, w2, ln_weight, ln_bias, w1f, b1f, w2t, BJ=16, num_warps=1)
    return w1f, b1f, w2t


@torch.library.custom_op("wayformer_sm80::fused_ln_mlp_infer", mutates_args=())
def _infer_op(x: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor,
              w2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    T = x.shape[0]
    y = torch.empty_like(x)
    if T > 0:
        w1f, b1f, w2t = _fold(ln_weight, ln_bias, w1, b1, w2)
        _forward_kernel[(triton.cdiv(T, ROWS),)](x, w1f, b1f, w2t, b2, y, None, None, None, None, T, SAVE=False,
                                                 BM=ROWS, BH=STEP, num_warps=4)
    return y


@_infer_op.register_fake
def _(x, ln_weight, ln_bias, w1, b1, w2, b2):
    return torch.empty_like(x)


@torch.library.custom_op("wayformer_sm80::fused_ln_mlp_train", mutates_args=())
def _train_op(x: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor,
              w2: torch.Tensor, b2: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                         torch.Tensor]:
    """-> y, z, rstd, h, relu mask, W1f, w2^T (everything after y is saved for the backward pass)."""
    T = x.shape[0]
    y = torch.empty_like(x)
    z = torch.empty_like(x)
    rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=x.device)
    active = torch.empty((T, STEP), dtype=torch.int32, device=x.device)
    w1f, b1f, w2t = _fold(ln_weight, ln_bias, w1, b1, w2)
    if T > 0:
        _forward_kernel[(triton.cdiv(T, ROWS),)](x, w1f, b1f, w2t, b2, y, z, rstd, hidden, active, T, SAVE=True,
                                                 BM=ROWS, BH=STEP, num_warps=4)
    return y, z, rstd, hidden, active, w1f, w2t


@_train_op.register_fake
def _(x, ln_weight, ln_bias, w1, b1, w2, b2):
    T = x.shape[0]
    return (torch.empty_like(x), torch.empty_like(x), x.new_empty((T,), dtype=torch.float32),
            x.new_empty((T, HIDDEN)), x.new_empty((T, STEP), dtype=torch.int32),
            x.new_empty((HIDDEN, WIDTH)), x.new_empty((HIDDEN, WIDTH)))


@torch.library.custom_op("wayformer_sm80::fused_ln_mlp_backward", mutates_args=())
def _backward_op(dy: torch.Tensor, z: torch.Tensor, rstd: torch.Tensor, hidden: torch.Tensor, active: torch.Tensor,
                 w1f: torch.Tensor, w2t: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor, w1: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                            torch.Tensor]:
    """-> dx bf16 [T, 128] and fp32 d ln_weight, d ln_bias, d w1, d b1, d w2, d b2."""
    T = z.shape[0]
    dy = dy.to(torch.bfloat16).contiguous()
    programs = triton.cdiv(T, ROWS)
    stripes = _stripes(z.device)

    def empty(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=z.device)

    dx = torch.empty_like(z)
    dpre = empty(T, HIDDEN, dtype=torch.bfloat16)
    dysum = empty(programs, WIDTH)
    partial = empty(stripes, PARTIAL)
    if T > 0:
        _dx_kernel[(programs,)](dy, z, rstd, active, w1f, w2t, dx, dpre, dysum, T, BM=ROWS, BH=STEP, num_warps=4)
    _dw_kernel[(4 * stripes,)](dpre, z, partial, 0, T, stripes, SUMS=True, BK=BLOCK, num_warps=4)
    _dw_kernel[(4 * stripes,)](hidden, dy, partial, HIDDEN * WIDTH, T, stripes, SUMS=False, BK=BLOCK, num_warps=4)
    dw1, db1, dw2 = empty(HIDDEN, WIDTH), empty(HIDDEN), empty(WIDTH, HIDDEN)
    dln_weight, dln_bias, db2 = empty(WIDTH), empty(WIDTH), empty(WIDTH)
    _finish_kernel[(WIDTH,)](partial.sum(0), dysum, w1, ln_weight, ln_bias, dw1, db1, dw2, dln_weight, dln_bias,
                             db2, programs, BP=256, num_warps=1)
    return dx, dln_weight, dln_bias, dw1, db1, dw2, db2


@_backward_op.register_fake
def _(dy, z, rstd, hidden, active, w1f, w2t, ln_weight, ln_bias, w1):
    f32 = torch.float32
    return (torch.empty_like(z), z.new_empty((WIDTH,), dtype=f32), z.new_empty((WIDTH,), dtype=f32),
            z.new_empty((HIDDEN, WIDTH), dtype=f32), z.new_empty((HIDDEN,), dtype=f32),
            z.new_empty((WIDTH, HIDDEN), dtype=f32), z.new_empty((WIDTH,), dtype=f32))


def _setup_context(ctx, inputs, output):
    x, ln_weight, ln_bias, w1, b1, w2, b2 = inputs
    y, z, rstd, hidden, active, w1f, w2t = output
    ctx.save_for_backward(z, rstd, hidden, active, w1f, w2t, ln_weight, ln_bias, w1)
    ctx.mark_non_differentiable(z, rstd, hidden, active, w1f, w2t)
    # Otherwise eager autograd hands the backward zero-filled cotangents of the saved outputs (0.5 ms).
    ctx.set_materialize_grads(False)


def _backward(ctx, dy, *saved_cotangents):
    # torch.compile keeps the traced backward graph in its on-disk cache under a key that covers the
    # forward graph only: after changing this formula or the schema of the backward op, clear that cache.
    if dy is None:
        return (None,) * 7
    return _backward_op(dy, *ctx.saved_tensors)


_train_op.register_autograd(_backward, setup_context=_setup_context)


def fused_ln_mlp(x, ln_weight, ln_bias, w1, b1, w2, b2):
    """y = x + Linear2(relu(Linear1(LayerNorm(x)))); x bf16 [T, 128], parameters fp32."""
    assert x.dtype == torch.bfloat16 and w1.dtype == torch.float32, "bf16 tokens and fp32 parameters expected"
    x = x.contiguous()
    if torch.is_grad_enabled():
        return _train_op(x, ln_weight, ln_bias, w1, b1, w2, b2)[0]
    return _infer_op(x, ln_weight, ln_bias, w1, b1, w2, b2)
