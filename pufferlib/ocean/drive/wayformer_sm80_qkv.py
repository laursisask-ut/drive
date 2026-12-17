"""Fused LayerNorm + attention input projection for sm_80+ (Triton, mma.sync, fp32 accumulation).

    qkv, stream = ln_qkv(x, ln_weight, ln_bias, in_proj_weight, in_proj_bias)

  x bf16 [T, 128], ln_weight/ln_bias fp32 [128], in_proj_weight fp32 [384, 128], in_proj_bias fp32 [384]
  qkv bf16 [T, 384] = LayerNorm(x) @ in_proj_weight^T + in_proj_bias       (LayerNorm eps 1e-5)
  stream: None without grad.  With grad it is xhat bf16 [T, 128], the normalized tokens before the
  LayerNorm affine.  It stands for x on the residual path: hand it to out_proj_residual as `carrier`
  and the residual gradient of x arrives here as the cotangent of `stream`, where the dx kernel adds
  it in fp32 instead of autograd spending a separate pass over [T, 128] on the sum.

Kernels (bf16 mma.sync operands, fp32 accumulators, results rounded to bf16 once)
  _forward_kernel   one program per 64 tokens: LayerNorm statistics in fp32, the affine applied in
                    registers, the projection in six 64-column chunks, bias added before rounding.
                    With grad it also stores xhat.
  _dx_kernel        one program per 64 tokens: d = (dqkv @ W) * ln_weight, then the LayerNorm backward
                    (statistics recomputed from x) plus the cotangent of `stream`.
  _dw_kernel        split-K weight gradient.  Program (p, c) owns column chunk c (q, k or v) of dqkv
                    and every `programs`-th block of 32 tokens.  It keeps G_c = dqkv_c^T @ xhat
                    [128, 128] and the column sums s_c of dqkv_c in registers and stores them once:
                    partial sums [programs, 384 * 128 G + 384 s].
  _assemble_kernel  the parameter gradients from the summed partials, one program per column of G:
                        d in_proj_weight = G * ln_weight + s (x) ln_bias      d in_proj_bias = s
                        d ln_weight = colsum(G * in_proj_weight)              d ln_bias = s @ in_proj_weight
  The token count T changes with every batch, so no kernel is specialized on its value
  (do_not_specialize): Triton would otherwise compile and run separate binaries for T % 16 == 0 (one
  batch in 16) and T == 1, the first of each in the middle of a run.

Measured with stage_bench.py on an RTX 3090 (82 SMs; bf16 mma.sync peaks at 70-80 TFLOPS without
memory traffic, memory traffic at about 820 GB/s), PyTorch ops in brackets:
  rollout, 5120 scenes (487K tokens): forward 0.90 ms [2.96]
  train, 4096 scenes (395K tokens): forward 0.76 ms, forward + backward 2.2 ms [6.59]
  Kernel times at 395K tokens: forward 0.70 ms, dx 0.79 ms, dW 0.62-0.67 ms, assembly 0.02 ms.  Each
  of the three large kernels runs at 49-63 TFLOPS while moving 400-610 MB, so neither the tensor
  cores nor the memory leave much room.
  Block sizes follow from sweeps: larger tiles run out of registers (255 per thread) or shared
  memory, which leaves too few programs per SM to hide the memory latency.
"""

import torch
import triton
import triton.language as tl

D, Q = 128, 384
GRADS = Q * D + Q + 2 * D  # d in_proj_weight, d in_proj_bias, d ln_weight, d ln_bias
_NSM = {}


@triton.jit
def _layer_norm(X, at, live):
    """xhat [BM, 128] fp32 and 1 / sqrt(var + eps) [BM] of the token rows at offsets `at`."""
    x = tl.load(X + at, mask=live[:, None], other=0.0).to(tl.float32)
    centered = x - (tl.sum(x, axis=1) / 128)[:, None]
    rstd = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=1) / 128 + 1e-5)
    return centered * rstd[:, None], rstd


@triton.jit(do_not_specialize=["T"])
def _forward_kernel(X, QKV, XH, W, B, LNW, LNB, T, SAVE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, 128)
    live = rows < T
    r64 = rows.to(tl.int64)
    at = r64[:, None] * 128 + cols[None, :]
    xh, _ = _layer_norm(X, at, live)
    if SAVE:
        tl.store(XH + at, xh.to(tl.bfloat16), mask=live[:, None])
    xn = (xh * tl.load(LNW + cols)[None, :] + tl.load(LNB + cols)[None, :]).to(tl.bfloat16)
    for c in tl.range(0, 384, BN, num_stages=1):
        out = c + tl.arange(0, BN)
        w = tl.load(W + out[None, :] * 128 + cols[:, None])  # [128, BN] of W [384, 128]
        q = tl.dot(xn, w) + tl.load(B + out)[None, :]
        tl.store(QKV + r64[:, None] * 384 + out[None, :], q.to(tl.bfloat16), mask=live[:, None])


@triton.jit(do_not_specialize=["T"])
def _dx_kernel(X, DQKV, DSTREAM, W, LNW, DX, T, BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, 128)
    live = rows < T
    r64 = rows.to(tl.int64)
    at = r64[:, None] * 128 + cols[None, :]
    d = tl.zeros((BM, 128), tl.float32)
    for c in tl.range(0, 384, BK, num_stages=4):
        k = c + tl.arange(0, BK)
        g = tl.load(DQKV + r64[:, None] * 384 + k[None, :], mask=live[:, None], other=0.0)  # [BM, BK]
        w = tl.load(W + k[:, None] * 128 + cols[None, :])  # [BK, 128] of W [384, 128]
        d = tl.dot(g, w, d)
    # The statistics are taken after the product: the kernel is short of registers before it.
    xh, rstd = _layer_norm(X, at, live)
    d = d * tl.load(LNW + cols)[None, :]
    mean_d = tl.sum(d, axis=1) / 128
    mean_dx = tl.sum(d * xh, axis=1) / 128
    residual = tl.load(DSTREAM + at, mask=live[:, None], other=0.0).to(tl.float32)
    dx = rstd[:, None] * (d - mean_d[:, None] - xh * mean_dx[:, None]) + residual
    tl.store(DX + at, dx.to(tl.bfloat16), mask=live[:, None])


@triton.jit(do_not_specialize=["T", "NP"])
def _dw_kernel(DQKV, XH, P, T, NP, BK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % 3
    p = pid // 3
    cols = tl.arange(0, 128)
    acc = tl.zeros((128, 128), tl.float32)
    acc_s = tl.zeros((BK, 128), tl.float32)
    # The three chunk programs of one p read the same xhat blocks side by side: two of the three
    # reads are served by the L2 cache (0.62 ms; 0.73 ms when every program reads a copy of its own).
    for block in tl.range(p, tl.cdiv(T, BK), NP, num_stages=3):
        rows = block * BK + tl.arange(0, BK)
        live = rows < T
        r64 = rows.to(tl.int64)
        g = tl.load(DQKV + r64[:, None] * 384 + c * 128 + cols[None, :], mask=live[:, None], other=0.0)
        xh = tl.load(XH + r64[:, None] * 128 + cols[None, :], mask=live[:, None], other=0.0)
        acc = tl.dot(tl.trans(g), xh, acc)
        acc_s += g.to(tl.float32)
    mine = c * 128 + cols
    out = P + p.to(tl.int64) * (384 * 129)  # one row of [384 * 128 G, 384 s] per p
    tl.store(out + mine[:, None] * 128 + cols[None, :], acc)
    tl.store(out + 384 * 128 + mine, tl.sum(acc_s, axis=0))


@triton.jit
def _assemble_kernel(TOTAL, W, LNW, LNB, OUT):
    """TOTAL [384 * 128 G, 384 s] -> OUT [384 * 128 d weight, 384 d bias, 128 d ln_weight, 128 d ln_bias]."""
    k = tl.program_id(0)
    rows = tl.arange(0, 128)
    lnw = tl.load(LNW + k)
    lnb = tl.load(LNB + k)
    dlnw = 0.0
    dlnb = 0.0
    for c in tl.static_range(3):
        j = c * 128 + rows
        g = tl.load(TOTAL + j * 128 + k)  # column k of G [384, 128]
        s = tl.load(TOTAL + 384 * 128 + j)
        w = tl.load(W + j * 128 + k)
        tl.store(OUT + j * 128 + k, g * lnw + s * lnb)
        if k == 0:
            tl.store(OUT + 384 * 128 + j, s)
        dlnw += tl.sum(g * w)
        dlnb += tl.sum(s * w)
    tl.store(OUT + 384 * 129 + k, dlnw)
    tl.store(OUT + 384 * 129 + 128 + k, dlnb)


def _num_sms(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _NSM:
        _NSM[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _NSM[index]


def _fp32(parameter):
    return parameter.float().contiguous()


def _forward(x, ln_weight, ln_bias, weight, bias, save):
    T = x.shape[0]
    qkv = torch.empty((T, Q), device=x.device, dtype=torch.bfloat16)
    xh = torch.empty((T, D), device=x.device, dtype=torch.bfloat16) if save else None
    if T > 0:
        _forward_kernel[(triton.cdiv(T, 64),)](x, qkv, xh, weight.to(torch.bfloat16), bias, ln_weight, ln_bias, T,
                                               SAVE=save, BM=64, BN=64, num_warps=4)
    return qkv, xh


@torch.library.custom_op("wayformer_sm80::ln_qkv_infer", mutates_args=())
def _infer_op(x: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor) -> torch.Tensor:
    return _forward(x, ln_weight, ln_bias, weight, bias, False)[0]


@_infer_op.register_fake
def _(x, ln_weight, ln_bias, weight, bias):
    return x.new_empty((x.shape[0], Q))


@torch.library.custom_op("wayformer_sm80::ln_qkv_fwd", mutates_args=())
def _fwd_op(x: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor, weight: torch.Tensor,
            bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _forward(x, ln_weight, ln_bias, weight, bias, True)


@_fwd_op.register_fake
def _(x, ln_weight, ln_bias, weight, bias):
    return x.new_empty((x.shape[0], Q)), x.new_empty((x.shape[0], D))


@torch.library.custom_op("wayformer_sm80::ln_qkv_bwd", mutates_args=())
def _bwd_op(dqkv: torch.Tensor, dstream: torch.Tensor, x: torch.Tensor, xh: torch.Tensor, ln_weight: torch.Tensor,
            ln_bias: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> dx bf16 [T, 128] and fp32 [GRADS]: d weight (row-major), d bias, d ln_weight, d ln_bias."""
    T = x.shape[0]
    dx = torch.empty_like(x)
    if T == 0:
        return dx, weight.new_zeros((GRADS,))
    dqkv = dqkv.to(torch.bfloat16).contiguous()
    dstream = dstream.to(torch.bfloat16).contiguous()
    _dx_kernel[(triton.cdiv(T, 64),)](x, dqkv, dstream, weight.to(torch.bfloat16), ln_weight, dx, T,
                                      BM=64, BK=32, num_warps=4)
    # Two programs fit on an SM and all 3 * programs of them have to run at once: one that waits for
    # a free slot runs alone afterwards and takes as long again (0.61 ms with 54, 0.96 ms with 55).
    programs = min(max(2 * _num_sms(x.device) // 3, 1), triton.cdiv(T, 32))
    partial = torch.empty((programs, Q * (D + 1)), device=x.device, dtype=torch.float32)
    _dw_kernel[(3 * programs,)](dqkv, xh, partial, T, programs, BK=32, num_warps=4)
    grads = torch.empty((GRADS,), device=x.device, dtype=torch.float32)
    _assemble_kernel[(D,)](partial.sum(0), weight, ln_weight, ln_bias, grads, num_warps=1)
    return dx, grads


@_bwd_op.register_fake
def _(dqkv, dstream, x, xh, ln_weight, ln_bias, weight):
    return torch.empty_like(x), weight.new_empty((GRADS,))


def _setup_context(ctx, inputs, output):
    x, ln_weight, ln_bias, weight, bias = inputs
    ctx.save_for_backward(x, output[1], ln_weight, ln_bias, weight)


def _backward(ctx, dqkv, dstream):
    x, xh, ln_weight, ln_bias, weight = ctx.saved_tensors
    dx, grads = _bwd_op(dqkv, dstream, x, xh, ln_weight, ln_bias, weight)
    dweight, dbias, dln_weight, dln_bias = grads.split((Q * D, Q, D, D))
    return dx, dln_weight, dln_bias, dweight.view(Q, D), dbias


_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def ln_qkv(x, ln_weight, ln_bias, in_proj_weight, in_proj_bias):
    """(qkv, stream): qkv = Linear(LayerNorm(x)) for width 128 -> 384, LayerNorm eps 1e-5."""
    assert x.dtype == torch.bfloat16 and x.shape[1] == D and ln_weight.shape == ln_bias.shape == (D,)
    assert in_proj_weight.shape == (Q, D) and in_proj_bias.shape == (Q,)
    args = (x.contiguous(), _fp32(ln_weight), _fp32(ln_bias), _fp32(in_proj_weight), _fp32(in_proj_bias))
    if torch.is_grad_enabled():
        return _fwd_op(*args)
    return _infer_op(*args), None
