"""Fused attention output projection + residual for sm_80+ (Triton, mma.sync, fp32 accumulation).

    y = out_proj_residual(x, o, weight, bias, carrier=None)          y = x + o @ weight^T + bias

  x, o bf16 [T, 128] (residual stream, attention output), weight fp32 [128, 128], bias fp32 [128], y bf16 [T, 128]
  carrier: the `stream` returned by ln_qkv.  With a carrier the gradient of the residual path is sent to
  it (and added to the other gradient of x inside ln_qkv's backward kernel); without one x receives it.

Kernels (bf16 mma.sync operands, fp32 accumulators, results rounded to bf16 once)
  _forward_kernel   one program per 64 tokens: o @ W^T in two 64-column chunks, bias and residual
                    added in fp32.
  _do_kernel        one program per 64 tokens: d_o = dy @ W.
  _dw_kernel        split-K weight gradient: every program takes every `programs`-th block of 32
                    tokens and keeps dW = dy^T @ o [128, 128] and the column sums of dy (the bias
                    gradient) in registers.  Partial sums: [programs, 128 * 128 dW + 128 db].
  The gradient of x is dy itself.
  The token count T changes with every batch, so no kernel is specialized on its value
  (do_not_specialize): Triton would otherwise compile and run separate binaries for T % 16 == 0 (one
  batch in 16) and T == 1, the first of each in the middle of a run.

Measured with stage_bench.py on an RTX 3090 (82 SMs, memory traffic at about 820 GB/s), PyTorch ops
in brackets:
  rollout, 5120 scenes (487K tokens): forward 0.52 ms [0.80]
  train, 4096 scenes (395K tokens): forward 0.44 ms, forward + backward 0.99 ms [1.68]
  Kernel times: forward 0.46 ms at 487K tokens, where a plain x + o (the same memory traffic) takes
  0.45 ms; at 395K tokens forward 0.38 ms, d_o 0.27 ms, dW 0.26 ms, each within 10% of the time
  its memory traffic takes.
"""

import torch
import triton
import triton.language as tl

D = 128
_NSM = {}


@triton.jit(do_not_specialize=["T"])
def _forward_kernel(X, O, Y, W, B, T, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, 128)
    live = rows < T
    r64 = rows.to(tl.int64)
    o = tl.load(O + r64[:, None] * 128 + cols[None, :], mask=live[:, None], other=0.0)
    for c in tl.range(0, 128, BN, num_stages=1):
        out = c + tl.arange(0, BN)
        at = r64[:, None] * 128 + out[None, :]
        w = tl.load(W + out[None, :] * 128 + cols[:, None])  # [128, BN] of W [128, 128]
        x = tl.load(X + at, mask=live[:, None], other=0.0).to(tl.float32)
        y = x + tl.dot(o, w) + tl.load(B + out)[None, :]
        tl.store(Y + at, y.to(tl.bfloat16), mask=live[:, None])


@triton.jit(do_not_specialize=["T"])
def _do_kernel(DY, W, DO, T, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, 128)
    live = rows < T
    r64 = rows.to(tl.int64)
    dy = tl.load(DY + r64[:, None] * 128 + cols[None, :], mask=live[:, None], other=0.0)
    for c in tl.range(0, 128, BN, num_stages=1):
        out = c + tl.arange(0, BN)
        w = tl.load(W + cols[:, None] * 128 + out[None, :])  # [128, BN] of W [128, 128]
        tl.store(DO + r64[:, None] * 128 + out[None, :], tl.dot(dy, w).to(tl.bfloat16), mask=live[:, None])


@triton.jit(do_not_specialize=["T"])
def _dw_kernel(DY, O, P, T, BK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, 128)
    acc = tl.zeros((128, 128), tl.float32)
    acc_s = tl.zeros((BK, 128), tl.float32)
    for block in tl.range(pid, tl.cdiv(T, BK), tl.num_programs(0), num_stages=3):
        rows = block * BK + tl.arange(0, BK)
        live = rows < T
        at = rows.to(tl.int64)[:, None] * 128 + cols[None, :]
        dy = tl.load(DY + at, mask=live[:, None], other=0.0)
        o = tl.load(O + at, mask=live[:, None], other=0.0)
        acc = tl.dot(tl.trans(dy), o, acc)
        acc_s += dy.to(tl.float32)
    out = P + pid * (128 * 129)  # one row of [128 * 128 dW, 128 db] per program
    tl.store(out + cols[:, None] * 128 + cols[None, :], acc)
    tl.store(out + 128 * 128 + cols, tl.sum(acc_s, axis=0))


def _num_sms(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _NSM:
        _NSM[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _NSM[index]


@torch.library.custom_op("wayformer_sm80::out_proj_residual", mutates_args=())
def _op(o: torch.Tensor, x: torch.Tensor, carrier: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
    T = x.shape[0]
    y = torch.empty_like(x)
    if T > 0:
        _forward_kernel[(triton.cdiv(T, 64),)](x, o, y, weight.to(torch.bfloat16), bias, T, BM=64, BN=64, num_warps=4)
    return y


@_op.register_fake
def _(o, x, carrier, weight, bias):
    return torch.empty_like(x)


@torch.library.custom_op("wayformer_sm80::out_proj_residual_bwd", mutates_args=())
def _bwd_op(dy: torch.Tensor, o: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> d_o bf16 [T, 128] and fp32 [128 * 129]: d weight (row-major) followed by d bias."""
    T = o.shape[0]
    d_o = torch.empty_like(o)
    if T == 0:
        return d_o, weight.new_zeros((D * (D + 1),))
    dy = dy.to(torch.bfloat16).contiguous()
    _do_kernel[(triton.cdiv(T, 64),)](dy, weight.to(torch.bfloat16), d_o, T, BM=64, BN=64, num_warps=4)
    # Two programs fit on an SM; with more, the ones that wait for a free slot run on their own afterwards.
    programs = min(2 * _num_sms(o.device), triton.cdiv(T, 32))
    partial = torch.empty((programs, D * (D + 1)), device=o.device, dtype=torch.float32)
    _dw_kernel[(programs,)](dy, o, partial, T, BK=32, num_warps=4)
    return d_o, partial.sum(0)


@_bwd_op.register_fake
def _(dy, o, weight):
    return torch.empty_like(o), weight.new_empty((D * (D + 1),))


def _setup_context(ctx, inputs, output):
    o, x, carrier, weight, bias = inputs
    ctx.save_for_backward(o, weight)


def _backward(ctx, dy):
    o, weight = ctx.saved_tensors
    d_o, grads = _bwd_op(dy, o, weight)
    # x itself is passed detached: its gradient travels on the carrier.
    return d_o, None, dy, grads[: D * D].view(D, D), grads[D * D :]


_op.register_autograd(_backward, setup_context=_setup_context)


def out_proj_residual(x, o, weight, bias, carrier=None):
    """x + Linear(o) for width 128; `carrier` (ln_qkv's stream) receives the gradient of x when given."""
    assert x.dtype == torch.bfloat16 and o.dtype == torch.bfloat16 and x.shape[1] == D and o.shape == x.shape
    assert weight.shape == (D, D) and bias.shape == (D,)
    x = x.contiguous()
    return _op(o.contiguous(), x.detach(), x if carrier is None else carrier, weight.float().contiguous(),
               bias.float().contiguous())
