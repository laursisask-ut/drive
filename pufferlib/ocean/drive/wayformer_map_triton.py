"""Map attention over Drive's 200 road slots, with shared learned queries.

BF16 forward uses one program per scene. Backward also computes the derivative
of the softmax, so split the query rows between two programs to limit
register pressure. Each program uses two warps on B200.
FP32 uses smaller query tiles and IEEE products for supervised training. The road
features are observations, so only the shared score weights need a gradient.
Recompute the probabilities in backward instead of saving a B x 64 x 200
tensor. The final reduction across scenes accumulates in FP32.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pool(Roads, Score, Grad, Output, stride_b, stride_n, stride_c, Q: tl.constexpr, BACKWARD: tl.constexpr):
    dtype: tl.constexpr = Grad.dtype.element_ty if BACKWARD else Output.dtype.element_ty
    scene = tl.program_id(0) // (64 // Q)
    road = tl.arange(0, 256)
    feature = tl.arange(0, 16)
    query = tl.program_id(0) % (64 // Q) * Q + tl.arange(0, Q)
    base = Roads + scene.to(tl.int64) * stride_b + road * stride_n
    category = tl.load(base + 6 * stride_c, mask=road < 200, other=0.0).to(tl.int32)
    cont = tl.load(base[:, None] + feature[None, :] * stride_c,
                   mask=(road[:, None] < 200) & (feature[None, :] < 6), other=0.0)
    valid = (category != 0) | (tl.max(tl.abs(cont.to(tl.float32)), axis=1) != 0)
    onehot = (feature[None, :] == category[:, None] + 6) & (feature[None, :] < 14)
    x = tl.where(onehot, 1.0, cont.to(tl.float32)).to(dtype)
    offset = query[:, None] * 16 + feature[None, :]
    w = tl.load(Score + offset).to(dtype)
    scores = tl.dot(w, tl.trans(x), input_precision="ieee")
    scores = tl.where(valid[None, :], scores, -float("inf"))
    # Fully masked scenes have zero probabilities, including the bias feature.
    peak = tl.max(scores, axis=1)
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    numer = tl.exp2((scores - peak[:, None]) * 1.4426950408889634)
    denom = tl.sum(numer, axis=1)
    prob = numer / tl.maximum(denom, 1.0)[:, None]
    index = scene * 1024 + offset
    if BACKWARD:
        # dScore = [P * (dP - sum(P * dP))] X, dP = dOutput X^T.
        # Column 14 is zero in x since the bias feature is constant.
        dy = tl.load(Grad + index).to(dtype)
        dp = tl.dot(dy, tl.trans(x), input_precision="ieee")
        ds = prob * (dp - tl.sum(dp * prob, axis=1)[:, None])
        result = tl.dot(ds.to(dtype), x, input_precision="ieee")
    else:
        result = tl.dot(prob.to(dtype), x, input_precision="ieee")
        # Extra column for value bias. It equals one iff any key is valid.
        result = tl.where(feature[None, :] == 14, (denom > 0)[:, None].to(tl.float32), result)
    tl.store(Output + index, result)


def _check(roads, score):
    if roads.ndim != 3 or roads.shape[1:] != (200, 7) or score.shape != (64, 16):
        raise ValueError("Expected roads [B, 200, 7] and score weights [64, 16]")
    if not roads.is_cuda or roads.device != score.device or score.dtype != torch.float32:
        raise ValueError("Expected CUDA roads and FP32 score weights on the same device")


@torch.library.custom_op("puffer_wayformer::map_pool", mutates_args=())
def map_pool(roads: torch.Tensor, score: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    _check(roads, score)
    out = roads.new_empty((roads.shape[0], 32, 32), dtype=dtype)
    if roads.shape[0]:
        q = 16 if dtype == torch.float32 else 64
        _pool[(roads.shape[0] * (64 // q),)](roads, score.contiguous(), None, out, *roads.stride(), q, False, num_warps=2)
    return out


@map_pool.register_fake
def _(roads, score, dtype):
    return roads.new_empty((roads.shape[0], 32, 32), dtype=dtype)


@torch.library.custom_op("puffer_wayformer::map_pool_grad", mutates_args=())
def _map_pool_grad(roads: torch.Tensor, score: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    _check(roads, score)
    if grad.shape != (roads.shape[0], 32, 32) or grad.device != roads.device:
        raise ValueError("Expected a [B, 32, 32] gradient on the input device")
    partial = score.new_empty((roads.shape[0], 64, 16))
    if roads.shape[0]:
        q = 16 if grad.dtype == torch.float32 else 32
        _pool[(roads.shape[0] * (64 // q),)](
            roads, score.contiguous(), grad.contiguous(), partial, *roads.stride(), q, True, num_warps=2
        )
    return partial.sum(0)


@_map_pool_grad.register_fake
def _(roads, score, grad):
    return torch.empty_like(score)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])


def _backward(ctx, grad):
    roads, score = ctx.saved_tensors
    return None, _map_pool_grad(roads, score, grad), None


map_pool.register_autograd(_backward, setup_context=_setup)
