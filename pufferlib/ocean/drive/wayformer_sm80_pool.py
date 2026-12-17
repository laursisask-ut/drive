"""Decoder cross-attention of the packed Wayformer as softmax pooling, for sm_80+ (Triton).

    pooled = attn_pool(e, u, bias, cu)

  e      [T, 128] bf16      encoder output before the final LayerNorm (no affine, eps 1e-5)
  u      [B, 4, 128]        per scene and head: query projected through the key weights (bf16 or fp32, any strides
                            with contiguous rows)
  bias   [T] fp32           attention key bias (log multiplicity of padding representatives)
  cu     [B + 1] int32      scene boundaries (cu[0] = 0, cu[B] = T)
  pooled [B, 4, 128] fp32   pooled[b, h] = sum_n p_n xhat_n,  p = softmax_n(xhat_n . u[b, h] + bias_n) over the
                            tokens n of scene b,  xhat = LayerNorm(e) rounded to bf16

One program per scene, everything in fp32 registers (no tensor cores: the products are only 4 x 128 per token).  A
tile is BT = 2 * num_warps tokens, so that a thread owns 8 consecutive channels of one token slot: sums over channels
are warp shuffles, sums over tokens are per-thread accumulators that are reduced once per scene.  All tensors are 2D
(one set per head): Triton gives 3D tensors a layout that moves every tile through shared memory.
  _pool_fwd_kernel  online softmax with one reference score per tile slot and head (no reduction across slots inside
                    the loop; the slots are merged at the end of the scene).  Also writes
                    lse[b, h] = log sum_n exp(score_n), 4 floats per scene, the only thing kept for the backward.
  _pool_bwd_kernel  recomputes xhat and p = exp(score - lse), then
                        g = xhat . dpooled,  ds = p * (g - dpooled . pooled),  du = sum_n ds_n xhat_n,
                        dxhat = sum_h p_h dpooled_h + ds_h u_h,
                        de = rstd * (dxhat - mean(dxhat) - y * mean(dxhat * y))     (y: xhat before rounding).

Measured on an RTX 3090 with stage_bench.py (reference stage in parentheses): rollout forward 0.32 ms at 5120 scenes /
487K tokens (13.5 ms); training at 4096 scenes / 395K tokens: forward 0.29 ms, forward + backward 0.67 ms (28.0 ms).
Kernels alone at 4096 scenes: forward 0.25 ms, backward 0.39 ms.  Requesting the next tile before the current one is
processed is worth 10% (two tiles ahead lose it again); tiles of 8 tokens are 45% slower (4 warps, or 2 warps with
twice the registers), tiles of 2 tokens on one warp are as fast.
"""

import torch
import triton
import triton.language as tl

HEADS, WIDTH = 4, 128
FWD = dict(BT=4, num_warps=2)
BWD = dict(BT=4, num_warps=2)


@triton.jit
def _tile(E, start, first, length, col, BT: tl.constexpr):
    """Tokens first .. first + BT - 1 of a scene (zeros beyond its end)."""
    r = first + tl.arange(0, BT)
    return tl.load(E + (start + r)[:, None] * 128 + col[None, :], mask=(r < length)[:, None], other=0.0)


@triton.jit
def _normalized(E, e, Bias, start, first, length, BT: tl.constexpr):
    """LayerNorm of a tile before (y) and after rounding to the token dtype (xhat), 1 / std, the key bias (-inf
    beyond the end of the scene), the live mask and the token indices."""
    r = first + tl.arange(0, BT)
    live = r < length
    e = e.to(tl.float32)
    centered = e - (tl.sum(e, axis=1) * 0.0078125)[:, None]
    rstd = tl.rsqrt(tl.sum(centered * centered, axis=1) * 0.0078125 + 1e-5)
    y = centered * rstd[:, None]
    bias = tl.load(Bias + start + r, mask=live, other=float("-inf"))
    return y, y.to(E.dtype.element_ty).to(tl.float32), rstd, bias, live, r


@triton.jit
def _absorb(acc, top, mass, score, xhat):
    """Online softmax step of one head; every tile slot keeps its own reference score `top`."""
    higher = score > top
    gap = tl.exp(-tl.abs(score - top))
    decay = tl.where(higher, gap, 1.0)
    p = tl.where(higher, 1.0, tl.where(score == float("-inf"), 0.0, gap))
    return acc * decay[:, None] + p[:, None] * xhat, tl.maximum(top, score), mass * decay + p


@triton.jit
def _merge(Pooled, Lse, acc, top, mass, col):
    """Merges the tile slots of one head: pooled = sum(acc) / sum(mass) under a common reference score."""
    best = tl.max(top, axis=0)
    scale = tl.where(top == float("-inf"), 0.0, tl.exp(top - best))
    total = tl.sum(mass * scale, axis=0)
    pooled = tl.sum(acc * scale[:, None], axis=0)
    tl.store(Pooled + col, tl.where(total > 0.0, pooled / total, 0.0))
    tl.store(Lse, best + tl.log(total))


@triton.jit
def _pool_fwd_kernel(E, U, Bias, CU, Pooled, Lse, u_scene_stride, u_head_stride, BT: tl.constexpr):
    scene = tl.program_id(0)
    begin = tl.load(CU + scene)
    length = tl.load(CU + scene + 1) - begin
    start = begin.to(tl.int64)
    scene64 = scene.to(tl.int64)
    col = tl.arange(0, 128)
    u_row = U + scene64 * u_scene_stride + col
    u0 = tl.load(u_row).to(tl.float32)
    u1 = tl.load(u_row + u_head_stride).to(tl.float32)
    u2 = tl.load(u_row + 2 * u_head_stride).to(tl.float32)
    u3 = tl.load(u_row + 3 * u_head_stride).to(tl.float32)
    top0 = tl.full((BT,), float("-inf"), tl.float32)
    top1 = tl.full((BT,), float("-inf"), tl.float32)
    top2 = tl.full((BT,), float("-inf"), tl.float32)
    top3 = tl.full((BT,), float("-inf"), tl.float32)
    mass0 = tl.zeros((BT,), tl.float32)
    mass1 = tl.zeros((BT,), tl.float32)
    mass2 = tl.zeros((BT,), tl.float32)
    mass3 = tl.zeros((BT,), tl.float32)
    acc0 = tl.zeros((BT, 128), tl.float32)
    acc1 = tl.zeros((BT, 128), tl.float32)
    acc2 = tl.zeros((BT, 128), tl.float32)
    acc3 = tl.zeros((BT, 128), tl.float32)
    ahead = _tile(E, start, 0, length, col, BT)
    for first in range(0, length, BT):
        # The next tile is requested before this one is processed: its latency hides behind the arithmetic.
        e = ahead
        ahead = _tile(E, start, first + BT, length, col, BT)
        _, xhat, _, bias, _, _ = _normalized(E, e, Bias, start, first, length, BT)
        acc0, top0, mass0 = _absorb(acc0, top0, mass0, tl.sum(xhat * u0[None, :], axis=1) + bias, xhat)
        acc1, top1, mass1 = _absorb(acc1, top1, mass1, tl.sum(xhat * u1[None, :], axis=1) + bias, xhat)
        acc2, top2, mass2 = _absorb(acc2, top2, mass2, tl.sum(xhat * u2[None, :], axis=1) + bias, xhat)
        acc3, top3, mass3 = _absorb(acc3, top3, mass3, tl.sum(xhat * u3[None, :], axis=1) + bias, xhat)
    pooled = Pooled + scene64 * 512
    lse = Lse + scene64 * 4
    _merge(pooled, lse, acc0, top0, mass0, col)
    _merge(pooled + 128, lse + 1, acc1, top1, mass1, col)
    _merge(pooled + 256, lse + 2, acc2, top2, mass2, col)
    _merge(pooled + 384, lse + 3, acc3, top3, mass3, col)


@triton.jit
def _head_bwd(xhat, bias, u, dp, lse, delta, du, dxhat):
    """Adds one head's du (per tile slot) and its part of dxhat."""
    p = tl.exp(tl.sum(xhat * u[None, :], axis=1) + bias - lse)
    ds = p * (tl.sum(xhat * dp[None, :], axis=1) - delta)
    return du + ds[:, None] * xhat, dxhat + p[:, None] * dp[None, :] + ds[:, None] * u[None, :]


@triton.jit
def _pool_bwd_kernel(E, U, Bias, CU, Pooled, Lse, DP, DE, DU, u_scene_stride, u_head_stride, BT: tl.constexpr):
    scene = tl.program_id(0)
    begin = tl.load(CU + scene)
    length = tl.load(CU + scene + 1) - begin
    start = begin.to(tl.int64)
    scene64 = scene.to(tl.int64)
    col = tl.arange(0, 128)
    u_row = U + scene64 * u_scene_stride + col
    u0 = tl.load(u_row).to(tl.float32)
    u1 = tl.load(u_row + u_head_stride).to(tl.float32)
    u2 = tl.load(u_row + 2 * u_head_stride).to(tl.float32)
    u3 = tl.load(u_row + 3 * u_head_stride).to(tl.float32)
    at = scene64 * 512 + col
    dp0 = tl.load(DP + at)
    dp1 = tl.load(DP + at + 128)
    dp2 = tl.load(DP + at + 256)
    dp3 = tl.load(DP + at + 384)
    delta0 = tl.sum(dp0 * tl.load(Pooled + at), axis=0)
    delta1 = tl.sum(dp1 * tl.load(Pooled + at + 128), axis=0)
    delta2 = tl.sum(dp2 * tl.load(Pooled + at + 256), axis=0)
    delta3 = tl.sum(dp3 * tl.load(Pooled + at + 384), axis=0)
    lse0 = tl.load(Lse + scene64 * 4)
    lse1 = tl.load(Lse + scene64 * 4 + 1)
    lse2 = tl.load(Lse + scene64 * 4 + 2)
    lse3 = tl.load(Lse + scene64 * 4 + 3)
    du0 = tl.zeros((BT, 128), tl.float32)
    du1 = tl.zeros((BT, 128), tl.float32)
    du2 = tl.zeros((BT, 128), tl.float32)
    du3 = tl.zeros((BT, 128), tl.float32)
    ahead = _tile(E, start, 0, length, col, BT)
    for first in range(0, length, BT):
        e = ahead
        ahead = _tile(E, start, first + BT, length, col, BT)
        y, xhat, rstd, bias, live, r = _normalized(E, e, Bias, start, first, length, BT)
        dxhat = tl.zeros((BT, 128), tl.float32)
        du0, dxhat = _head_bwd(xhat, bias, u0, dp0, lse0, delta0, du0, dxhat)
        du1, dxhat = _head_bwd(xhat, bias, u1, dp1, lse1, delta1, du1, dxhat)
        du2, dxhat = _head_bwd(xhat, bias, u2, dp2, lse2, delta2, du2, dxhat)
        du3, dxhat = _head_bwd(xhat, bias, u3, dp3, lse3, delta3, du3, dxhat)
        mean = tl.sum(dxhat, axis=1) * 0.0078125
        projection = tl.sum(dxhat * y, axis=1) * 0.0078125
        de = rstd[:, None] * (dxhat - mean[:, None] - y * projection[:, None])
        tl.store(DE + (start + r)[:, None] * 128 + col[None, :], de.to(DE.dtype.element_ty), mask=live[:, None])
    tl.store(DU + at, tl.sum(du0, axis=0).to(DU.dtype.element_ty))
    tl.store(DU + at + 128, tl.sum(du1, axis=0).to(DU.dtype.element_ty))
    tl.store(DU + at + 256, tl.sum(du2, axis=0).to(DU.dtype.element_ty))
    tl.store(DU + at + 384, tl.sum(du3, axis=0).to(DU.dtype.element_ty))


def _head_rows(u):
    """u with contiguous [128] rows (any scene / head strides)."""
    return u if u.stride(2) == 1 else u.contiguous()


@torch.library.custom_op("wayformer_sm80::attn_pool_fwd", mutates_args=())
def _pool_fwd(e: torch.Tensor, u: torch.Tensor, bias: torch.Tensor,
              cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B = u.size(0)
    pooled = torch.empty((B, HEADS, WIDTH), dtype=torch.float32, device=e.device)
    lse = torch.empty((B, HEADS), dtype=torch.float32, device=e.device)
    if B == 0:
        return pooled, lse
    u = _head_rows(u)
    _pool_fwd_kernel[(B,)](e.contiguous(), u, bias.contiguous(), cu.contiguous(), pooled, lse, u.stride(0),
                           u.stride(1), BT=FWD["BT"], num_warps=FWD["num_warps"])
    return pooled, lse


@_pool_fwd.register_fake
def _(e, u, bias, cu):
    B = u.size(0)
    return e.new_empty((B, HEADS, WIDTH), dtype=torch.float32), e.new_empty((B, HEADS), dtype=torch.float32)


@torch.library.custom_op("wayformer_sm80::attn_pool_bwd", mutates_args=())
def _pool_bwd(e: torch.Tensor, u: torch.Tensor, bias: torch.Tensor, cu: torch.Tensor, pooled: torch.Tensor,
              lse: torch.Tensor, dpooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B = u.size(0)
    de = torch.empty_like(e, memory_format=torch.contiguous_format)
    du = torch.empty((B, HEADS, WIDTH), dtype=u.dtype, device=e.device)
    if B == 0:
        return de, du
    u = _head_rows(u)
    _pool_bwd_kernel[(B,)](e.contiguous(), u, bias.contiguous(), cu.contiguous(), pooled.contiguous(),
                           lse.contiguous(), dpooled.float().contiguous(), de, du, u.stride(0), u.stride(1),
                           BT=BWD["BT"], num_warps=BWD["num_warps"])
    return de, du


@_pool_bwd.register_fake
def _(e, u, bias, cu, pooled, lse, dpooled):
    return torch.empty_like(e, memory_format=torch.contiguous_format), u.new_empty((u.size(0), HEADS, WIDTH))


def _setup_context(ctx, inputs, output):
    e, u, bias, cu = inputs
    pooled, lse = output
    ctx.save_for_backward(e, u, bias, cu, pooled, lse)
    ctx.mark_non_differentiable(lse)


def _backward(ctx, dpooled, dlse):
    e, u, bias, cu, pooled, lse = ctx.saved_tensors
    de, du = _pool_bwd(e, u, bias, cu, pooled, lse, dpooled)
    return de, du, None, None


_pool_fwd.register_autograd(_backward, setup_context=_setup_context)


def attn_pool(e, u, bias, cu):
    """pooled [B, 4, 128] fp32 (see the module docstring)."""
    return _pool_fwd(e, u, bias, cu)[0]
