"""Fused pre-LN residual MLP block for B200 (sm_100), Gluon/tcgen05 kernels.

    y = x + W2 @ relu(W1 @ LN(x) + b1) + b2         D=128, H=512, x bf16 [T,128], params fp32

The LayerNorm affine is folded into the first linear layer (exact algebra, done in fp32 on the
tiny parameters inside the autograd graph):
    W1f = W1 * gamma[None, :]      b1f = b1 + W1 @ beta      h = xhat @ W1f^T + b1f
so the kernels only need xhat = (x - mean) * rstd and the per-feature LN grads fall out of autograd
through the folding (no per-feature column reductions in the kernels).

Kernels (persistent, warp-specialized, accumulators in TMEM, weights streamed from L2 via TMA):
  fwd : LN stats + xhat, h chunks (64) kept on chip, acc += relu(h) @ W2c^T, residual folded into acc.
        Writes xhat (bf16 [T,128]) + rstd ([T] fp32) for backward instead of keeping x. No hidden activation.
  dx  : recompute h and g = dy @ W2c per chunk, dh = g*(h>0), dxhat += dh @ W1fc, LN backward epilogue
        (reads saved xhat, no LN recompute). W1/W2 chunks in separate TMA rings (W2 freed early).
  dw  : grid = (hidden chunk of 128) x (token split), "transposed": hidden on TMEM lanes, so h/g/dh live only
        in TMEM and serve directly as MMA A-operands (no SMEM for the hidden); weights resident in SMEM;
        64-token units through a 4-deep TMA ring. Per-split fp32 partials summed in torch (tiny).
"""

import torch

from pufferlib.ocean.drive import wayformer_mlp_dw as _k_dw
from pufferlib.ocean.drive import wayformer_mlp_dx as _k_dx
from pufferlib.ocean.drive import wayformer_mlp_fwd as _k_fwd

D, H = 128, 512
_NSM = {}


def _nsm(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]


@torch.library.custom_op("puffer_wayformer::fused_mlp_fwd", mutates_args=())
def _fwd_op(x: torch.Tensor, w1f: torch.Tensor, b1f: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = x.shape[0]
    if T == 0:
        e = torch.empty(0, device=x.device, dtype=torch.float32)
        return torch.empty_like(x), torch.empty_like(x), e
    w1b = w1f.to(torch.bfloat16).contiguous()
    w2b = w2.to(torch.bfloat16).contiguous()
    b1 = b1f.float().contiguous()
    b2f = b2.float().contiguous()
    y, xh, _, rstd, _ = _k_fwd.fwd(x, b1, b1, w1b, b1, w2b, b2f, AFFINE=False, SAVE_XH=True,
                                   nprog=min(triton_cdiv(T, 256), _nsm(x.device)))
    return y, xh, rstd


@_fwd_op.register_fake
def _(x, w1f, b1f, w2, b2):
    T = x.shape[0]
    return torch.empty_like(x), torch.empty_like(x), x.new_empty(T, dtype=torch.float32)


@torch.library.custom_op("puffer_wayformer::fused_mlp_infer", mutates_args=())
def _infer_op(x: torch.Tensor, w1f: torch.Tensor, b1f: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Same forward kernel without the xhat save that only the backward pass reads."""
    T = x.shape[0]
    if T == 0:
        return torch.empty_like(x)
    w1b = w1f.to(torch.bfloat16).contiguous()
    w2b = w2.to(torch.bfloat16).contiguous()
    b1 = b1f.float().contiguous()
    b2f = b2.float().contiguous()
    return _k_fwd.fwd(x, b1, b1, w1b, b1, w2b, b2f, AFFINE=False, SAVE_XH=False,
                      nprog=min(triton_cdiv(T, 256), _nsm(x.device)))[0]


@_infer_op.register_fake
def _(x, w1f, b1f, w2, b2):
    return torch.empty_like(x)


@torch.library.custom_op("puffer_wayformer::fused_mlp_bwd", mutates_args=())
def _bwd_op(dy: torch.Tensor, xh: torch.Tensor, rstd: torch.Tensor, w1f: torch.Tensor,
            b1f: torch.Tensor, w2: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = xh
    T = x.shape[0]
    if T == 0:
        return (torch.zeros_like(x), torch.zeros_like(w1f), torch.zeros_like(b1f), torch.zeros_like(w2),
                torch.zeros(D, device=x.device, dtype=torch.float32))
    dy = dy.to(torch.bfloat16).contiguous()
    w1b = w1f.to(torch.bfloat16).contiguous()
    w2b = w2.to(torch.bfloat16).contiguous()
    b1 = b1f.float().contiguous()
    nsm = _nsm(x.device)
    dx, _ = _k_dx.dx_bwd(xh, rstd, dy, w1b, b1, w2b, nprog=min(triton_cdiv(T, 128), nsm))
    nsplit = max(1, min(nsm // 4, triton_cdiv(T, 64)))
    dw1f, dw2, db1f, db2, _ = _k_dw.dw_bwd(xh, dy, w1b, b1, w2b, nsplit=nsplit)
    return dx, dw1f.contiguous(), db1f, dw2, db2


@_bwd_op.register_fake
def _(dy, x, rstd, w1f, b1f, w2):
    f32 = torch.float32
    return (torch.empty_like(x), w1f.new_empty(H, D, dtype=f32), b1f.new_empty(H, dtype=f32),
            w2.new_empty(D, H, dtype=f32), x.new_empty(D, dtype=f32))


def triton_cdiv(a, b):
    return (a + b - 1) // b


def _setup_context(ctx, inputs, output):
    x, w1f, b1f, w2, b2 = inputs
    y, xh, rstd = output
    ctx.save_for_backward(xh, rstd, w1f, b1f, w2)
    ctx.dtypes = (w1f.dtype, b1f.dtype, w2.dtype, b2.dtype)
    ctx.mark_non_differentiable(xh, rstd)


def _backward(ctx, dy, dxh, drstd):
    xh, rstd, w1f, b1f, w2 = ctx.saved_tensors
    dx, dw1f, db1f, dw2, db2 = torch.ops.puffer_wayformer.fused_mlp_bwd(dy, xh, rstd, w1f, b1f, w2)
    t1, tb1, t2, tb2 = ctx.dtypes
    return dx, dw1f.to(t1), db1f.to(tb1), dw2.to(t2), db2.to(tb2)


torch.library.register_autograd("puffer_wayformer::fused_mlp_fwd", _backward, setup_context=_setup_context)


def fused_ln_mlp(x, ln_weight, ln_bias, w1, b1, w2, b2):
    """y = x + Linear2(ReLU(Linear1(LayerNorm(x)))), LN eps=1e-5, D=128, H=512.

    x: [..., 128] (bf16 expected; other dtypes are cast to bf16). Params are fp32 master weights; matmuls
    run in bf16 with fp32 accumulation (autocast-like numerics). Differentiable w.r.t. x and all params.
    Works under torch.autocast and torch.compile(dynamic=True) (custom ops, no graph breaks, no host syncs).
    """
    shape = x.shape
    with torch.autocast("cuda", enabled=False):
        w1_ = w1.float()
        w1f = w1_ * ln_weight.float()[None, :]
        b1f = b1.float() + w1_ @ ln_bias.float()
        x2 = x.reshape(-1, D).to(torch.bfloat16).contiguous()
        if torch.is_grad_enabled():
            y, _, _ = torch.ops.puffer_wayformer.fused_mlp_fwd(x2, w1f, b1f, w2.float(), b2.float())
        else:
            y = torch.ops.puffer_wayformer.fused_mlp_infer(x2, w1f, b1f, w2.float(), b2.float())
    return y.reshape(shape)
