"""B200 execution of the latent map encoder defined in pufferlib.ocean.torch."""

import torch
from torch.nn import functional as F


def _compute_dtype(layer):
    return torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else layer.queries.dtype


def supported(layer, roads):
    """Check standalone or unpacked calls. Packed Wayformer already checks BF16 and device."""
    dtypes = (torch.bfloat16, torch.float16, torch.float32)
    return (
        roads.is_cuda
        and not roads.requires_grad
        and roads.ndim == 3
        and roads.shape[1:] == (200, 7)
        and roads.dtype in dtypes
        and _compute_dtype(layer) in dtypes
        and torch.cuda.get_device_capability(roads.device) == (10, 0)
    )


def folded_weights(layer):
    # For each head, Q K^T = (Q Wk) X^T + constant. The key bias
    # cancels in softmax. All scenes share these 64 score vectors.
    a = layer.attention
    bq, _, bv = a.in_proj_bias.float().chunk(3)
    q = F.linear(layer.queries[0].float(), a.q_proj_weight.float(), bq)
    wk = a.k_proj_weight.float().reshape(2, 32, 14)
    scores = torch.einsum("qhd,hdf->qhf", q.view(32, 2, 32), wk) * (32 ** -0.5)
    scores = F.pad(scores.reshape(64, 14), (0, 2))
    # P V = (P X) Wv^T + (P 1) bv. Fold Wv and the attention output
    # projection into the first linear layer before the ReLU. Column 14
    # of each head carries P 1, column 15 is alignment padding.
    v = F.pad(torch.cat((a.v_proj_weight.float(), bv[:, None]), -1), (0, 1))
    first = layer.mlp[0]
    w = first.weight.float() @ a.out_proj.weight.float()
    weight = torch.einsum("ohd,hdf->ohf", w.view(256, 2, 32), v.view(2, 32, 16))
    bias = first.bias.float() + first.weight.float() @ a.out_proj.bias.float()
    return scores, weight.reshape(256, 32), bias


def latent_map_forward(layer, roads):
    from pufferlib.ocean.drive.wayformer_map_triton import map_pool

    dtype = _compute_dtype(layer)
    with torch.autocast("cuda", enabled=False):
        scores, weight, bias = folded_weights(layer)
        pooled = map_pool(roads, scores, dtype)
        hidden = F.relu(F.linear(pooled, weight.to(dtype), bias.to(dtype)))
        return F.linear(hidden, layer.mlp[2].weight.to(dtype), layer.mlp[2].bias.to(dtype))
