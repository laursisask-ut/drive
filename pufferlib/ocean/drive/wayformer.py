"""Packed, variable-length execution of Wayformer on B200 (exact w.r.t. the dense model).

Padding is *not* masked in the original model. A run of n identical padding
tokens is instead represented once, adding log(n) to its key's attention score
(a representative with n == 0 is dropped). Every scene keeps its four ego
tokens, its real map and vehicle tokens and at most two padding
representatives. Scenes are concatenated without padding; attention runs over
cu_seqlens boundaries. Layer norms and MLPs act on tokens independently, so
outputs and parameter gradients match the dense model up to rounding.

Per scene the token order is: 4 ego tokens, `maps` map tokens, `vehicles`
vehicle tokens, the map-padding representative (if maps < 200), then the
vehicle-padding representative (if vehicles < 63). Attention is permutation
equivariant and Wayformer has no positional encoding, so order is free.

The decoder's single query attends to the encoded tokens. Its scores are
linear in the (final-normed) tokens, q_h . (Wk_h e + bk_h) = e . u_h + const,
and its values are linear too, so it is computed as softmax pooling of e
followed by the value projection (see wayformer_pool.py).

The dense PyTorch implementation in pufferlib/ocean/torch.py remains the
reference and the fallback for other devices, dtypes and eager calls.
"""

import functools

import torch
from torch.nn import functional as F

VEHICLES, MAPS = 63, 200
MAX_TOKENS = 4 + MAPS + VEHICLES


def prepare(observations, ego_dim):
    """Per-scene token counts and boundaries; info = (total tokens, padding holes)."""
    B = observations.size(0)
    valid = observations[:, ego_dim : ego_dim + (VEHICLES + MAPS) * 7].reshape(B, VEHICLES + MAPS, 7).ne(0).any(-1)
    vehicles = valid[:, :VEHICLES].sum(-1)
    maps = valid[:, VEHICLES:].sum(-1)
    vehicle_positions = torch.arange(VEHICLES, device=observations.device)
    map_positions = torch.arange(MAPS, device=observations.device)
    # Packing assumes valid tokens form a prefix; anything else uses the dense path.
    holes = (valid[:, :VEHICLES] & (vehicle_positions >= vehicles[:, None])).any() | (
        valid[:, VEHICLES:] & (map_positions >= maps[:, None])
    ).any()
    n = maps + vehicles + (maps < MAPS).long() + (vehicles < VEHICLES).long() + 4
    cu = F.pad(n.cumsum(0), (1, 0))
    info = torch.stack([cu[-1], holes.long()])
    return cu.int(), maps, vehicles, info


def packed_forward(model, observations, cu, maps, vehicles, total):
    from pufferlib.ocean.drive.wayformer_embed import embed
    from pufferlib.ocean.drive.wayformer_mlp import fused_ln_mlp
    from pufferlib.ocean.drive.wayformer_pool import attn_pool
    from pufferlib.ocean.drive.wayformer_post import out_proj_residual
    from pufferlib.ocean.drive.wayformer_qkv import ln_qkv
    from pufferlib.ocean.drive.wayformer_varlen_attention import attention_schedule, varlen_attention

    encoder, decoder = model.encoder, model.decoder
    ego_dim = encoder.ego_dim
    B = observations.size(0)
    width = decoder.hidden_dim

    ego = observations[:, :ego_dim]
    reward = ego[:, encoder.reward_pref_indices]
    ego_tokens = torch.stack(
        [
            encoder.ego_state_proj(ego[:, encoder.ego_state_indices]),
            encoder.goal_proj(ego[:, encoder.goal_indices]),
            encoder.next_goal_proj(ego[:, encoder.next_goal_indices]),
            encoder.reward_pref_proj(reward),
        ],
        dim=1,
    )
    gamma, beta = encoder.reward_film(reward).chunk(2, dim=-1)
    # Map (14 inputs) and vehicle (7 inputs) projections with their biases as
    # indicator columns; the embedding kernel builds each token's input row.
    map_projection, vehicle_projection = encoder.map_proj[0], encoder.vehicle_proj[0]
    weight = torch.cat(
        [map_projection.weight, vehicle_projection.weight, map_projection.bias[:, None], vehicle_projection.bias[:, None]],
        dim=-1,
    )
    weight = F.pad(weight, (0, 32 - weight.size(1)))
    x, bias = embed(observations, cu, maps, vehicles, weight, ego_tokens, 1 + gamma, beta, total, ego_dim)

    # Both attention layers have exactly the same scene boundaries.
    schedule = attention_schedule(cu)
    for block in encoder.blocks:
        attn = block.attn
        heads = attn.num_heads
        # LayerNorm and the q/k/v projection run as one kernel (affine folded into the weight).
        qkv, stream = ln_qkv(x, block.layer_norm1.weight, block.layer_norm1.bias, attn.in_proj_weight,
                             attn.in_proj_bias)
        o = varlen_attention(qkv.reshape(total, 3, heads, width // heads), bias, cu, MAX_TOKENS, schedule)
        x = out_proj_residual(x, o.reshape(total, width), attn.out_proj.weight, attn.out_proj.bias, stream)
        x = fused_ln_mlp(x, block.layer_norm2.weight, block.layer_norm2.bias, block.mlp[0].weight, block.mlp[0].bias,
                         block.mlp[2].weight, block.mlp[2].bias)
    # encoder.final_norm (no affine) is applied inside attn_pool.
    encoded = x.to(torch.bfloat16)

    y = decoder.seed.reshape(1, width).expand(B, width)
    for block in decoder.blocks:
        attn = block.attn
        heads = attn.num_heads
        head_dim = width // heads
        query = F.linear(block.layer_norm1(y), attn.in_proj_weight[:width], attn.in_proj_bias[:width]).float()
        key_weight = attn.in_proj_weight[width : 2 * width].float().reshape(heads, head_dim, width)
        u = torch.einsum("bhd,hdc->bhc", query.reshape(B, heads, head_dim), key_weight) * head_dim**-0.5
        pooled = attn_pool(encoded, u, bias, cu)  # [B, heads, width] fp32
        value_weight = attn.in_proj_weight[2 * width :].reshape(heads, head_dim, width)
        value_bias = attn.in_proj_bias[2 * width :].reshape(heads, head_dim)
        o = torch.einsum("bhc,hdc->bhd", pooled.to(value_weight.dtype), value_weight) + value_bias
        y = y + F.linear(o.reshape(B, width), attn.out_proj.weight, attn.out_proj.bias)
        y = y + block.mlp(block.layer_norm2(y))
    return decoder.decode_actions(decoder.final_norm(y).reshape(B, width))


def _dense(model, observations):
    return model._forward_dense(observations)


@functools.lru_cache(maxsize=1)
def _compiled_functions():
    # These functions take the model explicitly: deepcopy and state_dict never
    # retain a compiled closure referring to a different model's parameters.
    return torch.compile(prepare, dynamic=True), torch.compile(_dense, dynamic=True)


@functools.lru_cache(maxsize=None)
def _compiled_packed(mode):
    def run(model, observations, cu, maps, vehicles, total):
        return packed_forward(model, observations, cu, maps, vehicles, total)

    # Separate Dynamo caches per mode (training / rollout / anchor), so grad and
    # no-grad specializations never compete for one code object's cache.
    name = f"wayformer_packed_{mode}"
    run.__code__ = run.__code__.replace(co_name=name)
    run.__name__ = run.__qualname__ = name
    return torch.compile(run, dynamic=True)


def supported(model, observations):
    compute_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else model.encoder.map_proj[0].weight.dtype
    )
    blocks = [*model.encoder.blocks, *model.decoder.blocks]
    return (
        torch.cuda.get_device_capability(observations.device) == (10, 0)
        and observations.dtype == torch.bfloat16
        and compute_dtype == torch.bfloat16
        and model.decoder.hidden_dim == 128
        and all(block.attn.num_heads == 4 and block.attn.dropout == 0 for block in blocks)
        and model.encoder.final_norm.weight is None
        and model.encoder.final_norm.eps == 1e-5
        and all(block.layer_norm1.eps == 1e-5 for block in model.encoder.blocks)
        # The fused LayerNorm + MLP kernels are specialized for 128 -> 512 -> 128 with ReLU.
        and all(
            block.layer_norm2.eps == 1e-5
            and block.mlp[0].out_features == 512
            and isinstance(block.mlp[1], torch.nn.ReLU)
            for block in model.encoder.blocks
        )
    )


def compact_begin(model, observations):
    """First half of compact_forward for pipelined callers: queue the packing and an asynchronous copy of
    its size, without waiting for the GPU. Pass the result to compact_end later."""
    prepare_fn, _ = _compiled_functions()
    compiled_packed = _compiled_packed
    if not supported(model, observations):
        from pufferlib.ocean.drive import wayformer_sm80

        if not wayformer_sm80.supported(model, observations):
            return None
        compiled_packed = wayformer_sm80.compiled_packed
    cu, maps, vehicles, info = prepare_fn(observations, model.encoder.ego_dim)
    host = torch.empty(info.shape, dtype=info.dtype, pin_memory=True)
    host.copy_(info, non_blocking=True)
    ready = torch.cuda.Event()
    ready.record()
    return compiled_packed, cu, maps, vehicles, host, ready


def compact_end(model, observations, begun):
    """Second half: the same result as compact_forward(model, observations), observations unchanged since."""
    _, dense = _compiled_functions()
    if begun is None:
        return dense(model, observations)
    compiled_packed, cu, maps, vehicles, host, ready = begun
    ready.synchronize()
    total, holes = host.tolist()
    if holes:
        return dense(model, observations)
    mode = "training" if torch.is_grad_enabled() else ("rollout" if model.decoder.seed.requires_grad else "anchor")
    return compiled_packed(mode)(model, observations, cu, maps, vehicles, total)


@torch.compiler.disable
def compact_forward(model, observations):
    prepare_fn, dense = _compiled_functions()
    compiled_packed = _compiled_packed
    if not supported(model, observations):
        # Other tensor-core GPUs (RTX 3090, A100, ...) run the same packed model with Triton kernels.
        from pufferlib.ocean.drive import wayformer_sm80

        if not wayformer_sm80.supported(model, observations):
            return dense(model, observations)
        compiled_packed = wayformer_sm80.compiled_packed
    cu, maps, vehicles, info = prepare_fn(observations, model.encoder.ego_dim)
    # One host transfer provides the token count and validates the prefix layout.
    total, holes = info.tolist()
    if holes:
        return dense(model, observations)
    mode = "training" if torch.is_grad_enabled() else ("rollout" if model.decoder.seed.requires_grad else "anchor")
    return compiled_packed(mode)(model, observations, cu, maps, vehicles, total)
