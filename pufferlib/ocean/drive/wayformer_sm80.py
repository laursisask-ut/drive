"""Packed, variable-length execution of Wayformer on pre-Blackwell tensor-core GPUs (sm_80 .. sm_90).

This is the RTX 3090 / A100 / RTX 40xx / H100 counterpart of pufferlib/ocean/drive/wayformer.py (B200).
The formulation is identical and exact with respect to the dense model in pufferlib/ocean/torch.py:

  * every scene keeps its four ego tokens, its real map and vehicle tokens and at most two padding
    representatives; a run of n identical padding tokens is one token whose attention key gets +log(n);
  * scenes are concatenated without padding and attention runs inside cu_seqlens boundaries;
  * the decoder's single query is computed as softmax pooling of the encoded tokens.

Per scene the token order is: 4 ego tokens, `maps` map tokens, `vehicles` vehicle tokens, the
map-padding representative (if maps < 200), the vehicle-padding representative (if vehicles < 63).

Every stage has a plain PyTorch reference implementation in this file (any device, any float dtype,
differentiable through autograd).  The fused kernels for sm_80+ live in wayformer_sm80_*.py and replace
the reference stages in STAGES once the packed path is known to be supported.
"""

import functools
import importlib
import math
import os

import torch
from torch.nn import functional as F

VEHICLES, MAPS = 63, 200
SLOTS = VEHICLES + MAPS
MAX_TOKENS = 4 + MAPS + VEHICLES
HEADS, HEAD_DIM, WIDTH = 4, 32, 128


# ------------------------------------------------------------------------------------------ token bookkeeping
def token_scene(cu, total):
    """Scene id and position inside its scene of every packed token."""
    position = torch.arange(total, device=cu.device)
    scene = torch.bucketize(position, cu[1:].long(), right=True)
    local = position - cu.long()[scene]
    return scene, local


# ------------------------------------------------------------------------------------- reference stages
def embed_reference(obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim):
    """x [T, C] and key bias [T] fp32.  w is [C, 32]: columns 0-13 map projection, 14-20 vehicle
    projection, 21 map bias, 22 vehicle bias.  ego [B, 4, C], g1 = 1 + gamma [B, C], beta [B, C]."""
    B = obs.size(0)
    scene, r = token_scene(cu, total)
    m, v = maps.long()[scene], vehs.long()[scene]
    q = r - 4
    hasm = m < MAPS
    is_ego = r < 4
    real_map = (q >= 0) & (q < m)
    real_veh = (q >= m) & (q < m + v)
    mrep = hasm & (q == m + v)
    vrep = q == m + v + hasm.long()
    maprow = real_map | mrep
    # Padding rows of the observation are all zero: the representatives read the first padding slot.
    slot = torch.where(real_map, VEHICLES + q, torch.where(mrep, VEHICLES + m, torch.where(real_veh, q - m, v)))
    slot = torch.where(is_ego, torch.zeros_like(slot), slot)
    feat = obs[:, ego_dim : ego_dim + SLOTS * 7].reshape(B * SLOTS, 7)[scene * SLOTS + slot]
    onehot = F.one_hot(feat[:, 6].long().clamp(0, 7), num_classes=8).to(feat.dtype)
    map_in = torch.cat([feat[:, :6], onehot], dim=1)
    a_map = F.relu(F.linear(map_in, w[:, :14], w[:, 21]))
    a_veh = F.relu(F.linear(feat, w[:, 14:21], w[:, 22]))
    a = torch.where(maprow[:, None], a_map, a_veh)
    a = torch.where(is_ego[:, None], ego.reshape(B * 4, -1)[scene * 4 + r.clamp(max=3)].to(a.dtype), a)
    x = a * g1[scene].to(a.dtype) + beta[scene].to(a.dtype)
    zero = torch.zeros((), device=obs.device, dtype=torch.float32)
    bias = torch.where(mrep, torch.log((MAPS - m).clamp(min=1).float()),
                       torch.where(vrep, torch.log((VEHICLES - v).clamp(min=1).float()), zero))
    return x, bias


def ln_qkv_reference(x, ln_weight, ln_bias, in_proj_weight, in_proj_bias):
    """(qkv [T, 3C], stream).  `stream` is None here: out_proj_residual then differentiates x directly."""
    return F.linear(F.layer_norm(x, (x.size(-1),), ln_weight, ln_bias, 1e-5), in_proj_weight, in_proj_bias), None


def attention_schedule_reference(cu):
    return None


def varlen_attention_reference(qkv, bias, cu, max_seqlen=None, schedule=None):
    """qkv [T, 3, H, D], bias [T], cu [B+1] -> out [T, H, D].  Padded per chunk of scenes; for tests and
    as the fallback when no kernel is available (memory ~ chunk * H * L^2)."""
    T, _, heads, dim = qkv.shape
    lens = (cu[1:] - cu[:-1]).long()
    B = lens.numel()
    longest = int(max_seqlen) if max_seqlen is not None else MAX_TOKENS
    outs = []
    chunk = max(1, min(B, (1 << 27) // (heads * longest * longest)))
    steps = torch.arange(longest, device=qkv.device)
    starts = cu.long()[:-1]
    for first in range(0, B, chunk):
        ln = lens[first : first + chunk]
        idx = starts[first : first + chunk, None] + steps[None, :]
        valid = steps[None, :] < ln[:, None]
        idx = torch.where(valid, idx, torch.zeros_like(idx))
        q, k, v = qkv[idx].permute(2, 0, 3, 1, 4).unbind(0)  # [b, H, L, D]
        key_bias = torch.where(valid, bias[idx].float(), torch.full((), float("-inf"), device=qkv.device))
        scores = (q.float() @ k.float().transpose(-1, -2)) * dim**-0.5 + key_bias[:, None, None, :]
        o = scores.softmax(-1).to(v.dtype) @ v  # [b, H, L, D]
        outs.append(o.permute(0, 2, 1, 3)[valid])
    return torch.cat(outs).to(qkv.dtype)


def out_proj_residual_reference(x, o, weight, bias, carrier=None):
    return x + F.linear(o.to(x.dtype), weight, bias)


def fused_ln_mlp_reference(x, ln_weight, ln_bias, w1, b1, w2, b2):
    h = F.relu(F.linear(F.layer_norm(x, (x.size(-1),), ln_weight, ln_bias, 1e-5), w1, b1))
    return x + F.linear(h, w2, b2)


def attn_pool_reference(e, u, bias, cu):
    """pooled [B, H, C] fp32 = sum_n softmax_n(xhat_n . u[b, h] + bias_n) xhat_n with xhat = LayerNorm(e)
    (no affine, eps 1e-5) over the tokens n of scene b."""
    B, heads, width = u.shape
    T = e.size(0)
    scene, _ = token_scene(cu, T)
    with torch.autocast(e.device.type, enabled=False):
        xhat = F.layer_norm(e.float(), (width,), eps=1e-5).to(e.dtype).float()
        scores = (xhat[:, None, :] * u.float()[scene]).sum(-1) + bias.float()[:, None]
        index = scene[:, None].expand(T, heads)
        top = torch.full((B, heads), float("-inf"), device=e.device).scatter_reduce(0, index, scores, "amax")
        p = torch.exp(scores - top[scene])
        p = p / torch.zeros((B, heads), device=e.device).index_add_(0, scene, p)[scene]
        weighted = p[:, :, None] * xhat[:, None, :]
        return torch.zeros((B, heads, width), device=e.device).index_add_(0, scene, weighted)


REFERENCE = dict(
    embed=embed_reference,
    ln_qkv=ln_qkv_reference,
    attention_schedule=attention_schedule_reference,
    varlen_attention=varlen_attention_reference,
    out_proj_residual=out_proj_residual_reference,
    fused_ln_mlp=fused_ln_mlp_reference,
    attn_pool=attn_pool_reference,
)
# The stages actually used by packed_forward(): the reference ones, replaced by kernels where they exist.
STAGES = dict(REFERENCE)


# stage -> (module, function) of its sm_80+ kernel
KERNELS = dict(
    embed=("wayformer_sm80_embed", "embed"),
    ln_qkv=("wayformer_sm80_qkv", "ln_qkv"),
    attention_schedule=("wayformer_sm80_attention", "attention_schedule"),
    varlen_attention=("wayformer_sm80_attention", "varlen_attention"),
    out_proj_residual=("wayformer_sm80_post", "out_proj_residual"),
    fused_ln_mlp=("wayformer_sm80_mlp", "fused_ln_mlp"),
    attn_pool=("wayformer_sm80_pool", "attn_pool"),
)


def register_kernels():
    """Select the sm_80+ kernels (bf16, CUDA). Called once the packed path is known to be supported."""
    if STAGES.get("_kernels"):
        return STAGES
    for stage, (module, name) in KERNELS.items():
        STAGES[stage] = getattr(importlib.import_module(f"pufferlib.ocean.drive.{module}"), name)
    # WAYFORMER_SM80_STAGES="stage=module:function,..." swaps single stages (A/B tests, kernel development);
    # "stage=reference" selects the plain PyTorch stage.
    for item in filter(None, os.environ.get("WAYFORMER_SM80_STAGES", "").split(",")):
        stage, _, target = item.partition("=")
        if stage not in REFERENCE:
            raise ValueError(f"Unknown Wayformer stage {stage!r}; stages are {sorted(REFERENCE)}")
        if target == "reference":
            STAGES[stage] = REFERENCE[stage]
        else:
            module, _, name = target.partition(":")
            STAGES[stage] = getattr(importlib.import_module(module), name)
    fused = [stage for stage in REFERENCE if STAGES[stage] is not REFERENCE[stage]]
    print(f"Wayformer packed sm_80 path: fused kernels for {', '.join(fused) or 'no stage'}", flush=True)
    STAGES["_kernels"] = True
    return STAGES


# -------------------------------------------------------------------------------------------- packed model
def packed_forward(model, observations, cu, maps, vehicles, total, stages=None):
    s = STAGES if stages is None else stages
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
    map_projection, vehicle_projection = encoder.map_proj[0], encoder.vehicle_proj[0]
    weight = torch.cat(
        [map_projection.weight, vehicle_projection.weight, map_projection.bias[:, None], vehicle_projection.bias[:, None]],
        dim=-1,
    )
    weight = F.pad(weight, (0, 32 - weight.size(1)))
    x, bias = s["embed"](observations, cu, maps, vehicles, weight, ego_tokens, 1 + gamma, beta, total, ego_dim)

    schedule = s["attention_schedule"](cu)
    for block in encoder.blocks:
        attn = block.attn
        heads = attn.num_heads
        qkv, stream = s["ln_qkv"](x, block.layer_norm1.weight, block.layer_norm1.bias, attn.in_proj_weight,
                                  attn.in_proj_bias)
        o = s["varlen_attention"](qkv.reshape(total, 3, heads, width // heads), bias, cu, MAX_TOKENS, schedule)
        x = s["out_proj_residual"](x, o.reshape(total, width), attn.out_proj.weight, attn.out_proj.bias, stream)
        x = s["fused_ln_mlp"](x, block.layer_norm2.weight, block.layer_norm2.bias, block.mlp[0].weight,
                              block.mlp[0].bias, block.mlp[2].weight, block.mlp[2].bias)
    # encoder.final_norm (no affine) is applied inside attn_pool.

    y = decoder.seed.reshape(1, width).expand(B, width)
    for block in decoder.blocks:
        attn = block.attn
        heads = attn.num_heads
        head_dim = width // heads
        query = F.linear(block.layer_norm1(y), attn.in_proj_weight[:width], attn.in_proj_bias[:width]).float()
        key_weight = attn.in_proj_weight[width : 2 * width].float().reshape(heads, head_dim, width)
        u = torch.einsum("bhd,hdc->bhc", query.reshape(B, heads, head_dim), key_weight) * head_dim**-0.5
        pooled = s["attn_pool"](x, u, bias, cu)  # [B, heads, width] fp32
        value_weight = attn.in_proj_weight[2 * width :].reshape(heads, head_dim, width)
        value_bias = attn.in_proj_bias[2 * width :].reshape(heads, head_dim)
        o = torch.einsum("bhc,hdc->bhd", pooled.to(value_weight.dtype), value_weight) + value_bias
        y = y + F.linear(o.reshape(B, width), attn.out_proj.weight, attn.out_proj.bias)
        y = y + block.mlp(block.layer_norm2(y))
    return decoder.decode_actions(decoder.final_norm(y).reshape(B, width))


def supported(model, observations):
    """Same model requirements as the B200 path, on any other CUDA device with bf16 tensor cores."""
    if not observations.is_cuda:
        return False
    capability = torch.cuda.get_device_capability(observations.device)
    compute_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else model.encoder.map_proj[0].weight.dtype
    )
    blocks = [*model.encoder.blocks, *model.decoder.blocks]
    return (
        capability[0] >= 8
        and capability != (10, 0)
        and observations.dtype == torch.bfloat16
        and compute_dtype == torch.bfloat16
        and model.decoder.hidden_dim == WIDTH
        and all(block.attn.num_heads == HEADS and block.attn.dropout == 0 for block in blocks)
        and model.encoder.final_norm.weight is None
        and model.encoder.final_norm.eps == 1e-5
        and all(block.layer_norm1.eps == 1e-5 for block in model.encoder.blocks)
        and all(
            block.layer_norm2.eps == 1e-5
            and block.mlp[0].out_features == 4 * WIDTH
            and isinstance(block.mlp[1], torch.nn.ReLU)
            for block in model.encoder.blocks
        )
    )


@functools.lru_cache(maxsize=None)
def compiled_packed(mode):
    register_kernels()

    def run(model, observations, cu, maps, vehicles, total):
        return packed_forward(model, observations, cu, maps, vehicles, total)

    # Separate Dynamo caches per mode (training / rollout / anchor), as in the B200 path.
    name = f"wayformer_sm80_packed_{mode}"
    run.__code__ = run.__code__.replace(co_name=name)
    run.__name__ = run.__qualname__ = name
    return torch.compile(run, dynamic=True)
