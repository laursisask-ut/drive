"""Packed Wayformer token embedding for sm_80+ (Triton): object projection + ego tokens + FiLM.

    x, bias = embed(obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim)

  obs  [B, ego_dim + 263 * 7] bf16   observation rows: ego features, 63 vehicle slots, 200 map slots (7 values each)
  cu   [B + 1] int32                 scene boundaries of the packed token matrix (cu[0] = 0, cu[B] = total)
  maps, vehs [B] int64               number of real map / vehicle slots per scene
  w    [128, 32] fp32                columns 0-13 map projection (6 features + 8-way one-hot of feature 6),
                                     14-20 vehicle projection, 21 map bias, 22 vehicle bias, 23-31 unused
  ego  [B, 4, 128], g1 [B, 128], beta [B, 128]   ego tokens and FiLM scale (1 + gamma) / shift, bf16
  x    [total, 128] bf16             x = a * g1[scene] + beta[scene]
  bias [total] fp32                  attention key bias: log(multiplicity) on padding representatives, else 0

Token order inside a scene (local index r): 4 ego tokens (a = ego[scene, r]), `maps` map tokens, `vehs` vehicle
tokens, the map-padding representative (if maps < 200) and the vehicle-padding representative (if vehs < 63).
Object tokens are a = relu(W @ input row); a representative reads the first padding slot of its kind.

Kernels (one tile = BT tokens of one scene; the [BT, 32] input rows are built in registers from the sparse
observation, the projection is one bf16 mma.sync with fp32 accumulation):
  _embed_fwd_kernel  one program per scene: FiLM vectors loaded once, x = a * g1 + beta in fp32, written tile by
                     tile.
  _embed_bwd_kernel  persistent programs, each walking a contiguous range of scenes holding about T / P tokens.
                     The activation mask is recomputed from the observation (nothing is saved by the forward) and
                     the object rows of dx only meet the tensor cores, as [128, BT] tiles (channels x tokens):
                         sums   = dx @ ones                    token sum of dx                  [128, 8]
                         moment = (dx where z > 0) @ rows      z = W @ rows^T, per scene        [128, 32]
                     Per scene: dbeta = sums + the ego rows of dx, dg1 = sum_k w * moment + sum over the ego rows
                     of dx * ego (sum_n dx_n a_n = sum_k w_k sum_n [z_n > 0] dx_n rows_nk), dego = dx * g1 and
                     dw += g1 * moment, which stays in registers for the whole program and is written as one fp32
                     partial per program (summed on the host).

Measured on an RTX 3090 with stage_bench.py (reference stage in parentheses): rollout forward 0.26 ms at 5120 scenes /
487K tokens (4.80 ms); training at 4096 scenes / 395K tokens: forward 0.24 ms, forward + backward 0.56 ms (8.43 ms).
Kernels alone: forward 0.23 ms at 5120 scenes (BT 16 .. 64 and 2 .. 8 warps are within 20%), backward 0.33 ms at
4096 scenes.  The backward is bound by latency per program, so by how many programs an SM's registers hold: 2
programs of 8 warps per SM (128 registers per thread) 0.33 ms, one such program 0.47 ms, 4 warps (248 registers,
2 programs resident) 0.36 ms, BT 64 0.54 ms.  A version with fp32 sums over tokens (dx * a, dx * g1 per element)
took 0.44 ms, a quarter of it for a reduction over tokens that crossed warps; register caps (maxnreg) 2 ms and more.
"""

import torch
import triton
import triton.language as tl

WIDTH, INPUTS = 128, 32
FWD = dict(BT=32, num_warps=4)
BWD = dict(BT=32, num_warps=8, programs_per_sm=2)
_SMS = {}


@triton.jit
def _lower_bound(CU, n, value):
    """First scene index i in [0, n) with CU[i] >= value (n if there is none)."""
    lo = n * 0
    hi = n + 0
    while lo < hi:
        mid = (lo + hi) // 2
        right = tl.load(CU + mid) >= value
        hi = tl.where(right, mid, hi)
        lo = tl.where(right, lo, mid + 1)
    return lo


@triton.jit
def _input_rows(obs_row, r, m, v):
    """Projection inputs [BT, 32] bf16 of the tokens with local indices r, and their kind."""
    q = r - 4
    real_map = (q >= 0) & (q < m)
    map_rep = (m < 200) & (q == m + v)
    is_map = real_map | map_rep
    real_veh = (q >= m) & (q < m + v)
    slot = tl.where(real_map, 63 + q, tl.where(map_rep, 63 + m, tl.where(real_veh, q - m, v)))
    slot = tl.minimum(tl.maximum(slot, 0), 262)
    row = obs_row + slot * 7
    col = tl.arange(0, 32)
    feature = tl.where(col < 6, col, col - 14)
    wanted = (is_map[:, None] & (col < 6)[None, :]) | ((is_map == 0)[:, None] & ((col >= 14) & (col < 21))[None, :])
    values = tl.load(row[:, None] + feature[None, :], mask=wanted, other=0.0)
    category = tl.load(row + 6, mask=is_map, other=0.0).to(tl.int32)
    category = tl.minimum(tl.maximum(category, 0), 7)
    ones = (is_map[:, None] & (((col - 6)[None, :] == category[:, None]) | (col == 21)[None, :])) | (
        (is_map == 0)[:, None] & (col == 22)[None, :])
    return tl.where(ones, 1.0, values), map_rep, q


@triton.jit
def _embed_fwd_kernel(Obs, CU, Maps, Vehs, W, Ego, G1, Beta, X, Bias, obs_stride, g1_stride, beta_stride,
                      EGO: tl.constexpr, BT: tl.constexpr):
    scene = tl.program_id(0)
    start = tl.load(CU + scene)
    length = tl.load(CU + scene + 1) - start
    m = tl.load(Maps + scene).to(tl.int32)
    v = tl.load(Vehs + scene).to(tl.int32)
    start64 = start.to(tl.int64)
    scene64 = scene.to(tl.int64)
    col = tl.arange(0, 128)
    k = tl.arange(0, 32)
    weight = tl.load(W + col[None, :] * 32 + k[:, None]).to(tl.bfloat16)
    g1 = tl.load(G1 + scene64 * g1_stride + col).to(tl.float32)
    beta = tl.load(Beta + scene64 * beta_stride + col).to(tl.float32)
    obs_row = Obs + scene64 * obs_stride + EGO
    log_maps = tl.log(tl.maximum(200 - m, 1).to(tl.float32))
    log_vehs = tl.log(tl.maximum(63 - v, 1).to(tl.float32))
    veh_rep = m + v + (m < 200).to(tl.int32)
    for first in range(0, length, BT):
        r = first + tl.arange(0, BT)
        live = r < length
        is_ego = r < 4
        rows, map_rep, q = _input_rows(obs_row, r, m, v)
        a = tl.maximum(tl.dot(rows, weight), 0.0)
        e = tl.load(Ego + scene64 * 512 + r[:, None] * 128 + col[None, :], mask=is_ego[:, None], other=0.0)
        a = tl.where(is_ego[:, None], e.to(tl.float32), a)
        x = a * g1[None, :] + beta[None, :]
        tl.store(X + (start64 + r)[:, None] * 128 + col[None, :], x.to(tl.bfloat16), mask=live[:, None])
        key_bias = tl.where(map_rep, log_maps, tl.where(q == veh_rep, log_vehs, 0.0))
        tl.store(Bias + start64 + r, key_bias, mask=live)


# B and T change from batch to batch and only steer the scene partition: without do_not_specialize Triton compiles
# one more variant of the kernel for every combination of "is 1" / "is a multiple of 16" of their values.
@triton.jit(do_not_specialize=["B", "T"])
def _embed_bwd_kernel(Obs, CU, Maps, Vehs, W, Ego, G1, DX, DWP, DEgo, DG1, DBeta, B, T, obs_stride, g1_stride,
                      EGO: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    first_scene = _lower_bound(CU, B, ((pid.to(tl.int64) * T) // programs).to(tl.int32))
    last_scene = _lower_bound(CU, B, (((pid + 1).to(tl.int64) * T) // programs).to(tl.int32))
    if pid == programs - 1:
        last_scene = B + 0
    col = tl.arange(0, 128)
    k = tl.arange(0, 32)
    ego_row = tl.arange(0, 4)
    ego_at = ego_row[:, None] * 128 + col[None, :]
    w_at = W + col[:, None] * 32 + k[None, :]
    weight = tl.load(w_at).to(tl.bfloat16)
    ones = tl.full((BT, 8), 1.0, tl.bfloat16)
    dw = tl.zeros((128, 32), tl.float32)
    # Zero-based loop: Triton 3.5's axis analysis fails on a loop whose lower bound comes out of another loop.
    for index in range(0, last_scene - first_scene):
        scene = first_scene + index
        start = tl.load(CU + scene)
        length = tl.load(CU + scene + 1) - start
        m = tl.load(Maps + scene).to(tl.int32)
        v = tl.load(Vehs + scene).to(tl.int32)
        start64 = start.to(tl.int64)
        scene64 = scene.to(tl.int64)
        obs_row = Obs + scene64 * obs_stride + EGO
        sums = tl.zeros((128, 8), tl.float32)
        moment = tl.zeros((128, 32), tl.float32)
        # Object tokens, in [128, BT] tiles (channels x tokens): all products split their 128 rows over the warps,
        # the layout Triton picks for chained dots.  dx only meets the tensor cores: its token sum as dx @ ones
        # (8 equal columns), its masked moment with the input rows as (dx where z > 0) @ rows.
        for first in range(4, length, BT):
            r = first + tl.arange(0, BT)
            rows, _, _ = _input_rows(obs_row, r, m, v)
            z = tl.dot(weight, tl.trans(rows))
            dx = tl.load(DX + (start64 + r)[None, :] * 128 + col[:, None], mask=(r < length)[None, :], other=0.0)
            sums = tl.dot(dx, ones, sums)
            moment = tl.dot(tl.where(z > 0.0, dx, 0.0), rows, moment)
        # Per scene: dw += g1 * moment and dg1 = sum_k w * moment (= sum dx * a over the object tokens), then the
        # ego tokens: dego = dx * g1 and their share of dg1 and dbeta (zeros for rows a too short scene lacks).
        g1 = tl.load(G1 + scene64 * g1_stride + col).to(tl.float32)
        dx_ego = tl.load(DX + start64 * 128 + ego_at, mask=(ego_row < length)[:, None], other=0.0).to(tl.float32)
        ego = tl.load(Ego + scene64 * 512 + ego_at).to(tl.float32)
        tl.store(DEgo + scene64 * 512 + ego_at, (dx_ego * g1[None, :]).to(DEgo.dtype.element_ty))
        dw += g1[:, None] * moment
        dxa = tl.sum(tl.load(w_at).to(tl.bfloat16).to(tl.float32) * moment, axis=1) + tl.sum(dx_ego * ego, axis=0)
        sum_dx = tl.sum(sums, axis=1) * 0.125 + tl.sum(dx_ego, axis=0)
        tl.store(DBeta + scene64 * 128 + col, sum_dx.to(DBeta.dtype.element_ty))
        tl.store(DG1 + scene64 * 128 + col, dxa.to(DG1.dtype.element_ty))
    tl.store(DWP + pid * 4096 + col[:, None] * 32 + k[None, :], dw)


def _sms(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SMS:
        _SMS[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _SMS[index]


def _rows(t):
    """A [B, 128] matrix whose rows are contiguous (any row stride), and that stride."""
    if t.stride(1) != 1:
        t = t.contiguous()
    return t, t.stride(0)


@torch.library.custom_op("wayformer_sm80::embed_fwd", mutates_args=())
def _embed_fwd(obs: torch.Tensor, cu: torch.Tensor, maps: torch.Tensor, vehs: torch.Tensor, w: torch.Tensor,
               ego: torch.Tensor, g1: torch.Tensor, beta: torch.Tensor, total: int,
               ego_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    B = obs.size(0)
    x = torch.empty((total, WIDTH), dtype=torch.bfloat16, device=obs.device)
    bias = torch.empty((total,), dtype=torch.float32, device=obs.device)
    if B == 0 or total == 0:
        return x, bias
    obs, g1, beta = obs.contiguous(), _rows(g1), _rows(beta)
    _embed_fwd_kernel[(B,)](obs, cu.contiguous(), maps.contiguous(), vehs.contiguous(), w.contiguous(),
                            ego.contiguous(), g1[0], beta[0], x, bias, obs.stride(0), g1[1], beta[1],
                            EGO=ego_dim, BT=FWD["BT"], num_warps=FWD["num_warps"])
    return x, bias


@_embed_fwd.register_fake
def _(obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim):
    return obs.new_empty((total, WIDTH), dtype=torch.bfloat16), obs.new_empty((total,), dtype=torch.float32)


@torch.library.custom_op("wayformer_sm80::embed_bwd", mutates_args=())
def _embed_bwd(obs: torch.Tensor, cu: torch.Tensor, maps: torch.Tensor, vehs: torch.Tensor, w: torch.Tensor,
               ego: torch.Tensor, g1: torch.Tensor, dx: torch.Tensor,
               ego_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = obs.size(0), dx.size(0)
    device = obs.device
    dego = torch.empty((B, 4, WIDTH), dtype=ego.dtype, device=device)
    dg1 = torch.empty((B, WIDTH), dtype=g1.dtype, device=device)
    dbeta = torch.empty((B, WIDTH), dtype=g1.dtype, device=device)
    if B == 0:
        return torch.zeros((WIDTH, INPUTS), dtype=w.dtype, device=device), dego, dg1, dbeta
    programs = _sms(device) * BWD["programs_per_sm"]
    partial = torch.empty((programs, WIDTH, INPUTS), dtype=torch.float32, device=device)
    obs, g1 = obs.contiguous(), _rows(g1)
    _embed_bwd_kernel[(programs,)](obs, cu.contiguous(), maps.contiguous(), vehs.contiguous(), w.contiguous(),
                                   ego.contiguous(), g1[0], dx.contiguous(), partial, dego, dg1, dbeta, B, T,
                                   obs.stride(0), g1[1], EGO=ego_dim, BT=BWD["BT"], num_warps=BWD["num_warps"])
    return partial.sum(0).to(w.dtype), dego, dg1, dbeta


@_embed_bwd.register_fake
def _(obs, cu, maps, vehs, w, ego, g1, dx, ego_dim):
    B = obs.size(0)
    return (w.new_empty((WIDTH, INPUTS)), ego.new_empty((B, 4, WIDTH)), g1.new_empty((B, WIDTH)),
            g1.new_empty((B, WIDTH)))


def _setup_context(ctx, inputs, output):
    obs, cu, maps, vehs, w, ego, g1, _, _, ego_dim = inputs
    ctx.save_for_backward(obs, cu, maps, vehs, w, ego, g1)
    ctx.ego_dim = ego_dim
    ctx.mark_non_differentiable(output[1])


def _backward(ctx, dx, dbias):
    obs, cu, maps, vehs, w, ego, g1 = ctx.saved_tensors
    dw, dego, dg1, dbeta = _embed_bwd(obs, cu, maps, vehs, w, ego, g1, dx, ctx.ego_dim)
    return None, None, None, None, dw, dego, dg1, dbeta, None, None


_embed_fwd.register_autograd(_backward, setup_context=_setup_context)


def embed(obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim):
    """x [total, 128] bf16 and the attention key bias [total] fp32 (see the module docstring)."""
    return _embed_fwd(obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim)
