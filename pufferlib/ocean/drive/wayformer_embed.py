"""Packed Wayformer token embedding for B200 (object projection + ego tokens + FiLM).

Per scene (local token r): r < 4 are ego tokens; then `maps` map tokens,
`vehicles` vehicle tokens, one map-padding representative if maps < 200, one
vehicle-padding representative if vehicles < 63. Padding rows are all zero in
the observation. The representative's key bias is log(multiplicity).

Object input columns (K=32): 0-5 map continuous, 6-13 one-hot map category,
14-20 vehicle features, 21 map indicator (bias), 22 vehicle indicator (bias).

Gluon kernels (single-partition persistent CTAs over a fixed grid of 128-token tiles, several per SM):
  forward : per-row scene parameters -> sparse input rows in SMEM -> tcgen05 a = inp @ W^T (TMEM) -> relu / ego rows /
            FiLM epilogue written to SMEM and stored by TMA.  Bit-identical to the plain Triton kernel.
  backward: dx tile by TMA; dbeta = dx^T @ onehot(scene) and dg1 = (dx * a)^T @ onehot(scene) by tcgen05 (the product
            dx * a is rounded to bf16 for this, ~1.6e-3 relative on dg1); dW += dz^T @ inp; dego stored directly.
            Scenes continuing into the next tile are carried in registers; only scenes shared by two CTAs use atomics.
Requires C == 128 and w of shape [128, 32] (what wayformer.supported() guarantees).
"""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, tcgen05_mma, tcgen05_commit,
    mbarrier, tma, fence_async_shared)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

NM = gl.constexpr(200)
NV = gl.constexpr(63)


# ---------------------------------------------------------------------------------- Gluon kernels (tcgen05 / TMA)
@gluon.jit
def _lower_bound(Cu, n, val):
    lo = n * 0
    hi = n + 0
    while lo < hi:
        mid = (lo + hi) // 2
        if gl.load(Cu + mid) >= val:
            hi = mid
        else:
            lo = mid + 1
    return lo


@gluon.jit
def _scene_rows(Cu, Maps, Vehs, sb, B, rows, tend, RI: gl.constexpr):
    """Per-row scene parameters of one tile (rows: global token index per thread)."""
    BT: gl.constexpr = rows.shape[0]
    brow = gl.zeros([BT], gl.int32, RI)
    srow = gl.zeros([BT], gl.int32, RI)
    mrow = gl.zeros([BT], gl.int32, RI)
    vrow = gl.zeros([BT], gl.int32, RI)
    bias = gl.zeros([BT], gl.float32, RI)
    valid = rows < 0
    cnt = sb * 0
    go = sb < B
    while go:
        start = gl.load(Cu + sb)
        end = gl.load(Cu + sb + 1)
        if start >= tend:
            go = sb < 0
        else:
            m = gl.load(Maps + sb).to(gl.int32)
            v = gl.load(Vehs + sb).to(gl.int32)
            ins = (rows >= start) & (rows < end)
            brow = gl.where(ins, sb, brow)
            srow = gl.where(ins, start, srow)
            mrow = gl.where(ins, m, mrow)
            vrow = gl.where(ins, v, vrow)
            hasm = m < NM
            q0 = start + 4 + m + v
            lm = gl.log((NM - m).to(gl.float32))
            lv = gl.log((NV - v).to(gl.float32))
            bs = gl.where((rows == q0) & hasm, lm, gl.where(rows == q0 + hasm.to(gl.int32), lv, 0.0))
            bias = gl.where(ins, bs, bias)
            valid = valid | ins
            cnt += 1
            if end <= tend:
                sb += 1
                go = sb < B
            else:
                go = sb < 0
    return sb, brow, srow, mrow, vrow, bias, valid, cnt


@gluon.jit
def _inputs(Obs, OBS_STRIDE, rows, brow, srow, mrow, vrow, valid, EGO: gl.constexpr, IL: gl.constexpr):
    col = gl.arange(0, 32, layout=gl.SliceLayout(0, IL))[None, :]
    r = rows - srow
    q = r - 4
    hasm = mrow < NM
    is_ego = valid & (r < 4)
    real_map = valid & (q >= 0) & (q < mrow)
    real_veh = valid & (q >= mrow) & (q < mrow + vrow)
    mrep = valid & hasm & (q == mrow + vrow)
    vrep = valid & (q == mrow + vrow + hasm.to(gl.int32)) & (r >= 4)
    maprow = real_map | mrep
    vehrow = real_veh | vrep
    mbase = EGO + 7 * NV + 7 * q
    vbase = EGO + 7 * (q - mrow)
    base = gl.where(real_map, mbase, vbase)
    rowp = Obs + brow.to(gl.int64) * OBS_STRIDE
    c2 = gl.where(col < 6, col, col - 14)
    lmask = (real_map[:, None] & (col < 6)) | (real_veh[:, None] & (col >= 14) & (col < 21))
    vals = gl.load(rowp[:, None] + base[:, None] + c2, mask=lmask, other=0.0).to(gl.float32)
    cat = gl.load(rowp + mbase + 6, mask=real_map, other=0.0).to(gl.float32).to(gl.int32)
    onehot = maprow[:, None] & (col >= 6) & (col < 14) & ((col - 6) == cat[:, None])
    inp = gl.where(onehot, 1.0, vals)
    inp = gl.where((col == 21) & maprow[:, None], 1.0, inp)
    inp = gl.where((col == 22) & vehrow[:, None], 1.0, inp)
    return inp.to(gl.bfloat16), is_ego, r


@gluon.jit
def embed_fwd_gkernel(x_desc, Obs, Cu, Maps, Vehs, W, Ego, G1, Beta, Bias, T, B, OBS_STRIDE,
                      EGO: gl.constexpr, BT: gl.constexpr, EC: gl.constexpr):
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw * 32 == BT)
    ER: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, EC), TensorMemoryLayout((BT, EC), col_stride=1), nw)
    RE: gl.constexpr = gl.SliceLayout(1, ER)
    IL: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [nw, 1], [1, 0])
    RI: gl.constexpr = gl.SliceLayout(1, IL)
    r0 = gl.arange(0, BT, layout=RI)
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, BT)
    t0 = ((pid.to(gl.int64) * ntiles) // nprog).to(gl.int32)
    t1 = (((pid + 1).to(gl.int64) * ntiles) // nprog).to(gl.int32)
    sb = _lower_bound(Cu + 1, B, t0 * BT + 1)

    i_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BT, 32], gl.bfloat16)
    inp_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 32], i_l)
    w_s = gl.allocate_shared_memory(gl.bfloat16, [128, 32], gl.NVMMASharedLayout.get_default_for([128, 32], gl.bfloat16))
    o_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 128], x_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    cw = gl.arange(0, 128, layout=RI)
    kw = gl.arange(0, 32, layout=gl.SliceLayout(0, IL))
    w_s.store(gl.load(W + cw[:, None] * 32 + kw[None, :]).to(gl.bfloat16))
    fence_async_shared()
    gl.barrier()
    a_t = allocate_tensor_memory(gl.float32, [BT, 128], TensorMemoryLayout((BT, 128), col_stride=1))
    ce0 = gl.arange(0, EC, layout=gl.SliceLayout(0, ER))

    for t in range(t0, t1):
        rows = t * BT + r0
        sb, brow, srow, mrow, vrow, bias, valid, cnt = _scene_rows(Cu, Maps, Vehs, sb, B, rows, (t + 1) * BT, RI)
        inp, is_ego, r = _inputs(Obs, OBS_STRIDE, rows, brow, srow, mrow, vrow, valid, EGO, IL)
        inp_s.store(inp)
        fence_async_shared()
        gl.barrier()
        tcgen05_mma(inp_s, w_s.permute((1, 0)), a_t, use_acc=False, mbarriers=[bar])
        gl.store(Bias + rows, bias, mask=valid)
        be = gl.convert_layout(brow, RE).to(gl.int64) * 128
        ee = gl.convert_layout((brow * 4 + r), RE).to(gl.int64) * 128
        ego_e = gl.convert_layout(is_ego, RE)
        val_e = gl.convert_layout(valid, RE)
        tma.store_wait(0)
        mbarrier.wait(bar, (t - t0) & 1)
        for e in gl.static_range(128 // EC):
            ce = e * EC + ce0
            a = gl.maximum(a_t.slice(e * EC, EC).load(ER), 0.0)
            eg = gl.load(Ego + ee[:, None] + ce[None, :], mask=ego_e[:, None] & (ce[None, :] >= 0), other=0.0).to(gl.float32)
            a = gl.where(ego_e[:, None], eg, a).to(gl.bfloat16).to(gl.float32)
            vm = val_e[:, None] & (ce[None, :] >= 0)
            g = gl.load(G1 + be[:, None] + ce[None, :], mask=vm, other=0.0).to(gl.float32)
            bt = gl.load(Beta + be[:, None] + ce[None, :], mask=vm, other=0.0).to(gl.float32)
            o_s.slice(e * EC, EC, dim=1).store((a * g + bt).to(gl.bfloat16))
        fence_async_shared()
        gl.barrier()
        tma.async_copy_shared_to_global(x_desc, [t * BT, 0], o_s)
    tma.store_wait(0)


@gluon.jit
def _flush(Ptr, acc, carry, ncarry, s0, cnt, rd, cont_in, cont_out, foreign, lasttile, LA: gl.constexpr):
    """Per-scene column sums of one tile (acc: [128, 16] TMEM, thread per channel, column = scene s0 + 16 rd + j).
    A scene continuing into the next tile is carried in registers; finished scenes get one plain store.  Only
    scenes shared with a neighbouring CTA use (blocking) atomics; the outputs are zero-filled for those."""
    cc = gl.arange(0, 128, layout=gl.SliceLayout(1, LA))
    jj = gl.arange(0, 4, layout=gl.SliceLayout(0, LA))
    n = gl.minimum(cnt - 16 * rd, 16)
    for i in gl.static_range(4):
        if n > 4 * i:
            j = (16 * rd + 4 * i + jj)[None, :] + cc[:, None] * 0
            v = acc.slice(4 * i, 4).load(LA)
            v = v + gl.where((j == 0) & cont_in, carry[:, None], 0.0)
            last = j == cnt - 1
            keep = last & cont_out & (lasttile == False)
            shared = ((j == 0) & foreign) | (last & cont_out & lasttile)
            ncarry = ncarry + gl.sum(gl.where(keep, v, 0.0), axis=1)
            off = (s0 + j).to(gl.int64) * 128 + cc[:, None]
            inr = (j < cnt) & (keep == False)
            gl.store(Ptr + off, v, mask=inr & (shared == False))
            if foreign | (cont_out & lasttile):
                gl.atomic_add(Ptr + off, v, mask=inr & shared)
    return ncarry


@gluon.jit
def _sel(sel_s, brow, valid, s0, SL: gl.constexpr):
    jc = gl.arange(0, 16, layout=gl.SliceLayout(0, SL))
    slot = gl.convert_layout(brow, gl.SliceLayout(1, SL)) - s0
    ok = gl.convert_layout(valid, gl.SliceLayout(1, SL))
    one = gl.where(ok[:, None] & (slot[:, None] == jc[None, :]), 1.0, 0.0)
    sel_s.store(one.to(gl.bfloat16))


@gluon.jit
def embed_bwd_gkernel(dx_desc, Obs, Cu, Maps, Vehs, W, Ego, G1, DW, DEgo, DG1, DBeta, T, B, OBS_STRIDE,
                      EGO: gl.constexpr, BT: gl.constexpr, EC: gl.constexpr):
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw * 32 == BT)
    ER: gl.constexpr = get_tmem_reg_layout(gl.float32, (BT, EC), TensorMemoryLayout((BT, EC), col_stride=1), nw)
    RE: gl.constexpr = gl.SliceLayout(1, ER)
    LA: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, 4), TensorMemoryLayout((128, 4), col_stride=1), nw)
    LW: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, 32), TensorMemoryLayout((128, 32), col_stride=1), nw)
    IL: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [nw, 1], [1, 0])
    SL: gl.constexpr = gl.BlockedLayout([1, 16], [32, 1], [nw, 1], [1, 0])
    RI: gl.constexpr = gl.SliceLayout(1, IL)
    r0 = gl.arange(0, BT, layout=RI)
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, BT)
    t0 = ((pid.to(gl.int64) * ntiles) // nprog).to(gl.int32)
    t1 = (((pid + 1).to(gl.int64) * ntiles) // nprog).to(gl.int32)
    sb = _lower_bound(Cu + 1, B, t0 * BT + 1)

    inp_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 32], gl.NVMMASharedLayout.get_default_for([BT, 32], gl.bfloat16))
    w_s = gl.allocate_shared_memory(gl.bfloat16, [128, 32], gl.NVMMASharedLayout.get_default_for([128, 32], gl.bfloat16))
    sel_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 16], gl.NVMMASharedLayout.get_default_for([BT, 16], gl.bfloat16))
    d_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 128], dx_desc.layout)
    z_s = gl.allocate_shared_memory(gl.bfloat16, [BT, 128], dx_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    d_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    a_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    m_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    mbarrier.init(d_bar, count=1)
    mbarrier.init(a_bar, count=1)
    mbarrier.init(m_bar, count=1)
    cw = gl.arange(0, 128, layout=RI)
    kw = gl.arange(0, 32, layout=gl.SliceLayout(0, IL))
    w_s.store(gl.load(W + cw[:, None] * 32 + kw[None, :]).to(gl.bfloat16))
    fence_async_shared()
    gl.barrier()
    a_t = allocate_tensor_memory(gl.float32, [BT, 128], TensorMemoryLayout((BT, 128), col_stride=1))
    w_t = allocate_tensor_memory(gl.float32, [128, 32], TensorMemoryLayout((128, 32), col_stride=1))
    r_t = allocate_tensor_memory(gl.float32, [128, 16], TensorMemoryLayout((128, 16), col_stride=1))
    ce0 = gl.arange(0, EC, layout=gl.SliceLayout(0, ER))
    nm = pid * 0          # number of completed m_bar phases
    CL: gl.constexpr = gl.SliceLayout(1, LA)
    cb = gl.zeros([128], gl.float32, CL)
    cg = gl.zeros([128], gl.float32, CL)

    for t in range(t0, t1):
        k = t - t0
        mbarrier.expect(d_bar, BT * 128 * 2)
        tma.async_copy_global_to_shared(dx_desc, [t * BT, 0], d_bar, d_s)
        rows = t * BT + r0
        s0 = sb + 0
        sb, brow, srow, mrow, vrow, bias, valid, cnt = _scene_rows(Cu, Maps, Vehs, sb, B, rows, (t + 1) * BT, RI)
        inp, is_ego, r = _inputs(Obs, OBS_STRIDE, rows, brow, srow, mrow, vrow, valid, EGO, IL)
        inp_s.store(inp)
        fence_async_shared()
        gl.barrier()
        tcgen05_mma(inp_s, w_s.permute((1, 0)), a_t, use_acc=False, mbarriers=[a_bar])
        mbarrier.wait(d_bar, k & 1)
        # dbeta[b, c] = sum over the scene's rows of dx: dx^T @ one-hot(scene slot); 16 scenes per round
        nr = (cnt + 15) // 16
        st0 = gl.load(Cu + gl.minimum(s0, B))
        cont_in = st0 < t * BT
        foreign = st0 < t0 * BT
        cont_out = gl.load(Cu + gl.minimum(s0 + cnt, B)) > (t + 1) * BT
        ncb = gl.zeros([128], gl.float32, CL)
        ncg = gl.zeros([128], gl.float32, CL)
        for rd in range(nr):
            _sel(sel_s, brow, valid, s0 + 16 * rd, SL)
            fence_async_shared()
            gl.barrier()
            tcgen05_mma(d_s.permute((1, 0)), sel_s, r_t, use_acc=False, mbarriers=[m_bar])
            mbarrier.wait(m_bar, nm & 1)
            nm += 1
            ncb = _flush(DBeta, r_t, cb, ncb, s0, cnt, rd, cont_in, cont_out, foreign, t == t1 - 1, LA)
        cb = ncb
        mbarrier.wait(a_bar, k & 1)
        be = gl.convert_layout(brow, RE).to(gl.int64) * 128
        ee = gl.convert_layout((brow * 4 + r), RE).to(gl.int64) * 128
        ego_e = gl.convert_layout(is_ego, RE)
        val_e = gl.convert_layout(valid, RE)
        for e in gl.static_range(128 // EC):
            ce = e * EC + ce0
            dxv = d_s.slice(e * EC, EC, dim=1).load(ER).to(gl.float32)
            a = gl.maximum(a_t.slice(e * EC, EC).load(ER), 0.0)
            em = ego_e[:, None] & (ce[None, :] >= 0)
            eg = gl.load(Ego + ee[:, None] + ce[None, :], mask=em, other=0.0).to(gl.float32)
            a = gl.where(em, eg, a).to(gl.bfloat16).to(gl.float32)
            g = gl.load(G1 + be[:, None] + ce[None, :], mask=val_e[:, None] & (ce[None, :] >= 0), other=0.0).to(gl.float32)
            da = dxv * g
            gl.store(DEgo + ee[:, None] + ce[None, :], da, mask=em)
            z_s.slice(e * EC, EC, dim=1).store(gl.where((a > 0) & (em == False), da, 0.0).to(gl.bfloat16))
            d_s.slice(e * EC, EC, dim=1).store((dxv * a).to(gl.bfloat16))
        fence_async_shared()
        gl.barrier()
        # dW += dz^T @ inp ; dg1[b, c] = sum over the scene's rows of dx * a
        tcgen05_mma(z_s.permute((1, 0)), inp_s, w_t, use_acc=k > 0)
        for rd in range(nr):
            if nr > 1:
                _sel(sel_s, brow, valid, s0 + 16 * rd, SL)
                fence_async_shared()
                gl.barrier()
            tcgen05_mma(d_s.permute((1, 0)), sel_s, r_t, use_acc=False, mbarriers=[m_bar])
            mbarrier.wait(m_bar, nm & 1)
            nm += 1
            ncg = _flush(DG1, r_t, cg, ncg, s0, cnt, rd, cont_in, cont_out, foreign, t == t1 - 1, LA)
        cg = ncg
    if t1 > t0:
        cc = gl.arange(0, 128, layout=gl.SliceLayout(1, LW))
        kk = gl.arange(0, 32, layout=gl.SliceLayout(0, LW))
        gl.atomic_add(DW + cc[:, None] * 32 + kk[None, :], w_t.load(LW))


# ---------------------------------------------------------------------------------------------------- host side
GF = dict(BT=128, EC=32, ctas=4, maxnreg=128)                      # Gluon forward
GB = dict(BT=128, EC=64, ctas=2)                                   # Gluon backward
_NSM = {}


def _nsm(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]


def _check(w, ego):
    if ego.size(-1) != 128 or tuple(w.shape) != (128, 32):
        raise ValueError(f"embed needs C=128 and w [128, 32], got C={ego.size(-1)}, w {tuple(w.shape)}")


def _desc(t, block, dtype=gl.bfloat16):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, dtype))


@torch.library.custom_op("puffer_wayformer::embed_fwd", mutates_args=())
def embed_fwd(obs: torch.Tensor, cu: torch.Tensor, maps: torch.Tensor, vehs: torch.Tensor, w: torch.Tensor,
              ego: torch.Tensor, g1: torch.Tensor, beta: torch.Tensor, total: int, ego_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    B = obs.size(0)
    C = ego.size(-1)
    _check(w, ego)
    x = torch.empty((total, C), dtype=torch.bfloat16, device=obs.device)
    bias = torch.empty((total,), dtype=torch.float32, device=obs.device)
    if total == 0 or B == 0:
        return x, bias
    obs, cu, w, ego, g1, beta = obs.contiguous(), cu.int().contiguous(), w.contiguous(), ego.contiguous(), g1.contiguous(), beta.contiguous()
    c = GF
    nprog = max(1, min(_nsm(obs.device) * c["ctas"], triton.cdiv(total, c["BT"])))
    embed_fwd_gkernel[(nprog,)](_desc(x, [c["BT"], 128]), obs, cu, maps, vehs, w, ego, g1, beta, bias, total, B,
                                obs.stride(0), EGO=ego_dim, BT=c["BT"], EC=c["EC"], num_warps=4, maxnreg=c["maxnreg"])
    return x, bias


@embed_fwd.register_fake
def _(obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim):
    return obs.new_empty((total, ego.size(-1)), dtype=torch.bfloat16), obs.new_empty((total,), dtype=torch.float32)


@torch.library.custom_op("puffer_wayformer::embed_bwd", mutates_args=())
def embed_bwd(obs: torch.Tensor, cu: torch.Tensor, maps: torch.Tensor, vehs: torch.Tensor, w: torch.Tensor,
              ego: torch.Tensor, g1: torch.Tensor, dx: torch.Tensor, ego_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = obs.size(0)
    C = ego.size(-1)
    _check(w, ego)
    T = dx.size(0)
    dev = obs.device
    dw = torch.zeros((C, 32), dtype=torch.float32, device=dev)
    dego = torch.empty((B, 4, C), dtype=torch.float32, device=dev)
    if T == 0 or B == 0:
        return dw, dego.zero_(), torch.zeros((B, C), dtype=torch.float32, device=dev), torch.zeros((B, C), dtype=torch.float32, device=dev)
    obs, cu, w, ego, g1 = obs.contiguous(), cu.int().contiguous(), w.contiguous(), ego.contiguous(), g1.contiguous()
    dx = dx.to(torch.bfloat16).contiguous()
    c = GB
    # zero-filled: scenes shared by two CTAs accumulate with atomics
    dg1 = torch.zeros((B, C), dtype=torch.float32, device=dev)
    dbeta = torch.zeros((B, C), dtype=torch.float32, device=dev)
    nprog = max(1, min(_nsm(dev) * c["ctas"], triton.cdiv(T, c["BT"])))
    embed_bwd_gkernel[(nprog,)](_desc(dx, [c["BT"], 128]), obs, cu, maps, vehs, w, ego, g1, dw, dego, dg1, dbeta, T, B,
                                obs.stride(0), EGO=ego_dim, BT=c["BT"], EC=c["EC"], num_warps=4)
    return dw, dego, dg1, dbeta


@embed_bwd.register_fake
def _(obs, cu, maps, vehs, w, ego, g1, dx, ego_dim):
    B, C = obs.size(0), ego.size(-1)
    f32 = torch.float32
    return obs.new_empty((C, 32), dtype=f32), obs.new_empty((B, 4, C), dtype=f32), obs.new_empty((B, C), dtype=f32), obs.new_empty((B, C), dtype=f32)


def _setup(ctx, inputs, output):
    obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim = inputs
    ctx.save_for_backward(obs, cu, maps, vehs, w, ego, g1)
    ctx.ego_dim = ego_dim
    ctx.mark_non_differentiable(output[1])


def _backward(ctx, dx, dbias):
    obs, cu, maps, vehs, w, ego, g1 = ctx.saved_tensors
    dw, dego, dg1, dbeta = embed_bwd(obs, cu, maps, vehs, w, ego, g1, dx, ctx.ego_dim)
    return None, None, None, None, dw.to(w.dtype), dego.to(ego.dtype), dg1.to(g1.dtype), dbeta.to(g1.dtype), None, None


embed_fwd.register_autograd(_backward, setup_context=_setup)


def embed(obs, cu, maps, vehs, w, ego, g1, beta, total, ego_dim):
    """Returns x [T, C] bf16 and key bias [T] fp32. w is [C, 32] (padded Wcat)."""
    return embed_fwd(obs, cu, maps, vehs, w.contiguous(), ego.contiguous(), g1.contiguous(), beta.contiguous(), total, ego_dim)
