"""Fused attention output projection + residual for B200 (sm_100), Gluon/tcgen05.

    y = x + o @ W^T + b            x, o bf16 [T,128], W fp32 [128,128], b fp32 [128], y bf16 [T,128]

One pass: o tiles are the MMA operand, the product stays in TMEM, the epilogue adds the bias and
the residual (read from its own TMA ring) in fp32 and rounds once. The backward pass is the plain
linear/add backward on the saved o.
"""
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, mbarrier, tma, fence_async_shared,
    tcgen05_mma, tcgen05_commit)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from pufferlib.ocean.drive.wayformer_mlp_fwd import _issue_h2, _xloader
from pufferlib.ocean.drive.wayformer_qkv import _nsm, _wloader

D = 128


@gluon.jit
def _mma_part(o_s, w_s, h_t, w_ready, w_free, o_bar, o_free, h_ready, h_free, my_tiles,
              NCH: gl.constexpr, S1: gl.constexpr):
    HBUF: gl.constexpr = h_t.shape[0] // 2
    for it in range(my_tiles):
        mbarrier.wait(o_bar.index(0), it & 1)
        mbarrier.wait(o_bar.index(1), it & 1)
        for c in gl.static_range(NCH):
            _issue_h2(o_s, w_s, h_t, w_ready, w_free, h_free, h_ready, o_free, it * NCH + c, c == NCH - 1, S1, HBUF)


@gluon.jit
def _epi_part(y_desc, b_ptr, h_t, ys, x_s, x_bar, x_free, h_ready, h_free, my_tiles,
              BM: gl.constexpr, BH: gl.constexpr, NCH: gl.constexpr, SUB: gl.constexpr):
    HBUF: gl.constexpr = h_t.shape[0] // 2
    HC: gl.constexpr = 32
    NB: gl.constexpr = ys.shape[0]
    HR: gl.constexpr = get_tmem_reg_layout(gl.float32, (BM, HC), TensorMemoryLayout((BM, HC), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    cols2d = gl.zeros([BM, HC], gl.int32, HR) + gl.arange(0, HC, layout=gl.SliceLayout(0, HR))[None, :]
    for it in range(my_tiles):
        tile = pid + it * nprog
        mbarrier.wait(x_bar.index(SUB), it & 1)
        for c in gl.static_range(NCH):
            hc = it * NCH + c
            hb = hc % HBUF
            mbarrier.wait(h_ready.index(SUB * HBUF + hb), (hc // HBUF) & 1)
            for hh in gl.static_range(BH // HC):
                buf = (hc * (BH // HC) + hh) % NB
                b = gl.load(b_ptr + c * BH + hh * HC + cols2d)
                h = h_t.index(SUB * HBUF + hb).slice(hh * HC, HC).load(HR)
                xv = x_s.index(SUB).slice(c * BH + hh * HC, HC, dim=1).load(HR).to(gl.float32)
                tma.store_wait(NB - 1)
                gl.barrier()
                ys.index(buf).store((xv + (h + b)).to(gl.bfloat16))
                fence_async_shared()
                gl.barrier()
                tma.async_copy_shared_to_global(y_desc, [tile * (2 * BM) + SUB * BM, c * BH + hh * HC], ys.index(buf))
            gl.barrier()
            mbarrier.arrive(h_free.index(SUB * HBUF + hb))
        gl.barrier()
        mbarrier.arrive(x_free.index(SUB))
    tma.store_wait(0)


@gluon.jit
def post_kernel(o_desc, x_desc, y_desc, b_ptr, w_desc, T,
                BM: gl.constexpr, BH: gl.constexpr, S1: gl.constexpr, EC: gl.constexpr, R: gl.constexpr,
                NB: gl.constexpr = 2):
    NCH: gl.constexpr = 128 // BH
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(T, 2 * BM)
    my_tiles = gl.cdiv(ntiles - pid, nprog)
    o_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], o_desc.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [2, BM, 128], x_desc.layout)
    w_s = gl.allocate_shared_memory(gl.bfloat16, [S1, BH, 128], w_desc.layout)
    ys0 = gl.allocate_shared_memory(gl.bfloat16, [NB, BM, EC], y_desc.layout)
    ys1 = gl.allocate_shared_memory(gl.bfloat16, [NB, BM, EC], y_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    w_ready = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    w_free = gl.allocate_shared_memory(gl.int64, [S1, 1], BL)
    h_ready = gl.allocate_shared_memory(gl.int64, [4, 1], BL)
    h_free = gl.allocate_shared_memory(gl.int64, [4, 1], BL)
    o_bar = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    o_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    x_bar = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    x_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    for i in gl.static_range(S1):
        mbarrier.init(w_ready.index(i), count=1)
        mbarrier.init(w_free.index(i), count=1)
    for i in gl.static_range(4):
        mbarrier.init(h_ready.index(i), count=1)
        mbarrier.init(h_free.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(o_bar.index(i), count=1)
        mbarrier.init(o_free.index(i), count=1)
        mbarrier.init(x_bar.index(i), count=1)
        mbarrier.init(x_free.index(i), count=1)
    fence_async_shared()
    h_t = allocate_tensor_memory(gl.float32, [2 * (128 // BH), BM, BH], TensorMemoryLayout((BM, BH), col_stride=1))
    gl.warp_specialize([
        (_epi_part, (y_desc, b_ptr, h_t, ys0, x_s, x_bar, x_free, h_ready, h_free, my_tiles, BM, BH, NCH, 0)),
        (_mma_part, (o_s, w_s, h_t, w_ready, w_free, o_bar, o_free, h_ready, h_free, my_tiles, NCH, S1)),
        (_wloader, (w_desc, w_s, w_ready, w_free, my_tiles * NCH, BH, NCH, S1)),
        (_xloader, (o_desc, o_s, o_bar, o_free, my_tiles, BM)),
        (_xloader, (x_desc, x_s, x_bar, x_free, my_tiles, BM)),
        (_epi_part, (y_desc, b_ptr, h_t, ys1, x_s, x_bar, x_free, h_ready, h_free, my_tiles, BM, BH, NCH, 1)),
    ], [1, 1, 1, 1, 4], [R[0], R[1], R[1], R[1], R[2]])


def _desc(t, block):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, gl.bfloat16))


def run(o, x, wb, b, BM=128, BH=64, S1=2, EC=32, R=(48, 32, 96), NB=2, nprog=None):
    T = x.shape[0]
    y = torch.empty_like(x)
    if nprog is None:
        nprog = min(triton.cdiv(T, 2 * BM), _nsm(x.device))
    post_kernel[(nprog,)](_desc(o, [BM, 128]), _desc(x, [BM, 128]), _desc(y, [BM, EC]), b, _desc(wb, [BH, 128]), T,
                          BM=BM, BH=BH, S1=S1, EC=EC, R=R, NB=NB, num_warps=4)
    return y


# ---- backward: d_o = dy @ W, dW = dy^T @ o, db = colsum(dy) in one pass over dy ----
@gluon.jit
def _b_loader(g_desc, o_desc, g_s, o_s, in_ready, in_free, n_units, UT: gl.constexpr, NS: gl.constexpr):
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    for q in range(n_units):
        u = pid + q * nprog
        s = q % NS
        mbarrier.wait(in_free.index(s), ((q // NS) & 1) ^ 1)
        mbarrier.expect(in_ready.index(s), 2 * UT * 128 * 2)
        tma.async_copy_global_to_shared(g_desc, [u * UT, 0], in_ready.index(s), g_s.index(s))
        tma.async_copy_global_to_shared(o_desc, [u * UT, 0], in_ready.index(s), o_s.index(s))


@gluon.jit
def _b_mma(g_s, o_s, w_s, dx_t, dw_t, in_ready, in_free, dx_ready, dx_free, done_bar, n_units, NS: gl.constexpr):
    for q in range(n_units):
        s = q % NS
        tb = q % 2
        mbarrier.wait(in_ready.index(s), (q // NS) & 1)
        mbarrier.wait(dx_free.index(tb), ((q // 2) & 1) ^ 1)
        tcgen05_mma(g_s.index(s), w_s, dx_t.index(tb), use_acc=False, mbarriers=[dx_ready.index(tb)])
        tcgen05_mma(g_s.index(s).permute((1, 0)), o_s.index(s), dw_t, use_acc=q > 0, mbarriers=[in_free.index(s)])
    tcgen05_commit(done_bar)


@gluon.jit
def _b_epi(do_desc, pw_ptr, dx_t, dw_t, ys, dx_ready, dx_free, done_bar, n_units, UT: gl.constexpr):
    HC: gl.constexpr = 32
    NB: gl.constexpr = ys.shape[0]
    HR: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, HC), TensorMemoryLayout((128, HC), col_stride=1),
                                           gl.num_warps())
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    for q in range(n_units):
        u = pid + q * nprog
        tb = q % 2
        mbarrier.wait(dx_ready.index(tb), (q // 2) & 1)
        for e in gl.static_range(128 // HC):
            buf = (q * (128 // HC) + e) % NB
            v = dx_t.index(tb).slice(e * HC, HC).load(HR)
            tma.store_wait(NB - 1)
            gl.barrier()
            ys.index(buf).store(v.to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()
            tma.async_copy_shared_to_global(do_desc, [u * UT, e * HC], ys.index(buf))
        gl.barrier()
        mbarrier.arrive(dx_free.index(tb))
    tma.store_wait(0)
    mbarrier.wait(done_bar, 0)
    rows = gl.arange(0, 128, layout=gl.SliceLayout(1, HR))
    for c in gl.static_range(128 // HC):
        cols = c * HC + gl.arange(0, HC, layout=gl.SliceLayout(0, HR))
        a = dw_t.slice(c * HC, HC).load(HR)
        gl.store(pw_ptr + pid * (128 * 128) + rows[:, None] * 128 + cols[None, :], a)


@gluon.jit
def _b_colsum(pb_ptr, g_s, in_ready, in_free, n_units, UT: gl.constexpr, NS: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])
    RB: gl.constexpr = 32
    pid = gl.program_id(0)
    acc = gl.zeros([RB, 128], gl.float32, L)
    for q in range(n_units):
        s = q % NS
        mbarrier.wait(in_ready.index(s), (q // NS) & 1)
        for r in gl.static_range(UT // RB):
            acc += g_s.index(s).slice(r * RB, RB, dim=0).load(L).to(gl.float32)
        gl.barrier()
        mbarrier.arrive(in_free.index(s))
    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    rr = gl.arange(0, RB, layout=gl.SliceLayout(1, L))
    gl.store(pb_ptr + pid * (RB * 128) + rr[:, None] * 128 + cols[None, :], acc)


@gluon.jit
def post_bwd_kernel(pw_ptr, pb_ptr, g_desc, o_desc, do_desc, w_desc, T,
                    UT: gl.constexpr, NS: gl.constexpr, R: gl.constexpr, NB: gl.constexpr = 2):
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    nu = gl.cdiv(T, UT)
    n_units = gl.cdiv(nu - pid, nprog)
    g_s = gl.allocate_shared_memory(gl.bfloat16, [NS, UT, 128], g_desc.layout)
    o_s = gl.allocate_shared_memory(gl.bfloat16, [NS, UT, 128], o_desc.layout)
    w_s = gl.allocate_shared_memory(gl.bfloat16, [128, 128], w_desc.layout)
    ys = gl.allocate_shared_memory(gl.bfloat16, [NB, UT, 32], do_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    in_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    in_free = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    dx_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    dx_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    done_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    wbar = gl.allocate_shared_memory(gl.int64, [1], BL)
    for i in gl.static_range(NS):
        mbarrier.init(in_ready.index(i), count=1)
        mbarrier.init(in_free.index(i), count=2)
    for i in gl.static_range(2):
        mbarrier.init(dx_ready.index(i), count=1)
        mbarrier.init(dx_free.index(i), count=1)
    mbarrier.init(done_bar, count=1)
    mbarrier.init(wbar, count=1)
    fence_async_shared()
    mbarrier.expect(wbar, 128 * 128 * 2)
    tma.async_copy_global_to_shared(w_desc, [0, 0], wbar, w_s)
    mbarrier.wait(wbar, 0)
    a_l: gl.constexpr = TensorMemoryLayout((128, 128), col_stride=1)
    dx_t = allocate_tensor_memory(gl.float32, [2, 128, 128], a_l)
    dw_t = allocate_tensor_memory(gl.float32, [128, 128], a_l)
    gl.warp_specialize([
        (_b_epi, (do_desc, pw_ptr, dx_t, dw_t, ys, dx_ready, dx_free, done_bar, n_units, UT)),
        (_b_mma, (g_s, o_s, w_s, dx_t, dw_t, in_ready, in_free, dx_ready, dx_free, done_bar, n_units, NS)),
        (_b_loader, (g_desc, o_desc, g_s, o_s, in_ready, in_free, n_units, UT, NS)),
        (_b_colsum, (pb_ptr, g_s, in_ready, in_free, n_units, UT, NS)),
    ], [1, 1, 4], [R[0], R[1], R[2]])


def run_bwd(g, o, wb, UT=128, NS=2, R=(64, 48, 96), nprog=None):
    """g, o bf16 [T,128], wb bf16 [128,128] -> d_o bf16 [T,128], dW fp32 [128,128], db fp32 [128]."""
    T = g.shape[0]
    nu = triton.cdiv(T, UT)
    if nprog is None:
        nprog = min(nu, _nsm(g.device))
    d_o = torch.empty_like(g)
    pw = torch.empty((nprog, 128, 128), device=g.device, dtype=torch.float32)
    pb = torch.empty((nprog, 32, 128), device=g.device, dtype=torch.float32)
    post_bwd_kernel[(nprog,)](pw, pb, _desc(g, [UT, 128]), _desc(o, [UT, 128]), _desc(d_o, [UT, 32]),
                              _desc(wb, [128, 128]), T, UT=UT, NS=NS, R=R, num_warps=4)
    return d_o, pw.sum(0), pb.sum((0, 1))


@torch.library.custom_op("puffer_wayformer::out_proj_residual_bwd", mutates_args=())
def _bwd_op(dy: torch.Tensor, o: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dy.shape[0] == 0:
        return torch.empty_like(o), torch.zeros_like(w, dtype=torch.float32), dy.new_zeros(128, dtype=torch.float32)
    return run_bwd(dy.to(torch.bfloat16).contiguous(), o, w.to(torch.bfloat16).contiguous())


@_bwd_op.register_fake
def _(dy, o, w):
    return torch.empty_like(o), w.new_empty((128, 128), dtype=torch.float32), w.new_empty((128,), dtype=torch.float32)


@torch.library.custom_op("puffer_wayformer::out_proj_residual", mutates_args=())
def _op(o: torch.Tensor, x: torch.Tensor, carrier: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(x)
    return run(o, x, w.to(torch.bfloat16).contiguous(), b.float().contiguous())


@_op.register_fake
def _(o, x, carrier, w, b):
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    o, x, carrier, w, b = inputs
    ctx.save_for_backward(o, w)
    ctx.dtypes = (w.dtype, b.dtype)


def _backward(ctx, dy):
    o, w = ctx.saved_tensors
    tw, tb = ctx.dtypes
    d_o, dw, db = torch.ops.puffer_wayformer.out_proj_residual_bwd(dy, o, w)
    # The residual gradient of x travels on the carrier (see wayformer_qkv.ln_qkv).
    return d_o, None, dy, dw.to(tw), db.to(tb)


torch.library.register_autograd("puffer_wayformer::out_proj_residual", _backward, setup_context=_setup_context)


def out_proj_residual(x, o, weight, bias, carrier=None):
    """x + Linear(o) for D=128; bf16 matmul with fp32 accumulation, rounded once.

    `carrier` (from ln_qkv) receives the gradient of x; without one x receives it directly."""
    with torch.autocast("cuda", enabled=False):
        x2 = x.to(torch.bfloat16).contiguous()
        if carrier is None:
            return torch.ops.puffer_wayformer.out_proj_residual(
                o.to(torch.bfloat16).contiguous(), x2.detach(), x2, weight.float(), bias.float())
        return torch.ops.puffer_wayformer.out_proj_residual(
            o.to(torch.bfloat16).contiguous(), x2.detach(), carrier, weight.float(), bias.float())
