"""Gluon (tcgen05) weight-gradient kernel of the fused Wayformer LayerNorm + MLP block; see wayformer_mlp.py."""
import torch, triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, get_tmem_reg_layout, tcgen05_mma, tcgen05_commit,
    mbarrier, tma, fence_async_shared)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# Weight-gradient kernel (folded LN), v3 "transposed": hidden on the TMEM lane axis.
# CTA = (hidden chunk ch of 128 units, token split sp); token units of UT=64 tokens, SMEM ring of NS units.
#   hT = W1f_c @ xh^T  [128 hid, UT] ; gT = W2_c^T @ dy^T ; dhT = gT*(hT+b1>0) ; hrT = relu(hT+b1)  (bf16, in place in TMEM)
#   dW1f_c += dhT @ xh  [128 hid, 128 d] ; dW2_c^T += hrT @ dy ; db1_c += rowsum(dhT) ; db2 += colsum(dy)
# No SMEM for the hidden at all (TMEM operands), weights resident, 128-wide chunks halve L2 traffic.


@gluon.jit
def _loader(xh_desc, dy_desc, xh_s, dy_s, in_ready, in_free, n_units, NSPLIT, UT: gl.constexpr, NS: gl.constexpr,
            NCHK: gl.constexpr):
    sp = gl.program_id(0) // NCHK
    for q in range(n_units):
        u = sp + q * NSPLIT
        s = q % NS
        mbarrier.wait(in_free.index(s), ((q // NS) & 1) ^ 1)
        mbarrier.expect(in_ready.index(s), 2 * UT * 128 * 2)
        tma.async_copy_global_to_shared(xh_desc, [u * UT, 0], in_ready.index(s), xh_s.index(s))
        tma.async_copy_global_to_shared(dy_desc, [u * UT, 0], in_ready.index(s), dy_s.index(s))


@gluon.jit
def _issue_acc(xh_s, dy_s, h_t, g_t, w1acc_t, w2acc_t, relu_done, in_free, hg_free, p, NS: gl.constexpr,
               UT: gl.constexpr):
    s = p % NS
    tb = p % 2
    bl: gl.constexpr = TensorMemoryLayout((128, UT), col_stride=1)
    mbarrier.wait(relu_done.index(tb), (p // 2) & 1)
    dh = g_t.index(tb)._reinterpret(gl.bfloat16, [128, UT], bl)
    hr = h_t.index(tb)._reinterpret(gl.bfloat16, [128, UT], bl)
    tcgen05_mma(dh, xh_s.index(s), w1acc_t, use_acc=p > 0)
    tcgen05_mma(hr, dy_s.index(s), w2acc_t, use_acc=p > 0, mbarriers=[in_free.index(s), hg_free.index(tb)])


@gluon.jit
def _mma_part(xh_s, dy_s, w1_s, w2_s, h_t, g_t, w1acc_t, w2acc_t, in_ready, in_free, hg_ready, hg_free,
              relu_done, done_bar, n_units, UT: gl.constexpr, NS: gl.constexpr):
    for q in range(n_units):
        s = q % NS
        tb = q % 2
        mbarrier.wait(in_ready.index(s), (q // NS) & 1)
        mbarrier.wait(hg_free.index(tb), ((q // 2) & 1) ^ 1)
        tcgen05_mma(w1_s, xh_s.index(s).permute((1, 0)), h_t.index(tb), use_acc=False)
        tcgen05_mma(w2_s.permute((1, 0)), dy_s.index(s).permute((1, 0)), g_t.index(tb), use_acc=False,
                    mbarriers=[hg_ready.index(tb)])
        if q > 0:
            _issue_acc(xh_s, dy_s, h_t, g_t, w1acc_t, w2acc_t, relu_done, in_free, hg_free, q - 1, NS, UT)
    _issue_acc(xh_s, dy_s, h_t, g_t, w1acc_t, w2acc_t, relu_done, in_free, hg_free, n_units - 1, NS, UT)
    tcgen05_commit(done_bar)


@gluon.jit
def _relu_part(b1_ptr, pm_ptr, pw2_ptr, pb1_ptr, h_t, g_t, w1acc_t, w2acc_t, hg_ready, relu_done, done_bar,
               n_units, UT: gl.constexpr, NCHK: gl.constexpr, HC: gl.constexpr):
    HR: gl.constexpr = get_tmem_reg_layout(gl.float32, (128, HC), TensorMemoryLayout((128, HC), col_stride=1),
                                           gl.num_warps())
    bl: gl.constexpr = TensorMemoryLayout((128, UT), col_stride=1)
    pid = gl.program_id(0)
    ch = pid % NCHK
    sp = pid // NCHK
    rows = gl.arange(0, 128, layout=gl.SliceLayout(1, HR))
    b1r = gl.load(b1_ptr + ch * 128 + rows)
    db1 = gl.zeros([128], gl.float32, gl.SliceLayout(1, HR))
    for q in range(n_units):
        tb = q % 2
        mbarrier.wait(hg_ready.index(tb), (q // 2) & 1)
        hd = h_t.index(tb)._reinterpret(gl.bfloat16, [128, UT], bl)
        gd = g_t.index(tb)._reinterpret(gl.bfloat16, [128, UT], bl)
        for c in gl.static_range(UT // HC):
            h = h_t.index(tb).slice(c * HC, HC).load(HR) + b1r[:, None]
            g = g_t.index(tb).slice(c * HC, HC).load(HR)
            pos = h > 0
            dh = gl.where(pos, g, 0.0).to(gl.bfloat16)
            db1 += gl.sum(dh.to(gl.float32), axis=1)
            gl.barrier()
            hd.slice(c * HC, HC).store(gl.maximum(h, 0.0).to(gl.bfloat16))
            gd.slice(c * HC, HC).store(dh)
        gl.barrier()
        mbarrier.arrive(relu_done.index(tb))
    mbarrier.wait(done_bar, 0)
    # dW1f partial [512,128] rows ch*128.. ; dW2 partial [128, 512] (transposed store) ; db1
    for c in gl.static_range(128 // HC):
        cols = c * HC + gl.arange(0, HC, layout=gl.SliceLayout(0, HR))
        a = w1acc_t.slice(c * HC, HC).load(HR)
        gl.store(pm_ptr + sp * (512 * 128) + (ch * 128 + rows)[:, None] * 128 + cols[None, :], a)
        b = w2acc_t.slice(c * HC, HC).load(HR)
        gl.store(pw2_ptr + sp * (512 * 128) + cols[None, :] * 512 + (ch * 128 + rows)[:, None], b)
    gl.store(pb1_ptr + sp * 512 + ch * 128 + rows, db1)


@gluon.jit
def _dyred(pdb2_ptr, dy_s, in_ready, in_free, n_units, UT: gl.constexpr, NS: gl.constexpr, NCHK: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])
    RB: gl.constexpr = 32
    pid = gl.program_id(0)
    ch = pid % NCHK
    sp = pid // NCHK
    acc = gl.zeros([RB, 128], gl.float32, L)
    for q in range(n_units):
        s = q % NS
        mbarrier.wait(in_ready.index(s), (q // NS) & 1)
        if ch == 0:
            for r in gl.static_range(UT // RB):
                acc += dy_s.index(s).slice(r * RB, RB, dim=0).load(L).to(gl.float32)
        gl.barrier()
        mbarrier.arrive(in_free.index(s))
    if ch == 0:
        cols = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
        rr = gl.arange(0, RB, layout=gl.SliceLayout(1, L))
        gl.store(pdb2_ptr + sp * (RB * 128) + rr[:, None] * 128 + cols[None, :], acc)


@gluon.jit
def dw_kernel(b1_ptr, pm_ptr, pw2_ptr, pb1_ptr, pdb2_ptr, xh_desc, dy_desc, w1_desc, w2_desc, T, NSPLIT,
              UT: gl.constexpr, NS: gl.constexpr, HC: gl.constexpr, R: gl.constexpr):
    NCHK: gl.constexpr = 4
    pid = gl.program_id(0)
    ch = pid % NCHK
    sp = pid // NCHK
    nu = gl.cdiv(T, UT)
    n_units = gl.cdiv(nu - sp, NSPLIT)
    xh_s = gl.allocate_shared_memory(gl.bfloat16, [NS, UT, 128], xh_desc.layout)
    dy_s = gl.allocate_shared_memory(gl.bfloat16, [NS, UT, 128], dy_desc.layout)
    w1_s = gl.allocate_shared_memory(gl.bfloat16, [128, 128], w1_desc.layout)
    w2_s = gl.allocate_shared_memory(gl.bfloat16, [128, 128], w2_desc.layout)
    BL: gl.constexpr = mbarrier.MBarrierLayout()
    in_ready = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    in_free = gl.allocate_shared_memory(gl.int64, [NS, 1], BL)
    hg_ready = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    hg_free = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    relu_done = gl.allocate_shared_memory(gl.int64, [2, 1], BL)
    done_bar = gl.allocate_shared_memory(gl.int64, [1], BL)
    wbar = gl.allocate_shared_memory(gl.int64, [1], BL)
    for i in gl.static_range(NS):
        mbarrier.init(in_ready.index(i), count=1)
        mbarrier.init(in_free.index(i), count=2)
    for i in gl.static_range(2):
        mbarrier.init(hg_ready.index(i), count=1)
        mbarrier.init(hg_free.index(i), count=1)
        mbarrier.init(relu_done.index(i), count=1)
    mbarrier.init(done_bar, count=1)
    mbarrier.init(wbar, count=1)
    fence_async_shared()
    mbarrier.expect(wbar, 2 * 128 * 128 * 2)
    tma.async_copy_global_to_shared(w1_desc, [ch * 128, 0], wbar, w1_s)
    tma.async_copy_global_to_shared(w2_desc, [0, ch * 128], wbar, w2_s)
    mbarrier.wait(wbar, 0)
    t_l: gl.constexpr = TensorMemoryLayout((128, UT), col_stride=1)
    h_t = allocate_tensor_memory(gl.float32, [2, 128, UT], t_l)
    g_t = allocate_tensor_memory(gl.float32, [2, 128, UT], t_l)
    a_l: gl.constexpr = TensorMemoryLayout((128, 128), col_stride=1)
    w1acc_t = allocate_tensor_memory(gl.float32, [128, 128], a_l)
    w2acc_t = allocate_tensor_memory(gl.float32, [128, 128], a_l)
    gl.warp_specialize([
        (_relu_part, (b1_ptr, pm_ptr, pw2_ptr, pb1_ptr, h_t, g_t, w1acc_t, w2acc_t, hg_ready, relu_done, done_bar,
                      n_units, UT, NCHK, HC)),
        (_mma_part, (xh_s, dy_s, w1_s, w2_s, h_t, g_t, w1acc_t, w2acc_t, in_ready, in_free, hg_ready, hg_free,
                     relu_done, done_bar, n_units, UT, NS)),
        (_loader, (xh_desc, dy_desc, xh_s, dy_s, in_ready, in_free, n_units, NSPLIT, UT, NS, NCHK)),
        (_dyred, (pdb2_ptr, dy_s, in_ready, in_free, n_units, UT, NS, NCHK)),
    ], [1, 1, 4], [R[0], R[1], R[2]])


def _desc(t, block):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, gl.bfloat16))


def dw_bwd(xh, dy, w1f, b1f, w2b, UT=64, NS=4, HC=32, R=(64, 48, 96), nsplit=None, RW=4):
    T = xh.shape[0]
    nch = 4
    nu = triton.cdiv(T, UT)
    if nsplit is None:
        nsplit = torch.cuda.get_device_properties(xh.device).multi_processor_count // nch
    nsplit = max(1, min(nsplit, nu))
    pm = torch.empty(nsplit, 512, 128, device=xh.device, dtype=torch.float32)
    pw2 = torch.empty(nsplit, 128, 512, device=xh.device, dtype=torch.float32)
    pb1 = torch.empty(nsplit, 512, device=xh.device, dtype=torch.float32)
    pdb2 = torch.empty(nsplit, 32, 128, device=xh.device, dtype=torch.float32)
    k = dw_kernel[(nsplit * nch,)](b1f, pm, pw2, pb1, pdb2, _desc(xh, [UT, 128]), _desc(dy, [UT, 128]),
                                   _desc(w1f, [128, 128]), _desc(w2b, [128, 128]), T, nsplit,
                                   UT=UT, NS=NS, HC=HC, R=R, num_warps=RW)
    return pm.sum(0), pw2.sum(0), pb1.sum(0), pdb2.sum((0, 1)), k     # dW1f [512,128], dW2 [128,512], db1f, db2
