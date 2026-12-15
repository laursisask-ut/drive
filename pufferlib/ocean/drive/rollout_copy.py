"""Gather worker observations and store trajectories in one GPU pass."""

import triton
import triton.language as tl


@triton.jit
def _gather(Staging, Units, Ticks, Inputs, Trajectories, UNIT: tl.constexpr, HORIZON: tl.constexpr,
            DIM: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(1)
    unit = tl.load(Units + batch)
    tick = tl.load(Ticks + batch)
    # Linear loads and contiguous writes to the inference batch. Only
    # consecutive rows of the trajectory have a full horizon between them.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < UNIT * DIM
    x = tl.load(Staging + unit * (UNIT * DIM) + i, mask, 0.).to(Inputs.dtype.element_ty)
    tl.store(Inputs + batch * (UNIT * DIM) + i, x, mask)
    offset = (unit * UNIT + i // DIM) * (HORIZON * DIM) + tick * DIM + i % DIM
    tl.store(Trajectories + offset, x, mask)


def gather_observations(staging, units, ticks, inputs, trajectories):
    count, unit, dim = inputs.shape
    horizon = trajectories.size(1)
    assert units.is_contiguous() and ticks.is_contiguous()
    assert staging.is_contiguous() and inputs.is_contiguous() and trajectories.is_contiguous()
    _gather[(triton.cdiv(unit * dim, 2048), count)](
        staging, units, ticks, inputs, trajectories, unit, horizon, dim, 2048, num_warps=4
    )


@triton.jit
def _metadata(Host, HostIdx, Aux, Idx, n, stride, batches, stride_idx, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    i = block * BLOCK + tl.arange(0, BLOCK)
    for row in tl.static_range(3):
        value = tl.load(Host + stride * row + i, mask=i < n, other=0.)
        tl.store(Aux + n * row + i, value, mask=i < n)
    if block == 0:
        j = tl.arange(0, 256)
        for row in tl.static_range(2):
            x = tl.load(HostIdx + stride_idx * row + j, mask=j < batches, other=0)
            tl.store(Idx + batches * row + j, x, mask=j < batches)


def copy_metadata(host, indices, device):
    # Pinned tensors are directly accessible to CUDA. Avoid putting short
    # metadata copies behind observation uploads on the shared H2D engine.
    n, batches = host.size(1), indices.size(1)
    if batches > 256:
        return host.to(device, non_blocking=True), indices.to(device, non_blocking=True)
    aux = host.new_empty((3, n), device=device)
    idx = indices.new_empty((2, batches), device=device)
    _metadata[(triton.cdiv(n, 512),)](
        host, indices, aux, idx, n, host.stride(0), batches, indices.stride(0), 512
    )
    return aux, idx
