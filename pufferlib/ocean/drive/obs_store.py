"""Compact GPU store of Drive observations for one rollout (exact w.r.t. the dense BF16 rows).

A dense observation row contains 1946 floats, with 105 ego features, 63 partner tokens and 200 road tokens of
7 features each. Most of it is padding (on average ~7 partners and ~70 road tokens are present) and
every road token is a fixed function of the ego pose and one segment of the shared road table.

Per sample the store keeps
  * the ego features (BF16, as the dense row),
  * the partner tokens actually present (BF16, in one arena; their offset in the record),
  * the "observation reference" written by the env (observation.h): ego pose, grid cell, counts and a
    bitmask over the cell's road list,
and per environment and tick the traffic-light colors the road tokens were written with.
`load` rebuilds dense BF16 rows: road tokens are recomputed in float32 with exactly the operations of the
C env (no FMA contraction) and rounded like the dense rows, so the rows are bit-identical.
"""

import collections

import numpy as np
import torch
import triton
import triton.language as tl

from pufferlib.ocean.drive import observation as layout

EGO = layout.EGO_FEATURES
PARTNERS = layout.PARTNER_TOKENS * layout.TOKEN_FEATURES
ROADS = layout.ROAD_TOKENS * layout.TOKEN_FEATURES
DIM = EGO + PARTNERS + ROADS
# Stored record: x, y, heading_x, heading_y, cell, info, partner offset, road bitmask words.
REC_HEADER = 7
CHUNK = 256  # road-list positions handled per step of the load kernel


class RoadTables:
    """The shared road tables on the GPU, and the bitmask width every grid cell needs."""

    def __init__(self, tables, device):
        cols, rows, vision = tables["cols"], tables["rows"], tables["vision_range"]
        offsets = np.asarray(tables["offsets"], np.int64)
        # Longest road list of any cell: the segment count of its vision x vision neighborhood.
        counts = np.diff(offsets).reshape(rows, cols)
        integral = np.zeros((rows + 1, cols + 1), np.int64)
        integral[1:, 1:] = counts.cumsum(0).cumsum(1)
        half = vision // 2
        y0 = np.clip(np.arange(rows) - half, 0, rows)
        y1 = np.clip(np.arange(rows) + half + 1, 0, rows)
        x0 = np.clip(np.arange(cols) - half, 0, cols)
        x1 = np.clip(np.arange(cols) + half + 1, 0, cols)
        window = (integral[y1][:, x1] - integral[y0][:, x1] - integral[y1][:, x0] + integral[y0][:, x0])
        self.max_list = int(window.max())
        neighbors = np.asarray(tables["neighbor_offsets"], np.int32).reshape(-1, 2)
        if len(neighbors) != vision * vision or np.abs(neighbors).max() > half:
            raise ValueError("Unexpected road neighborhood layout")
        if self.max_list > layout.OBS_REF_BITS:
            raise ValueError(f"A road list of {self.max_list} segments exceeds {layout.OBS_REF_BITS} reference bits")
        # Whole chunks of positions; the env never marks a position past the longest list.
        self.words = max(CHUNK // 32, -(-self.max_list // CHUNK) * CHUNK // 32)
        self.cols, self.rows = cols, rows
        self.lights = tables["num_traffic_lights"]
        segments = np.ascontiguousarray(np.asarray(tables["segments"], np.int32).reshape(-1, 8))
        self.segments_i = torch.from_numpy(segments).to(device)
        self.segments_f = self.segments_i.view(torch.float32)
        self.offsets = torch.from_numpy(np.asarray(tables["offsets"], np.int32)).to(device)
        self.visible_offsets = torch.from_numpy(np.asarray(tables["visible_offsets"], np.int32)).to(device)
        visible = np.asarray(tables["visible_segments"], np.int16)
        self.visible_segments = torch.from_numpy(visible if len(visible) else np.zeros(1, np.int16)).to(device)
        self.neighbors = torch.from_numpy(neighbors.reshape(-1).copy()).to(device)
        self.light_of_road = torch.from_numpy(np.asarray(tables["traffic_light_idx"], np.int32)).to(device)
        self.off_type = torch.from_numpy(np.asarray(tables["traffic_light_off_type"], np.int32)).to(device)
        # Identifies the table: every process that writes references must use the same one.
        self.checksum = table_checksum(tables)


def table_checksum(tables):
    import hashlib

    digest = hashlib.sha256()
    for key in ("segments", "offsets", "visible_offsets", "visible_segments", "neighbor_offsets",
                "traffic_light_idx", "traffic_light_off_type"):
        digest.update(np.ascontiguousarray(tables[key]).tobytes())
    for key in ("cols", "rows", "vision_range", "num_traffic_lights"):
        digest.update(str(tables[key]).encode())
    return digest.hexdigest()


@triton.jit
def _store(Staging, Refs, Units, Ticks, Exclusive, Cursor, Inputs, Ego, Rec, Arena, arena_tokens,
           UNIT: tl.constexpr, HORIZON: tl.constexpr, DIM: tl.constexpr, EGO: tl.constexpr,
           REF_WORDS: tl.constexpr, REC_WORDS: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    batch = r // UNIT
    agent = tl.load(Units + batch).to(tl.int64) * UNIT + r % UNIT
    sample = agent * HORIZON + tl.load(Ticks + batch)
    i = tl.arange(0, BLOCK)
    m = i < DIM
    x = tl.load(Staging + agent * DIM + i, m, 0.).to(tl.bfloat16)
    tl.store(Inputs + r.to(tl.int64) * DIM + i, x, m)
    tl.store(Ego + sample * EGO + i, x, i < EGO)
    ref = Refs + agent * REF_WORDS
    count = tl.load(ref + 5) & 255
    offset = tl.load(Cursor) + tl.load(Exclusive + r)
    # Partner tokens; the caller grows the arena so that the whole batch fits.
    keep = (i >= EGO) & (i < EGO + count * 7) & (offset + count <= arena_tokens)
    tl.store(Arena + offset * 7 + (i - EGO), x, keep)
    w = tl.arange(0, 64)
    rec = Rec + sample * REC_WORDS
    tl.store(rec + w, tl.load(ref + w, w < 6, 0), w < 6)
    tl.store(rec + 6, offset.to(tl.int32))
    tl.store(rec + 7 + w, tl.load(ref + 6 + w, w < WORDS, 0), w < WORDS)


@triton.jit
def _load(Idx, Ego, Rec, Arena, Colors, SegF, SegI, Offsets, VisibleOffsets, VisibleSegments, Neighbors,
          LightOfRoad, OffType, Out, cols, rows, lights,
          HORIZON: tl.constexpr, AGENTS_PER_ENV: tl.constexpr, DIM: tl.constexpr, EGO: tl.constexpr,
          PARTNERS: tl.constexpr, ROADS: tl.constexpr, REC_WORDS: tl.constexpr, WORDS: tl.constexpr,
          NEIGHBORS: tl.constexpr, CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    sample = tl.load(Idx + pid).to(tl.int64)
    agent = sample // HORIZON
    tick = sample % HORIZON
    out = Out + pid.to(tl.int64) * DIM
    e = tl.arange(0, 128)
    tl.store(out + e, tl.load(Ego + sample * EGO + e, e < EGO, 0.), e < EGO)

    rec = Rec + sample * REC_WORDS
    x = tl.load(rec).to(tl.float32, bitcast=True)
    y = tl.load(rec + 1).to(tl.float32, bitcast=True)
    c = tl.load(rec + 2).to(tl.float32, bitcast=True)
    s = tl.load(rec + 3).to(tl.float32, bitcast=True)
    cell = tl.load(rec + 4)
    info = tl.load(rec + 5)
    partners = info & 255
    roads = (info >> 8) & 255
    offset = tl.load(rec + 6).to(tl.int64)

    p = tl.arange(0, 512)
    tokens = tl.load(Arena + offset * 7 + p, p < partners * 7, 0.)
    tl.store(out + EGO + p, tokens, p < PARTNERS)
    z = tl.arange(0, 2048)
    tl.store(out + EGO + PARTNERS + z, tl.zeros([2048], tl.bfloat16), (z >= roads * 7) & (z < ROADS))

    if roads > 0:
        light_row = Colors + ((agent // AGENTS_PER_ENV) * HORIZON + tick) * lights
        visible = tl.load(VisibleOffsets + cell)
        base = tl.load(Offsets + cell)
        cx = cell % cols
        cy = cell // cols
        rank = 0
        for chunk in tl.static_range(WORDS * 32 // CHUNK):
            q = chunk * CHUNK + tl.arange(0, CHUNK)
            word = tl.load(rec + 7 + (q >> 5))
            bit = (word >> (q & 31)) & 1
            on = bit != 0
            slot = rank + tl.cumsum(bit, 0) - bit
            rank += tl.sum(bit, 0)
            if visible >= 0:
                segment = base + tl.load(VisibleSegments + visible + q, on, 0).to(tl.int32)
            else:
                # Cell without a cached list: walk its neighborhood in the env's spiral order.
                segment = tl.zeros([CHUNK], tl.int32)
                start = 0
                for j in range(NEIGHBORS):
                    nx = cx + tl.load(Neighbors + 2 * j)
                    ny = cy + tl.load(Neighbors + 2 * j + 1)
                    inside = (nx >= 0) & (nx < cols) & (ny >= 0) & (ny < rows)
                    n = ny * cols + nx
                    lo = tl.load(Offsets + n, mask=inside, other=0)
                    hi = tl.load(Offsets + n + 1, mask=inside, other=0)
                    hit = (q >= start) & (q < start + hi - lo)
                    segment = tl.where(hit, lo + q - start, segment)
                    start += hi - lo
            row = SegF + segment.to(tl.int64) * 8
            mx = tl.load(row, on, 0.)
            my = tl.load(row + 1, on, 0.)
            length = tl.load(row + 2, on, 0.)
            attribute = tl.load(row + 3, on, 0.)
            dx_dir = tl.load(row + 4, on, 0.)
            dy_dir = tl.load(row + 5, on, 0.)
            kind = tl.load(row + 6, on, 0.)
            dx = mx - x
            dy = my - y
            o0 = (dx * c + dy * s) * 0.02
            o1 = (dy * c - dx * s) * 0.02
            o4 = dx_dir * c + dy_dir * s
            o5 = dy_dir * c - dx_dir * s
            signal = on & (kind == 5.0)
            road = tl.load(SegI + segment.to(tl.int64) * 8 + 7, signal, 0)
            light = tl.load(LightOfRoad + road, signal, -1)
            color = tl.load(light_row + light, signal & (light >= 0) & (light < lights), 0).to(tl.int32)
            off_kind = tl.load(OffType + road, signal, 0)
            kind = tl.where(signal & (color == 0), off_kind.to(tl.float32) - 4.0, kind)
            value = tl.where(color == 1, -0.5, tl.where(color == 2, 0.0, tl.where(color == 3, 0.5, -1.0)))
            attribute = tl.where(signal & (color != 0), value, attribute)
            dst = out + EGO + PARTNERS + slot * 7
            tl.store(dst, o0.to(tl.bfloat16), on)
            tl.store(dst + 1, o1.to(tl.bfloat16), on)
            tl.store(dst + 2, length.to(tl.bfloat16), on)
            tl.store(dst + 3, attribute.to(tl.bfloat16), on)
            tl.store(dst + 4, o4.to(tl.bfloat16), on)
            tl.store(dst + 5, o5.to(tl.bfloat16), on)
            tl.store(dst + 6, kind.to(tl.bfloat16), on)


class CompactObservationStore:
    """Observations of `agents` x `horizon` samples (flat index agent * horizon + tick)."""

    def __init__(self, agents, horizon, agents_per_env, tables, partner_tokens=None, device="cuda"):
        self.agents, self.horizon, self.agents_per_env = agents, horizon, agents_per_env
        self.road = RoadTables(tables, device)
        self.words = self.road.words
        self.rec_words = REC_HEADER + self.words
        samples = agents * horizon
        self.ego = torch.zeros((samples, EGO), dtype=torch.bfloat16, device=device)
        self.rec = torch.zeros((samples, self.rec_words), dtype=torch.int32, device=device)
        self.colors = torch.zeros((agents // agents_per_env, horizon, max(1, self.road.lights)), dtype=torch.int8,
                                  device=device)
        # Partner tokens: ~7.5 per sample are present on average; the arena grows if a rollout needs more.
        self.arena = torch.zeros((partner_tokens or samples * 12, 7), dtype=torch.bfloat16, device=device)
        self.cursor = torch.zeros(1, dtype=torch.int64, device=device)
        # Arena use is known on the host one batch late: each store() copies the cursor to a pinned slot,
        # read by the matching synced() once the caller has waited for that batch.
        self.cursor_slots = torch.zeros(4, dtype=torch.int64, pin_memory=True)
        self.outstanding = collections.deque()  # [slot, rows] per stored batch not yet synced
        self.next_slot = 0
        self.used = 0  # partner tokens used, as of the last synced batch
        self.pending = 0  # rows stored after it
        self.device = device

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.ego, self.rec, self.colors, self.arena))

    def reset(self):
        if self.outstanding:
            raise RuntimeError("Observation store reset with stored batches not synced")
        self.cursor.zero_()
        self.used = 0
        self.pending = 0

    def _reserve(self, rows):
        # Every row may hold up to 63 partners. Grow before the arena could overflow.
        self.pending += rows
        need = self.used + self.pending * layout.PARTNER_TOKENS
        if need <= self.arena.size(0):
            return
        torch.cuda.synchronize()
        self.used = int(self.cursor.item())
        self.pending = rows
        for entry in self.outstanding:
            entry[1] = 0  # complete and counted in `used`
        need = self.used + rows * layout.PARTNER_TOKENS
        if need > self.arena.size(0):
            grown = torch.empty((int(need * 1.25), 7), dtype=self.arena.dtype, device=self.device)
            grown[:self.used] = self.arena[:self.used]
            self.arena = grown

    def store(self, staging, refs, units, ticks, unit, inputs):
        """Copy `units` (unit-sized agent groups) of dense staging rows to `inputs` (BF16) and into the store.

        staging: [agents, DIM] float32, refs: [agents, OBS_REF_WORDS] int32, units/ticks: [count] on the GPU.
        """
        count = units.numel()
        rows = count * unit
        self._reserve(rows)
        agents = (units[:, None] * unit + torch.arange(unit, device=units.device)).reshape(-1)
        partners = refs[agents, layout.OBS_REF_INFO] & 255
        exclusive = partners.cumsum(0) - partners
        _store[(rows,)](staging, refs, units, ticks, exclusive, self.cursor, inputs, self.ego, self.rec, self.arena,
                        self.arena.size(0), UNIT=unit, HORIZON=self.horizon, DIM=DIM, EGO=EGO,
                        REF_WORDS=layout.OBS_REF_WORDS, REC_WORDS=self.rec_words, WORDS=self.words, BLOCK=2048,
                        num_warps=4)
        self.cursor += partners.sum()
        if len(self.outstanding) == self.cursor_slots.numel():
            raise RuntimeError("Too many observation batches stored without synced()")
        slot = self.next_slot
        self.next_slot = (slot + 1) % self.cursor_slots.numel()
        self.cursor_slots[slot:slot + 1].copy_(self.cursor, non_blocking=True)
        self.outstanding.append([slot, rows])

    def store_colors(self, colors, units, ticks, unit):
        """colors: [environments, lights] int8 for all agents' environments (agents_per_env agents each)."""
        if unit % self.agents_per_env:
            raise ValueError("Store units must hold whole environments")
        per = unit // self.agents_per_env
        envs = (units[:, None] * per + torch.arange(per, device=units.device)).reshape(-1)
        self.colors[envs, ticks.repeat_interleave(per)] = colors[envs]

    def synced(self):
        """Call once the GPU finished the oldest store() not yet synced (e.g. after its action transfer)."""
        slot, rows = self.outstanding.popleft()
        self.used = max(self.used, int(self.cursor_slots[slot]))
        self.pending -= rows

    def load(self, idx, out=None):
        """Dense BF16 rows of the flat sample indices `idx`."""
        n = idx.numel()
        if out is None:
            out = torch.empty((n, DIM), dtype=torch.bfloat16, device=self.device)
        if n:
            r = self.road
            _load[(n,)](idx, self.ego, self.rec, self.arena, self.colors, r.segments_f, r.segments_i, r.offsets,
                        r.visible_offsets, r.visible_segments, r.neighbors, r.light_of_road, r.off_type, out,
                        r.cols, r.rows, r.lights, HORIZON=self.horizon, AGENTS_PER_ENV=self.agents_per_env,
                        DIM=DIM, EGO=EGO, PARTNERS=PARTNERS, ROADS=ROADS, REC_WORDS=self.rec_words,
                        WORDS=self.words, NEIGHBORS=r.neighbors.numel() // 2, CHUNK=CHUNK, num_warps=4,
                        enable_fp_fusion=False)
        return out
