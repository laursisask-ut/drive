"""Collect feed-forward Wayformer trajectories with worker-owned CUDA uploads."""

import math
import os
import random
import traceback
import time
from pathlib import Path
from multiprocessing.connection import wait

import numpy as np
import torch
import torch.multiprocessing as mp

import pufferlib.pytorch
from pufferlib.ocean.drive.drive import Drive
from pufferlib.ocean.drive.mapgen import agents_per_generated_map


def _cpu_list(path):
    """CPUs named by a sysfs cpulist file such as "0-7,16-23"."""
    cpus = set()
    for part in Path(path).read_text().strip().split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def plan_cpus(workers, allowed):
    """Choose one CPU per environment worker and the CPUs of the learner thread.

    Returns (worker_cpus, learner_cpus); learner_cpus is None when `allowed` has no physical core left for
    the learner.  Each worker gets one hardware thread of its own physical core, and the cores are dealt out
    evenly over the last-level-cache domains: environments that step at the same time evict each other's
    map data.  The learner thread launches every GPU kernel and busy-waits on the GPU, so sharing a core
    with a stepping environment slows both; it gets every hardware thread of a free physical core in the
    cache domain with the fewest workers.
    """
    cores, domains = {}, {}
    for cpu in sorted(allowed):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        key = tuple((base / "topology" / name).read_text().strip() for name in ("physical_package_id", "core_id"))
        if key not in cores:
            cache = base / "cache/index3/shared_cpu_list"
            domain = min(_cpu_list(cache)) if cache.exists() else key[0]
            domains.setdefault(domain, []).append(key)
        cores.setdefault(key, []).append(cpu)
    if len(cores) < workers:
        raise ValueError(f"Need {workers} CPUs; affinity contains {len(cores)}")
    load = dict.fromkeys(domains, 0)
    worker_cpus = []
    for _ in range(workers):
        domain = min((d for d in domains if domains[d]), key=load.get)
        load[domain] += 1
        worker_cpus.append(cores[domains[domain].pop(0)][0])
    free = [d for d in domains if domains[d]]
    learner_cpus = set(cores[domains[min(free, key=load.get)][0]]) if free else None
    return worker_cpus, learner_cpus


def _worker(pipe, core, env_kwargs, seed, arrays, shapes):
    env = None
    try:
        os.sched_setaffinity(0, {core})
        torch.set_num_threads(1)
        random.seed(seed)
        np.random.seed(seed)
        staging = pipe.recv()
        pinned = torch.empty(staging.shape, dtype=torch.float32, pin_memory=True)
        stream = torch.cuda.Stream(device=staging.device)
        buf = {key: np.frombuffer(arrays[key], dtype=dtype).reshape(shape)
               for key, (shape, dtype) in shapes.items()}
        buf.update(observations=pinned.numpy(), masks=np.ones(staging.shape[0], dtype=bool))
        env = Drive(**env_kwargs, buf=buf, seed=seed)
        _, info = env.reset(seed=seed)
        generation = 0
        while True:
            # Upload only. A kernel launched from this process would make the GPU switch away from
            # the learner's context, so the learner casts the staged float32 rows to BF16 itself.
            with torch.cuda.stream(stream):
                staging.copy_(pinned, non_blocking=True)
            stream.synchronize()
            pipe.send((generation, info))
            if pipe.recv() == "close":
                break
            _, _, _, _, info = env.step(buf["actions"])
            generation += 1
    except Exception:
        pipe.send((-1, traceback.format_exc()))
        raise
    finally:
        if env is not None:
            env.close()
        pipe.close()


class CudaDriveRollout:
    def __init__(self, args):
        vec, cfg, env = args["vec"], args["train"], args["env"]
        self.workers = vec["num_workers"]
        self.n = env["num_agents"]
        self.num_agents = self.workers * self.n
        self.agents_per_batch = size = vec["forward_batch_size"]
        if (args["policy_name"] != "Wayformer" or cfg["use_rnn"] or cfg["cpu_offload"]
                or cfg["device"] != "cuda" or cfg["precision"] != "bfloat16"
                or env["action_type"] != "discrete" or not env.get("dynamic_map_generation", True)):
            raise ValueError("CUDA Drive collection requires feed-forward BF16 Wayformer with discrete generated maps")
        if (self.workers != vec["num_envs"] or not 0 < size <= self.num_agents
                or size % agents_per_generated_map or self.n % agents_per_generated_map
                or cfg["batch_size"] != self.num_agents * cfg["bptt_horizon"]):
            raise ValueError("CUDA Drive requires one Drive per worker, whole maps, and one full horizon per agent")
        self.driver_env = Drive(**env)
        self.single_observation_space = self.driver_env.single_observation_space
        self.single_action_space = self.driver_env.single_action_space
        self.env_kwargs = dict(env)
        self.unit = math.gcd(size, self.n)
        self.units_per_worker = self.n // self.unit
        self.batch_units = size // self.unit
        self.all_units = self.num_agents // self.unit
        self.connections = []
        self.processes = []
        self.ready = {}
        self.generation = [0] * self.workers
        self.offset = [0] * self.workers
        self.learner_cpus = None
        self.park_cpu = {}
        self.parked = None

    def async_reset(self, seed):
        ctx = mp.get_context("forkserver")
        mp.set_forkserver_preload(["pufferlib.ocean.drive.cuda_rollout"])
        cores, own_core = plan_cpus(self.workers, os.sched_getaffinity(0))
        self.park_cpu = {}
        if own_core:
            # A core of its own: the learner never shares one with a stepping env, so it never parks.
            os.sched_setaffinity(0, own_core)
        else:
            # Every physical core holds a worker. The learner takes the workers' SMT siblings when the
            # allocation holds them, and during collection parks on the core of a waiting worker.
            for w, cpu in enumerate(cores):
                siblings = _cpu_list(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") - {cpu}
                self.park_cpu[w] = min(siblings) if siblings else cpu
            spare = set(self.park_cpu.values()) - set(cores)
            try:
                os.sched_setaffinity(0, spare or cores)
            except OSError:
                # The siblings are outside this task's cpuset: share the workers' threads as before.
                os.sched_setaffinity(0, cores)
                self.park_cpu = {w: cpu for w, cpu in enumerate(cores)}
        self.learner_cpus = os.sched_getaffinity(0)
        d, = self.single_observation_space.shape
        self.inputs = torch.empty((self.batch_units, self.unit, d), device="cuda", dtype=torch.bfloat16)
        self.indices = torch.empty((2, self.all_units), dtype=torch.int64, pin_memory=True)
        self.aux = torch.empty((3, self.num_agents), dtype=torch.float32, pin_memory=True)
        self.staging = torch.empty((self.workers, self.n, d), device="cuda", dtype=torch.float32)
        shapes = {"rewards": ((self.n,), np.float32), "terminals": ((self.n,), np.bool_),
                  "truncations": ((self.n,), np.bool_), "actions": ((self.n, *self.single_action_space.shape), np.int32)}
        self.host = {key: [] for key in shapes}
        try:
            for w in range(self.workers):
                shared = {}
                for key, (shape, dtype) in shapes.items():
                    shared[key] = ctx.RawArray("b", math.prod(shape) * np.dtype(dtype).itemsize)
                    self.host[key].append(np.frombuffer(shared[key], dtype=dtype).reshape(shape))
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker, args=(child, cores[w], self.env_kwargs, seed + w, shared, shapes))
                proc.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(proc)
            self.worker_for = {c: w for w, c in enumerate(self.connections)}
            for w, c in enumerate(self.connections):
                c.send(self.staging[w])
            print(f"Drive CUDA rollout: {self.workers} workers x {self.n // agents_per_generated_map} maps x "
                  f"{agents_per_generated_map} agents, forward batch {self.agents_per_batch}, worker H2D, "
                  f"workers on CPUs {cores}, learner on CPUs {sorted(self.learner_cpus)}"
                  f"{'' if own_core else ' (parking)'}", flush=True)
        except BaseException:
            self.close()
            raise

    def _receive(self, block):
        pending = [c for w, c in enumerate(self.connections) if w not in self.ready]
        if not pending:
            if block:
                raise RuntimeError("No pending workers can supply this forward batch")
            return
        for c in wait(pending, timeout=None if block else 0):
            w = self.worker_for[c]
            generation, info = c.recv()
            if generation == -1:
                raise RuntimeError(f"Drive worker {w} failed:\n{info}")
            if generation != self.generation[w]:
                raise RuntimeError(f"Unexpected generation {generation} from Drive worker {w}")
            self.ready[w] = info

    def _park(self, leaving=()):
        """Pin the learner thread to the core of the waiting worker that will be stepped last."""
        if not self.park_cpu or (self.parked is not None and self.parked not in leaving):
            return
        for w in reversed(self.ready):
            if w not in leaving:
                try:
                    os.sched_setaffinity(0, {self.park_cpu[w]})
                    self.parked = w
                except OSError:
                    pass
                return

    def _unpark(self):
        if self.parked is not None:
            self.parked = None
            try:
                os.sched_setaffinity(0, self.learner_cpus)
            except OSError:
                pass

    def _take(self, end):
        # Pending map regeneration on one worker must not stall the other maps.
        # Workers remain in the same policy horizon and write their own time index.
        available = sum(self.units_per_worker - self.offset[w] for w in range(self.workers)
                        if self.generation[w] < end)
        units = min(self.batch_units, available)
        while True:
            workers = [w for w in self.ready if self.generation[w] < end]
            if sum(self.units_per_worker - self.offset[w] for w in workers) >= units:
                break
            self._receive(True)
        # Give lagging trajectories priority and finish any split workers first.
        workers.sort(key=lambda w: (self.generation[w], self.offset[w] == 0))
        spans = []
        for w in workers:
            first = self.offset[w]
            length = min(units, self.units_per_worker - first)
            spans.append((w, first, length))
            units -= length
            if not units:
                break
        return spans

    @torch.no_grad()
    def collect(self, learner):
        from pufferlib.ocean.drive.rollout_copy import copy_metadata, gather_observations

        profile, epoch = learner.profile, learner.epoch
        profile("eval", epoch)
        profile("env", epoch, nest=True)
        start = self.generation[0]
        horizon = learner.config["bptt_horizon"]
        total = self.all_units * horizon
        position = 0
        while position < total:
            profile("env", epoch)
            self._receive(False)
            spans = self._take(start + horizon)
            count = sum(n for _, _, n in spans)

            profile("eval_copy", epoch)
            units = [w * self.units_per_worker + u for w, a, n in spans for u in range(a, a + n)]
            ticks = [self.generation[w] - start for w, _, n in spans for _ in range(n)]
            # Reuse pinned host buffers. The action copy below fences them and
            # the worker staging rows before either can be overwritten.
            indices = self.indices[:, :count]
            indices.numpy()[:] = (units, ticks)
            host = self.aux[:, :count*self.unit]
            for row, key in enumerate(("rewards", "terminals", "truncations")):
                np.concatenate([self.host[key][w][a*self.unit:(a+n)*self.unit] for w, a, n in spans],
                               out=host[row].numpy(), casting="safe")
            (rewards, terminals, truncations), (idx, tick) = copy_metadata(host, indices, self.staging.device)
            inputs = self.inputs[:count]
            gather_observations(self.staging, idx, tick, inputs, learner.observations)
            # The first batch fills every slot. At the end of a horizon some
            # workers finish early. Keep the input shape stable for Inductor
            # and discard the old rows before drawing any actions. Wayformer
            # is stateless and has no operations across scenes.
            obs = self.inputs.flatten(0, 1)

            profile("eval_forward", epoch)
            with learner.amp_context():
                logits, value = learner.policy_eval(obs, {})
                if count < self.batch_units:
                    size = count * self.unit
                    logits = tuple(head[:size] for head in logits)
                    value = value[:size]
                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)

            profile("eval_copy", epoch)
            fields = dict(actions=action, values=value.flatten(), logprobs=logprob,
                          rewards=rewards.clamp(-1, 1), terminals=terminals, truncations=truncations)
            for key, batch in fields.items():
                store = getattr(learner, key)
                tail = store.shape[2:]
                store.view(self.all_units, self.unit, horizon, *tail)[idx, :, tick] = (
                    batch.reshape(count, self.unit, *tail).to(store.dtype))
            # This synchronous action transfer also fences all reads from the workers' GPU slots.
            actions = action.cpu().numpy()
            cursor = 0
            profile("eval_misc", epoch)
            self._park([w for w, a, n in spans if self.offset[w] + n == self.units_per_worker])
            for w, a, n in spans:
                end = cursor + n * self.unit
                self.host["actions"][w][a*self.unit:(a+n)*self.unit] = actions[cursor:end]
                cursor = end
                if a == 0:
                    learner.record_env_infos(self.ready[w])
                self.offset[w] += n
                if self.offset[w] == self.units_per_worker:
                    self.offset[w] = 0
                    self.generation[w] += 1
                    del self.ready[w]
                    self.connections[w].send("step")
            learner.global_step += count * self.unit
            position += count
        self._unpark()
        if any(self.offset) or any(g != start + horizon for g in self.generation):
            raise RuntimeError("Incomplete Drive trajectory")
        profile.end()
        return learner.stats

    def close(self):
        deadline = time.monotonic() + 20
        for conn in self.connections:
            try:
                conn.send("close")
            except (BrokenPipeError, EOFError, OSError):
                pass
        for w, conn in enumerate(self.connections):
            if w not in self.ready and conn.poll(max(0, deadline - time.monotonic())):
                try:
                    conn.recv()
                except (EOFError, OSError):
                    pass
        for proc in self.processes:
            proc.join(max(0, deadline - time.monotonic()))
            if proc.is_alive():
                proc.terminate()
        for proc in self.processes:
            proc.join()
        for conn in self.connections:
            conn.close()
        self.driver_env.close()
