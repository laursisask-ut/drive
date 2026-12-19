## puffer [train | eval | sweep] [env_name] [optional args] -- See https://puffer.ai for full detail0
# This is the same as python -m pufferlib.pufferl [train | eval | sweep] [env_name] [optional args]
# Distributed example: torchrun --standalone --nnodes=1 --nproc-per-node=6 -m pufferlib.pufferl train puffer_nmmo3

import contextlib
import warnings

warnings.filterwarnings("error", category=RuntimeWarning)

import os
import sys
import glob
import ast
import time
import random
import shutil
import subprocess
import argparse
import importlib
import configparser
from threading import Thread
from collections import defaultdict, deque

import numpy as np
import psutil

import torch
import torch.distributed
from torch.distributed.elastic.multiprocessing.errors import record
import torch.utils.cpp_extension
import wandb

import pufferlib
import pufferlib.sweep
import pufferlib.vector
import pufferlib.pytorch
from pufferlib.ocean.drive.drive import Drive
from pufferlib.ocean.drive.mapgen import agents_per_generated_map

try:
    from pufferlib import _C
except ImportError:
    raise ImportError(
        "Failed to import C/CUDA advantage kernel. If you have non-default PyTorch, try installing with --no-build-isolation"
    )

import rich
import rich.traceback
from rich.table import Table
from rich.console import Console
from rich_argparse import RichHelpFormatter

rich.traceback.install(show_locals=False)

import signal  # Aggressively exit on ctrl+c

signal.signal(signal.SIGINT, lambda sig, frame: os._exit(0))


def _is_loss_outlier(magnitude, rolling_max, multiplier):
    # A small rolling maximum can make ordinary losses look like spikes.
    return magnitude >= 1.0 and rolling_max > 0 and magnitude > multiplier * rolling_max


def require_cuda_advantage(device):
    if (torch.device(device).type != "cuda" or not torch.cuda.is_available()
            or not torch._C._dispatch_has_kernel_for_dispatch_key("pufferlib::compute_puff_advantage", "CUDA")):
        raise RuntimeError("PufferL training requires the PufferLib CUDA advantage kernel on a CUDA device")


TABLE_METRIC_KEYS = {
    "collision_counts",
    "expert_collision_counts",
    "offroad_counts",
    "stop_line_counts",
    "comfort_violation_counts",
    "lane_center_offset_counts",
    "acceleration_action_counts",
    "steering_action_counts",
    "speed_counts",
}

DRIVE_CLASSIC_ACCELERATION_VALUES = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
DRIVE_CLASSIC_STEERING_VALUES = [
    -0.667, -0.5, -0.333, -0.167, -0.08, -0.01, 0.0,
    0.01, 0.08, 0.167, 0.333, 0.5, 0.667,
]

YIELD_VALIDATION_MAP_COUNT = 64
DRIVE_STEPS_PER_SECOND = 10
YIELD_VALIDATION_SECONDS = 10
YIELD_VALIDATION_SCENARIO_LENGTH = YIELD_VALIDATION_SECONDS * DRIVE_STEPS_PER_SECOND
YIELD_VALIDATION_AGENTS_PER_MAP = 1
DEFAULT_EVAL_SET = "yield_multi_car_validation"

VALIDATION_SPECS = (
    {
        "name": "traffic_light_validation",
        "env_kwargs": dict(
            resample_frequency=-1,
            num_maps=64,
            num_agents=64,
            map_dir="traffic-light-validation",
            dynamic_map_generation=False,
            all_maps_exactly_once=True,
            deterministic_agent_selection=True,
            use_goal_generation=False,
            init_steps=0,
            dt=0.1,
            scenario_length=201,
        ),
        "max_scenario_length": 202,
    },
    {
        "name": "validation",
        "env_kwargs": dict(
            resample_frequency=-1,
            num_maps=-1,
            map_dir="validation-maps",
            dynamic_map_generation=False,
            all_maps_exactly_once=True,
        ),
        "max_scenario_length": 620,
    },
    {
        "name": "synthetic_validation",
        "env_kwargs": dict(
            resample_frequency=-1,
            num_maps=1,
            num_agents=agents_per_generated_map,
            map_dir="synthetic-validation-maps",
            dynamic_map_generation=False,
            all_maps_exactly_once=True,
            scenario_length=500,
        ),
        "max_scenario_length": 501,
    },
    {
        "name": "yield_validation",
        "sample_count": YIELD_VALIDATION_MAP_COUNT,
        "sample_seed": 0,
        "env_kwargs": dict(
            resample_frequency=-1,
            num_maps=YIELD_VALIDATION_MAP_COUNT,
            num_agents=YIELD_VALIDATION_MAP_COUNT * YIELD_VALIDATION_AGENTS_PER_MAP,
            map_dir="yield-validation",
            dynamic_map_generation=False,
            all_maps_exactly_once=True,
            scenario_length=YIELD_VALIDATION_SCENARIO_LENGTH,
        ),
        "max_scenario_length": YIELD_VALIDATION_SCENARIO_LENGTH + 1,
    },
    {
        "name": "yield_two_agent_validation",
        "sample_count": YIELD_VALIDATION_MAP_COUNT,
        "sample_seed": 0,
        "env_kwargs": dict(
            resample_frequency=-1,
            num_maps=YIELD_VALIDATION_MAP_COUNT,
            num_agents=YIELD_VALIDATION_MAP_COUNT * 2,
            map_dir="yield-two-agent-validation",
            dynamic_map_generation=False,
            all_maps_exactly_once=True,
            scenario_length=YIELD_VALIDATION_SCENARIO_LENGTH,
        ),
        "max_scenario_length": YIELD_VALIDATION_SCENARIO_LENGTH + 1,
    },
    {
        "name": "yield_multi_car_validation",
        "sample_count": YIELD_VALIDATION_MAP_COUNT,
        "sample_seed": 1,
        "env_kwargs": dict(
            resample_frequency=-1,
            num_maps=YIELD_VALIDATION_MAP_COUNT,
            num_agents=YIELD_VALIDATION_MAP_COUNT * YIELD_VALIDATION_AGENTS_PER_MAP,
            map_dir="yield-multi-car-validation",
            dynamic_map_generation=False,
            all_maps_exactly_once=True,
            scenario_length=YIELD_VALIDATION_SCENARIO_LENGTH,
        ),
        "max_scenario_length": YIELD_VALIDATION_SCENARIO_LENGTH + 1,
    },
)


class PuffeRL:
    def __init__(self, config, vecenv, policy, logger=None, anchor_policy=None):
        require_cuda_advantage(config["device"])
        # Backend perf optimization
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.deterministic = config["torch_deterministic"]
        torch.backends.cudnn.benchmark = True

        # Reproducibility
        seed = config["seed"]
        # random.seed(seed)
        # np.random.seed(seed)
        # torch.manual_seed(seed)

        # Vecenv info
        vecenv.async_reset(seed)
        obs_space = vecenv.single_observation_space
        atn_space = vecenv.single_action_space
        total_agents = vecenv.num_agents
        self.total_agents = total_agents

        # Experience
        if config["batch_size"] == "auto" and config["bptt_horizon"] == "auto":
            raise pufferlib.APIUsageError("Must specify batch_size or bptt_horizon")
        elif config["batch_size"] == "auto":
            config["batch_size"] = total_agents * config["bptt_horizon"]
        elif config["bptt_horizon"] == "auto":
            config["bptt_horizon"] = config["batch_size"] // total_agents

        batch_size = config["batch_size"]
        horizon = config["bptt_horizon"]
        segments = batch_size // horizon
        self.segments = segments
        if total_agents > segments:
            raise pufferlib.APIUsageError(f"Total agents {total_agents} <= segments {segments}")

        device = config["device"]
        # Match floating observation storage to the policy's compute precision.
        precision = config["precision"]
        if precision not in ("float32", "bfloat16"):
            raise pufferlib.APIUsageError(f"Invalid precision: {precision}: use float32 or bfloat16")
        policy_dtype = next(policy.parameters()).dtype
        self.amp_context = contextlib.nullcontext
        if config.get("amp", True) and device == "cuda" and precision == "bfloat16":
            policy_dtype = getattr(torch, precision)
            self.amp_context = lambda: torch.amp.autocast(device_type="cuda", dtype=policy_dtype)

        obs_dtype = pufferlib.pytorch.numpy_to_torch_dtype_dict[obs_space.dtype]
        if obs_dtype.is_floating_point:
            obs_dtype = policy_dtype
        # A backend may keep the rollout observations itself (e.g. the compact Drive store); rows of
        # (segment, step) samples then come from its load().
        self.observation_store = getattr(vecenv, "observation_store", None)
        self.observations = None
        if self.observation_store is None:
            self.observations = torch.zeros(
                segments,
                horizon,
                *obs_space.shape,
                dtype=obs_dtype,
                pin_memory=device == "cuda" and config["cpu_offload"],
                device="cpu" if config["cpu_offload"] else device,
            )
        elif config["use_rnn"] or (segments, horizon) != (self.observation_store.agents,
                                                           self.observation_store.horizon):
            raise pufferlib.APIUsageError("The backend observation store needs a feed-forward policy and one "
                                          "segment per agent and horizon")
        self.actions = torch.zeros(
            segments,
            horizon,
            *atn_space.shape,
            device=device,
            dtype=pufferlib.pytorch.numpy_to_torch_dtype_dict[atn_space.dtype],
        )
        self.values = torch.zeros(segments, horizon, device=device)
        self.logprobs = torch.zeros(segments, horizon, device=device)
        self.rewards = torch.zeros(segments, horizon, device=device)
        self.terminals = torch.zeros(segments, horizon, device=device)
        self.truncations = torch.zeros(segments, horizon, device=device)
        self.ratio = torch.ones(segments, horizon, device=device)
        self.importance = torch.ones(segments, horizon, device=device)
        self.ep_lengths = torch.zeros(total_agents, device=device, dtype=torch.int32)
        self.ep_indices = torch.arange(total_agents, device=device, dtype=torch.int32)
        self.free_idx = total_agents
        self.render = config["render"]
        self.render_interval = config["render_interval"]

        if self.render:
            ensure_drive_binary()

        # LSTM
        if config["use_rnn"]:
            n = vecenv.agents_per_batch
            h = policy.hidden_size
            self.lstm_h = {i * n: torch.zeros(n, h, device=device) for i in range(total_agents // n)}
            self.lstm_c = {i * n: torch.zeros(n, h, device=device) for i in range(total_agents // n)}
            self.initial_lstm_h = torch.zeros(segments, h, device=device)
            self.initial_lstm_c = torch.zeros(segments, h, device=device)

        # Minibatching & gradient accumulation
        minibatch_size = config["minibatch_size"]
        max_minibatch_size = config["max_minibatch_size"]
        self.minibatch_size = min(minibatch_size, max_minibatch_size)
        if minibatch_size > max_minibatch_size and minibatch_size % max_minibatch_size != 0:
            raise pufferlib.APIUsageError(
                f"minibatch_size {minibatch_size} > max_minibatch_size {max_minibatch_size} must divide evenly"
            )

        if batch_size < minibatch_size:
            raise pufferlib.APIUsageError(f"batch_size {batch_size} must be >= minibatch_size {minibatch_size}")

        self.accumulate_minibatches = max(1, minibatch_size // max_minibatch_size)
        self.total_minibatches = int(config["update_epochs"] * batch_size / self.minibatch_size)
        self.minibatch_segments = self.minibatch_size // horizon
        if self.minibatch_segments * horizon != self.minibatch_size:
            raise pufferlib.APIUsageError(
                f"minibatch_size {self.minibatch_size} must be divisible by bptt_horizon {horizon}"
            )

        # Torch compile
        self.uncompiled_policy = policy
        self.policy = policy
        self.policy_eval = policy.forward_eval
        if config["compile"]:
            self.policy = torch.compile(policy, mode=config["compile_mode"])
            self.policy_eval = torch.compile(policy.forward_eval, mode=config["compile_mode"])
            pufferlib.pytorch.sample_logits = torch.compile(
                pufferlib.pytorch.sample_logits, mode=config["compile_mode"]
            )
        self.anchor_policy = anchor_policy
        if anchor_policy is not None and config["compile"]:
            self.anchor_policy = torch.compile(anchor_policy, mode=config["compile_mode"])

        # Optimizer
        if config["optimizer"] == "adam":
            optimizer = torch.optim.Adam(
                self.policy.parameters(),
                lr=config["learning_rate"],
                betas=(config["adam_beta1"], config["adam_beta2"]),
                eps=config["adam_eps"],
            )
        elif config["optimizer"] == "muon":
            from pufferlib.fast_muon import FastMuon as ForeachMuon

            warnings.filterwarnings(action="ignore", category=UserWarning, module=r"heavyball.*")
            import heavyball.utils

            # Heavyball 1.7.2 defaults to QR for square matrices, which can reverse updates.
            heavyball.utils.zeroth_power_mode = "newtonschulz"
            heavyball.utils.compile_mode = config["compile_mode"] if config["compile"] else None
            optimizer = ForeachMuon(
                self.policy.parameters(),
                lr=config["learning_rate"],
                betas=(config["adam_beta1"], config["adam_beta2"]),
                eps=config["adam_eps"],
            )
        else:
            raise ValueError(f"Unknown optimizer: {config['optimizer']}")

        self.optimizer = optimizer

        # Logging
        self.logger = logger
        if logger is None:
            self.logger = NoLogger(config)

        # Learning rate scheduler
        epochs = config["total_timesteps"] // config["batch_size"]
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        self.total_epochs = epochs

        # Initializations
        self.config = config
        self.vecenv = vecenv
        self.epoch = 0
        self.global_step = 0
        self.last_log_step = 0
        self.last_log_time = time.time()
        self.start_time = time.time()
        self.utilization = Utilization()
        self.profile = Profile()
        self.stats = defaultdict(list)
        self._reset_validation_stats()
        self.last_stats = defaultdict(list)
        self.collision_counts = np.zeros((5151,), np.int64)
        self.expert_collision_counts = np.zeros((100,), np.int64)
        self.offroad_counts = np.zeros((100,), np.int64)
        self.stop_line_counts = np.zeros((100,), np.int64)
        self.comfort_violation_counts = np.zeros((100,), np.int64)
        self.lane_center_offset_counts = np.zeros((10000,), np.int64)
        self.acceleration_action_counts = np.zeros((7,), np.int64)
        self.steering_action_counts = np.zeros((13,), np.int64)
        self.speed_counts = np.zeros((100,), np.int64)
        self.last_table_metrics_sent_epoch = 0
        self.losses = {}
        self.policy_loss_history = deque(maxlen=250)
        self.value_loss_history = deque(maxlen=250)

        self.validation_envs = self._create_validation_envs()
        self.run_validations()

        # Dashboard
        self.model_size = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        self.print_dashboard(clear=True)

    def _reset_validation_stats(self):
        self.validation_stats = {spec["name"]: defaultdict(list) for spec in VALIDATION_SPECS}

    def _create_validation_envs(self):
        validation_envs = {}
        for spec in VALIDATION_SPECS:
            validation_envs[spec["name"]] = (
                Drive(**spec["env_kwargs"]),
                spec["max_scenario_length"],
            )

        return validation_envs

    @property
    def uptime(self):
        return time.time() - self.start_time

    @property
    def sps(self):
        if self.global_step == self.last_log_step:
            return 0

        return (self.global_step - self.last_log_step) / (time.time() - self.last_log_time)

    def accumulate_table_metric(self, key, value):
        if key == "collision_counts":
            self.collision_counts += value
            return True
        if key == "expert_collision_counts":
            self.expert_collision_counts += value
            return True
        if key == "offroad_counts":
            self.offroad_counts += value
            return True
        if key == "stop_line_counts":
            self.stop_line_counts += value
            return True
        if key == "comfort_violation_counts":
            self.comfort_violation_counts += value
            return True
        if key == "lane_center_offset_counts":
            self.lane_center_offset_counts += value
            return True
        if key == "acceleration_action_counts":
            self.acceleration_action_counts += value
            return True
        if key == "steering_action_counts":
            self.steering_action_counts += value
            return True
        if key == "speed_counts":
            self.speed_counts += value
            return True
        return False

    def record_env_infos(self, info):
        for i in info:
            for k, v in pufferlib.unroll_nested_dict(i):
                if self.accumulate_table_metric(k, v):
                    continue
                elif isinstance(v, (list, tuple)):
                    self.stats[k].extend(v)
                else:
                    self.stats[k].append(v)

    def evaluate(self):
        if hasattr(self.vecenv, "collect"):
            return self.vecenv.collect(self)
        profile = self.profile
        epoch = self.epoch
        profile("eval", epoch)
        profile("eval_misc", epoch, nest=True)

        config = self.config
        device = config["device"]

        self.full_rows = 0
        while self.full_rows < self.segments:
            profile("env", epoch)
            o, r, d, t, info, env_id, mask = self.vecenv.recv()

            profile("eval_misc", epoch)
            env_id = slice(env_id[0], env_id[-1] + 1)

            self.global_step += int(mask.sum())

            profile("eval_copy", epoch)
            o = torch.as_tensor(o)
            o_device = o.to(device=device, dtype=self.observations.dtype)
            r = torch.as_tensor(r).to(device)  # , non_blocking=True)
            d = torch.as_tensor(d).to(device)  # , non_blocking=True)
            t = torch.as_tensor(t).to(device)  # , non_blocking=True)

            # Fast path for fully vectorized envs
            l = self.ep_lengths[env_id.start].item()
            batch_rows = slice(self.ep_indices[env_id.start].item(), 1 + self.ep_indices[env_id.stop - 1].item())

            profile("eval_forward", epoch)
            with torch.no_grad(), self.amp_context():
                state = dict(
                    reward=r,
                    done=d,
                    env_id=env_id,
                    mask=mask,
                )

                if config["use_rnn"]:
                    lstm_h = self.lstm_h[env_id.start]
                    lstm_c = self.lstm_c[env_id.start]
                    reset = (d.bool() | t.bool()).unsqueeze(-1)
                    lstm_h = lstm_h.masked_fill(reset, 0)
                    lstm_c = lstm_c.masked_fill(reset, 0)
                    self.lstm_h[env_id.start] = lstm_h
                    self.lstm_c[env_id.start] = lstm_c
                    if l == 0:
                        self.initial_lstm_h[batch_rows] = lstm_h
                        self.initial_lstm_c[batch_rows] = lstm_c
                    state["lstm_h"] = lstm_h
                    state["lstm_c"] = lstm_c

                logits, value = self.policy_eval(o_device, state)
                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                r = torch.clamp(r, -1, 1)

            profile("eval_copy", epoch)
            with torch.no_grad():
                if config["use_rnn"]:
                    self.lstm_h[env_id.start] = state["lstm_h"]
                    self.lstm_c[env_id.start] = state["lstm_c"]

                if config["cpu_offload"]:
                    self.observations[batch_rows, l] = o
                else:
                    self.observations[batch_rows, l] = o_device

                self.actions[batch_rows, l] = action
                self.logprobs[batch_rows, l] = logprob
                self.rewards[batch_rows, l] = r
                self.terminals[batch_rows, l] = d.float()
                self.truncations[batch_rows, l] = t.float()
                self.values[batch_rows, l] = value.flatten()

                # Note: We are not yet handling masks in this version
                self.ep_lengths[env_id] += 1
                if l + 1 >= config["bptt_horizon"]:
                    num_full = env_id.stop - env_id.start
                    self.ep_indices[env_id] = self.free_idx + torch.arange(num_full, device=config["device"]).int()
                    self.ep_lengths[env_id] = 0
                    self.free_idx += num_full
                    self.full_rows += num_full

                action = action.cpu().numpy()
                if isinstance(logits, torch.distributions.Normal):
                    action = np.clip(action, self.vecenv.action_space.low, self.vecenv.action_space.high)

            profile("eval_misc", epoch)
            self.record_env_infos(info)

            profile("env", epoch)
            self.vecenv.send(action)

        profile("eval_misc", epoch)
        self.free_idx = self.total_agents
        self.ep_indices = torch.arange(self.total_agents, device=device, dtype=torch.int32)
        self.ep_lengths.zero_()
        profile.end()
        return self.stats

    def load_observations(self, idx):
        """Observation rows of flat (segment, step) sample indices, on the training device."""
        if self.observation_store is not None:
            return self.observation_store.load(idx)
        flat = self.observations.reshape(-1, *self.observations.shape[2:])
        return flat[idx.to(flat.device)].to(self.config["device"], non_blocking=True)

    @record
    def train(self):
        profile = self.profile
        epoch = self.epoch
        profile("train", epoch)
        losses = defaultdict(float)
        grad_norm_steps = 0
        config = self.config
        device = config["device"]

        b0 = config["prio_beta0"]
        a = config["prio_alpha"]
        clip_coef = config["clip_coef"]
        vf_clip = config["vf_clip_coef"]
        anneal_beta = b0 + (1 - b0) * a * self.epoch / self.total_epochs
        self.ratio[:] = 1

        num_minibatches = self.total_minibatches
        if not config["use_rnn"]:
            # The advantage kernel skips boundary observations and needs a next row.
            invalid_rows = torch.logical_or(self.terminals, self.truncations)
            invalid_rows[:, -1] = True
            invalid_rows = invalid_rows.flatten()
            valid_count = invalid_rows.numel() - invalid_rows.count_nonzero()
            min_valid_count = valid_count
            if torch.distributed.is_initialized():
                min_valid_count = valid_count.clone()
                torch.distributed.all_reduce(min_valid_count, op=torch.distributed.ReduceOp.MIN)
            # One prioritized draw of the whole minibatch per optimizer step. Above max_minibatch_size it is
            # processed in micro-batches whose gradients add up to the gradient of the whole minibatch.
            sample_size = min(self.minibatch_size * self.accumulate_minibatches, min_valid_count.item())
            if sample_size == 0:
                num_minibatches = 0

        def draw_minibatch():
            """Advantages and one prioritized feed-forward minibatch from the current values/ratios."""
            advantages = torch.zeros(self.values.shape, device=device)
            advantages = compute_puff_advantage(
                self.values,
                self.rewards,
                self.terminals,
                self.truncations,
                self.ratio,
                advantages,
                config["gamma"],
                config["gae_lambda"],
                config["vtrace_rho_clip"],
                config["vtrace_c_clip"],
            )
            flat_count = self.values.numel()
            adv = advantages.abs().reshape(-1)
            prio_weights = torch.nan_to_num(adv**a, 0, 0, 0)
            prio_weights.add_(1e-6).masked_fill_(invalid_rows, 0)
            idx = pufferlib.pytorch.sample_priority_indices(prio_weights, sample_size)
            sampled_probs = prio_weights[idx] / prio_weights.sum()
            mb_prio = (valid_count * sampled_probs) ** -anneal_beta
            mb_actions = self.actions.reshape(flat_count, *self.actions.shape[2:])[idx]
            mb_logprobs = self.logprobs.reshape(flat_count)[idx]
            mb_values = self.values.reshape(flat_count)[idx]
            mb_returns = advantages.reshape(flat_count)[idx] + mb_values
            mb_advantages = advantages.reshape(flat_count)[idx]
            # Normalized over the whole minibatch, also when it is processed in micro-batches.
            mb_advantages = mb_prio * (mb_advantages - mb_advantages.mean()) / (
                mb_advantages.std(unbiased=mb_advantages.numel() > 1) + 1e-8)
            return advantages, idx, mb_actions, mb_logprobs, mb_values, mb_returns, mb_advantages

        def skip_reason(policy_loss_abs, value_loss_value):
            if len(self.policy_loss_history) < 250 or len(self.value_loss_history) < 250:
                return None
            max_outlier = 5 if epoch > self.total_epochs * 0.1 else 20
            policy_loss_max = max(self.policy_loss_history)
            value_loss_max = max(self.value_loss_history)
            if _is_loss_outlier(policy_loss_abs, policy_loss_max, max_outlier):
                return f"|policy_loss| {policy_loss_abs:.6g} > {max_outlier}x rolling max {policy_loss_max:.6g}"
            if _is_loss_outlier(value_loss_value, value_loss_max, max_outlier):
                return f"value_loss {value_loss_value:.6g} > {max_outlier}x rolling max {value_loss_max:.6g}"
            return None

        # The next minibatch depends only on values/ratios already written, not on the weights, so on
        # CUDA it is drawn while the CPU runs the optimizer step (same operations, same RNG order).
        overlap_draw = (not config["use_rnn"] and str(device).startswith("cuda")
                        and not torch.distributed.is_initialized())
        grad_norm_host = torch.empty(1, pin_memory=True) if overlap_draw else None
        drawn = None

        def optimizer_step(last):
            """Clip, step and clear the accumulated gradients. Returns the gradient norm."""
            nonlocal drawn, grad_norm_steps
            profile("learn", epoch)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config["max_grad_norm"])
            if overlap_draw and not last:
                grad_norm_host.copy_(grad_norm.reshape(1), non_blocking=True)
                clipped = torch.cuda.Event()
                clipped.record()
                drawn = draw_minibatch()
                clipped.synchronize()
                grad_norm = grad_norm_host.item()
            else:
                grad_norm = grad_norm.item()
            losses["grad_norm"] += grad_norm
            grad_norm_steps += 1
            if np.isfinite(grad_norm):
                self.optimizer.step()
            else:
                print("Gradient is not finite, skipping parameter update!")
            self.optimizer.zero_grad()

        def train_step(step, steps):
            """One optimizer step on one prioritized feed-forward minibatch, in micro-batches if it is large."""
            nonlocal drawn
            profile("train_misc", epoch, nest=True)
            if drawn is None:
                drawn = draw_minibatch()
            advantages, idx, mb_actions, mb_logprobs, mb_values, mb_returns, mb_advantages = drawn
            drawn = None
            count = idx.numel()
            # Whole-minibatch sums: policy, value, entropy and anchor losses, old/new approx KL, clip fraction, ratio.
            totals = torch.zeros(8, device=device)
            new_values = torch.empty(count, device=device)
            for start in range(0, count, self.minibatch_size):
                end = min(start + self.minibatch_size, count)
                micro_idx = idx[start:end]
                actions_in = mb_actions[start:end]

                profile("train_copy", epoch)
                mb_obs = self.load_observations(micro_idx)

                profile("train_forward", epoch)
                state = dict(action=actions_in, lstm_h=None, lstm_c=None)
                with self.amp_context():
                    logits, newvalue = self.policy(mb_obs, state)
                    actions, newlogprob, entropy = pufferlib.pytorch.sample_logits(logits, action=actions_in)

                profile("train_misc", epoch)
                old_logprobs = mb_logprobs[start:end]
                newlogprob = newlogprob.reshape(old_logprobs.shape)
                logratio = newlogprob - old_logprobs
                ratio = logratio.exp()
                self.ratio.reshape(-1)[micro_idx] = ratio.detach()

                # Losses are sums divided by the whole minibatch size: the micro-batch gradients add up to the
                # gradient of the whole minibatch's mean losses.
                adv = mb_advantages[start:end]
                pg_loss1 = -adv * ratio
                pg_loss2 = -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).sum() / count

                returns = mb_returns[start:end]
                values = mb_values[start:end]
                newvalue = newvalue.view(returns.shape)
                v_clipped = values + torch.clamp(newvalue - values, -vf_clip, vf_clip)
                v_loss_unclipped = (newvalue - returns) ** 2
                v_loss_clipped = (v_clipped - returns) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).sum() / count

                entropy_loss = entropy.sum() / count

                profile("train_anchor", epoch)
                behavior_anchor_kl_div = newlogprob.new_zeros((), dtype=torch.float32)
                if self.anchor_policy is not None:
                    with torch.no_grad(), self.amp_context():
                        regularizer_logits, _ = self.anchor_policy(mb_obs, state)
                    behavior_anchor_kl_div = sum(
                        pufferlib.pytorch.kl_div(p.float(), q.float()).sum() / count
                        for p, q in zip(regularizer_logits, logits)
                    )

                profile("train_misc", epoch)
                loss = (pg_loss + config["vf_coef"] * v_loss - config["ent_coef"] * entropy_loss
                        + 0.001 * behavior_anchor_kl_div)
                with torch.no_grad():
                    totals += torch.stack([
                        pg_loss.detach().float(), v_loss.detach().float(), entropy_loss.detach().float(),
                        behavior_anchor_kl_div.detach().float(), (-logratio).sum().float() / count,
                        ((ratio - 1) - logratio).sum().float() / count,
                        ((ratio - 1.0).abs() > config["clip_coef"]).float().sum() / count, ratio.sum().float() / count,
                    ])
                new_values[start:end] = newvalue.detach().float()

                profile("learn", epoch)
                loss.backward()

            profile("train_misc", epoch)
            (policy_loss, value_loss, entropy_value, anchor_kl, old_approx_kl, approx_kl, clipfrac,
             importance) = totals.tolist()
            reason = skip_reason(abs(policy_loss), value_loss)
            if reason is not None:
                print(f"Skipping optimizer update at epoch {self.epoch}, minibatch {step}: {reason}", flush=True)
                self.optimizer.zero_grad()
                return advantages

            # This breaks vloss clipping?
            self.values.reshape(-1)[idx] = new_values

            # Logging
            losses["policy_loss"] += policy_loss / steps
            losses["value_loss"] += value_loss / steps
            losses["behavior_anchor_kl_div"] += anchor_kl / steps
            losses["entropy"] += entropy_value / steps
            losses["old_approx_kl"] += old_approx_kl / steps
            losses["approx_kl"] += approx_kl / steps
            losses["clipfrac"] += clipfrac / steps
            losses["importance"] += importance / steps
            self.policy_loss_history.append(abs(policy_loss))
            self.value_loss_history.append(value_loss)

            optimizer_step(step + 1 == steps)
            return advantages

        # Keep the forward graph local to one minibatch. Skipped updates never run
        # backward(), so their saved activations must go out of scope before the next forward.
        def train_recurrent_minibatch(mb):
            profile("train_misc", epoch, nest=True)
            shape = self.values.shape
            advantages = torch.zeros(shape, device=device)
            advantages = compute_puff_advantage(
                self.values,
                self.rewards,
                self.terminals,
                self.truncations,
                self.ratio,
                advantages,
                config["gamma"],
                config["gae_lambda"],
                config["vtrace_rho_clip"],
                config["vtrace_c_clip"],
            )

            profile("train_copy", epoch)
            adv = advantages.abs().sum(axis=1)
            prio_weights = torch.nan_to_num(adv**a, 0, 0, 0)
            prio_probs = (prio_weights + 1e-6) / (prio_weights.sum() + 1e-6)
            idx = pufferlib.pytorch.sample_priority_indices(prio_probs, self.minibatch_segments)
            mb_prio = (self.segments * prio_probs[idx, None]) ** -anneal_beta
            mb_obs = self.observations[idx]
            mb_actions = self.actions[idx]
            mb_logprobs = self.logprobs[idx]
            mb_terminals = self.terminals[idx]
            mb_truncations = self.truncations[idx]
            mb_values = self.values[idx]
            mb_returns = advantages[idx] + mb_values
            mb_advantages = advantages[idx]

            profile("train_forward", epoch)
            state = dict(
                action=mb_actions,
                lstm_h=self.initial_lstm_h[idx].unsqueeze(0),
                lstm_c=self.initial_lstm_c[idx].unsqueeze(0),
                terminals=mb_terminals,
                truncations=mb_truncations,
            )

            with self.amp_context():
                logits, newvalue = self.policy(mb_obs, state)
                actions, newlogprob, entropy = pufferlib.pytorch.sample_logits(logits, action=mb_actions)

            profile("train_misc", epoch)
            newlogprob = newlogprob.reshape(mb_logprobs.shape)
            logratio = newlogprob - mb_logprobs
            ratio = logratio.exp()
            self.ratio[idx] = ratio.detach()

            with torch.no_grad():
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfrac = ((ratio - 1.0).abs() > config["clip_coef"]).float().mean()

            adv = mb_advantages
            adv = mb_prio * (adv - adv.mean()) / (adv.std(unbiased=adv.numel() > 1) + 1e-8)

            # Losses
            pg_loss1 = -adv * ratio
            pg_loss2 = -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            newvalue = newvalue.view(mb_returns.shape)
            v_clipped = mb_values + torch.clamp(newvalue - mb_values, -vf_clip, vf_clip)
            v_loss_unclipped = (newvalue - mb_returns) ** 2
            v_loss_clipped = (v_clipped - mb_returns) ** 2
            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

            entropy_loss = entropy.mean()

            policy_loss_abs = abs(pg_loss.item())
            value_loss_value = v_loss.item()
            reason = skip_reason(policy_loss_abs, value_loss_value)
            if reason is not None:
                print(f"Skipping optimizer update at epoch {self.epoch}, minibatch {mb}: {reason}", flush=True)
                self.optimizer.zero_grad()
                return advantages

            profile("train_anchor", epoch)
            behavior_anchor_kl_div = newlogprob.new_zeros((), dtype=torch.float32)
            if self.anchor_policy is not None:
                with torch.no_grad(), self.amp_context():
                    regularizer_logits, _ = self.anchor_policy(mb_obs, state)
                behavior_anchor_kl_div = sum(
                    pufferlib.pytorch.kl_div(p.float(), q.float()).mean()
                    for p, q in zip(regularizer_logits, logits)
                )

            profile("train_misc", epoch)
            loss = pg_loss + config["vf_coef"] * v_loss - config["ent_coef"] * entropy_loss + 0.001 * behavior_anchor_kl_div

            # This breaks vloss clipping?
            self.values[idx] = newvalue.detach().float()

            # Logging
            profile("train_misc", epoch)
            losses["policy_loss"] += pg_loss.item() / self.total_minibatches
            losses["value_loss"] += v_loss.item() / self.total_minibatches
            losses["behavior_anchor_kl_div"] += behavior_anchor_kl_div.item() / self.total_minibatches
            losses["entropy"] += entropy_loss.item() / self.total_minibatches
            losses["old_approx_kl"] += old_approx_kl.item() / self.total_minibatches
            losses["approx_kl"] += approx_kl.item() / self.total_minibatches
            losses["clipfrac"] += clipfrac.item() / self.total_minibatches
            losses["importance"] += ratio.mean().item() / self.total_minibatches
            self.policy_loss_history.append(policy_loss_abs)
            self.value_loss_history.append(value_loss_value)

            # Learn on accumulated minibatches
            profile("learn", epoch)
            loss.backward()
            if (mb + 1) % self.accumulate_minibatches == 0:
                optimizer_step(True)

            return advantages

        if config["use_rnn"]:
            for mb in range(num_minibatches):
                advantages = train_recurrent_minibatch(mb)
        else:
            steps = num_minibatches // self.accumulate_minibatches
            for step in range(steps):
                advantages = train_step(step, steps)
            num_minibatches = steps

        # Reprioritize experience
        profile("train_misc", epoch)
        if grad_norm_steps > 0:
            losses["grad_norm"] /= grad_norm_steps
        if config["anneal_lr"] and grad_norm_steps > 0:
            self.scheduler.step()

        if num_minibatches:
            y_pred = self.values.flatten()
            y_true = advantages.flatten() + y_pred
            var_y = y_true.var()
            explained_var = torch.nan if var_y == 0 else 1 - (y_true - y_pred).var() / var_y
            losses["explained_variance"] = float(explained_var)

        profile.end()
        logs = None
        self.epoch += 1
        done_training = self.global_step >= config["total_timesteps"]
        if done_training or self.global_step == 0 or time.time() > self.last_log_time + 0.25:
            logs = self.mean_and_log()
            self.losses = losses
            self.print_dashboard()
            self.stats = defaultdict(list)
            self._reset_validation_stats()
            self.last_log_time = time.time()
            self.last_log_step = self.global_step
            profile.clear()

        if self.epoch % config["validation_interval"] == 0 or done_training:
            self.run_validations()

        if self.epoch % config["checkpoint_interval"] == 0 or done_training:
            self.save_checkpoint()
            self.msg = f"Checkpoint saved at update {self.epoch}"

        if self.render and self.epoch % self.render_interval == 0:
            run_id = self.logger.run_id
            model_dir = os.path.join(self.config["data_dir"], f"{self.config['env']}_{run_id}")

            if os.path.exists(model_dir):
                model_files = glob.glob(os.path.join(model_dir, "model_*.pt"))
                if model_files:
                    # Take the latest checkpoint
                    latest_cpt = max(model_files, key=os.path.getctime)
                    bin_path = f"{model_dir}.bin"

                    # Export to .bin for rendering with raylib
                    try:
                        export_args = {"env_name": self.config["env"], "load_model_path": latest_cpt, **self.config}

                        export(
                            args=export_args,
                            env_name=self.config["env"],
                            vecenv=self.vecenv,
                            policy=self.uncompiled_policy,
                            path=bin_path,
                            silent=True,
                        )

                    except Exception as e:
                        print(f"Failed to export model weights: {e}")
                        return logs

                    # Now call the C rendering function
                    try:
                        # Create output directory for videos
                        video_output_dir = os.path.join(model_dir, "videos")
                        os.makedirs(video_output_dir, exist_ok=True)

                        # Copy the binary weights to the expected location
                        expected_weights_path = "resources/drive/puffer_drive_weights.bin"
                        os.makedirs(os.path.dirname(expected_weights_path), exist_ok=True)
                        shutil.copy2(bin_path, expected_weights_path)

                        # TODO: Fix memory leaks so that this is not needed
                        # Suppress AddressSanitizer exit code (temp)
                        env = os.environ.copy()
                        env["ASAN_OPTIONS"] = "exitcode=0"

                        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24", "./visualize"]

                        # Add render configurations
                        if config["show_grid"]:
                            cmd.append("--show-grid")
                        if config["obs_only"]:
                            cmd.append("--obs-only")
                        if config["show_lasers"]:
                            cmd.append("--lasers")
                        if config["show_human_logs"]:
                            cmd.append("--log-trajectories")

                        if self.vecenv.driver_env.control_non_vehicles:
                            cmd.append("--control-non-vehicles")
                        if self.vecenv.driver_env.goal_radius is not None:
                            cmd.extend(["--goal-radius", str(self.vecenv.driver_env.goal_radius)])
                        if self.vecenv.driver_env.init_steps > 0:
                            cmd.extend(["--init-steps", str(self.vecenv.driver_env.init_steps)])
                        if config["render_map"] is not None:
                            map_path = config["render_map"]
                            if os.path.exists(map_path):
                                cmd.extend(["--map-name", map_path])

                        # Specify output paths for videos
                        cmd.extend(["--output-topdown", "resources/drive/output_topdown.mp4"])
                        cmd.extend(["--output-agent", "resources/drive/output_agent.mp4"])

                        env_cfg = getattr(self, "vecenv", None)
                        env_cfg = getattr(env_cfg, "driver_env", None)
                        if env_cfg is not None:
                            if getattr(env_cfg, "control_all_agents", False):
                                cmd.append("--pure-self-play")
                            n_policy = getattr(env_cfg, "num_policy_controlled_agents", -1)
                            try:
                                n_policy = int(n_policy)
                            except (TypeError, ValueError):
                                n_policy = -1
                            if n_policy > 0:
                                cmd += ["--num-policy-controlled-agents", str(n_policy)]
                            if getattr(env_cfg, "deterministic_agent_selection", False):
                                cmd.append("--deterministic-selection")
                            if getattr(env_cfg, "num_maps", False):
                                cmd.extend(["--num-maps", str(env_cfg.num_maps)])
                            if getattr(env_cfg, "scenario_length", None):
                                cmd.extend(["--scenario-length", str(env_cfg.scenario_length)])

                        # Call C code that runs eval_gif() in subprocess
                        result = subprocess.run(
                            cmd, cwd=os.getcwd(), capture_output=True, text=True, timeout=120, env=env
                        )

                        vids_exist = os.path.exists("resources/drive/output_topdown.mp4") and os.path.exists(
                            "resources/drive/output_agent.mp4"
                        )

                        if result.returncode == 0 or (result.returncode == 1 and vids_exist):
                            # Move both generated videos to the model directory
                            videos = [
                                ("resources/drive/output_topdown.mp4", f"epoch_{self.epoch:06d}_topdown.mp4"),
                                ("resources/drive/output_agent.mp4", f"epoch_{self.epoch:06d}_agent.mp4"),
                            ]

                            for source_vid, target_filename in videos:
                                if os.path.exists(source_vid):
                                    target_gif = os.path.join(video_output_dir, target_filename)
                                    shutil.move(source_vid, target_gif)

                                    # Log to wandb if available
                                    if hasattr(self.logger, "wandb") and self.logger.wandb:
                                        import wandb

                                        view_type = "world_state" if "topdown" in target_filename else "agent_view"
                                        self.logger.wandb.log(
                                            {f"render/{view_type}": wandb.Video(target_gif, format="mp4")},
                                            step=self.global_step,
                                        )

                                else:
                                    print(f"Video generation completed but {source_vid} not found")

                        else:
                            print(f"C rendering failed with exit code {result.returncode}: {result.stderr}")

                    except subprocess.TimeoutExpired:
                        print("C rendering timed out")
                    except Exception as e:
                        print(f"Failed to generate GIF: {e}")

                    finally:
                        # Clean up bin weights file
                        if os.path.exists(expected_weights_path):
                            os.remove(expected_weights_path)

        return logs

    def is_grad_finite(self):
        for param in self.policy.parameters():
            if param.grad is not None and not param.grad.isfinite().all().item():
                return False
        return True

    def _mean_stats(self, stats):
        for k in list(stats.keys()):
            v = stats[k]
            try:
                v = np.sum(v) if k in ("priority_violations", "traffic_light_violations") else np.mean(v)
            except:
                del stats[k]
                continue

            stats[k] = v

    def mean_and_log(self):
        config = self.config
        self._mean_stats(self.stats)
        for stats in self.validation_stats.values():
            self._mean_stats(stats)

        validation_logs = {}
        for name, stats in self.validation_stats.items():
            validation_logs.update({f"{name}/{k}": v for k, v in stats.items()})
        device = config["device"]
        agent_steps = int(dist_sum(self.global_step, device))
        logs = {
            "SPS": dist_sum(self.sps, device),
            "agent_steps": agent_steps,
            "uptime": time.time() - self.start_time,
            "epoch": int(dist_sum(self.epoch, device)),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            **{f"environment/{k}": v for k, v in self.stats.items()},
            **validation_logs,
            **{f"losses/{k}": v for k, v in self.losses.items()},
            **{f"performance/{k}": v["elapsed"] for k, v in self.profile},
            # **{f'environment/{k}': dist_mean(v, device) for k, v in self.stats.items()},
            # **{f'losses/{k}': dist_mean(v, device) for k, v in self.losses.items()},
            # **{f'performance/{k}': dist_sum(v['elapsed'], device) for k, v in self.profile},
        }

        if self.epoch - self.last_table_metrics_sent_epoch >= config["table_metrics_interval"]:
            logs["collision_counts"] = self.create_collision_counts_table()
            logs["expert_collision_counts"] = self.create_expert_collision_counts_table()
            logs["offroad_counts"] = self.create_offroad_counts_table()
            logs["stop_line_counts"] = self.create_stop_line_counts_table()
            logs["comfort_violation_counts"] = self.create_comfort_violation_counts_table()
            logs["lane_center_offset_counts"] = self.create_lane_center_offset_counts_table()
            logs["acceleration_action_counts"] = self.create_acceleration_action_counts_table()
            logs["steering_action_counts"] = self.create_steering_action_counts_table()
            logs["speed_counts"] = self.create_speed_counts_table()
            self.last_table_metrics_sent_epoch = self.epoch

        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                self.logger.log(logs, agent_steps)
                return logs
            else:
                return None

        self.logger.log(logs, agent_steps)
        return logs

    def create_collision_counts_table(self):
        data = []
        i = 0
        for coef1 in range(0, 101):
            for coef2 in range(coef1, 101):
                data.append([coef1/100, coef2/100, self.collision_counts[i]])
                i += 1
        self.collision_counts[:] = 0

        return wandb.Table(data=data, columns=["collision_coef1", "collision_coef2", "n"], log_mode="MUTABLE")

    def create_expert_collision_counts_table(self):
        data = []
        for coef_bin in range(100):
            data.append([coef_bin / 100, self.expert_collision_counts[coef_bin]])
        self.expert_collision_counts[:] = 0

        return wandb.Table(data=data, columns=["collision_coefficient", "n"], log_mode="MUTABLE")

    def create_offroad_counts_table(self):
        data = []
        for coef_bin in range(100):
            data.append([coef_bin / 100, self.offroad_counts[coef_bin]])
        self.offroad_counts[:] = 0

        return wandb.Table(data=data, columns=["offroad_coefficient", "n"], log_mode="MUTABLE")

    def create_stop_line_counts_table(self):
        data = []
        for coef_bin in range(100):
            data.append([coef_bin / 100, self.stop_line_counts[coef_bin]])
        self.stop_line_counts[:] = 0

        return wandb.Table(data=data, columns=["stop_line_coefficient", "n"], log_mode="MUTABLE")

    def create_comfort_violation_counts_table(self):
        data = []
        for coef_bin in range(100):
            data.append([coef_bin / 10000, self.comfort_violation_counts[coef_bin]])
        self.comfort_violation_counts[:] = 0

        return wandb.Table(data=data, columns=["comfort_coefficient", "n"], log_mode="MUTABLE")

    def create_lane_center_offset_counts_table(self):
        data = []
        i = 0
        for lateral_offset_bin in range(100):
            lateral_offset = -2.0 + lateral_offset_bin * 4.0 / 100
            for lane_center_bias_bin in range(100):
                lane_center_bias = -0.3 + lane_center_bias_bin * 0.6 / 100
                data.append([lateral_offset, lane_center_bias, self.lane_center_offset_counts[i]])
                i += 1
        self.lane_center_offset_counts[:] = 0

        return wandb.Table(data=data, columns=["lateral_offset", "lane_center_bias", "n"], log_mode="MUTABLE")

    def create_acceleration_action_counts_table(self):
        data = []
        for action, acceleration in enumerate(DRIVE_CLASSIC_ACCELERATION_VALUES):
            data.append([action, acceleration, self.acceleration_action_counts[action]])
        self.acceleration_action_counts[:] = 0

        return wandb.Table(data=data, columns=["action", "acceleration", "n"], log_mode="MUTABLE")

    def create_steering_action_counts_table(self):
        data = []
        for action, steering in enumerate(DRIVE_CLASSIC_STEERING_VALUES):
            data.append([action, steering, self.steering_action_counts[action]])
        self.steering_action_counts[:] = 0

        return wandb.Table(data=data, columns=["action", "steering", "n"], log_mode="MUTABLE")

    def create_speed_counts_table(self):
        data = []
        for speed_bin in range(100):
            data.append([speed_bin / 100, self.speed_counts[speed_bin]])
        self.speed_counts[:] = 0

        return wandb.Table(data=data, columns=["speed_fraction", "n"], log_mode="MUTABLE")

    def close(self):
        self.vecenv.close()
        self.utilization.stop()
        model_path = self.save_checkpoint()
        run_id = self.logger.run_id
        path = os.path.join(self.config["data_dir"], f"{self.config['env']}_{run_id}.pt")
        shutil.copy(model_path, path)
        return path

    def save_checkpoint(self):
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        run_id = self.logger.run_id
        path = os.path.join(self.config["data_dir"], f"{self.config['env']}_{run_id}")
        if not os.path.exists(path):
            os.makedirs(path)

        model_name = f"model_{self.config['env']}_{self.epoch:06d}.pt"
        model_path = os.path.join(path, model_name)
        if os.path.exists(model_path):
            return model_path

        torch.save(self.uncompiled_policy.state_dict(), model_path)

        state = {
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "agent_step": self.global_step,
            "update": self.epoch,
            "model_name": model_name,
            "run_id": run_id,
        }
        state_path = os.path.join(path, "trainer_state.pt")
        torch.save(state, state_path + ".tmp")
        os.rename(state_path + ".tmp", state_path)
        return model_path

    @torch.no_grad()
    def run_validations(self):
        for name in self.validation_envs:
            env, max_scenario_length = self.validation_envs[name]
            self._run_validation_env(env, self.validation_stats[name], max_scenario_length)

    def _run_validation_env(self, env, stats, max_scenario_length):
        observations, _ = env.reset()
        num_agents = observations.shape[0]

        device = self.config["device"]

        if self.config["use_rnn"]:
            state = dict(
                lstm_h=torch.zeros(num_agents, self.policy.hidden_size, device=device),
                lstm_c=torch.zeros(num_agents, self.policy.hidden_size, device=device),
            )
        else:
            state = None

        for _ in range(max_scenario_length):
            with self.amp_context():
                logits, _value = self.policy_eval(torch.as_tensor(observations).to(device), state)
            actions = torch.stack([l.argmax(dim=-1) for l in logits], dim=-1)
            observations, _rewards, _terminals, _truncations, info = env.step(actions.cpu())

            for i in info:
                for k, v in pufferlib.unroll_nested_dict(i):
                    if k in TABLE_METRIC_KEYS:
                        continue
                    elif isinstance(v, (list, tuple)):
                        stats[k].extend(v)
                    else:
                        stats[k].append(v)

    def print_dashboard(self, clear=False, idx=[0], c1="[cyan]", c2="[white]", b1="[bright_cyan]", b2="[bright_white]"):
        config = self.config
        sps = dist_sum(self.sps, config["device"])
        agent_steps = dist_sum(self.global_step, config["device"])
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        profile = self.profile
        console = Console()
        dashboard = Table(box=rich.box.ROUNDED, expand=True, show_header=False, border_style="bright_cyan")
        table = Table(box=None, expand=True, show_header=False)
        dashboard.add_row(table)

        table.add_column(justify="left", width=30)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=13)
        table.add_column(justify="right", width=13)

        table.add_row(
            f"{b1}PufferLib {b2}3.0 {idx[0] * ' '}:blowfish:",
            f"{c1}CPU: {b2}{np.mean(self.utilization.cpu_util):.1f}{c2}%",
            f"{c1}GPU: {b2}{np.mean(self.utilization.gpu_util):.1f}{c2}%",
            f"{c1}DRAM: {b2}{np.mean(self.utilization.cpu_mem):.1f}{c2}%",
            f"{c1}VRAM: {b2}{np.mean(self.utilization.gpu_mem):.1f}{c2}%",
        )
        idx[0] = (idx[0] - 1) % 10

        s = Table(box=None, expand=True)
        remaining = "A hair past a freckle"
        if sps != 0:
            remaining = duration((config["total_timesteps"] - agent_steps) / sps, b2, c2)

        s.add_column(f"{c1}Summary", justify="left", vertical="top", width=10)
        s.add_column(f"{c1}Value", justify="right", vertical="top", width=14)
        s.add_row(f"{c2}Env", f"{b2}{config['env']}")
        s.add_row(f"{c2}Params", abbreviate(self.model_size, b2, c2))
        s.add_row(f"{c2}Steps", abbreviate(agent_steps, b2, c2))
        s.add_row(f"{c2}SPS", abbreviate(sps, b2, c2))
        s.add_row(f"{c2}Epoch", f"{b2}{self.epoch}")
        s.add_row(f"{c2}Uptime", duration(self.uptime, b2, c2))
        s.add_row(f"{c2}Remaining", remaining)

        delta = profile.eval["buffer"] + profile.train["buffer"]
        p = Table(box=None, expand=True, show_header=False)
        p.add_column(f"{c1}Performance", justify="left", width=10)
        p.add_column(f"{c1}Time", justify="right", width=8)
        p.add_column(f"{c1}%", justify="right", width=4)
        p.add_row(*fmt_perf("Evaluate", b1, delta, profile.eval, b2, c2))
        p.add_row(*fmt_perf("  Forward", c2, delta, profile.eval_forward, b2, c2))
        p.add_row(*fmt_perf("  Env", c2, delta, profile.env, b2, c2))
        p.add_row(*fmt_perf("  Copy", c2, delta, profile.eval_copy, b2, c2))
        p.add_row(*fmt_perf("  Misc", c2, delta, profile.eval_misc, b2, c2))
        p.add_row(*fmt_perf("Train", b1, delta, profile.train, b2, c2))
        p.add_row(*fmt_perf("  Forward", c2, delta, profile.train_forward, b2, c2))
        p.add_row(*fmt_perf("  Learn", c2, delta, profile.learn, b2, c2))
        p.add_row(*fmt_perf("  Copy", c2, delta, profile.train_copy, b2, c2))
        p.add_row(*fmt_perf("  Anchor", c2, delta, profile.train_anchor, b2, c2))
        p.add_row(*fmt_perf("  Misc", c2, delta, profile.train_misc, b2, c2))

        l = Table(
            box=None,
            expand=True,
        )
        l.add_column(f"{c1}Losses", justify="left", width=16)
        l.add_column(f"{c1}Value", justify="right", width=8)
        for metric, value in self.losses.items():
            l.add_row(f"{c2}{metric}", f"{b2}{value:.3f}")

        monitor = Table(box=None, expand=True, pad_edge=False)
        monitor.add_row(s, p, l)
        dashboard.add_row(monitor)

        table = Table(box=None, expand=True, pad_edge=False)
        dashboard.add_row(table)
        left = Table(box=None, expand=True)
        right = Table(box=None, expand=True)
        table.add_row(left, right)
        left.add_column(f"{c1}User Stats", justify="left", width=20)
        left.add_column(f"{c1}Value", justify="right", width=10)
        right.add_column(f"{c1}User Stats", justify="left", width=20)
        right.add_column(f"{c1}Value", justify="right", width=10)
        i = 0

        if self.stats:
            self.last_stats = self.stats

        for metric, value in (self.stats or self.last_stats).items():
            try:  # Discard non-numeric values
                int(value)
            except:
                continue

            u = left if i % 2 == 0 else right
            u.add_row(f"{c2}{metric}", f"{b2}{value:.3f}")
            i += 1
            if i == 30:
                break

        if clear:
            console.clear()

        with console.capture() as capture:
            console.print(dashboard)

        print("\033[0;0H" + capture.get())


def compute_puff_advantage(
    values, rewards, terminals, truncations, ratio, advantages, gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip
):
    if not values.is_cuda:
        raise RuntimeError("PufferLib advantage requires CUDA tensors")
    torch.ops.pufferlib.compute_puff_advantage(
        values, rewards, terminals, truncations, ratio, advantages, gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip
    )
    return advantages


def abbreviate(num, b2, c2):
    if num < 1e3:
        return str(num)
    elif num < 1e6:
        return f"{num / 1e3:.1f}K"
    elif num < 1e9:
        return f"{num / 1e6:.1f}M"
    elif num < 1e12:
        return f"{num / 1e9:.1f}B"
    else:
        return f"{num / 1e12:.2f}T"


def duration(seconds, b2, c2):
    if seconds < 0:
        return f"{b2}0{c2}s"
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{b2}{h}{c2}h {b2}{m}{c2}m {b2}{s}{c2}s" if h else f"{b2}{m}{c2}m {b2}{s}{c2}s" if m else f"{b2}{s}{c2}s"


def fmt_perf(name, color, delta_ref, prof, b2, c2):
    percent = 0 if delta_ref == 0 else int(100 * prof["buffer"] / delta_ref - 1e-5)
    return f"{color}{name}", duration(prof["elapsed"], b2, c2), f"{b2}{percent:2d}{c2}%"


def dist_sum(value, device):
    if not torch.distributed.is_initialized():
        return value

    tensor = torch.tensor(value, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor.item()


def dist_mean(value, device):
    if not torch.distributed.is_initialized():
        return value

    return dist_sum(value, device) / torch.distributed.get_world_size()


class Profile:
    def __init__(self, frequency=5):
        self.profiles = defaultdict(lambda: defaultdict(float))
        self.frequency = frequency
        self.stack = []

    def __iter__(self):
        return iter(self.profiles.items())

    def __getattr__(self, name):
        return self.profiles[name]

    def __call__(self, name, epoch, nest=False):
        if epoch % self.frequency != 0:
            return

        # if torch.cuda.is_available():
        #    torch.cuda.synchronize()

        tick = time.time()
        if len(self.stack) != 0 and not nest:
            self.pop(tick)

        self.stack.append(name)
        self.profiles[name]["start"] = tick

    def pop(self, end):
        profile = self.profiles[self.stack.pop()]
        delta = end - profile["start"]
        profile["elapsed"] += delta
        profile["delta"] += delta

    def end(self):
        # if torch.cuda.is_available():
        #    torch.cuda.synchronize()

        end = time.time()
        for i in range(len(self.stack)):
            self.pop(end)

    def clear(self):
        for prof in self.profiles.values():
            if prof["delta"] > 0:
                prof["buffer"] = prof["delta"]
                prof["delta"] = 0


class Utilization(Thread):
    def __init__(self, delay=1, maxlen=20):
        super().__init__()
        self.cpu_mem = deque([0], maxlen=maxlen)
        self.cpu_util = deque([0], maxlen=maxlen)
        self.gpu_util = deque([0], maxlen=maxlen)
        self.gpu_mem = deque([0], maxlen=maxlen)
        self.stopped = False
        self.delay = delay
        self.start()

    def run(self):
        while not self.stopped:
            self.cpu_util.append(100 * psutil.cpu_percent() / psutil.cpu_count())
            mem = psutil.virtual_memory()
            self.cpu_mem.append(100 * mem.active / mem.total)
            if torch.cuda.is_available():
                # Monitoring in distributed crashes nvml
                if torch.distributed.is_initialized():
                    time.sleep(self.delay)
                    continue

                self.gpu_util.append(torch.cuda.utilization())
                free, total = torch.cuda.mem_get_info()
                self.gpu_mem.append(100 * (total - free) / total)
            else:
                self.gpu_util.append(0)
                self.gpu_mem.append(0)

            time.sleep(self.delay)

    def stop(self):
        self.stopped = True


def downsample(arr, m):
    if len(arr) < m:
        return arr

    if m == 0:
        return [arr[-1]]

    orig_arr = arr
    last = arr[-1]
    arr = arr[:-1]
    arr = np.array(arr)
    n = len(arr)
    n = (n // m) * m
    arr = arr[-n:]
    downsampled = arr.reshape(m, -1).mean(axis=1)
    return np.concatenate([downsampled, [last]])


class NoLogger:
    def __init__(self, args):
        self.run_id = str(int(100 * time.time()))

    def log(self, logs, step):
        pass

    def close(self, model_path):
        pass


class NeptuneLogger:
    def __init__(self, args, load_id=None, mode="async"):
        import neptune as nept

        neptune_name = args["neptune_name"]
        neptune_project = args["neptune_project"]
        neptune = nept.init_run(
            project=f"{neptune_name}/{neptune_project}",
            capture_hardware_metrics=False,
            capture_stdout=False,
            capture_stderr=False,
            capture_traceback=False,
            with_id=load_id,
            mode=mode,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.run_id = neptune._sys_id
        self.neptune = neptune
        for k, v in pufferlib.unroll_nested_dict(args):
            neptune[k].append(v)

    def log(self, logs, step):
        for k, v in logs.items():
            self.neptune[k].append(v, step=step)

    def close(self, model_path):
        self.neptune["model"].track_files(model_path)
        self.neptune.stop()

    def download(self):
        self.neptune["model"].download(destination="artifacts")
        return f"artifacts/{self.run_id}.pt"


class WandbLogger:
    def __init__(self, args, load_id=None, resume="allow"):
        import wandb

        wandb.init(
            id=load_id or wandb.util.generate_id(),
            project=args["wandb_project"],
            group=args["wandb_group"],
            allow_val_change=True,
            save_code=False,
            resume=resume,
            config=args,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.wandb = wandb
        self.run_id = wandb.run.id

    def log(self, logs, step):
        self.wandb.log(logs, step=step)

    def close(self, model_path):
        artifact = self.wandb.Artifact(self.run_id, type="model")
        artifact.add_file(model_path)
        self.wandb.run.log_artifact(artifact)
        self.wandb.finish()

    def download(self):
        artifact = self.wandb.use_artifact(f"{self.run_id}:latest")
        data_dir = artifact.download()
        model_file = max(os.listdir(data_dir))
        return f"{data_dir}/{model_file}"


def train(env_name, args=None, vecenv=None, policy=None, logger=None):
    args = args or load_config(env_name)

    # Assume TorchRun DDP is used if LOCAL_RANK is set
    if "LOCAL_RANK" in os.environ:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        print("World size", world_size)
        master_addr = os.environ.get("MASTER_ADDR", "localhost")
        master_port = os.environ.get("MASTER_PORT", "29500")
        local_rank = int(os.environ["LOCAL_RANK"])
        print(f"rank: {local_rank}, MASTER_ADDR={master_addr}, MASTER_PORT={master_port}")
        torch.cuda.set_device(local_rank)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)

    require_cuda_advantage(args["train"]["device"])
    print("PufferLib advantage kernel: CUDA", flush=True)
    if args["neptune"]:
        logger = NeptuneLogger(args)
    elif args["wandb"]:
        logger = WandbLogger(args)
    else:
        logger = NoLogger(args)

    args["env"]["artifact_dir"] = f"/tmp/puffer_drive_{logger.run_id}"

    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv, env_name)
    anchor_policy = load_anchor_policy(args, vecenv)

    if "LOCAL_RANK" in os.environ:
        args["train"]["device"] = torch.cuda.current_device()
        torch.distributed.init_process_group(backend="nccl", world_size=world_size)
        policy = policy.to(local_rank)
        model = torch.nn.parallel.DistributedDataParallel(policy, device_ids=[local_rank], output_device=local_rank)
        if hasattr(policy, "lstm"):
            # model.lstm = policy.lstm
            model.hidden_size = policy.hidden_size

        model.forward_eval = policy.forward_eval
        policy = model.to(local_rank)

    train_config = dict(**args["train"], env=env_name)
    pufferl = PuffeRL(train_config, vecenv, policy, logger, anchor_policy)

    all_logs = []
    while pufferl.global_step < train_config["total_timesteps"]:
        if train_config["device"] == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        pufferl.evaluate()
        if train_config["device"] == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        logs = pufferl.train()

        if logs is not None:
            if pufferl.global_step > 0.20 * train_config["total_timesteps"]:
                all_logs.append(logs)

    # Final eval. You can reset the env here, but depending on
    # your env, this can skew data (i.e. you only collect the shortest
    # rollouts within a fixed number of epochs)
    i = 0
    stats = {}
    while i < 32 or not stats:
        stats = pufferl.evaluate()
        i += 1

    logs = pufferl.mean_and_log()
    if logs is not None:
        all_logs.append(logs)

    pufferl.print_dashboard()
    model_path = pufferl.close()
    pufferl.logger.close(model_path)
    return all_logs


def _validation_map_count(map_dir):
    if not os.path.isdir(map_dir):
        raise pufferlib.APIUsageError(f"Evaluation map directory does not exist: {map_dir}")

    map_names = sorted(name for name in os.listdir(map_dir) if name.endswith(".bin"))
    if not map_names:
        raise pufferlib.APIUsageError(f"No .bin scenarios found in evaluation map directory: {map_dir}")

    expected_names = [f"map_{i:03d}.bin" for i in range(len(map_names))]
    if map_names != expected_names:
        raise pufferlib.APIUsageError(
            f"Evaluation scenarios in {map_dir} must be named contiguously "
            f"from map_000.bin through map_{len(map_names) - 1:03d}.bin"
        )

    missing_targets = [name for name in map_names if not os.path.isfile(os.path.join(map_dir, name))]
    if missing_targets:
        raise pufferlib.APIUsageError(
            f"Evaluation map is missing or is a broken symlink: {os.path.join(map_dir, missing_targets[0])}"
        )

    return len(map_names)


def eval(env_name, args=None, vecenv=None, policy=None):
    args = args or load_config(env_name)
    if policy is None and not args["load_model_path"]:
        raise pufferlib.APIUsageError("eval requires --load-model-path pointing to a policy checkpoint")

    validation_spec = next(spec for spec in VALIDATION_SPECS if spec["name"] == args["eval_set"])
    map_dir = args["eval_map_dir"] or validation_spec["env_kwargs"]["map_dir"]
    map_dir = os.path.normpath(os.path.expandvars(os.path.expanduser(map_dir)))
    scenario_count = _validation_map_count(map_dir)

    validation_kwargs = dict(args["env"])
    validation_kwargs.update(validation_spec["env_kwargs"])
    validation_kwargs.update(
        map_dir=map_dir,
        num_maps=scenario_count,
        # binding.shared stops once num_agents is reached. This upper bound
        # ensures every map is opened even if a custom directory has maps
        # with more than one policy-controlled agent.
        num_agents=scenario_count * agents_per_generated_map,
        report_interval=1,
        artifact_dir="/tmp/puffer_drive_eval",
        replay_everything=True
    )

    owns_env = vecenv is None
    validation_env = vecenv or Drive(**validation_kwargs)
    device = args["train"]["device"]
    metric_keys = ("completion_rate", "collision_rate", "offroad_rate", "priority_violations", "traffic_light_violations", "avg_distance_driven_per_agent")
    metric_log = None

    try:
        policy = policy or load_policy(args, validation_env, env_name)
        policy.eval()
        observations, _ = validation_env.reset()
        num_agents = observations.shape[0]

        state = None
        if args["train"]["use_rnn"]:
            state = dict(
                lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
            )

        with torch.inference_mode():
            for _ in range(validation_spec["max_scenario_length"]):
                logits, _value = policy.forward_eval(torch.as_tensor(observations).to(device), state)
                actions = torch.stack([l.argmax(dim=-1) for l in logits], dim=-1)
                actions = actions.cpu().numpy()
                if isinstance(logits, torch.distributions.Normal):
                    actions = np.clip(actions, validation_env.action_space.low, validation_env.action_space.high)

                observations, _rewards, _terminals, _truncations, info = validation_env.step(actions)
                for item in info:
                    if all(key in item for key in metric_keys):
                        if metric_log is not None:
                            raise RuntimeError("Evaluation produced more than one aggregate scenario log")
                        metric_log = item

        if metric_log is None:
            raise RuntimeError("Evaluation finished without producing scenario metrics")

        metrics = {key: float(metric_log[key]) for key in metric_keys}
        print(f"Evaluated {scenario_count} scenarios from {map_dir}")
        print(f"Completion rate: {metrics['completion_rate']:.2%}")
        print(f"Collision rate: {metrics['collision_rate']:.2%}")
        print(f"Offroad rate: {metrics['offroad_rate']:.2%}")
        print(f"Priority violations: {metrics['priority_violations']:.0f}")
        print(f"Traffic light violations: {metrics['traffic_light_violations']:.0f}")
        print(f"Average distance driven per agent: {metrics['avg_distance_driven_per_agent']:.1f} m")
        return metrics
    finally:
        if owns_env:
            validation_env.close()


def sweep(args=None, env_name=None):
    args = args or load_config(env_name)
    if not args["wandb"] and not args["neptune"]:
        raise pufferlib.APIUsageError("Sweeps require either wandb or neptune")

    method = args["sweep"].pop("method")
    try:
        sweep_cls = getattr(pufferlib.sweep, method)
    except:
        raise pufferlib.APIUsageError(f"Invalid sweep method {method}. See pufferlib.sweep")

    sweep = sweep_cls(args["sweep"])
    points_per_run = args["sweep"]["downsample"]
    target_key = f"environment/{args['sweep']['metric']}"
    for i in range(args["max_runs"]):
        seed = time.time_ns() & 0xFFFFFFFF
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        sweep.suggest(args)
        total_timesteps = args["train"]["total_timesteps"]
        all_logs = train(env_name, args=args)
        all_logs = [e for e in all_logs if target_key in e]
        scores = downsample([log[target_key] for log in all_logs], points_per_run)
        costs = downsample([log["uptime"] for log in all_logs], points_per_run)
        timesteps = downsample([log["agent_steps"] for log in all_logs], points_per_run)
        for score, cost, timestep in zip(scores, costs, timesteps):
            args["train"]["total_timesteps"] = timestep
            sweep.observe(args, score, cost)

        # Prevent logging final eval steps as training steps
        args["train"]["total_timesteps"] = total_timesteps


def profile(args=None, env_name=None, vecenv=None, policy=None):
    args = load_config()
    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv)

    train_config = dict(**args["train"], env=args["env_name"], tag=args["tag"])
    pufferl = PuffeRL(train_config, vecenv, policy, neptune=args["neptune"], wandb=args["wandb"])

    from torch.profiler import profile, record_function, ProfilerActivity

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        with record_function("model_inference"):
            for _ in range(10):
                stats = pufferl.evaluate()
                pufferl.train()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
    prof.export_chrome_trace("trace.json")


def export(args=None, env_name=None, vecenv=None, policy=None, path=None, silent=False):
    args = args or load_config(env_name)
    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv)

    weights = []
    for name, param in policy.named_parameters():
        weights.append(param.data.cpu().numpy().flatten())
        if not silent:
            print(name, param.shape, param.data.cpu().numpy().ravel()[0])

    weights = np.concatenate(weights)
    if path is None:
        path = f"pufferlib/resources/drive/{args['env_name']}_weights.bin"

    weights.tofile(path)

    if not silent:
        print(f"Saved {len(weights)} weights to {path}")

    # Clean up vectorized environment to allow clean exit
    if vecenv is not None:
        vecenv.close()


def ensure_drive_binary():
    """Delete existing visualize binary and rebuild it. This ensures the
    binary is always up-to-date with the latest code changes.
    """
    if os.path.exists("./visualize"):
        print("Removing existing visualize binary...")
        os.remove("./visualize")

    print("Building visualize binary...")
    try:
        result = subprocess.run(
            ["bash", "scripts/build_ocean.sh", "visualize", "local"], capture_output=True, text=True, timeout=300
        )

        if result.returncode == 0:
            print("Successfully built visualize binary")
        else:
            print(f"Build failed: {result.stderr}")
            raise RuntimeError("Failed to build visualize binary for rendering")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Build timed out")
    except Exception as e:
        raise RuntimeError(f"Build error: {e}")


def autotune(args=None, env_name=None, vecenv=None, policy=None):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    env_name = args["env_name"]
    make_env = env_module.env_creator(env_name)
    pufferlib.vector.autotune(make_env, batch_size=args["train"]["env_batch_size"])


def load_env(env_name, args):
    if args["vec"]["backend"] == "CudaDriveRollout":
        from pufferlib.ocean.drive.cuda_rollout import CudaDriveRollout
        return CudaDriveRollout(args)
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    make_env = env_module.env_creator(env_name)
    return pufferlib.vector.make(make_env, env_kwargs=args["env"], **args["vec"])


def load_anchor_policy(args, vecenv):
    if "policy_name" not in args["behavioral_anchor"]:
        return

    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)

    device = args["train"]["device"]
    policy_cls = getattr(env_module.torch, args["behavioral_anchor"]["policy_name"])
    state = torch.load(args["behavioral_anchor"]["policy_weights"], map_location="cpu", weights_only=True)
    policy = policy_cls(vecenv.driver_env).to(device)
    policy.load_state_dict(state)
    policy.eval()
    policy.requires_grad_(False)

    return policy


def load_policy(args, vecenv, env_name=""):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)

    device = args["train"]["device"]
    policy_cls = getattr(env_module.torch, args["policy_name"])
    policy = policy_cls(vecenv.driver_env, **args["policy"])

    rnn_name = args["rnn_name"]
    if rnn_name is not None:
        rnn_cls = getattr(env_module.torch, args["rnn_name"])
        policy = rnn_cls(vecenv.driver_env, policy, **args["rnn"])

    policy = policy.to(device)

    load_id = args["load_id"]
    if load_id is not None:
        if args["neptune"]:
            path = NeptuneLogger(args, load_id, mode="read-only").download()
        elif args["wandb"]:
            path = WandbLogger(args, load_id).download()
        else:
            raise pufferlib.APIUsageError("No run id provided for eval")

        state_dict = torch.load(path, map_location=device)
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        policy.load_state_dict(state_dict)

    load_path = args["load_model_path"]
    if load_path == "latest":
        load_path = max(glob.glob(f"experiments/{env_name}*.pt"), key=os.path.getctime)

    if load_path is not None:
        state_dict = torch.load(load_path, map_location=device)
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        policy.load_state_dict(state_dict)
        print(f"Loaded policy weights from {load_path}", flush=True)
        # state_path = os.path.join(*load_path.split('/')[:-1], 'state.pt')
        # optim_state = torch.load(state_path)['optimizer_state_dict']
        # pufferl.optimizer.load_state_dict(optim_state)

    return policy


def load_config(env_name):
    parser = argparse.ArgumentParser(
        description=f":blowfish: PufferLib [bright_cyan]{pufferlib.__version__}[/]"
        " demo options. Shows valid args for your env and policy",
        formatter_class=RichHelpFormatter,
        add_help=False,
    )
    parser.add_argument("--load-model-path", type=str, default=None, help="Path to a pretrained checkpoint")
    parser.add_argument(
        "--eval-set",
        type=str,
        choices=[spec["name"] for spec in VALIDATION_SPECS],
        default=DEFAULT_EVAL_SET,
        help="Validation configuration to run",
    )
    parser.add_argument(
        "--eval-map-dir",
        "--map-path",
        dest="eval_map_dir",
        type=str,
        default=None,
        help="Override the validation configuration's scenario directory",
    )
    parser.add_argument("--config-file", type=str, default="config/ocean/drive.ini")
    parser.add_argument(
        "--load-id", type=str, default=None, help="Kickstart/eval from from a finished Wandb/Neptune run"
    )
    parser.add_argument(
        "--render-mode", type=str, default="auto", choices=["auto", "human", "ansi", "rgb_array", "raylib", "None"]
    )
    parser.add_argument("--save-frames", type=int, default=0)
    parser.add_argument("--gif-path", type=str, default="eval.gif")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--max-runs", type=int, default=200, help="Max number of sweep runs")
    parser.add_argument("--wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--wandb-project", type=str, default="pufferlib")
    parser.add_argument("--wandb-group", type=str, default="debug")
    parser.add_argument("--neptune", action="store_true", help="Use neptune for logging")
    parser.add_argument("--neptune-name", type=str, default="pufferai")
    parser.add_argument("--neptune-project", type=str, default="ablations")
    parser.add_argument("--local-rank", type=int, default=0, help="Used by torchrun for DDP")
    parser.add_argument("--tag", type=str, default=None, help="Tag for experiment")
    args = parser.parse_known_args()[0]

    # Load defaults and config
    puffer_dir = os.path.dirname(os.path.realpath(__file__))
    puffer_default_config = os.path.join(puffer_dir, "config/default.ini")
    if env_name == "default":
        p = configparser.ConfigParser()
        p.read(puffer_default_config)
    else:
        p = configparser.ConfigParser()
        p.read([puffer_default_config, args.config_file])
        if env_name not in p["base"]["env_name"].split():
            raise pufferlib.APIUsageError("No config for env_name {}".format(env_name))

    # Dynamic help menu from config
    def puffer_type(value):
        try:
            return ast.literal_eval(value)
        except:
            return value

    for section in p.sections():
        for key in p[section]:
            fmt = f"--{key}" if section == "base" else f"--{section}.{key}"
            parser.add_argument(fmt.replace("_", "-"), default=puffer_type(p[section][key]), type=puffer_type)

    parser.add_argument(
        "-h", "--help", default=argparse.SUPPRESS, action="help", help="Show this help message and exit"
    )

    # Unpack to nested dict
    parsed = vars(parser.parse_args())
    args = defaultdict(dict)
    for key, value in parsed.items():
        next = args
        for subkey in key.split("."):
            prev = next
            next = next.setdefault(subkey, {})

        prev[subkey] = value

    args["train"]["use_rnn"] = args["rnn_name"] is not None
    return args


def main():
    err = (
        "Usage: puffer [train, eval, sweep, autotune, profile, export] [env_name] [optional args]. --help for more info"
    )
    if len(sys.argv) < 3:
        raise pufferlib.APIUsageError(err)

    mode = sys.argv.pop(1)
    env_name = sys.argv.pop(1)
    if mode == "train":
        train(env_name=env_name)
    elif mode == "eval":
        eval(env_name=env_name)
    elif mode == "sweep":
        sweep(env_name=env_name)
    elif mode == "autotune":
        autotune(env_name=env_name)
    elif mode == "profile":
        profile(env_name=env_name)
    elif mode == "export":
        export(env_name=env_name)
    else:
        raise pufferlib.APIUsageError(err)


if __name__ == "__main__":
    main()
