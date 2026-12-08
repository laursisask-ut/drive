"""ForeachMuon with the per-matrix Newton-Schulz orthogonalisations run as one zero-padded batch.

heavyball's ForeachMuon orthogonalises every weight matrix with its own compiled call (about 15 tiny
matmuls each), which leaves the step bound by kernel-launch overhead on the host.  Here all matrices are
written, in their wide orientation, into the top-left corner of one zero-padded [n, R, C] bf16 batch.
Zero rows and columns stay exactly zero through the iteration and add exact zeros to every product,
so each matrix follows the same bf16 Newton-Schulz recurrence as before (same normalisation, same
coefficients, same number of steps, same rectangular scaling); only the summation order inside the
matmul kernels can differ.  Momentum, state layout and the parameter update are those of ForeachMuon.
Unsupported settings fall back to the heavyball implementation.
"""

import torch
import heavyball
from heavyball import chainable as C
from heavyball import utils

_NS = (3.4445, -4.7750, 2.0315)
_NS_STEPS = 5
_NS_EPS = 1e-7


class FastMuon(heavyball.ForeachMuon):
    def _batched(self, group, params):
        if getattr(self, "_fast_disabled", False):
            return False
        ok = (
            len(self.fns) == 2
            and self.fns[0] is C.nesterov_momentum
            and self.fns[1] is C.orthogonalize_update
            and utils.zeroth_power_mode == "newtonschulz"
            and group["foreach"]
            and len(params) > 1
            and not group["caution"]
            and not group.get("mars", False)
            and not group.get("merge_dims", False)
            and group.get("storage_dtype", "float32") == "float32"
            and not self.promote
            and not self.compile_step
            and all(p.dtype == torch.float32 and p.is_cuda for p in params)
        )
        if not ok:
            self._fast_disabled = True
        return ok

    def _plan(self, params):
        key = tuple(id(p) for p in params)
        plan = self.__dict__.get("_fast_plan")
        if plan is not None and plan["key"] == key:
            return plan
        device = params[0].device
        mats = [i for i, p in enumerate(params) if p.dim() > 1]
        shapes = [(params[i].size(0), params[i].numel() // params[i].size(0)) for i in mats]
        R = max(min(s) for s in shapes)
        Cc = max(max(s) for s in shapes)
        index, scale = [], []
        for n, (rows, cols) in enumerate(shapes):
            a = torch.arange(rows, device=device)[:, None]
            b = torch.arange(cols, device=device)[None, :]
            # Newton-Schulz runs on the wide orientation: tall matrices are stored transposed.
            wide_row, wide_col = (b, a) if rows > cols else (a, b)
            index.append((n * R * Cc + wide_row * Cc + wide_col).reshape(-1))
            scale.append(max(1, rows / cols) ** 0.5)
        plan = dict(
            key=key,
            mats=mats,
            sizes=[params[i].numel() for i in mats],
            index=torch.cat(index),
            scale=torch.tensor(scale, device=device, dtype=torch.float32)[:, None, None],
            padded=torch.zeros((len(mats), R, Cc), device=device, dtype=torch.float32),
        )
        self._fast_plan = plan
        return plan

    def _step(self, group):
        params = [p for p in group["params"] if p.grad is not None]
        if not params or not self._batched(group, params):
            return super()._step(group)

        if "base_lr" not in group:
            group["base_lr"] = group["lr"]
        if "prev_lr" in group and group["prev_lr"] != group["lr"]:
            group["base_lr"] = group["lr"]
        caution = group["caution"]

        grads = [p.grad.detach() for p in params]
        for p in params:
            p.grad = None

        state = self.state_(params[0])
        step = state.get("step", 0) + 1
        group["step"] = state["step"] = step
        group["prev_lr"] = group["lr"] = lr = group["base_lr"] * step / max(step, group["warmup_steps"] + 1)

        # Nesterov momentum: s = beta * s + g, update = g + beta * s
        name = self.fns[0].val_name("momentum")
        momentum = []
        for p in params:
            st = self.state_(p)
            if name not in st:
                st[name] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
            momentum.append(st[name])
        beta = utils.get_beta1(group)
        torch._foreach_mul_(momentum, beta)
        torch._foreach_add_(momentum, grads)
        updates = list(torch._foreach_add(grads, momentum, alpha=beta))

        plan = self._plan(params)
        if plan["mats"]:
            a, b, c = _NS
            padded = plan["padded"]
            padded.view(-1).index_copy_(0, plan["index"], torch.cat([updates[i].reshape(-1) for i in plan["mats"]]))
            X = padded.to(torch.bfloat16)
            X = X / (torch.linalg.vector_norm(X.flatten(1), dim=1) + _NS_EPS)[:, None, None]
            for _ in range(_NS_STEPS):
                A = torch.bmm(X, X.mT)
                B = torch.baddbmm(b * A, c * A, A)
                X = torch.baddbmm(a * X, B, X)
            Y = X.to(torch.float32) * plan["scale"]
            flat = Y.view(-1).index_select(0, plan["index"]).split(plan["sizes"])
            for i, u in zip(plan["mats"], flat):
                updates[i] = u.view(params[i].shape)

        decay = group["weight_decay"]
        if decay:
            torch._foreach_mul_(params, 1 - decay * lr)
        torch._foreach_add_(params, updates, alpha=-lr)

        group["caution"] = caution
        group["lr"] = group["prev_lr"]
        group["step"] = None
