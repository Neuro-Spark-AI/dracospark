"""Single-node SM120a MoE layer. All ranks must make the same collective calls."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from runner import Mega
from shapes import models
from shared import Shared, Shared4


def _check_tensor(value, shape, dtype):
    if not (
        tuple(value.shape) == shape
        and value.dtype == dtype
        and value.is_contiguous()
        and value.is_cuda
        and value.device.index == torch.cuda.current_device()
    ):
        raise ValueError(f"expected a contiguous CUDA {dtype} tensor of shape {shape}")


class Layer:
    """One shape and one workspace. Call on a single stream after collective setup."""

    def __init__(self, name, rows, routed, shared, group, gate=None):
        spec = self.spec = models[name]
        self.rows = rows
        if dist.get_world_size() != spec.world or dist.get_world_size(group) != spec.world:
            raise ValueError("the IPC group must contain the full world in rank order")
        if (
            dist.get_rank(group) != dist.get_rank()
            or torch.cuda.current_device() != dist.get_rank()
        ):
            raise ValueError("launch with torchrun and assign device i to rank i")
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        if (device.major, device.minor, device.multi_processor_count) != (12, 0, 188):
            raise RuntimeError("plans are calibrated for the 188 SM RTX PRO 6000 only")
        plan = json.loads(Path(__file__).with_name("plans.json").read_text())[name][str(rows)]
        cfg = dict(plan["config"], library=plan["library"])
        h, i, e = spec.h, spec.i, spec.e // spec.world
        if len(routed) != 4 or len(shared) != 4:
            raise ValueError("each branch needs two payload/scale pairs")
        fp8 = plan["shared"] == "fp8"
        for j, (n, k) in enumerate(((2 * i, h), (h, i))):
            _check_tensor(routed[2 * j], (e, n, k // 2), torch.uint8)
            _check_tensor(routed[2 * j + 1], (e, n, k // 32), torch.uint8)
            _check_tensor(shared[2 * j], (n, k if fp8 else k // 2), torch.uint8)
            _check_tensor(shared[2 * j + 1], (n // 32 if fp8 else n, k // 32), torch.uint8)
        if name == "qwen38":
            _check_tensor(gate, (1, h), torch.bfloat16)
        elif gate is not None:
            raise ValueError("only qwen38 has a separate shared gate")
        weights = SimpleNamespace(s=spec, w=routed, sh=shared, gate=gate)
        expert = Shared4(weights) if plan["shared"] == "stage8" else Shared(weights)
        self.op = Mega(weights, expert, rows, group, cfg)

    def __call__(self, x, ids, scores):
        if self.op is None:
            raise RuntimeError("workspace has been closed")
        _check_tensor(x, (self.rows, self.spec.h), torch.bfloat16)
        _check_tensor(ids, (self.rows, self.spec.k), torch.int32)
        _check_tensor(scores, (self.rows, self.spec.k), torch.float32)
        return self.op(x, ids, scores)

    def audit(self, global_ids, local_ids):
        return self.op.audit(global_ids, local_ids)

    def close(self):
        if self.op is not None:
            self.op.close()
            self.op = None
