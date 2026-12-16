"""Replay the vision modules of an SGLang tree that carries the integration patches.

This package does not include the patches. The script exits on an unpatched engine.
"""

import argparse
import json
import random
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.checkpoint import torch_weights
from benchmarks.nvidia_flash import graph, sample
from benchmarks.patched_engine import require_patched


def compare(model, rows, seed, weights, inference_parameters):
    torch.manual_seed(seed)
    op = "merge" if model == "glm" else "deepseek"
    w, b = torch_weights(weights, op, "cuda")
    if model == "glm":
        _SingleWindowMerge = require_patched("glm")
        with torch.inference_mode(inference_parameters):
            module = _SingleWindowMerge(
                1024, 4096, 2, stride=2, dtype=w.dtype, device=w.device
            ).eval()
        x = torch.randn(rows, 2, 2, 1024, device=w.device, dtype=w.dtype).permute(
            0, 3, 1, 2
        )
        ref = lambda: torch.nn.Conv2d.forward(module, x)
        wdest, bdest = module.weight, module.bias
    else:
        from sglang.srt.models.deepseek_v41_vit import PatchEmbed

        with torch.inference_mode(inference_parameters):
            module = (
                PatchEmbed(SimpleNamespace(vision_patch_size=14, vision_dim=1024))
                .to(w)
                .eval()
            )
        x = torch.randn(rows, 3, 14, 14, device=w.device, dtype=w.dtype)
        ref = lambda: module.proj(x.flatten(1))
        wdest, bdest = module.proj.weight, module.proj.bias
    trial = lambda: module(x)
    with torch.inference_mode():
        wdest.copy_(w)
        bdest.copy_(b)
        for sign in (-1, 1):
            wdest.copy_(w * sign)
            y = trial().reshape(rows, -1).float()
            oracle = torch.nn.functional.linear(
                x.contiguous().flatten(1).float(),
                (w * sign).reshape(w.shape[0], -1).float(),
                b.float(),
            )
            err = float((y - oracle).norm() / oracle.norm())
            assert (
                err < 0.004
                and (y - ref().reshape_as(y).float()).norm() / oracle.norm() < 0.005
            )
        # Warm both after restoring the learned weights.
        arms = {
            k: graph(fn)
            for k, fn in (("baseline", ref), ("candidate", trial), ("aa", ref))
        }
        rng = random.Random(seed)
        obs = []
        for i in range(24):
            if i % 3 == 0:
                order = list(arms)
                rng.shuffle(order)
            rot = i % 3
            obs.append({k: sample(arms[k]) for k in order[rot:] + order[:rot]})
    return dict(
        op=op,
        rows=rows,
        channels=w.shape[0],
        seed=seed,
        inference_weights=inference_parameters,
        relative_l2=err,
        paired_us=obs,
        median_us={k: statistics.median(o[k] for o in obs) for k in arms},
        saved=statistics.median(
            100 * (1 - o["candidate"] / o["baseline"]) for o in obs
        ),
        aa=statistics.median(100 * (1 - o["aa"] / o["baseline"]) for o in obs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["glm", "ds"])
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require_patched(a.model)
    assert torch.cuda.get_device_capability() == (10, 3)
    result = dict(
        torch=torch.__version__, product=torch.cuda.get_device_name(), cases=[]
    )
    for m in (144, 576) if a.model == "glm" else (1764, 7056):
        for inf in (True, False) if a.model == "glm" else (True,):
            for seed in (872401, 872407):
                r = compare(a.model, m, seed, a.weights, inf)
                result["cases"].append(r)
                a.out.write_text(json.dumps(result, indent=2) + "\n")
                print(a.model, m, inf, seed, round(r["saved"], 2), flush=True)
