"""Pair a pretrained SGLang vision encoder with its native and experimental projection.

The engine must carry the integration patches, which this package does not include. The
script exits on an unpatched engine.
"""

import argparse
import inspect
import json
import random
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from benchmarks.patched_engine import require_patched


def build_deepseek(config, weights):
    from sglang.srt.models import deepseek_v41_vit as engine

    args = SimpleNamespace(
        vision_dim=config["hidden_size"],
        vision_n_heads=config["num_attention_heads"],
        vision_rope_theta=config["rope_theta"],
        vision_n_layers=config["num_hidden_layers"],
        vision_patch_size=config["patch_size"],
        vision_inter_dim=config["intermediate_size"],
    )
    tower = engine.ViT(args).eval().cuda()
    state = {
        k.removeprefix("vision.")
        .replace(".attn.wqkv.", ".attn.qkv_proj.")
        .replace(".attn.wo.", ".attn.proj."): v
        for k, v in weights.items()
    }
    tower.load_state_dict(state, strict=True)
    trial = require_patched("ds")

    def prepare(grid):
        x = torch.randn(grid * grid, 3, 14, 14, device="cuda", dtype=torch.bfloat16)

        def run(arm):
            engine._neurospark_project = trial if arm == "candidate" else None
            return tower(x, grid, grid)

        return run

    return tower, prepare, (42, 84)


def build_glm(config, weights):
    from sglang.srt.configs.glm5_next import Glm5NextVisionConfig
    from sglang.srt.models.glm5_next import Glm5NextVisionModel

    tower = (
        Glm5NextVisionModel(Glm5NextVisionConfig(**config), use_data_parallel=True)
        .eval()
        .cuda()
    )
    state = {
        k.removeprefix("model.visual.").replace(".attn.qkv.", ".attn.qkv_proj."): v
        for k, v in weights.items()
    }
    for key in list(state):
        if ".gate_proj." in key:
            gate = state.pop(key)
            up = state.pop(key.replace(".gate_proj.", ".up_proj."))
            state[key.replace(".gate_proj.", ".gate_up_proj.")] = torch.cat((gate, up))
    tower.load_state_dict(state, strict=True)
    module = tower.downsample
    if type(module) is not require_patched("glm"):
        raise SystemExit("The patched vision merge is present but not enabled.")
    trial = module.forward
    native = torch.nn.Conv2d.forward.__get__(module)

    def prepare(grid):
        x = torch.randn(grid * grid, 1176, device="cuda", dtype=torch.bfloat16)
        grid_thw = torch.tensor([[1, grid, grid]], dtype=torch.int64)

        def run(arm):
            module.forward = trial if arm == "candidate" else native
            return tower(x, grid_thw)

        return run

    return tower, prepare, (24, 48)


def compare(run, seed, blocks):
    base, trial = run("baseline").float(), run("candidate").float()

    def error(x, y):
        return float((x - y).norm() / y.norm())

    err = error(trial, base)
    native_repeat = error(run("baseline").float(), base)
    trial_repeat = error(run("candidate").float(), trial)
    assert torch.isfinite(trial).all() and torch.isfinite(base).all()
    for arm in ("candidate", "baseline") * 3:
        run(arm)
    torch.cuda.synchronize()
    samples = []
    rng = random.Random(seed)
    for i in range(blocks):
        if i % 3 == 0:
            order = ["baseline", "candidate", "aa"]
            rng.shuffle(order)
        times = {}
        for arm in order[i % 3 :] + order[: i % 3]:
            begin = time.perf_counter_ns()
            value = run(arm)
            torch.cuda.synchronize()
            times[arm] = (time.perf_counter_ns() - begin) / 1000
            del value
        samples.append(times)
    med = statistics.median
    return dict(
        seed=seed,
        relative_l2=err,
        native_repeat_l2=native_repeat,
        trial_repeat_l2=trial_repeat,
        passed=err < 0.004,
        paired_us=samples,
        median_us={k: med(o[k] for o in samples) for k in order},
        saved=med(100 * (1 - o["candidate"] / o["baseline"]) for o in samples),
        aa=med(100 * (1 - o["aa"] / o["baseline"]) for o in samples),
    )


def main(args):
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from sglang.srt.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    settings = ServerArgs(model_path=str(args.directory), tp_size=1)
    set_global_server_args_for_scheduler(settings)
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method="tcp://127.0.0.1:29716",
        backend="nccl",
    )
    if (
        "tensor_model_parallel_size"
        in inspect.signature(initialize_model_parallel).parameters
    ):
        initialize_model_parallel(tensor_model_parallel_size=1)
    else:
        initialize_model_parallel(backend="nccl")
    try:
        config = json.loads((args.directory / "config.json").read_text())[
            "vision_config"
        ]
        weights = load_file(str(args.directory / "vision.safetensors"))
        torch.set_default_dtype(torch.bfloat16)
        with torch.inference_mode():
            build = build_glm if args.model == "glm" else build_deepseek
            tower, prepare, grids = build(config, weights)
            result = dict(
                torch=torch.__version__,
                layers=len(tower.blocks),
                tensors=len(weights),
                cases=[],
            )
            for grid in grids:
                for seed in args.seeds:
                    torch.manual_seed(seed)
                    row = compare(prepare(grid), seed, args.blocks)
                    row.update(op="vision tower", rows=grid * grid, channels=1024)
                    result["cases"].append(row)
                    args.out.write_text(json.dumps(result, indent=2) + "\n")
                    print(grid, seed, row["relative_l2"], row["saved"], flush=True)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("glm", "ds"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[872461, 872467])
    parser.add_argument("--blocks", type=int, default=24)
    main(parser.parse_args())
