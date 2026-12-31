"""GPU Flash sweeps. Run from the serving image with an explicitly pinned native function."""

import argparse
import importlib
import json
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from benchmarks.checkpoint import rank_zero_taps, torch_weights
from neuro_conv.nvidia import deepseek, kimi, prepared_linear


def graph(fn):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    handle = torch.cuda.CUDAGraph()
    with torch.cuda.graph(handle):
        for _ in range(8):
            fn()
    return handle


def sample(handle):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(8):
        handle.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 64


def arms(op, m, c, native, weights, learned_kda=False):
    bf = torch.bfloat16

    def rand(shape, dtype=bf):
        return torch.randn(shape, device="cuda", dtype=dtype)

    if op == "kda":
        x = rand((m, 6284))[:, :c] if c == 4608 else rand((m, c))
        w = rank_zero_taps(weights, c) if learned_kda else rand((c, 4), torch.float32)
        if torch.version.hip:
            from neuro_conv.qkv import prefill
        else:
            prefill = kimi.prefill
        h = rand((2, 3, c)).transpose(1, 2)
        slot = torch.tensor([0], dtype=torch.int32, device="cuda")
        starts = torch.tensor([0, m], dtype=torch.int32, device="cuda")
        prefix = torch.tensor([True], device="cuda")
        joined = torch.cat([h[0].T, x])
        oracle = F.silu((joined.unfold(0, 4, 1).float() * w).sum(-1))

        def make(tag):
            state = h.clone(memory_format=torch.preserve_format)
            if tag == "candidate":
                fn = lambda: prefill(x, w, state, slot, slot, prefix)
            else:
                fn = lambda: native(
                    x.T,
                    w,
                    None,
                    conv_states=state,
                    query_start_loc=starts,
                    seq_lens_cpu=[m],
                    cache_indices=slot,
                    has_initial_state=prefix,
                    activation="silu",
                ).T.chunk(3, dim=1)
            got = torch.cat(fn(), dim=1)
            torch.testing.assert_close(state[0], x[-3:].T, atol=0, rtol=0)
            torch.testing.assert_close(state[1], h[1], atol=0, rtol=0)
            return fn, got

        return {key: make(key) for key in ("baseline", "candidate", "aa")}, oracle
    if op == "deepseek":
        x, w, b = rand((m, 588)), rand((1024, 588)) * 0.03, rand((1024,))
        if weights:
            w, b = torch_weights(weights, op, "cuda")
        wp = deepseek.pad_weight(w)
        current = lambda: F.linear(x, w, b)
        fun = {
            "baseline": current,
            "candidate": lambda: deepseek.project(x, wp, b),
            "online_pack": lambda: deepseek.project(x, deepseek.pad_weight(w), b),
            "conv2d": lambda: F.conv2d(
                x.reshape(m, 3, 14, 14), w.reshape(1024, 3, 14, 14), b
            ).flatten(1),
            "aa": current,
        }
        oracle = F.linear(x.float(), w.float(), b.float())
    else:
        legacy = op.startswith("glm54_")
        op = op.removeprefix("glm54_")
        dims = (1024, 2, 2) if op == "merge" else (3, 2, 14, 14)
        x, w, b = rand((m, *dims)), rand((c, *dims)) * 0.02, rand((c,))
        if weights and not legacy:
            w, b = torch_weights(weights, op, "cuda")
        if op == "merge":
            x = x.contiguous(memory_format=torch.channels_last)
        packed = prepared_linear.pack(op, w)
        current = (
            (lambda: F.conv2d(x, w, b, stride=2))
            if op == "merge"
            else (lambda: F.conv3d(x, w, b, stride=(2, 14, 14)))
        )
        candidate = lambda: prepared_linear.project(op, x, packed, b)
        fun = {"baseline": current, "candidate": candidate, "aa": current}
        if op == "merge":
            fun["copy_input"] = lambda: F.linear(
                x.contiguous().flatten(1), w.flatten(1), b
            )
        if legacy:
            from neuro_conv import vision

            generated = vision.pack(op, w)
            fun["default_linear"] = candidate
            fun["candidate"] = lambda: vision.project(op, x, generated, b)
        elif op == "patch":
            fun["default_linear"] = lambda: F.linear(x.flatten(1), w.flatten(1), b)
        oracle = F.linear(
            x.contiguous().flatten(1).float(), w.flatten(1).float(), b.float()
        )
    return {k: (f, f().reshape(m, -1)) for k, f in fun.items()}, oracle


def run(op, m, c, seed, native, weights=None, learned_kda=False):
    torch.manual_seed(seed)
    cases, oracle = arms(op, m, c, native, weights, learned_kda)
    deltas = {}
    graphs = {}
    for k, (fn, y) in cases.items():
        err = float((y.float() - oracle).norm() / oracle.norm().clamp_min(1e-10))
        assert err < 0.004, (op, k, err)
        deltas[k] = err
        graphs[k] = graph(fn)
    rng = random.Random(seed)
    obs = []
    for i in range(24):
        if i % len(graphs) == 0:
            order = list(graphs)
            rng.shuffle(order)
        t = i % len(graphs)
        obs.append({k: sample(graphs[k]) for k in order[t:] + order[:t]})
    base = "default_linear" if "default_linear" in graphs else "baseline"
    return dict(
        op=op,
        rows=m,
        channels=c,
        seed=seed,
        reference=base,
        errors=deltas,
        paired_us=obs,
        median_us={k: statistics.median(o[k] for o in obs) for k in graphs},
        saved=statistics.median(100 * (1 - o["candidate"] / o[base]) for o in obs),
        aa=statistics.median(100 * (1 - o["aa"] / o["baseline"]) for o in obs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--native", required=True, help="module:function used by the engine")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--group", choices=["all", "vision", "text"], default="all")
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--model", choices=["glm", "deepseek", "both", "legacy"], default="both"
    )
    p.add_argument("--learned-kda", action="store_true")
    a = p.parse_args()
    if a.learned_kda and (not a.weights or a.model == "legacy"):
        p.error("--learned-kda requires GLM Flash weights")
    if torch.version.hip:
        assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] in (
            "gfx942",
            "gfx950",
        )
    else:
        assert torch.cuda.get_device_capability() == (10, 3)
    mod, attr = a.native.split(":")
    native = (
        getattr(importlib.import_module(mod), attr) if a.group != "vision" else None
    )
    cases = (
        [("deepseek", m, 1024) for m in (1764, 7056)]
        + [("merge", m, 4096) for m in (144, 576)]
        + [("patch", m, 1024) for m in (576, 2304)]
        + [("kda", m, c) for c in (3072, 6144) for m in (128, 1024)]
    )
    if a.model == "legacy":
        cases = (
            [("kda", m, 4608) for m in (128, 1024)]
            + [("glm54_merge", m, 6144) for m in (144, 576)]
            + [("glm54_patch", m, 1024) for m in (576, 2304)]
        )
    output = dict(
        product=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        hip=torch.version.hip,
        native=a.native,
        checkpoint_vision_weights=bool(a.weights),
        checkpoint_kda_weights=a.learned_kda,
        cases=[],
    )
    with torch.inference_mode():
        for seed in (872431, 872437) if a.learned_kda else (872311, 872329):
            for op, m, c in cases:
                if (a.group == "text" and op != "kda") or (
                    a.group == "vision" and op == "kda"
                ):
                    continue
                if (a.model == "deepseek" and op != "deepseek") or (
                    a.model == "glm" and op == "deepseek"
                ):
                    continue
                r = run(op, m, c, seed, native, a.weights, a.learned_kda)
                output["cases"].append(r)
                a.out.write_text(json.dumps(output, indent=2) + "\n")
                print(op, m, c, seed, round(r["saved"], 2), flush=True)
