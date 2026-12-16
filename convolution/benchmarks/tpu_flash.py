"""Single-chip, warmed JAX/XLA comparisons. Run with python -m benchmarks.tpu_flash."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from neuro_conv.tpu import flash
from benchmarks.checkpoint import jax_weights, read_bf16


def fixtures(case, m, c, seed, weights=None, learned_kda=False):
    rng = np.random.default_rng(seed)

    def array(shape, dtype=jnp.bfloat16, scale=1):
        return jax.device_put(
            jnp.asarray(
                rng.standard_normal(shape, dtype=np.float32) * scale, dtype=dtype
            )
        )

    if case == "kda":
        x, w, h = array((m, c)), array((c, 4), jnp.float32), array((3, c))
        if learned_kda:
            from ml_dtypes import bfloat16

            parts = []
            for letter in "qkv":
                name = f"glm-model.language_model.layers.0.self_attn.{letter}_conv1d.weight"
                part = read_bf16(weights, name).view(bfloat16)
                if part.shape != (8192, 1, 4) or c not in (3072, 6144):
                    raise ValueError("Expected a rank-zero GLM Flash TP4/TP8 filter")
                parts.append(part[: c // 3, 0])
            w = jnp.asarray(np.concatenate(parts).astype(np.float32))

        def native(x, w, h):
            z = jnp.concatenate([h, x], 0)
            y = lax.conv_general_dilated(
                z[None].astype(jnp.float32),
                w.T[:, None, :],
                (1,),
                "VALID",
                dimension_numbers=("NWC", "WIO", "NWC"),
                feature_group_count=c,
            )
            return (*jnp.split(jax.nn.silu(y[0]).astype(x.dtype), 3, axis=1), z[-3:])

        return (native, (x, w, h)), (flash.prefill, (x, w, h))
    if case == "deepseek":
        x, w, b = array((m, 588)), array((588, 1024), scale=0.035), array((1024,))
        if weights:
            w, b = jax_weights(weights, case)
        return (flash.project, (x, w, b)), (
            flash.pad_project,
            (x, jnp.pad(w, ((0, 52), (0, 0))), b),
        )
    spatial = (2, 14, 14) if case == "patch" else (2, 2)
    channels = 3 if case == "patch" else 1024
    dims = ("NDHWC", "DHWIO", "NDHWC") if case == "patch" else ("NHWC", "HWIO", "NHWC")
    x, w, b = (
        array((m, *spatial, channels)),
        array((*spatial, channels, c), scale=0.015),
        array((c,)),
    )

    if weights:
        w, b = jax_weights(weights, case)

    def conv(x, w, b):
        y = lax.conv_general_dilated(
            x,
            w,
            spatial,
            "VALID",
            dimension_numbers=dims,
            preferred_element_type=jnp.float32,
        )
        return (y.reshape(m, c) + b.astype(jnp.float32)).astype(x.dtype)

    return (conv, (x, w, b)), (flash.project, (x, w.reshape(-1, c), b))


def run(case, m, c, seed, pairs, make_cases=fixtures):
    ref, trial = make_cases(case, m, c, seed)

    def prepare(arm):
        f, args = arm
        f = jax.jit(f).lower(*args).compile()
        return lambda: f(*args)

    a, b = prepare(ref), prepare(trial)
    ya = jax.tree.leaves(jax.device_get(a()))
    yb = jax.tree.leaves(jax.device_get(b()))
    errors = []
    for x, y in zip(ya, yb, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
        e = float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-12))
        assert e <= 0.004 and np.isfinite(y).all(), (case, e)
        errors.append(e)
    if case == "kda":
        assert np.array_equal(ya[-1], yb[-1])
        x, w, h = [np.asarray(v, dtype=np.float32) for v in ref[1]]
        joined = np.concatenate([h, x])
        summed = sum(joined[k : k + m] * w[:, k] for k in range(4))
        oracle = summed / (1 + np.exp(-np.clip(summed, -80, 80)))
        actual = np.concatenate(yb[:3], axis=1).astype(np.float32)
        assert np.linalg.norm(actual - oracle) / np.linalg.norm(oracle) < 0.004
    ops = {"baseline": a, "candidate": b, "aa": a}
    for fn in ops.values():
        for _ in range(4):
            jax.block_until_ready(fn())
    obs = []
    rng = random.Random(seed)
    for i in range(pairs):
        if i % 3 == 0:
            order = list(ops)
            rng.shuffle(order)
        row = {}
        for name in order[i % 3 :] + order[: i % 3]:
            start = time.perf_counter_ns()
            for _ in range(4):
                jax.block_until_ready(ops[name]())
            row[name] = (time.perf_counter_ns() - start) / 4000
        obs.append(row)
    return dict(
        op=case,
        rows=m,
        channels=c,
        seed=seed,
        relative_l2=errors,
        paired_us=obs,
        median_us={k: statistics.median(o[k] for o in obs) for k in ops},
        saved=statistics.median(
            100 * (1 - o["candidate"] / o["baseline"]) for o in obs
        ),
        aa=statistics.median(100 * (1 - o["aa"] / o["baseline"]) for o in obs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "tpu"], default="tpu")
    p.add_argument("--pairs", type=int, default=18)
    p.add_argument(
        "--weights",
        type=Path,
        help="Replay the six Flash vision cases with checkpoint projections",
    )
    p.add_argument(
        "--learned-kda",
        action="store_true",
        help="Replay only the four layer-zero Flash text shapes",
    )
    a = p.parse_args()
    if a.learned_kda and not a.weights:
        p.error("--learned-kda requires --weights")
    devices = jax.devices()
    assert all(d.platform == a.device for d in devices)
    result = dict(
        device=str(devices[0].device_kind),
        jax=jax.__version__,
        checkpoint_vision_weights=bool(a.weights) and not a.learned_kda,
        checkpoint_kda_weights=a.learned_kda,
        cases=[],
    )
    cases = [("deepseek", m, 1024) for m in (1764, 7056)]
    cases += [("merge", m, c) for c in (4096, 6144) for m in (144, 576)]
    cases += [("patch", m, 1024) for m in (576, 2304)]
    cases += [("kda", m, c) for c in (3072, 6144, 4608) for m in (128, 1024)]
    for seed in (872431, 872437) if a.learned_kda else (872311, 872329):
        for op, m, c in cases:
            if a.learned_kda and (op != "kda" or c == 4608):
                continue
            if (
                a.weights
                and not a.learned_kda
                and (op == "kda" or (op == "merge" and c != 4096))
            ):
                continue
            from functools import partial

            r = run(
                op,
                m,
                c,
                seed,
                a.pairs,
                partial(fixtures, weights=a.weights, learned_kda=a.learned_kda),
            )
            result["cases"].append(r)
            a.out.write_text(json.dumps(result, indent=2) + "\n")
            print(op, m, c, seed, round(r["saved"], 2), flush=True)
