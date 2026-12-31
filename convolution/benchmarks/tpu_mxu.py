"""Compare fixed MXU tiles against the native JAX/XLA projection."""

import functools
import json
from pathlib import Path
import jax
import jax.numpy as jnp
from benchmarks.tpu_flash import fixtures, run
from neuro_conv.tpu.flash import mxu_project


def mxu_fixtures(shape, op, m, c, seed):
    native, prepared = fixtures(op, m, c, seed)
    x, w, b = native[1] if op == "deepseek" else prepared[1]
    bk = 256
    padded = jnp.pad(w, ((0, -w.shape[0] % bk), (0, 0)))
    return native, (
        functools.partial(mxu_project, block_m=shape[0], block_n=shape[1], block_k=bk),
        (x, padded, b),
    )


if __name__ == "__main__":
    assert jax.devices()[0].platform == "tpu"
    out = dict(device=jax.devices()[0].device_kind, screen=[], holdout=[])
    cases = [("deepseek", m, 1024) for m in (1764, 7056)] + [
        ("merge", m, 4096) for m in (144, 576)
    ]
    for op, m, c in cases:
        screen = []
        for shape in [(128, 256), (256, 256)]:
            r = run(op, m, c, 872341, 9, functools.partial(mxu_fixtures, shape))
            r["tile"] = shape
            screen.append(r)
            out["screen"].append(r)
        chosen = min(screen, key=lambda r: r["median_us"]["candidate"])["tile"]
        for seed in (872353, 872369):
            r = run(op, m, c, seed, 18, functools.partial(mxu_fixtures, chosen))
            r["tile"] = chosen
            out["holdout"].append(r)
            print(op, m, chosen, round(r["saved"], 2), flush=True)
            Path("mxu.json").write_text(json.dumps(out, indent=2) + "\n")
