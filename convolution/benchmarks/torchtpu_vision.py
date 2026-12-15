"""TorchTPU eager operator replays for the Flash vision projections."""

import json
import random
import statistics
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from neuro_conv.nvidia import prepared_linear


def measure(op, m, seed):
    torch.manual_seed(seed)
    dims = (3, 14, 14) if op == "deepseek" else (1024, 2, 2)
    c = 1024 if op == "deepseek" else 4096
    bf = torch.bfloat16
    x = torch.randn(m, *dims, dtype=bf)
    w = torch.randn(c, *dims, dtype=bf) * 0.02
    b = torch.randn(c, dtype=bf)
    oracle = F.linear(x.flatten(1).float(), w.flatten(1).float(), b.float())
    if op == "merge":
        x = x.contiguous(memory_format=torch.channels_last)
    x, w, b = (v.to("tpu") for v in (x, w, b))
    if op == "merge":
        packed = prepared_linear.pack("merge", w)
        native = lambda: F.conv2d(x, w, b, stride=2)
        trial = lambda: prepared_linear.project("merge", x, packed, b)
    else:
        rows = x.flatten(1)
        wt = w.flatten(1)
        native = lambda: F.linear(rows, wt, b)
        trial = lambda: F.conv2d(x, w, b).flatten(1)
    funcs = {"baseline": native, "candidate": trial, "aa": native}
    errors = {}
    for k, fn in funcs.items():
        y = fn().cpu().reshape(m, c).float()
        errors[k] = float((y - oracle).norm() / oracle.norm())
        assert errors[k] < 0.004, (k, errors)
        for _ in range(4):
            fn()
        torch.tpu.synchronize()
    obs = []
    rng = random.Random(seed)
    for i in range(18):
        if i % 3 == 0:
            order = list(funcs)
            rng.shuffle(order)
        rot = i % 3
        row = {}
        for k in order[rot:] + order[:rot]:
            torch.tpu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(4):
                funcs[k]()
                torch.tpu.synchronize()
            row[k] = (time.perf_counter_ns() - start) / 4000
        obs.append(row)
    return dict(
        op=op,
        rows=m,
        channels=c,
        seed=seed,
        relative_l2=errors,
        paired_us=obs,
        median_us={k: statistics.median(o[k] for o in obs) for k in funcs},
        saved=statistics.median(
            100 * (1 - o["candidate"] / o["baseline"]) for o in obs
        ),
        aa=statistics.median(100 * (1 - o["aa"] / o["baseline"]) for o in obs),
    )


if __name__ == "__main__":
    import torch_tpu  # noqa: F401

    out = dict(torch=torch.__version__, cases=[])
    with torch.inference_mode():
        for seed in (872383, 872393):
            for op, m in [
                ("deepseek", 1764),
                ("deepseek", 7056),
                ("merge", 144),
                ("merge", 576),
            ]:
                r = measure(op, m, seed)
                out["cases"].append(r)
                print(op, m, r["saved"], flush=True)
                Path("torchtpu.json").write_text(json.dumps(out, indent=2) + "\n")
