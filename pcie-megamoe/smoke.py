"""Synthetic smoke test only. No checkpoint, network access or performance claims."""

import argparse
from types import SimpleNamespace

import torch
import torch.distributed as dist
from layer import Layer
from shapes import batch, models

import eval_harness as h
from common import gather, init


def fixture(name, rank):
    spec = models[name]
    n = spec.e // spec.world
    device = torch.device("cuda", rank)
    gen = torch.Generator(device=device)

    def pair(rows, cols, leading=(), fp8=False):
        if fp8:
            w = torch.randn((rows, cols), device=device, generator=gen)
            return (
                w.to(torch.float8_e4m3fn).view(torch.uint8),
                torch.full((rows // 32, cols // 32), 121, dtype=torch.uint8, device=device),
            )
        return (
            torch.randint(
                0, 256, (*leading, rows, cols // 2), dtype=torch.uint8, device=device, generator=gen
            ),
            torch.full((*leading, rows, cols // 32), 119, dtype=torch.uint8, device=device),
        )

    gen.manual_seed(72 + rank)
    routed = (*pair(2 * spec.i, spec.h, (n,)), *pair(spec.h, spec.i, (n,)))
    gen.manual_seed(71)
    shared = (
        *pair(2 * spec.i, spec.h, fp8=name == "dsv41"),
        *pair(spec.h, spec.i, fp8=name == "dsv41"),
    )
    gate = (
        torch.zeros((1, spec.h), device=device, dtype=torch.bfloat16) if name == "qwen38" else None
    )
    return SimpleNamespace(s=spec, w=routed, sh=shared, gate=gate)


def run(args):
    rank, world = init("nccl")
    if world != models[args.model].world:
        raise ValueError("wrong number of workers")
    group = dist.new_group(backend="gloo")
    with torch.cuda.stream(torch.cuda.Stream()):
        weights = fixture(args.model, rank)
        oracle = h.Oracle(weights)
        for m in args.rows:
            op = Layer(args.model, m, weights.w, weights.sh, group, weights.gate)
            data = [
                tuple(t.cuda() for t in batch(weights.s, m, j, rank, rt))
                for j, rt in enumerate(("hot", "ragged"))
            ]
            data[0][2][0, 0] = 0
            empty = tuple(torch.zeros_like(t) for t in data[0])
            empty[1].fill_(-1)
            data.append(empty)
            refs = [oracle.run(sample) for sample in data]
            buf = tuple(torch.empty_like(t) for t in data[0])
            graph, out, metrics, expected = h.validate(op, buf, data, refs, args.model != "dsv41")
            if not all(v["val_ok"] for v in gather(metrics, group)):
                raise RuntimeError(
                    f"acceptance failed on {args.model}, M={m}, rank={rank}: {metrics}"
                )
            h.copy(buf, data[1])
            # Recreate a long-lived workspace just below a signed barrier wrap.
            # The reset must be inside the captured graph as well as eager calls.
            op.op.pool["state"][2:12].fill_(2147483016)
            graph.replay()
            if op.op.pool["state"][2:12].abs().max().item() >= 1000000:
                raise RuntimeError("local grid state survived graph replay")
            ok = all(torch.equal(a, b) for a, b in zip(out, expected[1]))
            if not all(gather(ok, group)):
                raise RuntimeError("postcheck failed")
            del graph, out, refs
            op.close()
            if rank == 0:
                print("PASS", args.model, m, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=models)
    parser.add_argument("--rows", nargs="+", type=int, default=[8, 64, 4096])
    run(parser.parse_args())
