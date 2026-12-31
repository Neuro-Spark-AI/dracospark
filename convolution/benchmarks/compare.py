"""Paired operator benchmarks on synthetic tensors. Run from an installed checkout."""

import argparse
import json
import statistics

import torch
import torch.nn.functional as F
import triton

from neuro_conv import qkv, video, vision


def forward_qkv(x, w, state, src, dst):
    """Eager mixed-precision oracle, including updating the destination cache."""
    history = state[src].T
    joined = torch.cat((history, x), dim=0)
    windows = joined.unfold(0, 4, 1)
    y = F.silu((windows.float() * w).sum(-1)).bfloat16()
    state[dst].copy_(joined[-3:].T)
    return tuple(part.contiguous() for part in y.chunk(3, dim=-1))


def case(name, size, device):
    bf = torch.bfloat16

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=bf)

    if name in ("patch", "merge"):
        dims, n = ((3, 2, 14, 14), 1024) if name == "patch" else ((1024, 2, 2), 6144)
        x, w, bias = rand(size, *dims), rand(n, *dims), rand(n)
        if name == "merge":
            x = x.contiguous(memory_format=torch.channels_last)
        packed = vision.pack(name, w)
        native = F.conv3d if name == "patch" else F.conv2d
        return (
            lambda: native(x, w, bias),
            lambda: vision.project(name, x, packed, bias),
            f"torch.{native.__name__}",
            None,
        )

    if name == "qkv":
        x = rand(size, 6284)[:, :4608]
        w = torch.randn((4608, 4), dtype=torch.float32, device=device)
        a = rand(2, 3, 4608).transpose(1, 2)
        b = a.clone(memory_format=torch.preserve_format)
        src = torch.tensor([0], dtype=torch.int32, device=device)
        dst = torch.tensor([1], dtype=torch.int32, device=device)
        init = torch.tensor([True], device=device)
        return (
            lambda: forward_qkv(x, w, a, 0, 1),
            lambda: qkv.prefill(x, w, b, src, dst, init),
            "eager FP32 four-tap PyTorch reference",
            (a, b),
        )

    c = 512 if name == "symmetric" else 128
    x, w, bias = rand(1, c, 3, size, size), rand(c, c, 3, 3, 3) * 0.01, rand(c)
    packed = video.pack(w)
    if name == "symmetric":
        return (
            lambda: F.conv3d(x, w, padding=1) + bias.view(1, c, 1, 1, 1),
            lambda: video.symmetric3d(x, packed, bias),
            "torch.conv3d + bias",
            None,
        )

    x = x.contiguous(memory_format=torch.channels_last_3d)
    residual = torch.randn_like(x)

    def native():
        padded = F.pad(F.pad(x, (1, 1, 1, 1, 0, 0), mode="reflect"), (0, 0, 0, 0, 2, 0))
        # FP32 convolution preserves the single rounding after both epilogue adds.
        return (
            F.conv3d(padded.float(), w.float(), bias.float()) + residual.float()
        ).bfloat16()

    return (
        native,
        lambda: video.causal3d(x, packed, bias, residual),
        "PyTorch FP32 oracle + residual",
        None,
    )


def check(ref, trial, states=None):
    if isinstance(ref, torch.Tensor):
        ref, trial = (ref,), (trial,)
    for a, b in zip(ref, trial, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
        assert torch.isfinite(b).all()
        rel = (a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-12)
        if rel.item() > 0.004:
            raise AssertionError(f"relative L2 error {rel.item():.5f} exceeds 0.004")
    if states:
        torch.testing.assert_close(*states, rtol=0, atol=0)


def run(name, size, pairs, repeats):
    native, trial, baseline, states = case(name, size, "cuda")
    check(native(), trial(), states)

    def sample(fn):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(repeats):
            fn()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000 / repeats

    for fn in (native, trial):
        sample(fn)
    deltas, native_us, trial_us = [], [], []
    for i in range(pairs):
        if i % 2:
            t, n = sample(trial), sample(native)
        else:
            n, t = sample(native), sample(trial)
        native_us.append(n)
        trial_us.append(t)
        deltas.append(100 * (1 - t / n))
    print(
        json.dumps(
            dict(
                op=name,
                size=size,
                baseline=baseline,
                scope="eager operator",
                paired_gain_percent=statistics.median(deltas),
                pairs=pairs,
                repeats=repeats,
                native_us=native_us,
                neuro_conv_us=trial_us,
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                triton=triton.__version__,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["qkv", "patch", "merge", "symmetric", "causal"])
    parser.add_argument(
        "--size",
        type=int,
        required=True,
        help="token/row count or square spatial width",
    )
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.pairs, args.repeats, args.size) < 1:
        parser.error("size, pairs and repeats must be positive")
    torch.manual_seed(739)
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        run(args.op, args.size, args.pairs, args.repeats)
