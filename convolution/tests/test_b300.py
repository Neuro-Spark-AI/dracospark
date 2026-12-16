import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from neuro_conv.nvidia import kimi, pika, prepared_linear

b300 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip
    or torch.cuda.get_device_capability() != (10, 3),
    reason="requires a B300",
)


@pytest.mark.parametrize(
    "fn,args",
    [
        (
            kimi._prefill_kernel,
            [
                "*bf16",
                "*fp32",
                "*bf16",
                "*i32",
                "*i32",
                "*i1",
                "*bf16",
                None,
                128,
                1536,
                2,
                6284,
                1,
                4,
                1,
                13824,
                1,
                4608,
                8,
                128,
            ],
        ),
        (
            kimi._rolling,
            [
                "*bf16",
                "*fp32",
                "*bf16",
                "*i32",
                "*i32",
                "*i1",
                "*bf16",
                1024,
                1536,
                6284,
                13824,
                4608,
                2,
                8,
                256,
                1,
                1,
            ],
        ),
        (
            pika._spatial_halo,
            ["*bf16", "*bf16", 512, 3, 32, 32, 3 * 34 * 34 * 512, 1024],
        ),
    ],
)
def test_compile_sm103(fn, args):
    fields = dict(zip(fn.arg_names, args, strict=True))
    const = {k: v for k, v in fields.items() if not isinstance(v, str)}
    sig = {k: "constexpr" if k in const else v for k, v in fields.items()}
    kernel = triton.compile(
        ASTSource(fn, sig, const),
        target=GPUTarget("cuda", 103, 32),
        options={"num_warps": 4},
    )
    assert kernel.asm["cubin"].startswith(b"\x7fELF")


@b300
@pytest.mark.parametrize("t", [128, 1024])
def test_kimi(t):
    torch.manual_seed(42024)
    x = torch.randn(t, 6284, device="cuda", dtype=torch.bfloat16)[:, :4608]
    w = torch.randn(4608, 4, device="cuda")
    for src, dst, active in [
        (0, 1, True),
        (1, 1, True),
        (1, 1, False),
        (-1, 1, True),
        (0, -1, True),
    ]:
        state = torch.randn(2, 3, 4608, device="cuda", dtype=x.dtype).transpose(1, 2)
        want = state.clone()
        hist = want[src].T if active and src >= 0 else torch.zeros_like(want[0].T)
        seq = torch.cat((hist, x))
        ref = torch.nn.functional.silu(
            (seq.unfold(0, 4, 1).float() * w).sum(-1)
        ).bfloat16()
        if dst >= 0:
            want[dst].copy_(seq[-3:].T)
        else:
            ref.zero_()

        def slot(i):
            return torch.tensor([i], device="cuda", dtype=torch.int32)

        result = kimi.prefill(
            x, w, state, slot(src), slot(dst), torch.tensor([active], device="cuda")
        )
        torch.testing.assert_close(state, want, atol=0, rtol=0)
        assert all(tensor.is_contiguous() for tensor in result)
        assert (
            torch.cat(result, -1).float() - ref
        ).norm() / ref.float().norm().clamp_min(1) < 0.004


@b300
@pytest.mark.parametrize("shape", pika._PLANS)
def test_pika(shape):
    from torch.nn import functional as F

    _, c, *_ = shape

    def make(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x = make(shape).contiguous(memory_format=torch.channels_last_3d)
    r = make(shape).contiguous(memory_format=torch.channels_last_3d)
    w = make((c, c, 3, 3, 3))
    b = make((c,))
    with pika.prepared(x, w, b, r) as run:
        actual = run(x, r)
        halo = F.pad(F.pad(x, (1, 1, 1, 1, 0, 0), mode="reflect"), (0, 0, 0, 0, 2, 0))
        ref = (
            F.conv3d(halo.float(), w.float())
            + b.float()[None, :, None, None, None]
            + r.float()
        ).bfloat16()
        assert actual.stride() == x.stride()
        assert (actual.float() - ref).norm() / ref.float().norm() < 0.008


def test_prepared_patch():
    x = torch.randn(2, 3, 2, 14, 14, dtype=torch.bfloat16)
    w = torch.randn(8, 3, 2, 14, 14, dtype=x.dtype)
    b = torch.randn(8, dtype=x.dtype)
    out = prepared_linear.project("patch", x, prepared_linear.pack("patch", w), b)
    ref = torch.nn.functional.conv3d(x, w, b)
    torch.testing.assert_close(out, ref, atol=0.25, rtol=0.015)
