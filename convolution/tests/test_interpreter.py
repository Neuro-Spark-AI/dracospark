"""Set TRITON_INTERPRET=1 to check device code on CPU with synthetic operands."""

import os

import pytest
import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from neuro_conv import qkv

pytestmark = pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1",
    reason="run separately with TRITON_INTERPRET=1",
)


@triton.jit
def _interpreter_cast(X, Y, N: tl.constexpr):
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    v = tl.load(X + i, i < N, other=0)
    tl.store(Y + i, v.to(tl.bfloat16, fp_downcast_rounding="rtne"), i < N)


@pytest.mark.parametrize(
    "length,src,dst,init",
    [
        (0, 0, 0, True),
        (1, 0, 0, True),
        (2, 0, 1, True),
        (5, 1, 1, True),
        (9, 0, 1, False),
        (2, -1, 1, True),
        (2, 0, -1, True),
        (2, 0, 2, True),
    ],
)
def test_qkv_window(length, src, dst, init):
    t, c = 14, 51
    torch.manual_seed(821)
    x = torch.randn(t, c + 9, dtype=torch.bfloat16)[:, :c]
    w = torch.randn(c, 4)
    state = torch.randn(2, 3, c, dtype=x.dtype).transpose(1, 2)
    expected = state.clone()
    out = torch.full((3, t, c // 3), -101, dtype=x.dtype)
    start = 3

    def ints(n):
        return torch.tensor(n, dtype=torch.int32)

    qkv._prefill_kernel[(1, 4, 3)](
        x,
        w,
        state,
        ints([src]),
        ints([dst]),
        torch.tensor([init]),
        out,
        ints([start, start + length]),
        t,
        c // 3,
        2,
        *x.stride(),
        *w.stride(),
        *state.stride(),
        4,
        32,
        num_warps=1,
    )
    assert (out[:, :start] == -101).all() and (out[:, start + length :] == -101).all()
    actual = out[:, start : start + length]
    if length and 0 <= dst < 2:
        work = expected.clone()
        if not init or src < 0:
            work[max(src, 0)].zero_()
        joined = torch.cat((work[max(src, 0)].T, x[start : start + length]))
        ref = F.silu((joined.unfold(0, 4, 1).float() * w).sum(-1)).contiguous()
        expected[dst] = joined[-3:].T
        # Isolate the interpreter's BF16 conversion from the convolution math.
        # The hardware tests compare to PyTorch's round-to-nearest directly.
        cast = torch.empty_like(ref, dtype=torch.bfloat16)
        _interpreter_cast[(triton.cdiv(ref.numel(), 64),)](ref, cast, ref.numel())
        torch.testing.assert_close(
            torch.cat(actual.unbind(), dim=1), cast, rtol=0, atol=0
        )
    else:
        assert torch.count_nonzero(actual) == 0
    torch.testing.assert_close(state, expected, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["patch", "merge"])
def test_projection_tile_in_physical_order(case):
    from neuro_conv import vision

    window, n, k, packed_k = vision._shape(case)
    torch.manual_seed(36)
    x = torch.randint(-2, 3, (3, *window)).bfloat16()
    if case == "merge":
        x = x.contiguous(memory_format=torch.channels_last)
    w = torch.randint(-1, 2, (32, *window)).bfloat16()
    w.flatten(1)[:, 1::2] = 0
    # Use the public packer on repeated channels, then inspect the first output tile.
    weights = w.repeat(n // 32, *([1] * len(window)))
    packed = vision.pack(case, weights)
    bias = torch.ones(n, dtype=x.dtype)
    out = torch.empty(3, n, dtype=x.dtype)
    # Triton 3.6's CPU dot interprets BF16 storage as uint16. FP32 operands
    # carrying the exact BF16 values exercise indexing and accumulation here.
    vision._project_kernel[(1,)](
        x.float(), packed.float(), bias, out, 3, n, k, packed_k, True, 1, 16, 32, 64, 1
    )
    conv = F.conv3d if case == "patch" else F.conv2d
    ref = conv(x.float(), w.float(), bias[:32].float()).view(3, 32).bfloat16()
    torch.testing.assert_close(out[:, :32], ref, rtol=0, atol=0)


def test_video_boundaries():
    from neuro_conv import video, _dense3d, _causal3d

    # Spatially asymmetric taps distinguish reflection from zero padding.
    d, h, w, c = 3, 3, 4, 128
    x = (
        (torch.arange(d * h * w).reshape(1, 1, d, h, w) % 8)
        .expand(1, c, d, h, w)
        .bfloat16()
        .contiguous(memory_format=torch.channels_last_3d)
    )
    weight = torch.zeros(c, c, 3, 3, 3, dtype=x.dtype)
    idx = torch.arange(c)
    weight[idx, idx, 0, 0, 2] = 1
    weight[idx, idx, 2, 2, 0] = -1
    data = video.pack(weight).data
    out = torch.empty_like(x)
    bias = torch.ones(c, dtype=x.dtype)
    residual = torch.full_like(x, 2)
    reflected = F.pad(x.float(), (1, 1, 1, 1, 0, 0), mode="reflect")
    halo = torch.empty(d, h + 2, w + 2, c, dtype=x.dtype)
    _causal3d._spatial_halo[(triton.cdiv(halo.numel(), 256),)](
        x, halo, c, d, h, w, halo.numel(), 256
    )
    _causal3d._live_conv[(d * 4, 1, 1)](
        halo.float(),
        data.float(),
        out,
        None,
        bias,
        residual,
        c,
        d,
        h,
        w,
        1,
        16,
        32,
        32,
        8,
        0,
    )
    ref = (
        F.conv3d(F.pad(reflected, (0, 0, 0, 0, 2, 0)), weight.float(), bias.float())
        + residual.float()
    )
    torch.testing.assert_close(out, ref.bfloat16(), rtol=0, atol=0)
    padded = F.pad(x, (1, 1, 1, 1, 1, 1)).contiguous(
        memory_format=torch.channels_last_3d
    )
    _dense3d._conv_gemm[(triton.cdiv(d * h * w, 16) * 4, 1)](
        padded.float(), data.float(), out, None, None, c, d, h, w, 16, 32, 32, 8, 1
    )
    ref = F.conv3d(x.float(), weight.float(), padding=1)
    torch.testing.assert_close(out, ref.bfloat16(), rtol=0, atol=0)
