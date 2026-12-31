import pytest
import torch
from benchmarks.compare import case, check, forward_qkv
from neuro_conv import qkv, video, vision


@pytest.mark.parametrize(
    "name,shape", [("patch", (1024, 3, 2, 14, 14)), ("merge", (6144, 1024, 2, 2))]
)
def test_pack_order(name, shape):
    row = torch.arange(torch.tensor(shape[1:]).prod()).bfloat16().reshape(shape[1:])
    packed = vision.pack(name, row.expand(shape))
    want = row.flatten() if name == "patch" else row.permute(1, 2, 0).flatten()
    assert torch.equal(packed[0, : want.numel()], want)
    assert torch.count_nonzero(packed[:, want.numel() :]) == 0


def test_nonfinite_weight_guard():
    w = torch.zeros(128, 128, 3, 3, 3, dtype=torch.bfloat16)
    w[0, 1, 0, 2, 1] = float("inf")
    result = video.pack(w)
    assert not result.finite
    assert result.data[7, 0, 0, 1].isinf()


def test_qkv_rejects_rounded_weights():
    x = torch.zeros(1, 6, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP32"):
        qkv.prefill(x, x, None, None, None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize(
    "name,size",
    [
        ("patch", 33),
        ("merge", 7),
        ("qkv", 128),
        ("qkv", 1024),
        ("symmetric", 5),
        ("causal", 7),
    ],
)
def test_device_parity(name, size):
    torch.manual_seed(73)
    torch.backends.cudnn.allow_tf32 = False
    native, trial, _, states = case(name, size, "cuda")
    check(native(), trial(), states)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize(
    "length,source,dest,prefix",
    [
        (1, 1, 1, True),
        (2, 0, 1, True),
        (7, 0, 0, False),
        (0, 0, 0, True),
        (2, -1, 0, True),
        (2, 0, -1, True),
    ],
)
def test_state_edges(length, source, dest, prefix):
    t, c = 11, 30
    x = torch.randn(t, c, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(c, 4, device="cuda")
    state = torch.randn(2, 3, c, device="cuda", dtype=x.dtype).transpose(1, 2)
    expected = state.clone()

    def scalar(n):
        return torch.tensor([n], device=x.device)

    start = 2
    out = qkv.prefill(
        x,
        w,
        state,
        scalar(source),
        scalar(dest),
        scalar(prefix),
        starts=torch.tensor([start, start + length], device=x.device),
    )
    if dest < 0:
        assert all(torch.count_nonzero(a[start : start + length]) == 0 for a in out)
    elif length:
        work = expected.clone()
        if not prefix or source < 0:
            work[max(0, source)].zero_()
        ref = forward_qkv(x[start : start + length], w, work, max(0, source), dest)
        expected[dest].copy_(work[dest])
        check(ref, tuple(a[start : start + length] for a in out))
    torch.testing.assert_close(state, expected, rtol=0, atol=0)
