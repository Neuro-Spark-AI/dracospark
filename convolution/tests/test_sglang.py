import pytest
import torch

from neuro_conv.sglang import try_kda_prefill


def test_cpu_falls_back():
    assert (
        try_kda_prefill(torch.zeros(2, 2), None, None, None, None, None, [2], 1, 1, 1)
        is None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a supported GPU")
@pytest.mark.parametrize(
    "rows,width", [(128, 3072), (1024, 3072), (128, 6144), (1024, 6144)]
)
@pytest.mark.parametrize("prefix", [True, False])
def test_single_sequence_dispatch(rows, width, prefix):
    cuda = torch.cuda
    if torch.version.hip:
        if cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
            pytest.skip("requires gfx950")
    elif cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    x = torch.randn(rows, width + 32, device="cuda", dtype=torch.bfloat16)[:, :width]
    taps = torch.randn(width, 4, device="cuda")
    state = torch.randn(2, 3, width, device="cuda", dtype=x.dtype).transpose(1, 2)
    slot = torch.tensor([1], dtype=torch.int32, device="cuda")
    initialized = torch.tensor([prefix], device="cuda")
    original = state.clone()
    args = (x, taps, None, state, slot, initialized)
    d = width // 3
    assert try_kda_prefill(*args, [rows // 2, rows // 2], d, d, d) is None
    torch.testing.assert_close(state, original, atol=0, rtol=0)
    parts = try_kda_prefill(*args, [rows], d, d, d)
    assert len(parts) == 3 and all(y.shape == (rows, d) for y in parts)
    previous = original[1].T if prefix else torch.zeros_like(original[1].T)
    windows = torch.cat((previous, x)).unfold(0, 4, 1).float()
    oracle = torch.nn.functional.silu((windows * taps).sum(-1))
    err = (torch.cat(parts, 1).float() - oracle).norm() / oracle.norm()
    assert err.item() < 0.004
    torch.testing.assert_close(state[1], x[-3:].T, atol=0, rtol=0)
    torch.testing.assert_close(state[0], original[0], atol=0, rtol=0)
