"""Run against the installed provider and upstream AITER on gfx950."""

import pytest
import torch
from benchmarks.compare import check


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(),
    reason="requires ROCm AITER and gfx950",
)
@pytest.mark.parametrize("t", [128, 1024])
def test_real_aiter_route(t):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("requires gfx950")
    plugin = pytest.importorskip("aiter.plugin")
    from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import (
        causal_conv1d_split_qkv_triton_tile_fn as op,
    )

    assert plugin.validate("neuro-conv")
    x = torch.randn(t, 6284, device="cuda", dtype=torch.bfloat16)[:, :4608].T
    w = torch.randn(4608, 4, device="cuda")
    state = torch.randn(2, 3, 4608, device="cuda", dtype=x.dtype).transpose(1, 2)
    copy = state.clone(memory_format=torch.preserve_format)
    starts = torch.tensor([0, t], dtype=torch.int32, device=x.device)
    slot = starts[:1]
    init = torch.tensor([True], device=x.device)
    try:
        plugin.configure(source="baseline test", enable=[])
        native = op(x, w, None, state, starts, 1536, 1536, slot, init)
        plugin.configure(source="provider test", enable=["neuro-conv"])
        candidate = op(x, w, None, copy, starts, 1536, 1536, slot, init)
        assert plugin.last_decision().provider == "neuro-conv"
        check(native, candidate, (state, copy))
        assert (
            plugin.explain(
                "causal_conv1d_split_qkv",
                x,
                w.bfloat16(),
                None,
                copy,
                starts,
                1536,
                1536,
                slot,
                init,
            ).decision.provider
            is None
        )
    finally:
        plugin.configure(source="provider test teardown", enable=[])
