"""Opt-in provider for AITER's version-one causal_conv1d_split_qkv contract."""

from hashlib import sha256
from pathlib import Path

import torch
from aiter import plugin

from . import qkv


def _run(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    k_dim,
    v_dim,
    cache_indices,
    has_initial_state,
    activation,
    pad_slot_id,
    block_m,
    block_n,
    num_warps,
    metadata,
    preserve_input_dtype,
):
    return qkv.prefill(
        x.T,
        weight,
        conv_states,
        cache_indices,
        cache_indices,
        has_initial_state,
        starts=query_start_loc,
        cache_launcher=True,
    )


def _eligible(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    k_dim,
    v_dim,
    cache_indices,
    has_initial_state,
    activation,
    pad_slot_id,
    block_m,
    block_n,
    num_warps,
    metadata,
    preserve_input_dtype,
):
    tensors = (
        x,
        weight,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
    )
    if not all(
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and t.device == x.device
        for t in tensors
    ):
        return False
    if not (
        x.is_cuda
        and torch.version.hip
        and x.dtype == conv_states.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and weight.shape == (4608, 4)
        and x.shape in ((4608, 128), (4608, 1024))
        and x.stride(0) == 1
        and k_dim == v_dim == 1536
        and bias is None
        and activation in ("swish", "silu")
        and pad_slot_id == -1
        and query_start_loc.shape == (2,)
        and query_start_loc.is_contiguous()
        and cache_indices.shape == has_initial_state.shape == (1,)
        and cache_indices.dtype in (torch.int32, torch.int64)
        and query_start_loc.dtype in (torch.int32, torch.int64)
        and has_initial_state.dtype in (torch.bool, torch.uint8)
        and conv_states.ndim == 3
        and conv_states.shape[1:] == (4608, 3)
        and conv_states.transpose(1, 2).is_contiguous()
    ):
        return False
    return (
        torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx950"
    )


class Provider:
    name = "neuro-conv"
    api_versions = {1}
    op_versions = {"causal_conv1d_split_qkv": {1}}

    def __init__(self):
        digest = sha256()
        for path in (Path(__file__), Path(qkv.__file__)):
            digest.update(path.read_bytes())
        self.candidate = plugin.KernelCandidate(
            provider=self.name,
            kernel_id="qkv-width4-f32-bf16",
            artifact_digest="sha256:" + digest.hexdigest(),
            run=_run,
        )

    def select(self, op, args, kwargs):
        if (
            op.name in self.op_versions
            and op.version == 1
            and _eligible(*args, **kwargs)
        ):
            return self.candidate
        return None
