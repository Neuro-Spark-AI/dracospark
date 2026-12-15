"""Opt-in adapter for SGLang's normal single-sequence KDA extend path."""

import torch


def try_kda_prefill(
    x, weight, bias, state, slot, initialized, seq_lens_cpu, q_dim, k_dim, v_dim
):
    """Return Q/K/V or None for native fallback. The caller owns the cache slot."""
    if (
        x.ndim != 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or bias is not None
        or not isinstance(seq_lens_cpu, (tuple, list))
        or len(seq_lens_cpu) != 1
        or not isinstance(seq_lens_cpu[0], int)
        or seq_lens_cpu[0] != x.size(0)
    ):
        return None
    t, c = x.shape
    if (
        t not in (128, 1024)
        or c not in (3072, 4608, 6144)
        or q_dim != k_dim
        or k_dim != v_dim
        or 3 * q_dim != c
        or x.stride(1) != 1
        or x.stride(0) * t >= 2**31
        or not all(
            isinstance(a, torch.Tensor)
            and a.device == x.device
            and a.layout == torch.strided
            for a in (weight, state, slot, initialized)
        )
        or weight.shape != (c, 4)
        or weight.dtype != torch.float32
        or not weight.is_contiguous()
        or state.ndim != 3
        or state.dtype != x.dtype
        or state.shape[1:] != (c, 3)
        or not state.shape[0]
        or state.numel() >= 2**31
        or not state.transpose(1, 2).is_contiguous()
        or slot.shape != (1,)
        or slot.dtype not in (torch.int32, torch.int64)
        or initialized.shape != (1,)
        or initialized.dtype not in (torch.bool, torch.uint8)
    ):
        return None
    if torch.version.hip:
        if (
            torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
            != "gfx950"
        ):
            return None
        from .qkv import prefill
    else:
        if torch.cuda.get_device_capability(x.device) != (10, 3):
            return None
        from .nvidia.kimi import prefill
    return prefill(x, weight, state, slot, slot, initialized)
