"""Prepared cuBLAS linear projection of disjoint BF16 GLM-5.4 vision windows."""

import torch
from torch import Tensor
from torch.nn import functional as F


_PATCH_SHAPE = (3, 2, 14, 14)
_MERGE_SHAPE = (1024, 2, 2)


def pack(case: str, weight: Tensor) -> Tensor:
    """Prepare contiguous [O, K] weights in the activation's storage order."""
    if case == "patch":
        kernel_shape = _PATCH_SHAPE
    elif case == "merge":
        kernel_shape = _MERGE_SHAPE
    else:
        raise ValueError(f"unknown projection case {case!r}")

    if weight.dtype != torch.bfloat16 or weight.layout != torch.strided:
        raise ValueError("weight must be a strided BF16 tensor")
    if weight.shape[1:] != kernel_shape or weight.ndim != len(kernel_shape) + 1:
        raise ValueError(f"{case} weight must have trailing dimensions {kernel_shape}")

    if case == "merge":
        weight = weight.permute(0, 2, 3, 1)  # O, H, W, C
    return weight.contiguous().flatten(1)


def project(case: str, x: Tensor, packed: Tensor, bias: Tensor | None = None) -> Tensor:
    """Project one patch or window per batch entry, preserving conv rank."""
    if x.dtype != torch.bfloat16 or x.layout != torch.strided:
        raise ValueError("x must be a strided BF16 tensor")

    if case == "patch":
        if x.ndim != 5 or x.shape[1:] != _PATCH_SHAPE or not x.is_contiguous():
            raise ValueError("patch input must be contiguous [M, 3, 2, 14, 14]")
        rows = x.view(x.size(0), 1176)
    elif case == "merge":
        if (
            x.ndim != 4
            or x.shape[1:] != _MERGE_SHAPE
            or not x.is_contiguous(memory_format=torch.channels_last)
        ):
            raise ValueError("merge input must be channels-last [M, 1024, 2, 2]")
        # The permutation exposes the physical order. view guarantees no copy.
        rows = x.permute(0, 2, 3, 1).view(x.size(0), 4096)
    else:
        raise ValueError(f"unknown projection case {case!r}")

    if (
        packed.ndim != 2
        or packed.size(1) != rows.size(1)
        or packed.dtype != x.dtype
        or packed.device != x.device
        or packed.layout != torch.strided
        or not packed.is_contiguous()
    ):
        raise ValueError("packed must be contiguous [O, K] BF16 on the input device")

    out_channels = packed.size(0)
    if bias is not None and (
        bias.shape != (out_channels,)
        or bias.dtype != x.dtype
        or bias.device != x.device
        or bias.layout != torch.strided
    ):
        raise ValueError("bias must be strided [O] BF16 on the input device")

    output = F.linear(rows, packed, bias)
    return output.view(x.size(0), out_channels, *([1] * (x.ndim - 2)))
