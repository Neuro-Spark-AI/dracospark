"""BF16 DeepSeek-V4.1 vision projection for B300, keeping the checkpoint row order."""

import torch
import torch.nn.functional as F


def pad_weight(weight):
    if weight.shape != (1024, 588) or weight.dtype != torch.bfloat16:
        raise ValueError("expected the BF16 RGB patch projection [1024,588]")
    return F.pad(weight, (0, 52))


def project(rows, packed, bias):
    if rows.ndim != 2 or rows.shape[1] != 588 or rows.dtype != torch.bfloat16:
        raise ValueError("expected flattened BF16 14x14 RGB patches")
    if (
        packed.shape != (1024, 640)
        or packed.dtype != rows.dtype
        or packed.device != rows.device
    ):
        raise ValueError("expected a matching BF16 padded filter")
    return F.linear(F.pad(rows, (0, 52)), packed, bias)


def try_project(x, layer):
    """Prepare from current weights on every eligible call, including after a reload."""
    if (
        layer.training
        or torch.is_grad_enabled()
        or not x.is_cuda
        or torch.version.hip
        or x.dtype != torch.bfloat16
        or x.size(0) not in (1764, 7056)
        or x.numel() != x.size(0) * 588
        or not x.is_contiguous()
        or layer.weight.shape != (1024, 588)
        or layer.weight.dtype != x.dtype
        or layer.weight.device != x.device
        or (layer.bias is not None and layer.bias.dtype != x.dtype)
        or torch.cuda.get_device_capability(x.device) != (10, 3)
    ):
        return None
    return project(x.flatten(1), pad_weight(layer.weight), layer.bias)
