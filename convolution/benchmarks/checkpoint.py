"""Read selected BF16 checkpoint tensors for vision replay without loading a model."""

import json
from pathlib import Path

import numpy as np

PROJECTIONS = {
    "deepseek": "ds-vision.patch_embed.proj",
    "merge": "glm-model.visual.downsample",
    "patch": "glm-model.visual.patch_embed.proj",
}


def read_bf16(root, name):
    meta = json.loads((Path(root) / (name + ".json")).read_text())
    if meta["dtype"] != "BF16":
        raise ValueError(f"{name} requires BF16")
    return np.fromfile(Path(root) / (name + ".bin"), dtype="<u2").reshape(meta["shape"])


def torch_weights(root, case, device):
    import torch

    return tuple(
        torch.from_numpy(read_bf16(root, PROJECTIONS[case] + "." + p))
        .view(torch.bfloat16)
        .to(device)
        for p in ("weight", "bias")
    )


def jax_weights(root, case):
    import jax.numpy as jnp
    from ml_dtypes import bfloat16

    w, b = (
        read_bf16(root, PROJECTIONS[case] + "." + p).view(bfloat16)
        for p in ("weight", "bias")
    )
    # PyTorch checkpoints store OI followed by spatial axes; JAX kernels use spatial IO.
    axes = (*range(2, w.ndim), 1, 0)
    return jnp.asarray(np.ascontiguousarray(w.transpose(axes))), jnp.asarray(b)


def rank_zero_taps(root, channels):
    """Recreate GLM layer zero's Q/K/V rank-zero rows and FP32 runtime parameters."""
    import torch

    d = channels // 3
    taps = []
    for letter in "qkv":
        key = f"glm-model.language_model.layers.0.self_attn.{letter}_conv1d.weight"
        tensor = torch.from_numpy(read_bf16(root, key)).view(torch.bfloat16)
        if tensor.shape != (8192, 1, 4) or channels not in (3072, 6144):
            raise ValueError("Expected a GLM Flash TP4 or TP8 filter")
        taps.append(tensor[:d, 0])
    return torch.cat(taps).to(device="cuda", dtype=torch.float32)
