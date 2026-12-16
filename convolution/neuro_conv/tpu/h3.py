"""H3 one-block ablation: give halo DMA and global statistics a common input."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P


def origins(h, w):
    return np.stack(
        np.meshgrid(np.arange(4) * h // 4, np.arange(4) * w // 4, indexing="ij"),
        axis=-1,
    ).astype(np.int32)


def make_early(mesh, runtime):
    """Use the H3 recipe sharded module for its partition, padding and activation contract."""

    def local(x, scale, shift, kernel, bias, origin):
        config = runtime.DEFAULT_CONFIG
        part = runtime.DEFAULT_PARTITION
        n, t, h, w, c = x.shape
        raw = runtime.spatial_halo(x, (1, 1), part)
        g = x.astype(jnp.float32).reshape(n, t, h, w, config.groups, -1)
        axes = (1, 2, 3, 5)
        count = t * h * w * (c // config.groups) * part.h * part.w
        mean = lax.psum(g.sum(axes, keepdims=True), part.axis_names) / count
        variance = (
            lax.psum(jnp.square(g - mean).sum(axes, keepdims=True), part.axis_names)
            / count
        )
        rg = raw.astype(jnp.float32).reshape(n, t, h + 2, w + 2, config.groups, -1)
        normalized = ((rg - mean) * lax.rsqrt(variance + config.eps)).reshape(raw.shape)
        activation = runtime.silu(
            (normalized * scale.astype(jnp.float32) + shift.astype(jnp.float32)).astype(
                x.dtype
            )
        )
        # Global zero padding is inserted AFTER the nonlinear operation in the reference.
        # Derive valid coordinates from the same sharded origin operand used by the bridge.
        y0, x0 = origin.reshape(2)
        yy = y0 + jnp.arange(-1, h + 1)
        xx = x0 + jnp.arange(-1, w + 1)
        valid = ((yy >= 0) & (yy < h * part.h))[:, None] & (
            (xx >= 0) & (xx < w * part.w)
        )[None, :]
        padded = jnp.where(
            valid[None, None, :, :, None], activation, jnp.zeros((), x.dtype)
        )
        y = lax.conv_general_dilated(
            padded,
            kernel,
            (1, 1, 1),
            ((1, 1), (0, 0), (0, 0)),
            dimension_numbers=("NTHWC", "THWIO", "NTHWC"),
            precision=lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        return (y + bias.astype(jnp.float32)).astype(x.dtype)

    tiled = P(None, None, "h", "w", None)
    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(tiled, P(), P(), P(), P(), P("h", "w", None)),
            out_specs=tiled,
            check_vma=False,
        )
    )
