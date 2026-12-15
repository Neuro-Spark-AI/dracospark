"""JAX operator candidates for frozen BF16 vision projections and width-four KDA."""

import jax
import jax.numpy as jnp


def project(rows, packed_weight, bias):
    """Packed weight has shape [K, O] in the physical order of each window."""
    y = jnp.matmul(
        rows.reshape(rows.shape[0], -1),
        packed_weight,
        preferred_element_type=jnp.float32,
    )
    return (y + bias.astype(jnp.float32)).astype(rows.dtype)


def prefill(activations, weights, history):
    """One sequence with initialized history [3,C] and FP32 weights [C,4]."""
    if (
        activations.ndim != 2
        or activations.dtype != jnp.bfloat16
        or weights.shape != (activations.shape[1], 4)
        or weights.dtype != jnp.float32
        or history.shape != (3, activations.shape[1])
        or history.dtype != activations.dtype
        or activations.shape[1] % 3
    ):
        raise ValueError(
            "expected token-major BF16 QKV, three history frames and four FP32 taps"
        )
    rows = activations.shape[0]
    joined = jnp.concatenate((history, activations), axis=0)
    acc = sum(
        joined[k : k + rows].astype(jnp.float32) * weights[:, k] for k in range(4)
    )
    values = jax.nn.silu(acc).astype(activations.dtype)
    return (*jnp.split(values, 3, axis=1), joined[-3:])


def pad_project(rows, packed_weight, bias):
    """Accept a prepacked [padded K,O] weight, paying the input-pad cost."""
    flat = rows.reshape(rows.shape[0], -1)
    return project(
        jnp.pad(flat, ((0, 0), (0, packed_weight.shape[0] - flat.shape[1]))),
        packed_weight,
        bias,
    )


def mxu_project(rows, packed_weight, bias, *, block_m=128, block_n=256, block_k=256):
    """Use TPU MXUs for disjoint windows, fusing FP32 bias before the BF16 store.

    The [K,O] filter must be pre-padded to block_k. Token padding and removal
    are charged to the caller. Output channels must be divisible by block_n.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows = rows.reshape(rows.shape[0], -1)
    m, k = rows.shape
    kp, n = packed_weight.shape
    if kp < k or kp % block_k or n % block_n or bias.shape != (n,):
        raise ValueError("incorrectly packed TPU projection weights")
    padded = jnp.pad(rows, ((0, -m % block_m), (0, kp - k)))

    def kernel(x, w, b, y, acc):
        step = pl.program_id(2)

        @pl.when(step == 0)
        def clear():
            acc[...] = jnp.zeros((block_m, block_n), jnp.float32)

        acc[...] += jnp.dot(x[...], w[...], preferred_element_type=jnp.float32)

        @pl.when(step == kp // block_k - 1)
        def write():
            y[...] = (acc[...] + b[0, :].astype(jnp.float32)[None, :]).astype(
                rows.dtype
            )

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[
            pl.BlockSpec((block_m, block_k), lambda i, j, z: (i, z)),
            pl.BlockSpec((block_k, block_n), lambda i, j, z: (z, j)),
            pl.BlockSpec((1, block_n), lambda i, j, z: (0, j)),
        ],
        out_specs=pl.BlockSpec((block_m, block_n), lambda i, j, z: (i, j)),
        scratch_shapes=[pltpu.VMEM((block_m, block_n), jnp.float32)],
        grid=(padded.shape[0] // block_m, n // block_n, kp // block_k),
    )
    result = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((padded.shape[0], n), rows.dtype),
        grid_spec=grid,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
    )(padded, packed_weight, bias[None, :])
    return result[:m]
