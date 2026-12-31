# Running the integrations

The Python distribution is `neurospark-convolution`. Keep one installed provider distribution per environment. The original experimental `neuro-conv` wheel owned the same Python namespace and AITER entry point. Build or install the package from `convolution/` in a fresh serving environment to avoid ambiguous ownership.

## AMD and AITER

The public AITER revision below exposes the version-one `causal_conv1d_split_qkv` router. Install the wheel into the process using that router, then opt in before the first operator call.

```python
from aiter import plugin

assert plugin.validate("neuro-conv")
plugin.configure(source="neurospark convolution evaluation", enable=["neuro-conv"])
```

The provider handles gfx950 Kimi prefill at 128 or 1,024 tokens and 4,608 channels. It requires the recipe's FP32 taps, BF16 inputs and cache, SiLU, equal Q/K/V widths, a single sequence, and explicit slot and prefix metadata. Unsupported inputs return to AITER. The installed-wheel tests check both a dispatch and a fallback. The video and vision operators also have direct package entry points.

[AITER routed contract at d53764d](https://github.com/ROCm/aiter/blob/d53764d95b356e49721ac1f5bf87247ee02d4a6c/aiter/ops/triton/gated_delta_net/causal_conv1d_prefill.py) · [Archived AMD implementations](../archives/README.md) · [AMD control measurements](../results/amd-replay-controls.json)

## NVIDIA and historical engine runs

Use the [direct projection example](../README.md#call-a-convolution-directly)
for GLM-5.4 vision windows. For Kimi prefill, see the
[SM103 implementation](../neuro_conv/nvidia/kimi.py).

The SGLang KDA, GLM and DeepSeek module comparisons and the TorchTPU Pika
keyframe experiment used modified engines. Their patches are outside this
distribution. Treat the engine measurements as historical. The standalone
operators do not register SGLang hooks or change model dispatch.
`benchmarks.sglang_vision` and `benchmarks.vision_encoder` replay those
patched modules and exit when the engine is not patched.

[KDA checkpoint replay](../results/flash/nvidia-kda-weights.json) · [Corrected GLM module replay](../results/flash/module-glm-corrected.json)

## TPU

The JAX API for the Flash models operates on one rank's tensors. `neuro_conv.tpu.flash.prefill(x, taps, history)` returns three BF16 tensors plus the exact next history. A serving integration owns the mapping from sequence IDs to histories. `flash.project(rows, packed_ko, bias)` accepts static prepared filters in the activation's physical order. `flash.mxu_project` records the Pallas experiment. The existing TPU recipes for MiniMax H3 and Pika use their own native JAX and TorchTPU implementations. A TPU serving recipe for the two Flash checkpoints is still needed for request tests.

The [H3 halo experiment](../neuro_conv/tpu/h3.py) also requires the matching sharded runtime supplied to `make_early`. See the [request cohort](../results/request-cohorts.json) for the recorded TPU comparison.

## Reproduce the Flash operator comparison

Run these commands from `convolution/`. The harnesses are available in a checkout. The vision checkpoints are `zai-org/GLM-5.3-Flash@3f1971b7b5f7a528c9c4ef6212c8785298a8c24a` and `deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170`. Fetch selected projections into a local directory outside Git. The optional text flag includes Q/K/V layer-zero filters. Range reads verify the pinned files' format and dtype. The benchmark checks outputs and state before recording performance.

```sh
python -m benchmarks.fetch_vision_weights /tmp/flash-weights --with-kda

# GLM image, one B300
python -m benchmarks.nvidia_flash --model glm --weights /tmp/flash-weights \
  --learned-kda --native sglang.kernels.ops.mamba.causal_conv1d_triton:causal_conv1d_fn --out glm.json

# One TPU v6e under JAX 0.9.2 with the platform's single-chip topology configured
python -m benchmarks.tpu_flash --device tpu --out tpu.json
python -m benchmarks.tpu_flash --device tpu --weights /tmp/flash-weights --out tpu-vision.json
python -m benchmarks.tpu_flash --device tpu --weights /tmp/flash-weights --learned-kda --out tpu-qkv.json
```

Use the runtime matching the recorded baseline image. The optional cuDNN frontend is needed for the B300 Pika paths. Run `python -m pytest -q` for numerical, dispatch and offline compilation checks and `TRITON_INTERPRET=1 python -m pytest -q tests/test_interpreter.py` for the CPU state tests. The hardware tests skip on unsupported architectures.
