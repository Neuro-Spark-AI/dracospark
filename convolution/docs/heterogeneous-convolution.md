# When a faster convolution changes the request

A Pika keyframe enters its causal encoder with one real frame. The preceding temporal planes contain zeros. With finite frozen weights, only the last plane of the filter contributes. Packing that plane after weights materialize lets TorchTPU run a spatial convolution with the same reflection, stride and bias. Applying the change at all 30 eligible sites failed a BF16 encoder check. The narrower 14-site route passed tile checks on 34 inputs per dtype. The live encoder uses FP32. A text-only request never enters it. [Request measurements](../results/request-cohorts.json)

The warm TPU request saved 3.06% on one fixed video fixture. Changing the convolution also changed the decoded video and audio. Repeating the seed measures latency variation. Assessing output quality across scenes needs additional fixtures. [Request results](benchmarks.md#what-reached-the-request)

![Pika TPU latency saved at operator, encoder tile and request boundaries](figures/pika-tpu-latency.svg)

## Choosing a backend for the caller

On AMD, the synthetic video pilot and the shorter Pika calls favored different implementations. Splitting the reduction on the short midlayer exposed more independent work. Removing framework padding launches changed the cost of the complete caller. Testing the weights for finiteness preserved the dense fallback for cases where a skipped zero would multiply infinity. The original implementation still won the full pilot on both GPUs. [Archived routes and timings](../archives/amd_video/routing.csv)

The B300 Pika experiment changed the cuDNN execution plan while keeping reflection and the fused bias and residual fixed. For H3, both layout conversions counted against the challenger and native cuDNN won. H3 also illustrates the distance between a captured operator and a video request on MI350X. Its convolution ran faster on the captured inputs, but request timing varied across seeds and several outputs failed the video gate. [Operator and request comparisons](benchmarks.md)

## Following state and weights into the engine

Kimi prefill consumes BF16 activations and history with FP32 taps. The caller needs three output views and an updated cache, including when a sequence forks to another slot. A single-sequence operator replay can check this contract. An eager TP8 request additionally pays for everything between operators, and loaded serving introduces scheduling and rank imbalance. The measured request gain depended on how many tokens followed prefill. [Request cohorts](../results/request-cohorts.json)

For GLM's vision merge, a prepared filter works while its identity and version remain reliable. Inference tensors have no version counter. Copying the smaller activation lets the operator read the current weight each time. Restoring the native BF16 rounding order before bias addition then brought the complete encoder under its error limit. The corrected layer was faster in isolation and the encoder timing stayed within noise. [Encoder holdouts](benchmarks.md#what-changed-in-the-full-b300-vision-encoders)

DeepSeek's patch embedding already takes flattened RGB patches. Padding the reduction to 640 helped the B300 projection even when it paid to pad the weights on every call. The complete encoder amplified the small numerical differences and failed parity. AMD and TPU favored their existing linear implementations. The shape and accuracy contract travel across hardware. The choice of kernel depends on the device, library and enclosing model. [Device results](benchmarks.md#results-by-model-and-device)
