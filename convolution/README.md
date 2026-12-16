# NeuroSpark Convolution

This package compares generated convolution kernels with the libraries and engine operators used by six inference workloads on AMD MI300X and MI350X, NVIDIA B300 and Google TPU v6e. It includes runnable operators, an opt-in AITER provider and measurements from isolated calls through complete requests. The [benchmark reference](docs/benchmarks.md) identifies the comparator, precision, timing boundary and numerical gate for each decision.

## Quick start

From the `convolution/` directory in a fresh Python 3.12 environment, install the CPU test dependencies and run:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy triton pytest
python -m pip install --no-deps .
python -m pytest -q
TRITON_INTERPRET=1 python -m pytest -q tests/test_interpreter.py
```

Install only one provider distribution per environment. Both `neurospark-convolution` and the older `neuro-conv` wheel own the `neuro_conv` Python package and the AITER `neuro-conv` entry point. On accelerators, use the platform's PyTorch/Triton or TPU runtime. B300 Pika also needs the cuDNN frontend.

## Call a convolution directly

With PyTorch installed, run this example on CPU. Each input contains one
3D patch. Pack the frozen filter once and reuse it across calls. Repack
after changing the weights. No serving engine is required.

```python
import torch
from neuro_conv.nvidia.prepared_linear import pack, project

x = torch.ones((2, 3, 2, 14, 14), dtype=torch.bfloat16)
weight = torch.ones((8, 3, 2, 14, 14), dtype=x.dtype)
packed = pack("patch", weight)
y = project("patch", x, packed)
torch.testing.assert_close(y, torch.nn.functional.conv3d(x, weight))
```

The [benchmark reference](docs/benchmarks.md) includes historical SGLang
and TorchTPU runs. Engine patches are omitted, so the full request runs
cannot be reproduced from this package alone. The [results guide](results/README.md)
explains which comparisons have only summary data.

## Directory map and backend entry points

| Location | Entry point or contents |
|---|---|
| [AMD operators](neuro_conv) | `neuro_conv.video`, `vision` and `qkv` expose direct calls. AITER dispatches eligible Kimi prefill through `neuro_conv.aiter_provider`. |
| [NVIDIA operators](neuro_conv/nvidia) | SM103 Pika, Kimi and projection implementations. |
| [TPU operators](neuro_conv/tpu) | JAX Flash prefill and projection, Pallas trials and the sharded H3 block. |
| [Integration guide](docs/integration.md) | AITER setup, direct calls and replay scope. |
| [Benchmarks](benchmarks) and [tests](tests) | Run harnesses as `python -m benchmarks.<module>` from the `convolution/` directory. Tests cover numerical behavior, compilation and dispatch. |
| [Results](results/README.md), [archives](archives/README.md) and [tools](tools) | Measurement files, earlier implementations and report generators. |

## Operator status on measured signatures

“Recommended” identifies the named operator choice. “Opt-in” identifies a measured alternative with limited scope. “Experimental” covers replay-only candidates, and “rejected” identifies a candidate that lost on timing or quality. “Historical” marks a route measured in a modified engine whose patch is not part of this package. Request outcomes have their own [results](docs/benchmarks.md#what-reached-the-request).

| Operator | MI300X | MI350X | B300 | TPU v6e |
|---|---|---|---|---|
| H3 output convolution or sharded block | Opt-in layout rewrite | Opt-in layout rewrite | Recommended native cuDNN | Recommended native block |
| Pika causal convolution | Opt-in routed BF16 caller | Opt-in routed BF16 caller | Opt-in tuned cuDNN plan | Historical 14-site FP32 keyframe route, engine patch not included |
| GLM-5.4 patch / merge | Opt-in 576-row patch, recommended prepared merge | Opt-in captured patch, recommended prepared merge at 144/576 rows | Recommended prepared linear | Experimental shared patch, recommended XLA merge |
| Kimi QKV prefill | Experimental source replay | Opt-in AITER | Opt-in SM103 kernel | Experimental explicit taps |
| GLM-5.3 Flash KDA prefill | Experimental source replay | Opt-in measured shapes | Opt-in kernel, engine hook not included | Experimental long prefill |
| GLM-5.3 Flash vision patch / merge | Experimental prepared projection | Experimental merge | Recommended existing patch, historical corrected merge, engine patch not included | Experimental large patch, recommended native merge |
| DeepSeek Flash padded projection | Rejected | Rejected | Rejected at encoder gate | Rejected |

The [technical article](docs/heterogeneous-convolution.md) follows the choices from individual operators to complete requests.
