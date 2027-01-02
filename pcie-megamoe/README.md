# PCIe MegaMoE on SM120a

This directory contains a standalone experimental single-layer CUDA implementation for the [pcie-megamoe evaluation contract](../inference-opt/plugins/inference-opt/skills/pcie-megamoe/SKILL.md). Each process owns one RTX PRO 6000 Blackwell Server Edition with 188 SMs. The example assumes one node, rank equal to CUDA ordinal, full CUDA IPC peer access, and a dedicated GPU set. No checkpoint, traffic capture, third-party kernel or service credentials are included.

The input is a BF16 activation matrix plus global expert IDs and final routing scores. Each call returns the routed branch, shared branch and BF16 sum. The gate that selects experts is outside the layer. Expert ownership is a contiguous equal partition. All ranks must run the same plan, graph and sequence of calls. A missing peer can leave a persistent kernel waiting indefinitely. Run CPU tests and verify peer access and system-scope visibility on all directed pairs before using it.

## Build and test

Use a CUDA 13.3 toolkit with C++20 support, Python 3.12, PyTorch with CUDA and NCCL, and Triton for the E4M3 shared expert. Build inside this directory. The script checks ptxas register spill and stack usage. Run one torchrun command at a time on idle devices.

```sh
python -m unittest test_cpu
bash build_all.sh
torchrun --standalone --nproc-per-node=8 smoke.py glm53 --rows 8 64 4096
torchrun --standalone --nproc-per-node=4 smoke.py qwen38 --rows 4 16
torchrun --standalone --nproc-per-node=8 smoke.py dsv41 --rows 8
torchrun --standalone --nproc-per-node=8 smoke.py glm53flash --rows 8 64
```

The synthetic smoke test uses local random weights, independent FP32 math, two inputs and empty routing. It checks eager execution, graph replay in both orders, empty restoration, finite outputs, padding, exact addition, exactly-once slot processing, deterministic replay and a final postcheck. It is a functional test. It has no production performance thresholds.

## Calling the layer

The test in [smoke.py](smoke.py) shows the complete distributed lifecycle. Use a Gloo group containing every rank in world order for exchanging CUDA IPC handles. Construct the layer outside graph capture. Use one stream per instance, warm it up, and call `close()` collectively after releasing captured graphs. Local grid barrier counters are cleared on the launch stream before each call, including during graph replay. Peer epochs persist across calls. Recreate the workspace and captured graphs collectively before reaching one billion cumulative wave epochs per instance (one per call for small and mid sizes, one per wave for large sizes). The routed output is workspace-backed. Clone it before the next call if you need to keep it.

| Plan | Ranks | H | I | Experts | K | Shared |
|---|---:|---:|---:|---:|---:|---|
| glm53 | 8 | 6144 | 2048 | 256 | 8 | MXFP4 |
| glm53flash | 8 | 4096 | 2048 | 288 | 8 | MXFP4 |
| dsv41 | 8 | 5120 | 2304 | 384 | 6 | E4M3 |
| qwen38 | 4 | 2560 | 640 | 512 | 10 | MXFP4 with sigmoid gate |

Call `Layer(name, M, routed, shared, group, gate=None)` with the projection bytes in the order gate/up payload, gate/up scales, down payload, down scales. Concatenate gate then up along the output dimension. MXFP4 payloads use uint8 storage with the even column in the low nibble. UE8M0 scales have one byte per 32 input columns. For a projection of shape [N, D], routed payload and scale shapes are [local_experts, N, D/2] and [local_experts, N, D/32]. The shared branch drops the expert dimension. For E4M3 it uses [N, D] and [N/32, D/32] byte views. The optional Qwen gate is BF16 [1, H].

`layer(x, ids, scores)` takes contiguous CUDA tensors BF16 [M, H], int32 [M, K] and FP32 [M, K]. Supply trusted router outputs. Valid expert IDs must be within the global range and unique within each token. Mark absent slots with -1. A zero score remains a live slot. For an empty padding row zero the activation as well. The caller must enforce these invariants before capture. Raw device pointers are used without per-call content checks.

## Scheduling

* M 4 and 8 use persistent dispatch, independent fragments of at most eight rows per expert and an FC2 ready queue. The grouped return path compacts live slots and balances the two return batches by slot count.
* M 16 through 256 use phased dispatch on a separate stream. The compute kernel consumes ready expert chunks. M up to 64 returns each routed slot directly. Larger M performs local FP32 aggregation before BF16 remote writes.
* M 2048 and 4096 use BM64 and double-buffered waves with consumption acknowledgements. CTA teams visit disjoint XOR permutations of destinations. Teams include empty peers in the epoch barrier.
* Plans are fixed by model and local capacity in [plans.json](plans.json). They include retained control paths. A plan does not depend on a route label. A different topology, toolchain or SM count calls for repeat calibration and correctness testing.

All tiers use block-scaled E2M1 and E4M3 operands, FP32 accumulation and a separately scheduled shared expert. The kernel uses the legal SM120a mixed K32 MMA instruction. The end-to-end examples cover a single MoE layer and make no full-model speedup claim.
