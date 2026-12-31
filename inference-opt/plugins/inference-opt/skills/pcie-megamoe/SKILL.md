---
name: pcie-megamoe
description: Build or tune a complete expert-parallel MoE layer on PCIe-connected NVIDIA SM120 GPUs. Use for MXFP4 weights, MXFP8 routed activations, persistent or phased kernels, skewed expert loads, and controlled CUDA Graph comparisons against NCCL with Marlin and GC-MoE.
---

# PCIe MegaMoE

Use this workflow for one post-router MoE layer on a single PCIe host. Declare
the scope as `complete_moe_layer`. Keep routing decisions, model prefixes,
compilation, graph capture and static weight transforms outside the timer.
Include every operation from the router's BF16 output through the final
routed-plus-shared sum. Do not infer whole-model speedups.

## Establish the experiment

1. Use an isolated workspace. For a clean-room build, implement the candidate,
   input loader and harness independently. Do not search for or copy any existing
   MegaMoE implementation. For an authorized revision, archive the previous
   candidate and its frozen plans as a separate control. Leave both external
   baselines unchanged. Report unavailable baselines or data as missing.
2. Inventory every participating GPU, free memory, active processes, model,
   compute capability, SM count, L2 size, clocks, power, thermal state, driver,
   PCIe generation and width, NUMA and peer paths. Record CUDA, compiler,
   framework and baseline versions and commits in `env_profile.json`. Avoid
   interfering with running jobs. Use one process per GPU, TP=1 and DP=EP.
3. Before writing kernels, measure directed IPC writes, system-scope
   release/acquire visibility, small-message latency, full-duplex bandwidth per
   direction and all-rank contention. Test activation and return sizes across
   both PHB and SYS. Verify synchronization on every ordered pair. Measure
   sustained read-only device memory bandwidth with a working set larger than
   L2, for example 640 MB, using both `cp.async.cg` and
   `ld.global.nc.L1::no_allocate.L2::256B.v4.u32`.
4. Follow the [math, inputs and acceptance contract](references/contract.md)
   before optimizing. Run the tiny independent reference tests, single-device
   math, both real baselines and an end-to-end M=8 case before extending the
   matrix. Use exactly the same checkpoint bytes, input bytes, shared expert
   implementation and timing boundary for all three arms.

## Build and compare three execution paths

Compile every core variant with
`-O3 --use_fast_math -std=c++20 -gencode=arch=compute_120a,code=sm_120a -Xptxas=-v`.
Retain the build logs. Reject nonzero stack frames, spill loads or spill stores.
Verify the actual mixed operand instruction with a numerical microtest. A
tested FP4-weight, FP8-activation form is
`mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0`.
Do not silently substitute FP4 activations when a toolchain rejects a proposed
K64 mixed instruction. Record the rejection and exact accepted form.

- **M=4,8**. Use one persistent routed kernel for input quantization, dispatch,
  FC1, SwiGLU, requantization, FC2, combine and reduction. Skip empty experts,
  schedule at most eight rows per chunk and enqueue FC2 work as the last FC1
  tile publishes. Use device release/acquire for queue entries and an
  independent stream for the replicated shared expert. Measure register and
  shared-memory residency, CTA count, weight locality and L2 persistence.
- **M=16,32,64,128,256**. Dispatch on a dedicated high-priority stream and
  compute on another. Test four and eight incremental expert phases. Publish
  metadata with one warp per peer, send an activation only once per distinct
  destination and let phase zero start before the last delivery. Test BM16,
  BM32 and BM64, asynchronous scale prefetch, pipeline depth and a CAS-based
  early FC2 queue. Try a staged shared expert after dispatch at M=16–64
  (eight stages, FP16 dequantization and a persisting cache window) and
  predecoded BF16 weights before dispatch at M=128–256. Keep native FP8
  shared weights on the FP8 path. Compare direct slot returns with deterministic
  FP32 local pre-reduction. Default to direct through 64 and pre-reduce from 128.
- **M=2048,4096**. Start with waves of 512 rows. Run dispatch of the next
  wave concurrently with grouped BM64 FC1/FC2 work. Double-buffer by generation
  parity and require consumer acknowledgement before reuse. In the FC2
  epilogue, sum local slots in FP32 and send a single BF16 contribution per
  source row and destination. Vary wave size, FC2 consumers and prefetch depth
  independently. Check for stale generations with empty and reverse replays.

Calibrate grids from measured residency and available SMs. Reserve progress
capacity for waiting producers, consumers and shared work. Do not copy a
110-SM grid to a different device. Stage weights with `cp.async.cg` and
reused activations with `cp.async.ca`. For hot experts test grouping same-column
tiles across neighboring chunks. Separate rank imbalance, weight rereads and
PCIe contention in the [Roofline and confirmation workflow](references/evidence.md).

## Freeze and report

Run sample-0 A/B experiments at M=8,64,4096 first. Change one variable per
ablation and revalidate before timing. Choose one configuration for each
(model, M) across all routes with a declared objective and regression rule.
Seal the source, binaries, input hashes and plans before starting fresh
process groups. Never use formal samples to select implementations.

Report the full three-way run and the paired previous-version control
separately. Include P50 and P95, paired differences, win counts, validation
details, bottleneck hypotheses, failed and regressed cases, per-rank Roofline
tables and plots, machine profile, source archive and a rerun command. Keep
synthetic and captured inputs separate. Report incomplete coverage explicitly.
Keep checkpoints, request content, host identifiers and private artifacts out
of published examples. This skill does not publish, deploy or change services.
