# Roofline and independent confirmation

## Gather comparable evidence

Before freezing, use only sample 0. After freezing, recompute the model for
sample 1 without feeding it back to the selector. Run diagnostics separately
from timing. In a diagnostic build, timestamp compute start, last dispatch,
FC1 completion, FC2 completion, reduction completion and shared completion
using the device global timer. Align intervals within a rank and identify
the critical rank. Concurrent intervals cannot be added.

Measure a warmed sustained rate for the exact routed MMA shape and precision
on each device. Record the instruction, accumulator, sparsity, clocks, power,
partition, working set and at least three independent raw measurements with
their median. Calibrate BF16 and FP8 shared paths separately. Retain both
read-only memory probes, directional transmit and receive references for each
PCIe class, message sizes, fan-in, fan-out and all-rank contention.

For each rank and wave, count valid slots from actual IDs. Count useful
projection FLOPs as `6 * H * I` per slot (FMA counts twice), issued rows as
`sum(ceil(rows_per_expert / BM) * BM)`, and report fill and max/mean load.
Count shared rows and Qwen's scalar gate separately. Nonlinear work,
synchronization and quantization remain timed even when excluded from FLOPs.

Each MXFP4 expert's two projections request `3 * H * I * (1/2 + 1/32)`
bytes per complete weight pass. Separate payload, scales, activations,
scratch and outputs. Model ideal reuse, per-wave reload and per-tile requests.
Count metadata, unique dispatched rows and direct returns or reduced partials
from the actual source and destination. Exclude self traffic. State whether
signals, retries and protocol overhead are modeled.

Use arithmetic intensity F/D and observed performance F/T. Plot P_compute
and intensity × bandwidth, with a knee at P_compute / bandwidth. For each
rank compare F/P_compute, D_mem/BW_mem, D_tx/BW_tx and D_rx/BW_rx in the
same units. Take the maximum of overlapping terms and then the maximum across
ranks. Compare with slowest-rank P50/P95 and the diagnostic intervals. Never
divide aggregate multi-GPU throughput by a single-device ceiling.

Only label a physical hierarchy measurement when counters, bytes and elapsed
time describe the same call, rank and scope. If unavailable, mark it explicitly
and plot the scenario estimates separately. Keep points above the reference
and investigate caching, scope and units. Give a falsifiable follow-up for
each regression. To isolate peer contention, keep per-expert work fixed and
compare rank-local, single-PHB-peer, single-SYS-peer and many-peer placements.
Keep these counterfactuals separate from the formal five routes.

## Use the inference-opt harness

Read the [protocol commands](../../inference-opt/references/commands.md)
when running a paired experiment. The plugin and the Python package are
separate. The CPU fixture illustrates the protocol. It cannot supply GPU
measurements. A CUDA adapter must own the complete layer and declare the
covered scope explicitly.

1. Seal the previous and candidate arm, changed fields, runtime identity,
   source closure, weights, device set, plans and independent request seeds.
   Declare the practical threshold, confidence level, sample count, warmups,
   profile coverage key and statistical rule before executing either arm.
2. Implement protocol 1 with inspect, configure, request, validate,
   compare_outputs, analyze and reconcile. Require quiescent transitions.
   Retain request keys, input hashes, device identity, validation metrics,
   output evidence and timing provenance. On timeout reconcile the original
   request and preserve invalid attempts.
3. Let the agent propose one testable change at a time. Keep the reference,
   comparator kernels, seeds, acceptance checks and measurement rules outside
   its editable scope. For the opportunity advisor, supply same-rank seconds
   and work estimates. Leave unmatched physical ceilings unset. Keep modeled
   savings local to their measured scope.
4. Run the separate two-arm experiment with alternating AB/BA order, matched
   inputs within each pair and fresh independent confirmation seeds. Reprofile,
   verify evidence, review and restore the baseline. Do not reuse formal graph
   windows as independent requests. Preserve failed confirmations. Never
   replace the three-arm CUDA Graph rotation or its regression gates with
   a paired statistic or an agent verdict.
