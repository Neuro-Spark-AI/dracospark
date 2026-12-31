# Complete-layer contract

Use per-device capacity M, hidden width H and expert intermediate width I.
Verify model configuration, shard index and tensor shapes independently.
Exclude prediction heads, draft blocks and unrelated model layers. These
profiles use a zero-based layer index, contiguous equal partitions of routed
experts and a complete shared expert on every source rank.

| Profile | Ranks | Layer | H | I | Experts | Top K | Clamp | Captured score sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 3.8 Flash Next | 4 | 3 | 2560 | 640 | 512 | 10 | none | 1 |
| GLM 5.3 Flash | 8 | 3 | 4096 | 2048 | 288 | 8 | 10 | 2.5 |
| GLM 5.3 | 8 | 3 | 6144 | 2048 | 256 | 8 | none | 2.5 |
| DeepSeek V4.1 Flash | 8 | 7 | 5120 | 2304 | 384 | 6 | 10 | 1.5 |

Use Quark MXFP4 for the GLM and Qwen profiles and native MXFP4 for DeepSeek.
Record checkpoint revisions. A changed dimension or layer is a separate profile.

## Arithmetic

- Treat signed containers as raw bytes. Each output row stores even input
  columns in low nibbles and odd columns in high nibbles. E2M1 magnitudes
  are 0, 0.5, 1, 1.5, 2, 3, 4, 6 with a high sign bit. Every 32 inputs share
  a UE8M0 byte representing 2 raised to (byte − 127). Stack gate then up and
  permute their scales identically. Round-trip both payloads bit for bit.
- Quantize inputs and post-activation values in groups of 32. Use
  `exp = ceil(log2(max(amax / 448, 1e-10)))`, store the bounded biased
  exponent and round the scaled values to finite E4M3, ties to even.
- Accumulate projections in FP32. Round gate and up to BF16 then promote to
  FP32. When clamped, cap gate above and clamp up on both sides. Compute
  `silu(gate) * up * score`, applying the original score exactly once.
  Requantize before FC2. Round FC2 outputs to BF16 and accumulate valid slots
  in original order in FP32. Skip negative IDs even when their scores are
  nonzero. A valid zero-score slot must still execute. For local reduction,
  preserve original order within each partial and deterministic source
  ordering, and validate the additional BF16 rounding against the same oracle.
- The shared branch consumes the original BF16 input. Use MXFP4 weights and
  BF16 activations for GLM and Qwen. Multiply Qwen's shared output by its
  scalar sigmoid gate. Use native E4M3 with 32×32 block scales for DeepSeek's
  shared expert. Keep routed, shared and final sum outputs.

## Inputs

For M in 4, 8, 16, 32, 64, 128, 256, 2048, 4096 keep sample 0 for search and
sample 1 for a fresh formal run. Hash logical contiguous bytes with SHA-256.
Seed the synthetic CPU generator with
`20261215 + M * 104729 + sample + rank * 4099`. Draw standard normal inputs
and cast to BF16, then draw normal scores and apply a row-wise softmax. Reuse
the same active rows and scores in all synthetic patterns.

- **balanced** cycles a shared random permutation of all experts by global
  slot index. Omit the rank term from the permutation seed.
- **uniform** takes Top K of independent Gumbels without replacement.
- **hot** subtracts `1.1 * log(expert_id + 1)` from those Gumbels before Top K.
- **ragged** uses uniform with `floor(M * rank / (world - 1))` active rows,
  then zeros input and scores and fills tail IDs with −1.
- **capture** records complete distinct prefill or decode steps immediately
  after routing and before dispatch. Require exactly M valid rows per rank.
  Preserve BF16 inputs, int32 IDs, FP32 scores and scaling. Record request
  provenance and distinguish offline prefill from live traffic. Do not crop,
  pad, duplicate or relabel synthetic rows to fill a bucket.

## Admission and timing

Build a pure FP32 unpack, matmul and sum oracle independently of kernel packing
and indexing. Test M=4, H=64, I=32, two ranks, four routed experts and one
shared expert. Cover zero groups, scale boundaries, nibble order, signed
saturation, clamp, negative IDs and zero scores.

Require all nine checks per rank and arm before timing. Check eager execution,
forward graph replay (A then B), reverse replay, empty then restored input,
finite outputs, zero padding, exact sum, exactly-once execution of every
valid slot and bit-stable repeated replay. Audit slot identities or execution
counts independently of the output values. Record maximum absolute error,
relative L2 and cosine per branch. Require relative L2 ≤ 0.08 and cosine
≥ 0.996 for routed and sum, and ≤ 0.015 and ≥ 0.9998 for the MXFP4 shared
branch. A zero reference requires an all-zero output. Fail closed on any error.

Warm up each graph ten times. Rotate the first arm across 20 common windows
of MegaMoE, GC-MoE SM120 FP8×FP4 and Origin NCCL + Marlin. Record CUDA events
around 16 consecutive replays per arm and divide by 16. Take the maximum over
ranks in each window before interpolating percentiles at (n−1)×p. Repeat
output and slot checks after timing. Report per-baseline savings as
`100 * (baseline - candidate) / baseline`, median paired differences and win
windows. Distinguish equal-case mean savings from a ratio of sums.
