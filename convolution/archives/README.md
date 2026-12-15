# Archived implementations

AMD video row names below refer to [routing.csv](amd_video/routing.csv), which compares the original caller with the frozen route. A candidate can participate in a search without appearing as a selected route. The [benchmark reference](../docs/benchmarks.md) describes the timing boundaries.

| File | Generation or round | Implementation | Reason retained | Result rows or section |
|---|---|---|---|---|
| [amd_qkv/prefill_decode.py](amd_qkv/prefill_decode.py) | Experimental, round unknown | Chunked causal QKV with separate read/write slots and a state-tail update | Preserves the interpreter-checked experiment. gfx950 execution was unverified. | Unknown |
| [amd_video/n1.py](amd_video/n1.py) | Original dense | GroupNorm, activation and dense symmetric Conv3d | Original pilot comparator | MI300X pilot rows |
| [amd_video/n2.py](amd_video/n2.py) | Original edge | Conv3d with separate temporal regions and normalization | Original pilot comparator | MI350X pilot rows |
| [amd_video/n1_causal.py](amd_video/n1_causal.py) | Original dense | Dense causal convolution with caller epilogue | Original 512-channel Pika comparator | MI300X pika_mid and pika_medium |
| [amd_video/n2_causal.py](amd_video/n2_causal.py) | Original edge | Causal convolution split by live depth taps | Original 512-channel Pika comparator | MI350X pika_mid and pika_medium |
| [amd_video/n1_channel.py](amd_video/n1_channel.py) | Original dense, variable width | Dense convolution parameterized by channel count | Original narrow Pika comparator | MI300X pika_enc128 and pika_enc256 |
| [amd_video/n2_channel.py](amd_video/n2_channel.py) | Original edge, variable width | Temporal-region convolution parameterized by channel count | Original narrow Pika comparator | MI350X pika_enc128 and pika_enc256 |
| [amd_video/gfx942.base.json](amd_video/gfx942.base.json) | Original | gfx942 tile and launch configuration | Restores the original launch choices | MI300X original timings |
| [amd_video/gfx950.base.json](amd_video/gfx950.base.json) | Original | gfx950 tile and launch configuration | Restores the original launch choices | MI350X original timings |
| [amd_video/family.py](amd_video/family.py) | Cross-generation | Adapters for 512-channel pilot and Pika variants | Reconstructs caller padding, normalization and fallback | 512-channel pilot and Pika rows |
| [amd_video/channels.py](amd_video/channels.py) | Cross-generation | Adapters for other Pika channel widths | Restores original and trial launch paths | pika_enc128 and pika_enc256 |
| [amd_video/round1_run.py](amd_video/round1_run.py) | Round 1 | Varies dense/edge choice and launch configuration | Replays selected 512-channel variants | Pilot rows marked R1 |
| [amd_video/round1_width.py](amd_video/round1_width.py) | Round 1 | Varies the original launch for other channel widths | Preserves the width-specific challenger | Unknown |
| [amd_video/round2_run.py](amd_video/round2_run.py) | Round 2 | Streams filter rows through a packed BF16 reduction | Replays selected 512-channel variants | MI350X pilot_frame and pika_medium |
| [amd_video/round2_c128.py](amd_video/round2_c128.py) | Round 2 | Row-streaming candidate for 128 channels | Preserves the narrow-width challenger | Unknown |
| [amd_video/round2_c256.py](amd_video/round2_c256.py) | Round 2 | Row-streaming candidate for 256 channels | Replays the selected wider encoder variant | MI350X pika_enc256 |
| [amd_video/direct_zero.py](amd_video/direct_zero.py) | Later finite-weight route | Direct symmetric pilot with a spatial halo | Replays the direct route | MI350X pilot_short |
| [amd_video/latest_zero.py](amd_video/latest_zero.py) | Later finite-weight route | Zero-padded convolution used by the guarded pilot adapter | Preserves an alternative symmetric pilot path | Unknown |
| [amd_video/latest_fast.py](amd_video/latest_fast.py) | Later finite-weight route | Causal Pika caller with a spatial halo | Replays guarded 512-channel choices | Both pika_mid rows and MI300X pika_medium |
| [amd_video/fast_channel.py](amd_video/fast_channel.py) | Later finite-weight route | Width-parameterized Pika spatial halo and convolution | Replays guarded narrow-channel choices | Both pika_enc128 rows and MI300X pika_enc256 |
| [amd_video/latest_enriched.py](amd_video/latest_enriched.py) | Enriched candidate | Specialized convolution for the short Pika midlayer | Preserves the alternative wired into the family adapter | Unknown |
| [amd_video/enriched_port.py](amd_video/enriched_port.py) | Enriched candidate | Configurable convolution on padded activations | Preserves the general 512-channel adapter path | Unknown |
| [amd_video/enriched_channel.py](amd_video/enriched_channel.py) | Enriched candidate | Width-parameterized convolution with child tiles | Preserves the narrow-channel adapter path | Unknown |
| [amd_video/routed.py](amd_video/routed.py) | Frozen selection | Dispatch by architecture, shape and weight finiteness | Reconstructs the selected caller | All 18 routing rows |
| [amd_video/routes.json](amd_video/routes.json) | Frozen selection | Per-architecture and signature selections | Identifies the winner used by the dispatcher | All 18 routing rows |
| [amd_video/routing.csv](amd_video/routing.csv) | Frozen selection | Original and routed caller timings and gain ranges | Retains the historical comparison | AMD pilot and Pika generation rows in [comparison.csv](../results/comparison.csv) |
| [nvidia_projection/candidates.py](nvidia_projection/candidates.py) | B300 screening, round unknown | Rolling-tap QKV and tensor-descriptor projection candidates | Preserves SM103 challengers including losing projection kernels | B300 Kimi and GLM-5.4 comparisons, exact per-variant rows unknown |
