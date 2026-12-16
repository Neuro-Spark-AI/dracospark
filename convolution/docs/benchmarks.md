# Six-model convolution comparison

December 8, 2026. Each percentage is latency saved against the named comparator on the same hardware. The strongest new B300 results use the NVIDIA recipe images and checkpoint weights. On TPU v6e the two Flash checkpoints have framework operator baselines and a separate Pallas trial. The checked hardware recipe tree contains no TPU serving recipe for either Flash checkpoint.

[Download the full benchmark PDF](figures/convolution-benchmark.pdf) · [Download all 416 measurement rows](../results/comparison.csv) · [Request cohorts and uncertainty](../results/request-cohorts.json)

![Absolute comparator and DracoSpark latency for six workloads across MI300X, MI350X, B300 and TPU v6e](figures/convolution-overview.png)

The overview fixes one workload per model before comparing hardware. On AMD and NVIDIA, the Pika example has 512 channels, three frames and 32×32 spatial tiles. On TPU it is the live dtype’s single-frame, 128-channel, 192×192 keyframe operation. The MiniMax TPU measurement covers GroupNorm, SiLU, convolution and halo exchange on 16 chips. Each other TPU operator example uses one chip. The GLM-5.4 TPU patch uses the synthetic input geometry shared with GLM-5.3 Flash. These differences matter when reading across a row.

**Which baseline should you use?** For a serving decision, read the pinned engine or captured recipe row first. When the study has only an operator replay, the figure names the comparator. For instance, Kimi on B300 compares against a CUDA extension and adapter, Kimi on MI300X replays the SGLang source, and the Flash text results on TPU compare against JAX/XLA. None of these three measures a complete serving recipe. The AMD Pika midlayer compares against the fastest passing reviewed OPUS caller. Its four-shape generation sweep separately answers how much the new search improved on the original DracoSpark caller.

**Reading the graphs.** The gray and teal bars give absolute elapsed time for the comparator and trial, respectively. Both start at zero and share a scale within each pair. Positive percentages mean lower trial latency. Timing columns show the two medians from the lowest-numbered recorded seed, or the published summary for a historical row. Where available, the gain is the median of paired percentage changes. Its sign can differ from the ratio of the two displayed medians near zero. A range on a kernel page spans seed estimates or the original published range. The request graph explicitly plots uncertainty intervals.

The PDF bookmarks open every model and device, including comparisons with earlier generated kernels, failed candidates and a separate synthetic pilot. The 416 rows comprise 404 model measurements and 12 pilot measurements. Repeated seeds, different baselines and timing boundaries each have their own rows. The file gives operand dtypes, timer and evidence for each comparison. The expansion from 369 to 416 rows added 24 B300 tuning holdouts, eight GLM-5.4 projection controls, eight AMD block measurements and seven historical H3 and GLM-5.4 request comparisons. Five Pika and Kimi request cohorts were already represented.

## Results by model and device

| Model | AMD MI300X · gfx942 | AMD MI350X · gfx950 | NVIDIA B300 · SM103 | Google TPU v6e |
|---|---|---|---|---|
| MiniMax H3 | Captured upscaler output convolution saved **33.2–33.7%** vs recipe across two resolutions | **22.9–27.1%** on the same sites. Full video gain unconfirmed | Native cuDNN + BF16 bias won both resolutions | Early spatial halo saved **1.2–1.25%** on the larger 16-chip block. Retain the recipe |
| Pika | Four BF16 caller shapes saved **20.5–59.6%** vs original DracoSpark. Midlayer saved **7.7–7.9%** vs reviewed OPUS | Four caller shapes saved **29.0–70.5%** vs original DracoSpark. Midlayer saved **22.2–23.1%** vs OPUS | **54.0–75.4%** vs PyTorch reflection + cuDNN, **29.4–43.9%** vs previous generated hybrid | Live FP32 single-frame path saved **46.6–49.0%** per sampled site, **7.52%** per encoder tile, **3.06%** per warm 16-chip video request |
| GLM-5.4 | 576-window generated patch saved **23.4%** vs prepared linear. Prepared linear won the 2,304-window patch and both merges | Captured patch saved **12.25%** at 576 rows and **2.28%** at 2,304 vs native. Prepared vendor linear won both merges | Prepared cuBLAS won all four shapes against the Blackwell generated challenger | 6,144-output merge retained XLA. Shared 2,304-window patch geometry saved **6.6–7.4%** vs XLA convolution on synthetic inputs |
| Kimi K3.1 Pro | 128/1,024-token candidate saved **4.9–8.6%** vs a replay of the SGLang kernel, at the captured row pitch. MI300X ATOM request unmeasured | Captured prefill saved **24.7–26.5%** vs ATOM. Eager TP8 single-client requests saved **0.65–1.54%** | **73.3–78.7%** vs fastest measured external comparator, **12.0–17.8%** vs previous DracoSpark | At 1,024 tokens, **19.3–19.4%** vs XLA grouped convolution. The 128-token case was within 1% |
| GLM-5.3 Flash | KDA prefill saved **1.6–10.9%** vs AMD SGLang source replay. Prepacked vision merge saved **61.6–78.0%** vs framework Conv2d | KDA saved **3.3–19.3%** vs AMD recipe SGLang and **10.0–30.1%** vs ATOM. Engine-class vision merge also improved | KDA saved **22.8–26.5%** vs pinned SGLang. Corrected vision merge saved **62.8–72.7%** in isolation and had no repeatable encoder gain. Existing linear patch won or tied | At 1,024 tokens, **6.6–7.3%** at TP8 width and **23.1–23.8%** at TP4 width with trained taps. Learned-weight 2,304-row vision patch saved **6.5–6.7%** vs XLA convolution. Keep native merge |
| DeepSeek-V4.1 Flash | Existing linear won both image sizes. Padding K made it **55–92% slower** | Existing ATOM linear won both image sizes against padded linear and direct Conv2d | Pinned SGLang patch layer saved **36.9%** at 1,764 rows and **61.3–61.4%** at 7,056, including online weight padding. The complete encoder was slightly slower and failed parity. Keep native | Retain XLA linear. Padding failed the two-seed gain criterion at both sizes. Pallas lost both sizes |

Each row describes the specified call. Pika's GPU rows exercise multi-frame BF16 tensors. The TPU request exercises single-frame FP32 keyframe convolutions. Kimi's model quantization also differs from the convolution itself, which reads FP32 taps and BF16 activations and history. Results with a previous DracoSpark or vendor baseline are identified in the table. For the AMD Pika caller, native BF16 convolution followed by residual addition introduced an extra rounding and failed the numerical gate in the earlier study.

## Where the choice of baseline changes the result

| Workload | Measured comparison | Implication |
|---|---|---|
| MiniMax H3, large output convolution | MI300X recipe **19.249 → 12.862 ms**. MI350X recipe **10.706 → 8.253 ms**. B300 native cuDNN **4.976 → 7.192 ms** with the challenger on the independent comparison seed. | The AMD layout rewrite pays back its copy costs on both captured inputs. On B300 the incumbent handles the NCDHW layout more cheaply. |
| Pika, AMD 512×3×32×32 caller | MI350X original DracoSpark **307 → 91 µs**. Against reviewed OPUS the separate comparison was approximately **118 → 91.5 µs**. MI300X was approximately **202 → 186 µs** against OPUS. | The 70% generation gain and the 22–23% OPUS gain describe different starting points. The OPUS time columns use published range midpoints. The running AMD recipe at this complete model boundary has no matched DracoSpark request timing here. |
| GLM-5.4, 576-row merge on MI350X | Current recipe **51.19 µs**, previous generated **149.37 µs**, new generated **45.03 µs**, prepared vendor linear **40.50 µs**. At 256 merge rows from the 448 px control, fresh **36.30 µs** beat prepared **41.32 µs**. | Prepared linear wins the 144- and 576-row captured merge tests. The 448 px control reverses that ordering. Route by shape. |
| Kimi K3.1 Pro, 1,024 tokens | On MI350X, ATOM **11.81 → 8.88 µs**. On B300, CUDA extension and adapter **30.68 → 6.52 µs**. On that same B300 comparison seed, the original DracoSpark wheel already ran in **7.88 µs**. | The B300 library comparison gives a much larger gain than the incremental change to DracoSpark. Only the eager MI350X service has paired request results here. |
| GLM-5.3 Flash, 1,024 tokens × 6,144 channels | B300 SGLang **10.56 → 8.02 µs**. TPU XLA **293.68 → 224.65 µs**. Both use trained layer-zero filters, promoted to FP32, with BF16 activations and cache. | Four-tap prefill lowered latency on both devices. GPU graph timing and synchronized TPU host dispatch have different timing boundaries. |
| DeepSeek-V4.1 Flash, 7,056 patches | B300 SGLang layer **54.89 → 21.22 µs**. Its 32-layer encoder ran **0.19–0.41% slower** across the tested sizes and exceeded the numerical error limit. Both AMD devices retained linear. | Keep native for serving. Kernel-only ranking would select the wrong B300 path. |

## B300 Flash results in the recipe images

The two seeds had the same shape and trained weights with different synthetic activations. Times below are median microseconds from the first seed for each experiment. Saved percentages span the two paired estimates. QKV includes three output views and the cache update.

| Model and call | Input shape | Recipe µs | DracoSpark µs | Latency saved |
|---|---|---:|---:|---:|
| GLM KDA, TP8 rank | 128 × 3,072 | 4.14 | 3.12 | 24.6–24.8% |
| GLM KDA, TP8 rank | 1,024 × 3,072 | 6.98 | 5.16 | 25.9–26.5% |
| GLM KDA, TP4 rank | 128 × 6,144 | 4.39 | 3.39 | 22.8–23.2% |
| GLM KDA, TP4 rank | 1,024 × 6,144 | 10.56 | 8.02 | 23.9–24.1% |
| GLM merge, inference weights | 144 × 1,024 × 2 × 2 | 47.17 | 12.89 | 72.6–72.7% |
| GLM merge, inference weights | 576 × 1,024 × 2 × 2 | 73.27 | 27.26 | 62.8% |
| DeepSeek patch, inference weights | 1,764 × 588 | 18.74 | 11.83 | 36.9% |
| DeepSeek patch, inference weights | 7,056 × 588 | 54.89 | 21.22 | 61.3–61.4% |

The pinned GLM KDA backend imports SGLang's Triton prefill on CUDA. The layer stores each checkpoint BF16 Q/K/V filter as FP32 before convolution. The measured replay concatenated rank zero's trained slices from layer zero; activations, initial history and cache indices came from the harness. For GLM vision the model constructs an ordinary Conv2d downsample. With inference tensors, reordering the smaller activation allows linear to read the original filter on every call. The final B300 path rounds the GEMM result to BF16 before bias addition. Versioned weights can be packed once, giving **70.4–77.5%** in the same layer benchmark. The upstream patch embedding already uses `Conv3dLayer`'s linear path. Replacing it with another flattened linear stayed within 0.2%.

DeepSeek's `PatchEmbed.forward` calls a biased linear layer on flattened RGB patches. On B300, padding the reduction from 588 to 640 changes the GEMM shape. Keeping the padded weights indefinitely gave **54.6–67.6%** in the isolated arithmetic experiment. The integrated layer rereads the current weight on every call and pays for that padding. It also checks eligible shapes and the device. The table uses that integration. No counter measurement attributes the timing difference to a particular cuBLAS implementation.

[Paired GLM KDA data](../results/flash/nvidia-kda-weights.json) · [GLM module and mutation checks](../results/flash/module-glm-corrected.json) · [DeepSeek module and mutation checks](../results/flash/module-ds.json) · [Raw DeepSeek alternatives](../results/flash/nvidia-ds.json)

## What changed in the full B300 vision encoders

We loaded all **259 tensors in DeepSeek’s 32-layer vision encoder** and **347 tensors in GLM’s 24-layer encoder**. We compared the original and patched projections inside the same model with identical synthetic patch tensors and the same resident checkpoint. These are whole-encoder wall times on one B300. They exclude image preprocessing, language-model generation and serving overhead.

| Experiment | Terminal relative L2 | Paired whole-encoder latency saved | Decision |
|---|---:|---:|---|
| DeepSeek K=640, 1,764 and 7,056 patches | 0.00860–0.00905 | −0.41% to −0.19% across the initial run and repeat | Keep the native linear layer. The 0.004 encoder gate failed for all eight comparisons. Native/native outputs matched exactly in the independent repeat. |
| GLM first merge with fused bias, 576 and 2,304 input patches | 0.00848–0.00915 | −0.18% to +0.20% | Reject the fused-bias variant. |
| GLM corrected BF16 bias order, same two sizes | 0.00132–0.00145 on fresh integration holdouts | −0.21% to +0.01% on holdout | Passes encoder parity. Keep the recipe default for serving. |

For DeepSeek the padded projection differed in about 0.008% of BF16 elements on an isolated screening input. Thirty-two layers amplified those differences. Screening seven aligned K sizes and alternatives for weight stride and bias order found pitch-only variants that reproduced the baseline on this input; their timings were close to native. The expensive part of the encoder remained downstream. For GLM, restoring the native rounding order brought the terminal error under the gate on every held-out input, even though doing the BF16 add separately gave back some of the apparent layer speedup.

[DeepSeek full encoder](../results/flash/ds-tower.json) · [Independent repeats](../results/flash/ds-tower-repeat.json) · [DeepSeek arithmetic screen](../results/flash/deepseek-numeric-screen.csv) · [GLM first encoder run](../results/flash/glm-tower.json) · [GLM corrected holdout](../results/flash/glm-tower-corrected.json)

## TPU and AMD controls

On v6e, four explicit taps reuse the causal window across tokens and return the new three-row history. The JAX baseline groups a width-four convolution by channel, applies SiLU and returns the same split and history. With the same layer-zero checkpoint taps used on B300, at 1,024 tokens and TP4 width one TPU seed took **293.68 → 224.65 µs**. The second seed took **294.49 → 224.07 µs**. The TP8-width gain was 6.6–7.3% across the two seeds. At 128 tokens the gain stayed below 3% for every width. TPU labels “TP4” and “TP8” specify per-rank tensor widths; these operator runs used one physical chip. Stateful serving and chip-to-chip communication need their own timing.

The JAX dense projection already suited both DeepSeek patch grids. In a second round we screened two Pallas MXU tilings, froze a choice per shape and repeated with fresh seeds. The selected Pallas candidate was **16–18% slower** for the smaller grid and **78–79% slower** for the larger one. Independent TorchTPU trials also found that reformulating the large linear projection as Conv2d cost **37–38%**. Neither formulation belongs in a default TPU route.

The MI300X Flash study used one physical GPU, trained Flash vision weights and seeded activations. Its text comparator replayed the pinned AMD SGLang operator. The 1,024-token TP8 width saved under 2% on both seeds. The 576-window GLM-5.4 patch won, while the 2,304-window patch lost by 24–28%. Reusing the MI350X or B300 winner indiscriminately would pick the wrong kernel on several cells.

[TPU trained text taps](../results/flash/learned-kda-tpu.json) · [TPU text and vision sweeps](../results/flash/tpu.json) · [TPU learned-weight vision](../results/flash/learned-tpu.json) · [Pallas screening and holdouts](../results/flash/mxu.json) · [TorchTPU controls](../results/flash/torchtpu.json) · [MI300X Flash](../results/flash/mi300-both.json) · [MI300X GLM-5.4 and Kimi](../results/flash/mi300-legacy.json)

## What reached the request

![Full-request latency differences and uncertainty for MiniMax H3, Pika, GLM-5.4 and Kimi K3.1 Pro](figures/convolution-requests.png)

Pika saved **312.5 ms** between the two displayed medians. Its encoder ran in FP32 at 14 eligible sites, and all eight warm pairs favored the candidate. Kimi’s four paired estimates were positive, with their 95% intervals above zero, but each estimate stayed below the experiment’s 2% request target. The GLM-5.4 intervals crossed zero for all six combinations of resolution and route. Its hybrid used a generated patch and a prepared vendor merge. The prepared route retained native patch and used prepared vendor merge. At 672 pixels the generated pair of projections ran once per rank per image, which limits the wall time available to recover.

The H3 request plot shows the original convolution across eight seeds. Four passed the video gate. The later layout revision completed four pairs with mixed timing and one video passing both output gates. The full Flash encoders shown above are vision-only evaluations. For both Flash models, full-request timing and loaded serving throughput remain open. [Request cohorts, timing intervals and exact output counts](../results/request-cohorts.json)


| Workload | Observed request result |
|---|---|
| Pika, v6e-16 | One five-second 768p image-conditioned fixture, one seed and eight warm pairs. Wall time **10.2455 → 9.9330 s**. The reviewer accepted this fixture's video. Decoded pixels and audio changed relative to the baseline. |
| Kimi, eight MI350X | Native eager ATOM vs cached generated launch, 20 request pairs per setting. At 128 and 1,024 input tokens, one output token saved **1.49% and 1.54%**. With 16 output tokens, savings were **0.83% and 0.65%**. |
| MiniMax H3 and GLM-5.4, AMD | H3's first four-GPU comparison was 0.16% slower. A later partial comparison had mixed timings and output-gate failures. GLM's complete image-request intervals crossed zero. |
| Both Flash models, and the B300 model cohorts | Full-request improvement remains unmeasured. A text-only DeepSeek request bypasses its image projection. |

The GLM-5.4 and GLM-5.3 Flash patch share the 1,176→1,024 geometry on TPU. The synthetic run for this common case appears once under GLM-5.3 Flash in the CSV. Its learned-weight repeat uses only the Flash checkpoint.

## Methodology

The CSV records each route, shape, operand dtypes, comparison boundary, baseline latency, candidate latency and provenance. New raw GPU samples use 24 rotated graph timing blocks with 64 calls per observation. JAX and TorchTPU samples synchronize each invocation and include host dispatch. Weight preparation and graph capture are excluded except where explicitly timed. A/A repeats measure run-to-run variation. The standalone comparative GLM patch screens repeated the Conv3d control as A/A, while the gain uses the stronger linear comparator. Use the per-seed paired estimates rather than inferring significance from the difference between two independent medians. New Flash trials use a 3% per-seed practical threshold for operator routing; full-request qualification is independent.

Keep the generated implementations, library alternatives and selection evidence together. Capture the caller's precision, strides and state updates. Compare the fastest correct earlier route, the device baseline and the frozen challenger on held-out inputs. Check suspected bottlenecks against bandwidth and compute references or traces. A numerical failure vetoes a latency win. A new shape, runtime or device warrants a fresh comparison, including MI325X despite its shared gfx942 architecture. Full-request qualification depends on revision, flags, concurrency and output quality.

## Earlier experiments

The following details come from the earlier hardware studies. The checkout contains historical timing summaries. It omits the original counter traces, recipe environments and video fixtures.

The pilot processes a batch of one, 512 input and output channels, 13×96×168 positions and a symmetric 3×3×3 BF16 filter. We screened two reviewed OPUS revisions. The first revision supplied the fastest passing tile on each GPU. A component exchange on MI300X kept that convolution fixed and changed the GroupNorm/SiLU layout path. Block time fell from 15.73–15.75 to 8.46–8.49 ms. On MI350X, a separate set of calibrated counters measured **23.81 GB** through HBM for the second revision’s convolution versus **10.29 GB** for the generated call, including its padding and both convolution dispatches. These counters establish a traffic difference for this pair. They cannot assign a fraction of the runtime gain to memory versus matrix execution.

Across nine shapes on each AMD GPU, the dispatcher saved at least 3% against the original generated caller in 14 of 18 comparisons on two held-out inputs. The original winner kept the full-size pilot on both GPUs. [Archived signature sweep](../archives/amd_video/routing.csv)

For H3, about 77 ms of replay savings across the 48 eligible calls is small within a roughly one-minute request. The revised path had four completed pairs with mixed timings and only one video passed both output gates. Kimi's eager request cohorts disabled prefix caching. For GLM-5.4, faster patch projection did little to change rank arrival or complete request time. The color-task fixture also produced an incorrect answer in both arms.

On SM103, the short Kimi tile grew from 4×64 with one warp to 8×128 with four warps, reducing thread blocks per invocation from 2,304 to 576. At 1,024 tokens the winning kernel rolled four taps through registers and loaded the four FP32 weights contiguously. Both lengths won in eager execution as well as graph replay. For Pika the winning change was the cuDNN execution plan. Both arms ran the same BF16 reflection kernel and fused convolution, bias and residual. The comparison CSV records the complete operator on fresh inputs.

Prepared cuBLAS won all four GLM-5.4 projections, including against kernels that emitted TMA loads and Blackwell matrix instructions. Native cuDNN plus BF16 bias won both H3 resolutions. For the larger H3 input, isolated inbound and outbound layout conversions cost roughly 2.17 ms and 1.24 ms. The fused candidate paid for both. Two independent seeds, 16 balanced comparisons per seed and 12 repeated-baseline controls qualified the B300 operator results. The B300 study timed no complete model requests.

GLM-5.3 Flash has a width-four causal convolution in 34 of 45 text layers. A TP8 rank owns 3,072 QKV channels and a TP4 rank owns 6,144. On one MI350X, we screened tile configurations and froze the best at each shape. At 128 tokens, the original 4×64 tile held. At 1,024, an 8×256 tile won. We then replayed two pinned engine implementations with their respective strides, output views and cache behavior. All candidates had to preserve BF16 history exactly and pass an FP32 reference check with FP32 weights.

On one v6e chip the four isolated operator samples saved 46.6–49.0% in FP32 and 41.8–60.4% in BF16. A full checkpoint encoder tile saved 7.52% in FP32 and 7.82% in BF16. The live 16-chip request used a 768p fixture, one keyframe, six sampling steps and one fixed seed. The 14-site candidate won all eight warm pairs. A five-site alternative saved **2.46%** in four pairs and retained a closer seeded output. The text-only recipe bypasses the keyframe encoder entirely.

The 14-site video changed the distant landscape and the decoded audio waveform. A reviewer accepted the visible result for this fixture. Repeated timings of one seed do not establish general visual or audio quality. MiniMax H3 on the same TPU had a different opportunity. Moving the spatial halo exchange before GroupNorm saved **1.20–1.25%** on the larger sharded block across the initial run and repeat. The smaller block and the alternative GroupNorm gather showed no clear gain.

The MI350X GLM-5.3 Flash TP4 long-sequence comparison against SGLang was **12.27–12.33 → 9.96–9.98 µs**. These are single-rank, graph-replayed operator measurements on synthetic activations. The serving recipe’s handling of prefix reuse, rank imbalance and the next layer’s input layout can change the result.

GLM also exposed a weight-lifetime issue in the experimental vision route. Its 1,024-to-4,096 merge can use a prepared linear filter. When weights are created inside inference mode, PyTorch cannot detect their mutation through a version counter. The first patch safely repacked 32 MiB each time. Copying the smaller activation preserved the native CHW ordering. In the actual revised engine class, including dispatch, **144 windows took 28.20–28.67 µs, down from 44.91–46.37 µs**, and **576 took 44.03–44.05 µs, down from 63.32–63.81 µs**. The cached versioned-weight path remained faster in its own comparison. The current AMD text-only recipe bypasses this vision layer.

DeepSeek-V4.1 Flash’s vision encoder already projects flattened 14×14 RGB patches. We loaded the checkpoint’s BF16 [1,024, 588] weight and bias and compared the linear projection with two equivalent formulations on synthetic inputs. At 1,764 patch rows, linear took **15.05–15.94 µs**, padding the reduction to 640 took **24.62–24.93 µs**, and Conv2d over the extracted patches took **77.24–77.64 µs**. At 7,056 rows, the three took **19.95–20.99**, **31.35–31.88** and **118.73–118.95 µs** respectively. Keep the existing linear path. Neither Flash model has a measured request-level gain in this study.

### Synthetic AMD pilot

| Device and workload | Comparator → candidate | Boundary | What the request showed |
|---|---|---|---|
| MI300X, BF16 pilot Conv3d | Fastest reviewed OPUS 8.340–8.352 → 4.862 ms | Standalone, 41.7–41.8% saved | Synthetic pilot |
| MI350X, same pilot | Fastest reviewed OPUS 5.109–5.120 → 2.948–2.955 ms | Standalone, 42.3% saved. Separate run against MIOpen FAST saved 26.9%. | Synthetic pilot |

### B300 Pika plan comparison

| Channels × frames × height × width | Previous graph operator | New graph operator |
|---|---:|---:|
| 512 × 3 × 32 × 32 | 60.49 µs | 40.73 µs |
| 512 × 5 × 48 × 80 | 280.51 µs | 196.98 µs |
| 128 × 5 × 256 × 256 | 375.14 µs | 249.02 µs |
| 256 × 5 × 128 × 128 | 336.75 µs | 189.10 µs |

### MI350X Flash prefill comparators

| Local shape | Operator time saved vs ATOM | Operator time saved vs the AMD recipe’s SGLang |
|---|---:|---:|
| TP8 width, 128 tokens | 20.3–20.5% | 10.0–11.3% |
| TP8 width, 1,024 tokens | 20.7–21.5% | 7.7–7.8% |
| TP4 width, 128 tokens | 10.0–10.3% | 3.3–4.5% |
| TP4 width, 1,024 tokens | 30.0–30.1% | 18.4–19.3% |

### Historical integration checks

The installed wheel passed 27 tests on MI350X, including AITER selection/fallback, and 35 on B300 including the SGLang adapter. The Pika TorchTPU and SGLang integration patches were applied and syntax-checked at their pinned revisions. Hardware validation did not change any live serving recipe.
