# Reading the results

Each CSV row compares two implementations of one signature on the same device. Positive values in `latency_saved_pct` indicate lower candidate latency. The raw Flash files include paired samples, seed, numerical errors, A/A controls and runtime versions. Rows identified as synthetic replays or previous-generation comparisons have a different baseline from a captured production operator.

The older AMD and B300 studies used several holdout protocols. The evidence column contains paths relative to this directory. A row pointing to comparison.csv itself is a historical summary without its original raw samples. Some older summary rows use a ratio of displayed medians where only those medians were available, or a range of per-seed gains. The paired statistic can differ from the ratio of the two displayed times. The AMD OPUS summary uses midpoints for latency columns where a range was published.

Flash JSON files below live in [flash/](flash). For conclusions and timing protocols see the [benchmark reference](../docs/benchmarks.md).

| Artifact | Meaning |
|---|---|
| [comparison.csv](comparison.csv) | Index across devices. Times are microseconds. Filter by model, device, shape, scope and seed before comparing arms. |
| [b300-holdouts.csv](b300-holdouts.csv) | Independent B300 tuning holdouts, eager gain and qualification. |
| [amd-replay-controls.json](amd-replay-controls.json) | AMD control shapes, per-arm samples and enclosing block measurements. |
| [request-cohorts.json](request-cohorts.json) | Wall-time medians, pair counts, intervals and quality observations. Timing units appear in field names. |
| `nvidia-glm.json`, `nvidia-ds.json` | Recipe-image operator replays. The DeepSeek base image contains the recipe's unchanged vision module. Vision uses trained BF16 projections. |
| `nvidia-kda-weights.json` | GLM layer-zero BF16 checkpoint taps reshaped and cast to FP32 as in the NVIDIA recipe. |
| `module-glm*.json`, `module-ds.json` | Actual patched SGLang vision modules. GLM's corrected run restores BF16 rounding before bias. DeepSeek includes per-call weight and input padding. |
| `*-tower*.json` | Complete learned vision-encoder output and wall latency on B300. Use the `passed` field and the full-encoder comparison when interpreting operator improvements. |
| `tpu.json`, `learned-tpu.json`, `learned-kda-tpu.json`, `mxu.json`, `torchtpu.json` | Physical single-chip JAX/XLA, Pallas and TorchTPU replays. Learned vision data and learned KDA data use the same frozen projections and rank-zero taps as B300. |
| `mi300-*.json`, `mi350-*.json` | ROCm graph and eager replays. The MI300X legacy Kimi comparator is the AMD SGLang source replay. GLM-5.4 uses synthetic weights in the legacy suite. |
| `nvidia-reference.json`, `learned-reference.json` | Training-image controls. The pinned serving-image replays are the primary B300 Flash evidence. |

To rebuild the figures, install Matplotlib and PyMuPDF in a plotting environment and run `python tools/plot_comparison.py` from `convolution/`.

For an offline HTML report with searchable per-row charts, install `markdown-it-py` and run `python tools/export_comparison.py OUTPUT_DIRECTORY`. The exporter places the figures and linked evidence in the output directory.
