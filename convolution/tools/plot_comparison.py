"""Build the convolution benchmark figures and PDF with Python and matplotlib."""

import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
NAVY, GRAY, TEAL, RED, FAINT = "#152f40", "#697d8e", "#00756c", "#a24431", "#e4eaec"
MODELS = [
    "MiniMax H3",
    "Pika",
    "GLM-5.4",
    "Kimi K3.1 Pro",
    "GLM-5.3 Flash",
    "DeepSeek-V4.1 Flash",
]
PILOT = "Synthetic Conv3d pilot"
DEVICES = ["MI300X", "MI350X", "B300", "TPU v6e"]
CAPTIONS = {
    "MiniMax H3": "The AMD operator includes layout conversion and BF16 rounding before bias. NVIDIA cuDNN won both sizes. TPU times include the sharded block.",
    "Pika": "The AMD caller preserves FP32 bias and residual accumulation. NVIDIA tunes reflection and cuDNN. A single real frame enables the TPU last-plane route.",
    "GLM-5.4": "Preparation reorders static weights once. On MI350X, the generated merge beats the recipe, while prepared vendor linear is faster than either.",
    "Kimi K3.1 Pro": "One sequence uses 4,608 local channels, BF16 activations and history, and four FP32 taps. Outputs include the updated cache.",
    "GLM-5.3 Flash": "Text prefill has 3,072 or 6,144 rank-local channels. Vision patch, merge and whole-encoder trials measure separate paths.",
    "DeepSeek-V4.1 Flash": "The BF16 image patch projects 588 values to 1,024. The B300 padded layer failed full-encoder parity. Serving retains native linear.",
    PILOT: "Synthetic 512-channel Conv3d and its caller. These shapes measure kernel generations independently of the six models.",
}
# One fixed example per model/device. Filters match recorded experiments before
# timing values are read. The shorter projection uses a shared TPU geometry.
OVERVIEW = [
    [("Recipe Conv3d", {"op": "Conv3d + rounded bias, out", "shape": "512×32x96x168"})]
    * 2
    + [
        (
            "cuDNN + BF16 bias",
            {"baseline": "cuDNN + rounded BF16 bias", "op": "h3-large"},
        ),
        ("16-chip block", {"op": "GroupNorm/SiLU/Conv3d", "shape": "512×32×96×168"}),
    ],
    [("Reviewed OPUS caller", {"baseline": "best of two reviewed OPUS revisions"})] * 2
    + [
        (
            "PyTorch + cuDNN",
            {"baseline": "PyTorch reflection + cuDNN", "op": "pika-mid"},
        ),
        (
            "FP32 causal Conv3d",
            {"scope": "operator", "operand_dtypes": "FP32", "shape": "128→128 192×192"},
        ),
    ],
    [
        (
            "Prepared linear replay",
            {"op": "glm54_patch", "shape": "576 rows × 1176→1024"},
        ),
        (
            "Captured recipe",
            {"op": "patch", "baseline": "native recipe", "shape": "576 rows"},
        ),
        ("Prepared cuBLAS", {"op": "patch576", "baseline": "prepared cuBLAS linear"}),
        (
            "XLA, shared geometry",
            {
                "model": "GLM-5.3 Flash",
                "op": "patch",
                "shape": "576 rows × 1176→1024",
                "evidence": "flash/tpu.json",
            },
        ),
    ],
    [
        (
            "SGLang source replay",
            {"op": "kda", "shape": "1024 rows × 4608 local channels"},
        ),
        (
            "Captured ATOM",
            {"op": "kda", "shape": "1024 rows", "baseline": "native recipe"},
        ),
        (
            "CUDA extension + adapter",
            {"op": "qkv1024", "baseline": "causal-conv1d CUDA extension with adapter"},
        ),
        (
            "Grouped XLA Conv1d",
            {"op": "kda", "shape": "1024 rows × 4608 local channels"},
        ),
    ],
    [
        (
            label,
            {
                "op": "kda",
                "shape": "1024 rows × 6144 local channels",
                "evidence": "flash/" + file + ".json",
            },
        )
        for label, file in [
            ("SGLang source replay", "mi300-both"),
            ("Recipe SGLang replay", "mi350-sglang-timing"),
            ("Recipe SGLang replay", "nvidia-kda-weights"),
            ("Grouped XLA Conv1d", "learned-kda-tpu"),
        ]
    ],
    [
        (
            label,
            {
                "op": "deepseek",
                "shape": "7056 rows × 588→1024",
                "candidate": arm,
                "evidence": "flash/" + file + ".json",
            },
        )
        for label, arm, file in [
            ("Flattened linear", "padded K=640 projection", "mi300-both"),
            ("ATOM linear", "padded", "mi350-deepseek-timing"),
            ("SGLang linear †", "SGLang guarded online K=640 packing", "module-ds"),
            ("XLA dot + bias", "padded K=640 projection", "learned-tpu"),
        ]
    ],
]
WORKLOADS = [
    "512 channels, 32×96×168",
    "GPU midlayer / TPU keyframe",
    "576 RGB patch windows",
    "1,024 × 4,608 prefill",
    "1,024 × 6,144 prefill",
    "7,056 RGB patches",
]


def device_family(device):
    return "TPU v6e" if "v6e" in device else device.split(" ")[0]


def page():
    fig = plt.figure(figsize=(14.4, 8.9), facecolor="white")
    return fig


def label(fig, x, y, s, size=10, color=NAVY, **kwargs):
    return fig.text(x, y, s, fontsize=size, color=color, va="center", **kwargs)


def rect(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x, y),
            w,
            h,
            transform=fig.transFigure,
            linewidth=0,
            facecolor=color,
            zorder=0,
        )
    )


def header(fig, title, subtitle):
    label(fig, 0.045, 0.944, title, 26, weight="bold")
    label(fig, 0.045, 0.892, subtitle, 11)


def footer(fig, left, right):
    rect(fig, 0.045, 0.061, 0.91, 0.0015, FAINT)
    label(fig, 0.045, 0.038, left, 8.8, GRAY)
    label(fig, 0.955, 0.038, right, 8.8, GRAY, ha="right")


def pairbars(fig, x, y, width, a, b, h=0.006):
    scale = width / max(a, b)
    rect(fig, x, y + h / 2, a * scale, h, GRAY)
    rect(fig, x, y - 1.5 * h, b * scale, h, TEAL)


def timepair(a, b):
    scale, unit = (
        (1e6, "s")
        if max(a, b) >= 1e6
        else (1e3, "ms")
        if max(a, b) >= 1e3
        else (1, "µs")
    )
    prec = 4 if scale == 1e6 else 3 if scale == 1e3 and max(a, b) < 10000 else 2
    return f"{a / scale:,.{prec}f} → {b / scale:,.{prec}f} {unit}"


def bounds(rows):
    vals = [float(n) for row in rows for n in row["latency_saved_pct"].split(" to ")]
    return min(vals), max(vals)


def gains(rows):
    lo, hi = bounds(rows)
    if f"{lo:+.1f}" == f"{hi:+.1f}":
        return f"{lo:+.1f}%"
    return f"{lo:+.1f} to {hi:+.1f}%"


def delta_color(rows):
    lo, hi = bounds(rows)
    return TEAL if lo > 0 else RED if hi < 0 else NAVY


def overview(rows):
    fig = page()
    header(
        fig,
        "Convolution latency across six models",
        "One specified workload per row. Each cell compares two implementations on the same device.",
    )
    cols = [0.245, 0.427, 0.609, 0.791]
    for x, title in zip(
        cols, ["AMD MI300X", "AMD MI350X", "NVIDIA B300", "Google TPU v6e"]
    ):
        label(fig, x, 0.82, title, 13, weight="bold")
    for i, model in enumerate(MODELS):
        y = 0.738 - i * 0.106
        rect(fig, 0.045, y + 0.042, 0.91, 0.0015, FAINT)
        label(fig, 0.045, y + 0.012, model, 14, weight="bold")
        label(fig, 0.045, y - 0.019, WORKLOADS[i], 9, GRAY)
        for j, (caption, filters) in enumerate(OVERVIEW[i]):
            want = {"model": model, **filters}
            group = [
                r
                for r in rows
                if device_family(r["device"]) == DEVICES[j]
                and r["evidence"] != "b300-holdouts.csv"
                and all(r[k] == v for k, v in want.items())
            ]
            if not group or len({r["seed"] for r in group}) != len(group):
                raise ValueError(
                    f"Ambiguous or missing overview selection: {want}, {DEVICES[j]}"
                )
            r = min(group, key=seed_key)
            a, b = float(r["baseline_us"]), float(r["candidate_us"])
            x = cols[j]
            label(fig, x, y + 0.021, caption, 9.3, GRAY)
            label(fig, x, y - 0.006, timepair(a, b), 11, weight="bold")
            pairbars(fig, x, y - 0.032, 0.051, a, b)
            label(fig, x + 0.060, y - 0.032, gains(group), 8.8, delta_color(group))
    label(
        fig,
        0.045,
        0.137,
        "Gray = comparator     Teal = DracoSpark trial     + = less latency     − = more latency",
        10,
        weight="bold",
    )
    label(
        fig,
        0.045,
        0.106,
        "Bars share a zero origin within each cell. Times use the first recorded seed by number. Percentages span recorded estimates. † B300 DeepSeek failed encoder parity.",
        9.1,
    )
    footer(
        fig,
        "Measured December 2026  •  NeuroSpark Convolution",
        "Full timing boundaries and sources in the benchmark atlas",
    )
    return fig


def seed_key(row):
    return int(row["seed"] or 0)


def request_page(records):
    fig = page()
    header(
        fig,
        "What reached the full request",
        "Paired client wall latency. A point to the right of zero means a faster request. Lines show the interval for the paired estimate.",
    )
    ax = fig.add_axes([0.48, 0.232, 0.21, 0.539])
    ax.set_xlim(-1.45, 4.05)
    ax.set_ylim(len(records) - 0.5, -0.5)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_yticks([])
    ax.set_xticks([-1, 0, 1, 2, 3, 4], ["−1%", "0", "+1%", "+2%", "+3%", "+4%"])
    ax.tick_params(axis="x", labelsize=8, length=0)
    ax.spines[:].set_visible(False)
    for x, txt in [
        (0.045, "Workload"),
        (0.32, "Baseline → trial"),
        (0.485, "Paired latency saved"),
        (0.708, "Estimate [interval]"),
        (0.845, "Output check"),
    ]:
        label(fig, x, 0.807, txt, 10, weight="bold")
    for i, r in enumerate(records):
        y = 0.771 - (i + 0.5) * 0.539 / len(records)
        a, b = r["interval_pct"]
        g = r["gain_pct"]
        color = TEAL if a > 0 else NAVY
        ax.plot([a, b], [i, i], color=color, lw=2)
        ax.plot(g, i, "o", color=color, ms=5)
        label(fig, 0.045, y, r["model"] + " · " + r["case"], 9.4)
        label(
            fig,
            0.32,
            y,
            timepair(1000 * r["baseline_ms"], 1000 * r["candidate_ms"]),
            9.8,
        )
        label(fig, 0.708, y, f"{g:+.2f}% [{a:+.2f}, {b:+.2f}]", 9.2, color)
        label(fig, 0.845, y, r["quality"], 8.6)
    label(
        fig,
        0.045,
        0.166,
        "Pika used one v6e-16 video fixture and eight warm pairs. Kimi used eager ATOM on eight MI350X GPUs at one client and 20 pairs per cohort.",
        10,
    )
    label(
        fig,
        0.045,
        0.131,
        "H3 used four MI350X GPUs and eight paired seeds. GLM-5.4 used eight MI350X GPUs and 12 pairs per route and resolution. Its color control also failed.",
        10,
    )
    label(
        fig,
        0.045,
        0.096,
        "Intervals are 95% paired bootstrap, except H3’s 92.97% order-statistic interval. Neither Flash model has a measured full-request result.",
        10,
    )
    footer(
        fig,
        "Kimi’s four gains fall below its predeclared 2% request target.",
        "Request cohort data",
    )
    fig.texts[-1].set_url(evidence_url("request-cohorts.json"))
    return fig


def evidence_url(key):
    return os.path.relpath(ROOT / "results" / key, OUT)


def short(name):
    mapping = {
        "SGLang Triton causal_conv1d_fn + QKV split": "SGLang Triton prefill + split",
        " (AMD engine source replay)": " (AMD source replay)",
        "XLA grouped Conv1d + SiLU + split/history": "XLA grouped Conv1d + SiLU/history",
        "linear over flattened RGB patches": "linear on flat patches",
        "Conv2d on channels-last windows": "Conv2d on NHWC windows",
        "SGLang activation reorder + linear with separate BF16 bias": "reorder + linear + BF16 bias",
        "SGLang versioned weight cache + linear with separate BF16 bias": "cached linear + BF16 bias",
        "original_wheel": "original DracoSpark wheel",
        "compiled_torch": "compiled PyTorch",
        "native_conv": "native convolution",
        "earlier_tuned_tile": "earlier tuned tile",
    }
    for name_in, name_out in mapping.items():
        name = name.replace(name_in, name_out)
    return name


def setting(r):
    shape = (
        r["shape"].replace("x", "×")
        if re.fullmatch(r"[0-9x×]+", r["shape"])
        else r["shape"]
    )
    desc = [r["op"]] if r["op"] != shape else []
    desc += [
        shape,
        r["scope"],
        r["operand_dtypes"].replace(" activations/cache; FP32 taps", " + FP32 taps"),
    ]
    return "  ·  ".join(desc)


def row_groups(rows):
    keys = (
        "model",
        "device",
        "op",
        "shape",
        "scope",
        "operand_dtypes",
        "inputs",
        "timing",
        "baseline",
        "candidate",
        "evidence",
    )
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)

    def key(group):
        r = group[0]
        secondary = any(
            t in r["evidence"]
            for t in (
                "reference.json",
                "module-glm.json",
                "glm-tower-bias",
                "glm-tower.json",
            )
        )
        prev = "previous" in r["baseline"] or r["baseline"] in (
            "original_wheel",
            "earlier_tuned_tile",
        )
        return (
            secondary,
            prev,
            r["scope"] in ("request", "vision encoder"),
            r["op"],
            [int(n) for n in re.findall(r"\d+", r["shape"])],
            r["baseline"],
            r["candidate"],
            r["inputs"],
        )

    return sorted((sorted(g, key=seed_key) for g in groups.values()), key=key)


def details(model, device, groups, start, end, total):
    fig = page()
    header(fig, model + "   /   " + device, CAPTIONS[model])
    for x, t in [
        (0.045, "Operation, shape and implementations"),
        (0.577, "Relative latency"),
        (0.698, "Comparator → trial"),
        (0.865, "Latency saved"),
    ]:
        label(fig, x, 0.819, t, 10, weight="bold")
    for i, group in enumerate(groups):
        r = group[0]
        a, b = float(r["baseline_us"]), float(r["candidate_us"])
        y = 0.757 - i * 0.079
        rect(fig, 0.045, y + 0.033, 0.91, 0.001, FAINT)
        label(fig, 0.045, y + 0.011, setting(r), 10.0, weight="bold")
        label(
            fig,
            0.045,
            y - 0.011,
            short(r["baseline"]) + "  →  " + short(r["candidate"]),
            9.2,
        )
        evidence = r["evidence"].split("/")[-1].replace(".json", "")
        flag = ""
        if (
            "encoder quality failed" in r["observation"]
            or "encoder accuracy gate" in r["observation"]
        ):
            flag = "  ·  encoder parity failed"
        elif r["observation"] == "interval includes zero":
            flag = "  ·  interval includes zero"
        label(
            fig,
            0.045,
            y - 0.031,
            r["inputs"].replace("; ", ", ")
            + "  ·  "
            + r["timing"]
            + "  ·  source "
            + evidence
            + flag,
            7.8,
            GRAY,
            url=evidence_url(r["evidence"]),
        )
        pairbars(fig, 0.577, y - 0.002, 0.095, a, b, 0.007)
        label(fig, 0.698, y - 0.002, timepair(a, b), 10)
        label(
            fig, 0.865, y - 0.002, gains(group), 9.7, delta_color(group), weight="bold"
        )
    label(
        fig,
        0.045,
        0.119,
        "Gray upper bar = comparator. Teal lower bar = trial. Each pair is scaled to its slower arm. Time columns show one matched seed or the archived summary.",
        9.5,
    )
    label(
        fig,
        0.045,
        0.089,
        "The gain column preserves reported paired estimates or archived summaries. Ranges span estimates. Click the source beneath a row for the experiment.",
        9.5,
    )
    footer(
        fig,
        "NeuroSpark Convolution  •  December 2026",
        f"Comparisons {start + 1}–{end} of {total} for this model and device",
    )
    return fig


def main():
    with (ROOT / "results/comparison.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    req = json.loads((ROOT / "results/request-cohorts.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    bookmarks = [[1, "Six-model overview", 1], [1, "Full requests and uncertainty", 2]]
    path = OUT / "convolution-benchmark.pdf"
    with PdfPages(
        path,
        metadata={
            "Title": "NeuroSpark DracoSpark convolution benchmarks",
            "Author": "NeuroSpark",
        },
    ) as pdf:
        fig = overview(rows)
        fig.savefig(OUT / "convolution-overview.png", dpi=155)
        pdf.savefig(fig)
        plt.close(fig)
        fig = request_page(req)
        fig.savefig(OUT / "convolution-requests.png", dpi=155)
        pdf.savefig(fig)
        plt.close(fig)
        n = 0
        for model in [*MODELS, PILOT]:
            bookmarks.append([1, model, pdf.get_pagecount() + 1])
            for device in DEVICES:
                batch = [
                    r
                    for r in rows
                    if r["model"] == model and device_family(r["device"]) == device
                ]
                groups = row_groups(batch)
                n += sum(map(len, groups))
                # Balance pages instead of stranding a single row on a final page.
                pages = math.ceil(len(groups) / 8)
                if pages:
                    bookmarks.append([2, device, pdf.get_pagecount() + 1])
                for p in range(pages):
                    start = p * len(groups) // pages
                    end = (p + 1) * len(groups) // pages
                    fig = details(
                        model, device, groups[start:end], start, end, len(groups)
                    )
                    pdf.savefig(fig)
                    plt.close(fig)
        if n != len(rows):
            raise ValueError("Unassigned model or device in comparison.csv")
    with pymupdf.open(path) as doc:
        doc.set_toc(bookmarks)
        doc.saveIncr()


if __name__ == "__main__":
    main()
