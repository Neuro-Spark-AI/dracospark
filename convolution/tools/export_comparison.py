"""Export the report and its searchable comparison chart to a local directory."""

import argparse
import base64
import csv
from functools import cache
from html import escape
import mimetypes
from pathlib import Path
import shutil
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = {
    "model": "Model",
    "device": "Hardware",
    "op": "Operator",
    "shape": "Shape",
    "scope": "Boundary",
    "operand_dtypes": "Operands",
    "baseline": "Comparator",
    "baseline_us": "Comparator µs",
    "candidate": "Trial",
    "candidate_us": "Trial µs",
    "latency_saved_pct": "Saved %",
    "observation": "Result",
    "seed": "Seed",
    "timing": "Timing",
    "inputs": "Inputs",
}
CSS = """
*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:#152f40;margin:auto;max-width:1380px;padding:1.5rem 2.3rem}
h1,h2{line-height:1.2}h2{margin-top:2.1rem}a{color:#006e69}img{width:100%;height:auto}
table{border-collapse:collapse;text-align:left;font-size:.92rem}th,td{padding:.52rem .65rem;border-bottom:1px solid #d8e2e3;vertical-align:top}
thead{background:#eff5f5}section{max-width:100%;overflow-x:auto}label{display:flex;flex-direction:column;font-size:.85rem}
.controls,nav{display:flex;gap:1rem;flex-wrap:wrap;align-items:end}select,input{font:inherit;padding:.35rem}
.scroller{overflow:auto;max-height:72vh}.scroller table{font-size:.85rem;min-width:1900px}.scroller thead{position:sticky;top:0}
.bars{min-width:80px}.bars i{display:block;margin:3px 0;height:5px;background:#697d8e}.bars i+i{background:#00756c}
#count{font-variant-numeric:tabular-nums}@media(max-width:760px){body{padding:1rem}section table{min-width:680px}}
"""
JS = """
const selects = Array.from(document.querySelectorAll('[data-filter]'));
const search = document.querySelector('#query');
const lines = Array.from(document.querySelectorAll('#measurements tbody tr'));
function filter() {
  let count = 0;
  const term = search.value.trim().toLowerCase();
  for (const row of lines) {
    const match = selects.every(s => !s.value || row.dataset[s.dataset.filter] === s.value)
        && (!term || row.textContent.toLowerCase().includes(term));
    row.hidden = !match;
    if (match) count++;
  }
  document.querySelector('#count').textContent = count + ' of ' + lines.length + ' measurements';
}
for (const select of selects) select.addEventListener('change', filter);
search.addEventListener('input', filter);
filter();
"""


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    report = ROOT / "docs/benchmarks.md"
    raw = ROOT / "results/comparison.csv"
    pdf = ROOT / "docs/figures/convolution-benchmark.pdf"

    @cache
    def copy_artifact(path):
        relative = path.relative_to(ROOT)
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path != target.resolve():
            shutil.copyfile(path, target)
        return relative.as_posix()

    csv_link = copy_artifact(raw)
    pdf_link = copy_artifact(pdf)
    for figure in ("convolution-overview.png", "convolution-requests.png"):
        copy_artifact(pdf.with_name(figure))
    md = MarkdownIt("commonmark").enable("table")

    def resolve(token):
        for attr in ("src", "href"):
            value = token.attrGet(attr)
            if not value or urlsplit(value).scheme or value.startswith("#"):
                continue
            path = (report.parent / value).resolve(strict=True)
            if attr == "src":
                mime = mimetypes.guess_type(path)[0]
                value = (
                    f"data:{mime};base64,"
                    + base64.b64encode(path.read_bytes()).decode()
                )
            else:
                value = copy_artifact(path)
            token.attrSet(attr, value)
        for child in token.children or []:
            resolve(child)

    tokens = md.parse(report.read_text())
    for token in tokens:
        resolve(token)
    with raw.open(newline="") as f:
        data = list(csv.DictReader(f))
    controls = []
    for key, title in [
        ("model", "Model"),
        ("device", "Hardware"),
        ("scope", "Boundary"),
    ]:
        options = "".join(
            "<option>" + escape(v) + "</option>" for v in sorted({r[key] for r in data})
        )
        controls.append(
            f'<label>{title}<select data-filter="{key}"><option value="">All</option>{options}</select></label>'
        )
    table = []
    for r in data:
        attrs = " ".join(
            f'data-{k}="{escape(r[k], quote=True)}"'
            for k in ("model", "device", "scope")
        )
        a, b = float(r["baseline_us"]), float(r["candidate_us"])
        bars = "".join(
            f'<i style="width:{100 * t / max(a, b):.4f}%"></i>' for t in (a, b)
        )
        cells = "".join("<td>" + escape(r[k]) + "</td>" for k in COLUMNS)
        source = r["evidence"]
        if not urlsplit(source).scheme:
            path = (raw.parent / source).resolve(strict=True)
            source = copy_artifact(path)
        table.append(
            f'<tr {attrs}><td class="bars">{bars}</td>{cells}<td><a href="{escape(source, quote=True)}">Evidence</a></td></tr>'
        )
    heading = "".join("<th>" + s + "</th>" for s in COLUMNS.values())
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuroSpark convolution benchmarks</title><style>{CSS}</style></head><body>
<nav><a href="#explore">Explore all timings</a><a href="{pdf_link}">Open benchmark PDF</a><a href="{csv_link}">Download CSV</a></nav>
<section>{md.renderer.render(tokens, md.options, {})}</section>
<h2 id="explore">Explore all timings</h2><p>Each row uses one scale for both bars. Gray is the named comparator. Teal is the trial. All times in this table are microseconds.</p>
<div class="controls">{"".join(controls)}<label>Search shape, dtype or implementation<input type="search" id="query"></label></div>
<p id="count" aria-live="polite">{len(data)} measurements</p><div class="scroller"><table id="measurements"><thead><tr><th>Latency</th>{heading}<th>Source</th></tr></thead>
<tbody>{"".join(table)}</tbody></table></div><script>{JS}</script></body></html>"""
    (folder / "comparison.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
