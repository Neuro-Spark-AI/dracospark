"""Extract all pretrained vision tensors from a pinned Flash checkpoint."""

from collections import defaultdict
import argparse
import json
import struct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from benchmarks.fetch_vision_weights import MODELS, byte_range


def main(tag, directory):
    directory.mkdir(exist_ok=True, parents=True)
    target = str(directory / "vision.safetensors")
    model, rev, _ = MODELS[tag]
    base = f"https://huggingface.co/{model}/resolve/{rev}/"
    config = requests.get(base + "config.json", timeout=30)
    config.raise_for_status()
    (directory / "config.json").write_bytes(config.content)
    prefix = "vision." if tag == "ds" else "model.visual."
    idx = requests.get(base + "model.safetensors.index.json", timeout=30)
    idx.raise_for_status()
    groups = defaultdict(list)
    for k, v in idx.json()["weight_map"].items():
        if k.startswith(prefix):
            groups[v].append(k)
    pieces = []
    meta = {}
    offset = 0
    for shard, names in sorted(groups.items()):
        url = base + shard
        (size,) = struct.unpack("<Q", byte_range(url, 0, 7))
        hdr = json.loads(byte_range(url, 8, size + 7))
        ranges = []
        for key in sorted(names, key=lambda k: hdr[k]["data_offsets"][0]):
            t = hdr[key]
            a, b = t["data_offsets"]
            if ranges and ranges[-1][1] == a and b - ranges[-1][0] <= 64 * 1024**2:
                ranges[-1][1] = b
            else:
                ranges.append([a, b])
            meta[key] = {**t, "data_offsets": [offset, offset + b - a]}
            offset += b - a
        pieces.extend((url, size + 8 + a, size + 7 + b) for a, b in ranges)
    print(
        len(meta), "vision tensors", len(pieces), "ranges", offset, "bytes", flush=True
    )
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    with open(target + ".part", "wb") as f, ThreadPoolExecutor(max_workers=4) as pool:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for b in pool.map(lambda args: byte_range(*args), pieces):
            f.write(b)
    Path(target + ".part").replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["ds", "glm"])
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    main(args.model, args.directory)
