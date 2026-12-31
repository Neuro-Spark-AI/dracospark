"""Download only the six BF16 tensors needed by --weights into a local directory."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import requests

MODELS = {
    "glm": (
        "zai-org/GLM-5.3-Flash",
        "3f1971b7b5f7a528c9c4ef6212c8785298a8c24a",
        ("model.visual.downsample", "model.visual.patch_embed.proj"),
    ),
    "ds": (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "1bae0e1088993b9b82de08f59de5be5a34e42170",
        ("vision.patch_embed.proj",),
    ),
}


def byte_range(url, start, end):
    with requests.get(
        url,
        params={"range_start": start, "range_end": end},
        headers={"Range": f"bytes={start}-{end}"},
        timeout=(10, 90),
        stream=True,
    ) as response:
        if response.status_code != 206 or not response.headers.get(
            "Content-Range", ""
        ).startswith(f"bytes {start}-{end}/"):
            raise ValueError(f"Range response did not match {start}-{end}")
        data = response.content
        if len(data) != end - start + 1:
            raise ValueError("Incomplete range")
        return data


def fetch(root, with_kda=False):
    root.mkdir(exist_ok=True, parents=True)
    for tag, (model, revision, names) in MODELS.items():
        base = f"https://huggingface.co/{model}/resolve/{revision}/"
        response = requests.get(base + "model.safetensors.index.json", timeout=30)
        response.raise_for_status()
        index = response.json()["weight_map"]
        headers = {}
        if with_kda and tag == "glm":
            names += tuple(
                f"model.language_model.layers.0.self_attn.{letter}_conv1d"
                for letter in "qkv"
            )
        for prefix in names:
            for param in (
                ("weight",) if prefix.endswith("_conv1d") else ("weight", "bias")
            ):
                key = prefix + "." + param
                url = base + index[key]
                if url not in headers:
                    (size,) = struct.unpack("<Q", byte_range(url, 0, 7))
                    if size > 50_000_000:
                        raise ValueError("Unexpected safetensors header size")
                    headers[url] = (8 + size, json.loads(byte_range(url, 8, 7 + size)))
                offset, header = headers[url]
                meta = header[key]
                a, b = meta["data_offsets"]
                if meta["dtype"] != "BF16" or b - a > 64 * 1024**2:
                    raise ValueError(f"Unexpected tensor {key}")
                data = byte_range(url, offset + a, offset + b - 1)
                stem = tag + "-" + key
                temp = root / (stem + ".part")
                temp.write_bytes(data)
                temp.replace(root / (stem + ".bin"))
                (root / (stem + ".json")).write_text(
                    json.dumps(
                        {
                            "shape": meta["shape"],
                            "dtype": meta["dtype"],
                            "revision": revision,
                            "sha256": hashlib.sha256(data).hexdigest(),
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--with-kda", action="store_true", help="Include layer-zero Q/K/V filters"
    )
    args = parser.parse_args()
    fetch(args.directory, args.with_kda)
