"""Check tracked files and pending additions for internal references and CJK text.

Binary files are checked for internal references only, including inside the compressed
streams of PDF files.
"""

import os
from pathlib import Path
import re
import subprocess
import unicodedata
import zlib

ROOT = Path(__file__).resolve().parents[1]
INTERNAL = re.compile(
    r"neuro-spark-ai" r"/|neuro-spark\.ai\b|\bPR ?#?\d{2,}\b", re.IGNORECASE
)
# Random compressed bytes can look like a short pull request number, so raw binary data
# is checked for the organization names only.
INTERNAL_BYTES = re.compile(rb"neuro-spark-ai" rb"/|neuro-spark\.ai\b", re.IGNORECASE)
PDF_STREAM = re.compile(rb"stream\r?\n(.*?)endstream", re.DOTALL)
CJK = re.compile(
    r"CJK|HIRAGANA|KATAKANA|HANGUL|BOPOMOFO|IDEOGRAPHIC|KANA LETTER|KANGXI RADICAL"
)


def has_internal_bytes(data):
    if INTERNAL_BYTES.search(data):
        return True
    if not data.startswith(b"%PDF-"):
        return False
    for match in PDF_STREAM.finditer(data):
        try:
            stream = zlib.decompressobj().decompress(match[1])
        except zlib.error:
            continue
        if INTERNAL_BYTES.search(stream):
            return True
    return False


def problems(data):
    """Return one message per problem in the contents of a file."""
    if b"\0" in data or data.startswith(b"%PDF-"):
        return ["internal reference in binary file"] if has_internal_bytes(data) else []
    return [
        f"{number}: internal reference or CJK text"
        for number, line in enumerate(data.decode("utf-8").splitlines(), 1)
        if INTERNAL.search(line)
        or any(not c.isascii() and CJK.search(unicodedata.name(c, "")) for c in line)
    ]


def main():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    )
    errors = 0
    for name in os.fsdecode(paths).split("\0"):
        path = ROOT / name
        if not path.is_file():
            continue
        for problem in problems(path.read_bytes()):
            print(f"{name}:{problem}")
            errors += 1
    if not errors:
        print("Self-containment check passed.")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
