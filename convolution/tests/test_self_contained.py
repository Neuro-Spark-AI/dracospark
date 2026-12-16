import importlib.util
from pathlib import Path
import zlib

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_self_contained",
    Path(__file__).resolve().parents[1] / "tools/check_self_contained.py",
)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

# Split so that this file passes the check itself.
ORG = b"https://github.com/Neuro-Spark-AI" + b"/example"
PULL = "P" + "R83"


def pdf(stream):
    return b"%PDF-1.4\nstream\n" + stream + b"\nendstream\n"


@pytest.mark.parametrize(
    "data",
    [
        ORG,
        f"best revision ({PULL})".encode(),
        "\u4e2d".encode(),
        b"\x89PNG\0" + ORG,
        pdf(b"/URI (" + ORG + b")"),
        pdf(zlib.compress(b"/URI (" + ORG + b")")),
    ],
    ids=["text", "pull", "cjk", "binary", "pdf", "pdf-compressed"],
)
def test_internal_reference_is_reported(data):
    assert check.problems(data)


@pytest.mark.parametrize(
    "data",
    [
        b"first revision, 83 samples",
        b"\x89PNG\0" + PULL.encode(),
        pdf(zlib.compress(b"/URI (../../results/comparison.csv)")),
    ],
    ids=["text", "binary", "pdf"],
)
def test_clean_content_passes(data):
    assert check.problems(data) == []
