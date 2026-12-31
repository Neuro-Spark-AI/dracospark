"""Compile the packaged device code without requiring a driver or board."""

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from neuro_conv import qkv, vision, video, _rows3d, _dense3d, _edge3d, _causal3d

# Signatures follow the JIT arguments in launch order.
CASES = [
    (
        qkv._prefill_kernel,
        ["*bf16", "*fp32", "*bf16", "*i32", "*i32", "*i1", "*bf16", None],
        [128, 1536, 2, 6284, 1, 4, 1, 13824, 1, 4608, 4, 64],
    ),
    (
        qkv._prefill_kernel,
        ["*bf16", "*fp32", "*bf16", "*i32", "*i32", "*i1", "*bf16", "*i32"],
        [1024, 1536, 2, 6284, 1, 4, 1, 13824, 1, 4608, 16, 256],
    ),
    (
        vision._project_kernel,
        ["*bf16"] * 4,
        [576, 1024, 1176, 1280, True, 1, 32, 64, 64, 4],
    ),
    (
        vision._project_kernel,
        ["*bf16"] * 4,
        [144, 6144, 4096, 4096, True, 1, 64, 128, 128, 4],
    ),
    (
        _dense3d._conv_gemm,
        ["*bf16"] * 3 + [None, None],
        [512, 3, 5, 5, 32, 64, 64, 8, 1],
    ),
    (_edge3d._conv_gemm, ["*bf16"] * 3 + [None], [3, 5, 5, 2, 2, 128, 128, 64, 16, 1]),
    (_causal3d._spatial_halo, ["*bf16"] * 2, [128, 3, 7, 7, 3 * 9 * 9 * 128, 1024]),
    (
        _causal3d._live_conv,
        ["*bf16"] * 3 + ["*fp32", "*bf16", "*bf16"],
        [128, 3, 7, 7, 1, 32, 64, 64, 8, 3],
    ),
    (
        _causal3d._live_conv,
        ["*bf16"] * 3 + [None, "*bf16", "*bf16"],
        [128, 3, 7, 7, 1, 32, 64, 64, 8, 0],
    ),
    (
        _causal3d._merge_live_shards,
        ["*fp32"] + ["*bf16"] * 3,
        [128, 3, 1, 7 * 7 * 128, 3, 1024],
    ),
]


CASES.extend(
    [
        (
            _rows3d._conv,
            ["*bf16"] * 5,
            [
                5,
                128,
                128,
                256,
                2,
                0,
                3,
                64,
                128,
                64,
                1,
                True,
                1,
                True,
                1,
                128 * 128 * 256,
                128 * 256,
                256,
            ],
        ),
        (video._transpose, ["*bf16"] * 3, [32 * 96 * 168, 512, 64, 64, True]),
    ]
)


@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 80, 32),
        GPUTarget("cuda", 90, 32),
        GPUTarget("cuda", 103, 32),
        GPUTarget("hip", "gfx942", 64),
        GPUTarget("hip", "gfx950", 64),
    ],
    ids=lambda t: str(t.arch),
)
@pytest.mark.parametrize(
    "fn,pointers,constants",
    CASES,
    ids=[f"{f.__name__}-{i}" for i, (f, _, _) in enumerate(CASES)],
)
def test_compile(target, fn, pointers, constants):
    args = [*pointers, *constants]
    sig = {}
    const = {}
    for name, arg in zip(fn.arg_names, args, strict=True):
        if isinstance(arg, str):
            sig[name] = arg
        else:
            sig[name] = "constexpr"
            const[name] = arg
    options = {"num_warps": 4, "num_stages": 2}
    kernel = triton.compile(ASTSource(fn, sig, const), target=target, options=options)
    binary = kernel.asm["cubin" if target.backend == "cuda" else "hsaco"]
    assert binary.startswith(b"\x7fELF")
