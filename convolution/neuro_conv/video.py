"""Packed BF16 3x3x3 video convolutions with distinct padding and epilogues."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import _causal3d, _dense3d, _edge3d, _rows3d
from ._device import architecture

_LAYOUT = torch.channels_last_3d


@triton.jit
def _transpose(
    X,
    Y,
    BIAS,
    M: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    ADD: tl.constexpr,
):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.program_id(1) * COLS + tl.arange(0, COLS)
    data = tl.load(
        X + r[:, None] * N + c[None, :],
        mask=(r[:, None] < M) & (c[None, :] < N),
        other=0,
    )
    if ADD:
        b = tl.load(BIAS + c, mask=c < N, other=0)
        data = (data.to(tl.float32) + b[None, :].to(tl.float32)).to(tl.bfloat16)
    tl.store(
        Y + c[:, None] * M + r[None, :],
        tl.trans(data),
        mask=(c[:, None] < N) & (r[None, :] < M),
    )


class PackedFilter(NamedTuple):
    data: torch.Tensor
    finite: bool


def pack(weight):
    """Prepare immutable inference weights once, including the finite-weight check."""
    if weight.ndim != 5 or weight.dtype != torch.bfloat16:
        raise ValueError("expected BF16 [C,C,3,3,3] weights")
    c = weight.size(0)
    if c not in (128, 256, 512) or weight.shape[1:] != (c, 3, 3, 3):
        raise ValueError(
            "expected 128, 256 or 512 input and output channels and 3x3x3 taps"
        )
    data = weight.permute(2, 3, 4, 0, 1).reshape(27, c, c // 32, 32)
    data = data.permute(0, 2, 1, 3).contiguous()
    return PackedFilter(data, bool(data.isfinite().all()))


def _check(x, packed, bias):
    arch = architecture(x)
    if x.ndim != 5 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 [N,C,D,H,W] input")
    n, c, d, h, w = x.shape
    if min(n, d, h, w) < 1 or c not in (128, 256, 512):
        raise ValueError("unsupported input shape")
    if n * (d + 2) * (h + 2) * (w + 2) * c >= 2**31:
        raise ValueError("padded input exceeds 32-bit indexing")
    data = packed.data
    if (
        data.shape != (27, c // 32, c, 32)
        or not data.is_contiguous()
        or data.device != x.device
        or data.dtype != x.dtype
    ):
        raise ValueError("packed filter must match input channels, dtype and device")
    if bias is not None and (
        bias.shape != (c,) or bias.dtype != x.dtype or bias.device != x.device
    ):
        raise ValueError("expected BF16 bias[C] on the input device")
    return arch


def _dense(x, halo, data, bias, residual, arch):
    n, c, d, h, w = x.shape
    out = torch.empty_like(x, memory_format=_LAYOUT)
    bm, bn, warps = (128, min(c, 256), 8) if arch == "gfx942" else (32, 64, 4)
    opts = {"matrix_instr_nonkdim": 16} if arch in ("gfx942", "gfx950") else {}
    grid = (triton.cdiv(d * h * w, bm) * (c // bn), n)
    _dense3d._conv_gemm[grid](
        halo,
        data,
        out,
        bias,
        residual,
        c,
        d,
        h,
        w,
        bm,
        bn,
        64,
        8,
        1,
        num_warps=warps,
        num_stages=2,
        **opts,
    )
    return out


def causal3d(x, packed, bias=None, residual=None):
    """Spatial reflection, two left zero frames and a single BF16 output rounding."""
    arch = _check(x, packed, bias)
    n, c, d, h, w = x.shape
    if min(h, w) < 2 or not x.is_contiguous(memory_format=_LAYOUT):
        raise ValueError("expected channels-last-3d input with H,W >= 2")
    if residual is not None:
        if (
            residual.shape != x.shape
            or residual.dtype != x.dtype
            or residual.device != x.device
        ):
            raise ValueError("residual must match the input shape, dtype and device")
        residual = residual.contiguous(memory_format=_LAYOUT)
    bias = bias.contiguous() if bias is not None else None
    with torch.cuda.device(x.device):
        if (
            packed.finite
            and arch == "gfx950"
            and tuple(x.shape) in ((1, 256, 5, 128, 128), (1, 512, 5, 48, 80))
        ):
            return _rows3d.run(x, packed.data, bias, residual)
        if packed.finite:
            bm, bn, warps = (
                (128, min(c, 256), 8) if arch == "gfx942" else (64, min(c, 128), 4)
            )
            if arch == "cuda":
                bm, bn = 32, 64
            cfg = dict(BM=bm, BN=bn, BK=64, warps=warps, group=8)
            return _causal3d.run(x, packed.data, bias, residual, cfg)
        halo = F.pad(F.pad(x, (1, 1, 1, 1, 0, 0), mode="reflect"), (0, 0, 0, 0, 2, 0))
        return _dense(
            x, halo.contiguous(memory_format=_LAYOUT), packed.data, bias, residual, arch
        )


def symmetric3d(x, packed, bias):
    """MiniMax-style zero padding and BF16 conv rounding before the bias addition."""
    arch = _check(x, packed, bias)
    n, c, d, h, w = x.shape
    if c != 512 or bias is None or not x.is_contiguous():
        raise ValueError("expected contiguous NCDHW input with 512 channels and a bias")
    with torch.cuda.device(x.device):
        if n == 1:
            inp = torch.empty_like(x, memory_format=_LAYOUT)
            _transpose[(triton.cdiv(c, 64), triton.cdiv(d * h * w, 64))](
                x, inp, None, c, d * h * w, 64, 64, False
            )
        else:
            inp = x
        halo = F.pad(inp, (1, 1, 1, 1, 1, 1)).contiguous(memory_format=_LAYOUT)
        if arch == "gfx950" and packed.finite:
            out = torch.empty_like(x, memory_format=_LAYOUT)
            regions = ((d - 2, 3), (2, 2)) if d > 1 else ((1, 1),)
            for planes, taps in regions:
                if planes > 0:
                    grid = (planes * triton.cdiv(h * w, 128) * 4, n)
                    _edge3d._conv_gemm[grid](
                        halo,
                        packed.data,
                        out,
                        None,
                        d,
                        h,
                        w,
                        taps,
                        planes,
                        128,
                        128,
                        64,
                        16,
                        1,
                        num_warps=4,
                        num_stages=2,
                        matrix_instr_nonkdim=16,
                    )
        else:
            out = _dense(x, halo, packed.data, None, None, arch)
        if n == 1:
            y = torch.empty_like(x)
            _transpose[(triton.cdiv(d * h * w, 64), triton.cdiv(c, 64))](
                out, y, bias.contiguous(), d * h * w, c, 64, 64, True
            )
            return y
        return (out + bias.view(1, c, 1, 1, 1)).contiguous()
