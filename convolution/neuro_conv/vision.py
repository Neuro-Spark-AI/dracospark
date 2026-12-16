"""BF16 patch and merge projections with reusable packed weights."""

from typing import NamedTuple

from ._device import architecture

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn.functional import pad


__all__ = ["CONFIGS", "pack", "project"]

_PATCH_SHAPE = (3, 2, 14, 14)
_MERGE_SHAPE = (1024, 2, 2)
_PATCH_K = 1176
_PATCH_PACKED_K = 1280
_MERGE_K = 4096


class _Tile(NamedTuple):
    m: int
    n: int
    k: int
    group_m: int
    num_warps: int
    num_stages: int
    mfma_nonkdim: int


CONFIGS = (
    _Tile(16, 64, 64, 4, 4, 2, 16),
    _Tile(32, 64, 64, 4, 4, 2, 16),
    _Tile(32, 128, 64, 8, 4, 2, 16),
    _Tile(64, 64, 32, 4, 4, 2, 16),
    _Tile(64, 128, 64, 1, 4, 2, 16),
    _Tile(64, 128, 64, 4, 4, 2, 16),
    _Tile(64, 128, 64, 4, 4, 2, 32),
    _Tile(64, 128, 128, 4, 4, 2, 16),
    _Tile(128, 128, 64, 4, 8, 2, 32),
)


def _shape(case: str) -> tuple[tuple[int, ...], int, int, int]:
    if case == "patch":
        return _PATCH_SHAPE, 1024, _PATCH_K, _PATCH_PACKED_K
    if case == "merge":
        return _MERGE_SHAPE, 6144, _MERGE_K, _MERGE_K
    raise ValueError(f"unknown projection case {case!r}")


def pack(case: str, w: Tensor) -> Tensor:
    """Pack contiguous [N, packed_K] weights in activation storage order."""
    window, n, k, packed_k = _shape(case)
    if w.layout != torch.strided or w.dtype != torch.bfloat16:
        raise ValueError("w must be a strided BF16 tensor")
    if tuple(w.shape) != (n, *window):
        raise ValueError(f"{case} weight must have shape {(n, *window)}")

    if case == "merge":
        w = w.permute(0, 2, 3, 1)  # N, H, W, C
    weights = w.contiguous().view(n, k)
    if packed_k != k:
        # Align each patch weight row to 256 bytes and zero-fill its K tail.
        weights = pad(weights, (0, packed_k - k))
    return weights


@triton.jit
def _project_kernel(
    X,
    W,
    Bias,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PACKED_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    num_m: tl.constexpr = (M + BM - 1) // BM
    num_n: tl.constexpr = N // BN
    tl.static_assert(N % BN == 0)

    if GROUP_M == 1:
        tile_m = pid // num_n
        tile_n = pid % num_n
    else:
        group_width: tl.constexpr = GROUP_M * num_n
        first_m = (pid // group_width) * GROUP_M
        group_m = tl.minimum(num_m - first_m, GROUP_M)
        in_group = pid % group_width
        tile_m = first_m + in_group % group_m
        tile_n = in_group // group_m

    rm = tile_m * BM + tl.arange(0, BM)
    rn = tile_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # Reuse row zero for inactive lanes in the final M tile.
    # Those lanes are discarded at the store, so bulk loads stay unmasked.
    if M % BM:
        input_row = tl.where(rm < M, rm, 0)
    else:
        input_row = rm

    x_rows = X + input_row[:, None] * K
    w_rows = W + rn[None, :] * PACKED_K
    x_ptrs = x_rows + rk[None, :]
    w_ptrs = w_rows + rk[:, None]

    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    if K % BK:
        # Every patch tile in CONFIGS leaves 24 values at K offset 1152.
        # The packed weights make the full 32-wide tail safe to load.
        tl.static_assert(K % BK == 24)
        tail_start: tl.constexpr = K - K % BK
        tail = tl.arange(0, 32)
        a_tail = tl.load(
            x_rows + tail_start + tail[None, :],
            mask=tail[None, :] < 24,
            other=0,
        )
        b_tail = tl.load(w_rows + tail_start + tail[:, None])
        acc = tl.dot(a_tail, b_tail, acc)

    if HAS_BIAS:
        bias = tl.load(Bias + rn * BIAS_STRIDE).to(tl.float32)
        acc += bias[None, :]

    out = acc.to(tl.bfloat16)
    out_ptrs = Y + rm[:, None] * N + rn[None, :]
    if M % BM:
        tl.store(out_ptrs, out, mask=rm[:, None] < M)
    else:
        tl.store(out_ptrs, out)


def project(
    case: str,
    x: Tensor,
    packed: Tensor,
    bias: Tensor | None = None,
    config: int | None = None,
) -> Tensor:
    """Project physical input rows and return a contiguous conv-shaped tensor."""
    window, n, k, packed_k = _shape(case)
    arch = architecture(x)
    if config is None:
        config = 1
        if arch == "gfx950":
            config = {
                ("patch", 2304): 8,
                ("merge", 64): 7,
                ("merge", 144): 7,
                ("merge", 256): 4,
                ("merge", 576): 4,
            }.get((case, x.size(0)), 1)
    tile = CONFIGS[config]
    if (
        x.layout != torch.strided
        or x.dtype != torch.bfloat16
        or tuple(x.shape[1:]) != window
    ):
        raise ValueError(
            f"{case} input must be strided BF16 with trailing shape {window}"
        )

    m = x.size(0)
    if m * max(k, n) >= 2**31:
        raise ValueError("projection exceeds 32-bit indexing range")
    if case == "patch":
        if not x.is_contiguous():
            raise ValueError("patch input must be contiguous")
        rows = x.view(m, k)
    else:
        if not x.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("merge input must be channels-last")
        rows = x.permute(0, 2, 3, 1).view(m, k)

    if (
        packed.layout != torch.strided
        or packed.dtype != x.dtype
        or packed.device != x.device
        or tuple(packed.shape) != (n, packed_k)
        or not packed.is_contiguous()
    ):
        raise ValueError(
            f"packed must be contiguous BF16 [{n}, {packed_k}] on x.device"
        )
    if bias is not None and (
        bias.layout != torch.strided
        or bias.dtype != x.dtype
        or bias.device != x.device
        or tuple(bias.shape) != (n,)
    ):
        raise ValueError(f"bias must be strided BF16 [{n}] on x.device")

    out = torch.empty(
        (m, n, *((1,) * (x.ndim - 2))),
        dtype=torch.bfloat16,
        device=x.device,
    )
    if m == 0:
        return out

    grid = (triton.cdiv(m, tile.m) * (n // tile.n),)
    with torch.cuda.device(x.device):
        _project_kernel[grid](
            rows,
            packed,
            bias if bias is not None else rows,
            out,
            m,
            n,
            k,
            packed_k,
            bias is not None,
            bias.stride(0) if bias is not None else 0,
            tile.m,
            tile.n,
            tile.k,
            tile.group_m,
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
            **(
                {"matrix_instr_nonkdim": tile.mfma_nonkdim}
                if arch in ("gfx942", "gfx950")
                else {}
            ),
        )
    return out
