import torch
import triton
import triton.language as tl


__all__ = ["prepare", "norm", "conv", "block"]


@triton.jit
def _group_partials(
    X, PARTIAL,
    S: tl.constexpr, TILES: tl.constexpr,
    ROWS: tl.constexpr, GROUPS: tl.constexpr,
):
    tile = tl.program_id(0)
    group0 = tl.program_id(1) * GROUPS
    batch = tl.program_id(2)
    r = tile * ROWS + tl.arange(0, ROWS)
    c = group0 * 16 + tl.arange(0, GROUPS * 16)

    offset = (batch * S + r[:, None]) * 512 + c[None, :]
    x = tl.load(X + offset, mask=(r < S)[:, None], other=0).to(tl.float32)
    x = tl.reshape(x, (ROWS, GROUPS, 16))

    count = tl.minimum(S - tile * ROWS, ROWS) * 16
    total = tl.sum(tl.sum(x, axis=2), axis=0)
    mean = total / count
    delta = x - mean[None, :, None]
    square = tl.where((r < S)[:, None, None], delta * delta, 0.0)
    m2 = tl.sum(tl.sum(square, axis=2), axis=0)

    group = group0 + tl.arange(0, GROUPS)
    index = (batch * 64 + group) * TILES + tile
    tl.store(PARTIAL + index, mean)
    tl.store(PARTIAL + index + 32 * TILES, m2)


@triton.jit
def _group_stats(
    PARTIAL, STATS,
    S: tl.constexpr, TILES: tl.constexpr,
    ROWS: tl.constexpr, REDUCE: tl.constexpr,
):
    group = tl.program_id(0)
    batch = tl.program_id(1)
    tile = tl.arange(0, REDUCE)
    index = (batch * 64 + group) * TILES + tile
    local_mean = tl.load(PARTIAL + index, mask=tile < TILES, other=0)
    local_m2 = tl.load(PARTIAL + index + 32 * TILES, mask=tile < TILES, other=0)

    count = tl.maximum(0, tl.minimum(S - tile * ROWS, ROWS)) * 16
    inv_count: tl.constexpr = 1.0 / (S * 16)
    mean = tl.sum(local_mean * count, axis=0) * inv_count

    # Translate each tile's centered sum of squares to the full group's mean.
    delta = local_mean - mean
    correction = tl.where(tile < TILES, count * delta * delta, 0.0)
    var = tl.sum(local_m2 + correction, axis=0) * inv_count
    rstd = tl.rsqrt(var + 1.0e-5)

    out = batch * 64 + group
    tl.store(STATS + out, mean.to(tl.bfloat16))
    tl.store(STATS + out + 32, rstd.to(tl.bfloat16))


@triton.jit
def _apply_group_silu(x, STATS, batch, channel):
    group = channel // 16
    mean = tl.load(STATS + batch * 64 + group).to(tl.float32)
    rstd = tl.load(STATS + batch * 64 + 32 + group).to(tl.float32)
    z = ((x.to(tl.float32) - mean) * rstd).to(tl.bfloat16).to(tl.float32)
    return (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)


@triton.jit
def _write_activation(
    X, STATS, Y,
    D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    PAD: tl.constexpr, NORMALIZE: tl.constexpr, ELEMENTS: tl.constexpr,
):
    i = tl.program_id(0) * ELEMENTS + tl.arange(0, ELEMENTS)
    z = tl.program_id(1)
    batch = tl.program_id(2)
    p = i // 512
    c = i % 512

    if PAD:
        PW: tl.constexpr = W + 2
        PPLANE: tl.constexpr = (H + 2) * PW
        dst = ((batch * (D + 2) + z) * PPLANE + p) * 512 + c
        if (z == 0) | (z == D + 1):
            tl.store(Y + dst, 0, mask=p < PPLANE)
        else:
            px = p % PW
            py = p // PW
            inside = (px > 0) & (px <= W) & (py > 0) & (py <= H)
            src = (((batch * D + z - 1) * H + py - 1) * W + px - 1) * 512 + c
            v = tl.load(X + src, mask=inside, other=0)
            if NORMALIZE:
                v = _apply_group_silu(v, STATS, batch, c)
                v = tl.where(inside, v, tl.full((ELEMENTS,), 0, tl.bfloat16))
            tl.store(Y + dst, v, mask=p < PPLANE)
    else:
        valid = p < H * W
        offset = ((batch * D + z) * (H * W) + p) * 512 + c
        v = tl.load(X + offset, mask=valid, other=0)
        v = _apply_group_silu(v, STATS, batch, c)
        tl.store(Y + offset, v, mask=valid)


@triton.jit
def _conv_gemm(
    P, B, Y,
    D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, UNROLL: tl.constexpr,
):
    S: tl.constexpr = D * H * W
    PW: tl.constexpr = W + 2
    PLANE: tl.constexpr = (H + 2) * PW
    VOLUME: tl.constexpr = (D + 2) * PLANE

    MT: tl.constexpr = tl.cdiv(S, BM)
    NT: tl.constexpr = 512 // BN
    TAIL_M: tl.constexpr = MT % GROUP_M

    pid = tl.program_id(0)
    batch = tl.program_id(1)
    group = pid // (GROUP_M * NT)
    within = pid % (GROUP_M * NT)

    local_m = within % GROUP_M
    n_tile = within // GROUP_M
    if TAIL_M != 0:
        tail = group == MT // GROUP_M
        local_m = tl.where(tail, within % TAIL_M, local_m)
        n_tile = tl.where(tail, within // TAIL_M, n_tile)

    m = (group * GROUP_M + local_m) * BM + tl.arange(0, BM)
    n = n_tile * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    valid_m = m < S

    x = m % W
    y = (m // W) % H
    z = m // (H * W)
    corner = (z * PLANE + y * PW + x) * 512
    a_index = corner[:, None] + k[None, :]
    p_batch = P + batch * VOLUME * 512

    # Packed weights are [tap, input block of 32, output channel, input lane].
    b_k = (k // 32) * (512 * 32) + k % 32
    b_index = b_k[:, None] + (n * 32)[None, :]

    # The three horizontal taps occupy a contiguous run of 3 * 512 values.
    # Advance from the last BK slice in that run to the next tap row or plane.
    ROW_STEPS: tl.constexpr = 3 * 512 // BK
    ROW_ADVANCE: tl.constexpr = BK + (PW - 3) * 512
    PLANE_ADVANCE: tl.constexpr = BK + (PLANE - 2 * PW - 3) * 512

    a_offset = 0
    b_offset = 0
    row_last = ROW_STEPS - 1
    acc = tl.full((BM, BN), 0, tl.float32)

    for step in tl.range(0, 9 * ROW_STEPS, loop_unroll_factor=UNROLL):
        a_ptr = p_batch + (a_index + a_offset)
        b_ptr = B + (b_index + b_offset)
        if S % BM == 0:
            a = tl.load(a_ptr)
        else:
            a = tl.load(a_ptr, mask=valid_m[:, None], other=0)
        b = tl.load(b_ptr)
        acc = tl.dot(a, b, acc)

        row_end = step == row_last
        plane_end = (step == 3 * ROW_STEPS - 1) | (step == 6 * ROW_STEPS - 1)
        row_advance = tl.where(plane_end, PLANE_ADVANCE, ROW_ADVANCE)
        a_offset += tl.where(row_end, row_advance, BK)
        row_last += tl.where(row_end, ROW_STEPS, 0)

        if BK == 16:
            # Take both halves of a packed input block before advancing.
            b_offset += tl.where((step & 1) == 0, 16, 512 * 32 - 16)
        else:
            b_offset += BK * 512

    dst = (batch * S + m[:, None]) * 512 + n[None, :]
    tl.store(Y + dst, acc.to(tl.bfloat16), mask=valid_m[:, None])


def _empty_output(x):
    return torch.empty(
        x.shape,
        device=x.device,
        dtype=torch.bfloat16,
        memory_format=torch.channels_last_3d,
    )


def _empty_padded(x):
    batch, _, depth, height, width = x.shape
    return torch.empty(
        (batch, depth + 2, height + 2, width + 2, 512),
        device=x.device,
        dtype=torch.bfloat16,
    )


def _stats(x):
    batch, _, depth, height, width = x.shape
    spatial = depth * height * width
    rows = 128
    groups_per_tile = 4
    tiles = triton.cdiv(spatial, rows)
    partial = torch.empty((batch, 2, 32, tiles), device=x.device, dtype=torch.float32)
    stats = torch.empty((batch, 2, 32), device=x.device, dtype=torch.bfloat16)

    _group_partials[(tiles, 32 // groups_per_tile, batch)](
        x, partial, spatial, tiles, rows, groups_per_tile, num_warps=4,
    )
    _group_stats[(32, batch)](
        partial, stats, spatial, tiles, rows, triton.next_power_of_2(tiles),
        num_warps=4,
    )
    return stats


def _materialize(x, stats, out, pad):
    batch, _, depth, height, width = x.shape
    halo = 2 if pad else 0
    plane = (height + halo) * (width + halo)
    elements = 4096
    grid = (triton.cdiv(plane, elements // 512), depth + halo, batch)
    _write_activation[grid](
        x, stats, out, depth, height, width,
        pad, stats is not None, elements, num_warps=4,
    )


def _conv_config(config):
    config = {} if config is None else config
    bm = config.get("BM", 64)
    bn = config.get("BN", 128)
    bk = config.get("BK", 64)
    group_m = config.get("GROUP_M", 8)
    unroll = config.get("UNROLL", 1)

    for name, size in (("BM", bm), ("BN", bn), ("BK", bk)):
        if size < 16 or size & (size - 1):
            raise ValueError(f"{name} must be a power of two of at least 16")
    if 512 % bn or 512 % bk:
        raise ValueError("BN and BK must divide 512")
    if group_m < 1:
        raise ValueError("GROUP_M must be positive")
    if unroll not in (1, 2, 4):
        raise ValueError("UNROLL must be 1, 2, or 4")

    launch = {
        "num_warps": config.get("num_warps", 4),
        "num_stages": config.get("num_stages", 2),
    }
    if config.get("matrix_instr_nonkdim") is not None:
        launch["matrix_instr_nonkdim"] = config["matrix_instr_nonkdim"]

    return bm, bn, bk, group_m, unroll, launch


def _run_conv(x, packed, config, normalize):
    bm, bn, bk, group_m, unroll, launch = _conv_config(config)
    batch, _, depth, height, width = x.shape
    spatial = depth * height * width
    grid = (triton.cdiv(spatial, bm) * (512 // bn), batch)
    padded = _empty_padded(x)
    out = _empty_output(x)

    with torch.cuda.device(x.device):
        stats = _stats(x) if normalize else None
        _materialize(x, stats, padded, pad=True)
        _conv_gemm[grid](
            padded, packed, out, depth, height, width,
            bm, bn, bk, group_m, unroll, **launch,
        )
    return out


def prepare(w):
    """Pack static BF16 weights in depth-height-width tap order."""
    return (
        w.permute(2, 3, 4, 0, 1)
        .view(27, 512, 16, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
    )


def norm(x):
    """Apply 32-group GroupNorm and SiLU, returning BF16 channels_last_3d."""
    out = _empty_output(x)
    with torch.cuda.device(x.device):
        stats = _stats(x)
        _materialize(x, stats, out, pad=False)
    return out


def conv(x, packed, config):
    """Apply zero-padded BF16 cross-correlation with FP32 accumulation."""
    return _run_conv(x, packed, config, normalize=False)


def block(x, packed, config):
    """Apply GroupNorm, SiLU, and cross-correlation in that order."""
    return _run_conv(x, packed, config, normalize=True)
