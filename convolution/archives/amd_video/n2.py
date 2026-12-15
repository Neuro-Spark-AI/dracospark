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
    valid = r < S
    offset = (batch * S + r[:, None]) * 512 + c[None, :]
    x = tl.load(X + offset, mask=valid[:, None], other=0).to(tl.float32)
    x = tl.reshape(x, (ROWS, GROUPS, 16))

    count = tl.minimum(S - tile * ROWS, ROWS) * 16
    total = tl.sum(tl.sum(x, axis=2), axis=0)
    mean = total / count
    delta = x - mean[None, :, None]
    square = tl.where(valid[:, None, None], delta * delta, 0.0)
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
    valid = tile < TILES
    index = (batch * 64 + group) * TILES + tile
    local_mean = tl.load(PARTIAL + index, mask=valid, other=0)
    local_m2 = tl.load(PARTIAL + index + 32 * TILES, mask=valid, other=0)

    count = tl.maximum(0, tl.minimum(S - tile * ROWS, ROWS)) * 16
    inv_count: tl.constexpr = 1.0 / (S * 16)
    mean = tl.sum(local_mean * count, axis=0) * inv_count

    # Translate each tile's centered sum of squares to the full group's mean.
    delta = local_mean - mean
    correction = tl.where(valid, count * delta * delta, 0.0)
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
    z_bf16 = ((x.to(tl.float32) - mean) * rstd).to(tl.bfloat16)
    z = z_bf16.to(tl.float32)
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
        PAD_PLANE: tl.constexpr = (H + 2) * PW
        dst = ((batch * (D + 2) + z) * PAD_PLANE + p) * 512 + c
        if (z == 0) | (z == D + 1):
            tl.store(Y + dst, 0, mask=p < PAD_PLANE)
        else:
            px = p % PW
            py = p // PW
            inside = (px > 0) & (px <= W) & (py > 0) & (py <= H)
            src = (((batch * D + z - 1) * H + py - 1) * W + px - 1) * 512 + c
            value = tl.load(X + src, mask=inside, other=0)
            if NORMALIZE:
                value = _apply_group_silu(value, STATS, batch, c)
                value = tl.where(inside, value, tl.full((ELEMENTS,), 0, tl.bfloat16))
            tl.store(Y + dst, value, mask=p < PAD_PLANE)
    else:
        valid = p < H * W
        offset = ((batch * D + z) * (H * W) + p) * 512 + c
        value = tl.load(X + offset, mask=valid, other=0)
        value = _apply_group_silu(value, STATS, batch, c)
        tl.store(Y + offset, value, mask=valid)


@triton.jit
def _conv_gemm(
    P, B, Y,
    D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    DEPTH_TAPS: tl.constexpr, REGION_PLANES: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, UNROLL: tl.constexpr,
):
    HW: tl.constexpr = H * W
    PW: tl.constexpr = W + 2
    PAD_PLANE: tl.constexpr = (H + 2) * PW
    TILES_PER_PLANE: tl.constexpr = tl.cdiv(HW, BM)
    MT: tl.constexpr = REGION_PLANES * TILES_PER_PLANE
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

    m_tile = group * GROUP_M + local_m
    region_plane = m_tile // TILES_PER_PLANE
    plane_tile = m_tile % TILES_PER_PLANE
    p = plane_tile * BM + tl.arange(0, BM)
    n = n_tile * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)

    # P uses padded coordinates. B uses depth-height-width tap order.
    if DEPTH_TAPS == 3:
        out_z = region_plane + 1
        first_padded_z = out_z
        first_weight_tap = 0
    elif DEPTH_TAPS == 2:
        out_z = region_plane * (D - 1)
        leading = (region_plane == 0).to(tl.int32)
        first_padded_z = out_z + leading
        first_weight_tap = leading * 9
    else:
        out_z = 0
        first_padded_z = 1
        first_weight_tap = 9

    py = p // W
    px = p % W
    p_plane = P + ((batch * (D + 2) + first_padded_z) * PAD_PLANE) * 512
    a_index = (py * PW + px)[:, None] * 512 + k[None, :]

    # B is [tap, input block of 32, output channel, input lane].
    b_first = B + first_weight_tap * (512 * 512)
    b_k = (k // 32) * (512 * 32) + k % 32
    b_index = b_k[:, None] + (n * 32)[None, :]

    ROW_STEPS: tl.constexpr = 3 * 512 // BK
    ROW_GAP: tl.constexpr = (PW - 3) * 512
    PLANE_GAP: tl.constexpr = (PAD_PLANE - 3 * PW) * 512
    STEPS: tl.constexpr = DEPTH_TAPS * 3 * ROW_STEPS
    acc = tl.full((BM, BN), 0, tl.float32)

    for step in tl.range(0, STEPS, loop_unroll_factor=UNROLL):
        # Three horizontal taps are contiguous. Add the gaps at row and
        # plane boundaries using only the scalar loop index.
        tap_row = step // ROW_STEPS
        a_offset = step * BK + tap_row * ROW_GAP
        if DEPTH_TAPS > 1:
            a_offset += (tap_row // 3) * PLANE_GAP

        if BK == 16:
            b_offset = (step // 2) * (512 * 32) + (step % 2) * 16
        else:
            b_offset = step * (BK * 512)

        a_ptr = p_plane + (a_index + a_offset)
        b_ptr = b_first + (b_index + b_offset)
        if HW % BM == 0:
            a = tl.load(a_ptr)
        else:
            a = tl.load(a_ptr, mask=(p < HW)[:, None], other=0)
        b = tl.load(b_ptr)
        acc = tl.dot(a, b, acc)

    dst = ((batch * D + out_z) * HW + p[:, None]) * 512 + n[None, :]
    result = acc.to(tl.bfloat16)
    if HW % BM == 0:
        tl.store(Y + dst, result)
    else:
        tl.store(Y + dst, result, mask=(p < HW)[:, None])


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
    matrix_instr_nonkdim = config.get("matrix_instr_nonkdim")
    if matrix_instr_nonkdim is not None:
        launch["matrix_instr_nonkdim"] = matrix_instr_nonkdim

    return bm, bn, bk, group_m, unroll, launch


def _run_conv(x, packed, config, normalize):
    bm, bn, bk, group_m, unroll, launch = _conv_config(config)
    batch, _, depth, height, width = x.shape
    tiles_per_plane = triton.cdiv(height * width, bm)
    n_tiles = 512 // bn
    regions = ((depth - 2, 3), (2, 2)) if depth > 1 else ((1, 1),)

    padded = _empty_padded(x)
    out = _empty_output(x)

    with torch.cuda.device(x.device):
        stats = _stats(x) if normalize else None
        _materialize(x, stats, padded, pad=True)

        for planes, depth_taps in regions:
            if planes > 0:
                grid = (planes * tiles_per_plane * n_tiles, batch)
                _conv_gemm[grid](
                    padded, packed, out, depth, height, width,
                    depth_taps, planes, bm, bn, bk, group_m, unroll, **launch,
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
    """Apply 32-group GroupNorm and SiLU and return BF16 channels_last_3d."""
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
