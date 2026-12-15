import torch
import triton
import triton.language as tl


@triton.jit
def _spatial_halo(
    X,
    HALO,
    C: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    PW: tl.constexpr = W + 2
    PH: tl.constexpr = H + 2

    dst = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pixel = dst // C
    frame = pixel // (PH * PW)
    py = (pixel // PW) % PH - 1
    px = pixel % PW - 1
    iy = tl.where(py < 0, 1, tl.where(py >= H, H - 2, py))
    ix = tl.where(px < 0, 1, tl.where(px >= W, W - 2, px))

    src = ((frame * H + iy) * W + ix) * C + dst % C
    valid = dst < ELEMENTS
    value = tl.load(X + src, mask=valid, other=0)
    tl.store(HALO + dst, value, mask=valid)


@triton.jit
def _first_live_plane(z):
    # Frame 0 owns plane slot 0. Frame 1 owns slots 1 and 2.
    # Each later frame owns three consecutive slots.
    return tl.where(z < 2, z, 3 * (z - 1))


@triton.jit
def _store_output(acc, OUT, BIAS, RESIDUAL, dst, channel, valid):
    if BIAS is not None:
        acc = acc + tl.load(BIAS + channel).to(tl.float32)
    if RESIDUAL is not None:
        acc = acc + tl.load(RESIDUAL + dst, mask=valid, other=0).to(tl.float32)
    tl.store(OUT + dst, acc.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=valid)


@triton.jit
def _live_conv(
    HALO,
    PACKED,
    OUT,
    PARTIAL,
    BIAS,
    RESIDUAL,
    C: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BATCHES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    SHARDS_PER_PLANE: tl.constexpr,
):
    S: tl.constexpr = H * W
    PW: tl.constexpr = W + 2
    PLANE: tl.constexpr = (H + 2) * PW
    MT: tl.constexpr = (S + BM - 1) // BM
    NT: tl.constexpr = C // BN
    ROW_STEPS: tl.constexpr = 3 * C // BK

    batch = tl.program_id(2)
    if SHARDS_PER_PLANE == 0:
        # Interleave frame costs in the grid, starting with the deepest frame.
        tile = tl.program_id(0) // D
        z = D - 1 - tl.program_id(0) % D
        active_planes = tl.minimum(z + 1, 3)
        first_row = (3 - active_planes) * 3
        row_count = active_planes * 3
    else:
        tile = tl.program_id(0)
        shard = tl.program_id(1)
        plane_slot = shard // SHARDS_PER_PLANE
        z = tl.where(plane_slot == 0, 0, plane_slot // 3 + 1)
        active_planes = tl.minimum(z + 1, 3)
        tap_z = 3 - active_planes + plane_slot - _first_live_plane(z)
        row_count = 3 // SHARDS_PER_PLANE
        first_row = tap_z * 3 + (shard % SHARDS_PER_PLANE) * row_count

    first_m = (tile // (GROUP_M * NT)) * GROUP_M
    within_group = tile % (GROUP_M * NT)
    if MT % GROUP_M == 0:
        group_height = GROUP_M
    else:
        group_height = tl.minimum(GROUP_M, MT - first_m)
    m_tile = first_m + within_group % group_height
    n_tile = within_group // group_height

    m = m_tile * BM + tl.arange(0, BM)
    n = n_tile * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    valid_m = m < S

    input_z = z + first_row // 3 - 2
    input_corner = ((batch * D + input_z) * PLANE + (m // W) * PW + m % W) * C
    a_index = input_corner[:, None] + k[None, :]

    # Packed dimensions are [tap, Cin // 32, Cout, 32].
    b_index = ((k // 32) * (C * 32) + k % 32)[:, None] + n[None, :] * 32

    start_step = first_row * ROW_STEPS
    stop_step = start_step + row_count * ROW_STEPS
    a_offset = (first_row % 3) * PW * C
    b_offset = start_step * BK * C
    row_last = start_step + ROW_STEPS - 1
    ROW_ADVANCE: tl.constexpr = BK + (PW - 3) * C
    PLANE_ADVANCE: tl.constexpr = BK + (PLANE - 2 * PW - 3) * C

    acc = tl.full((BM, BN), 0, tl.float32)
    for step in tl.range(start_step, stop_step):
        if S % BM == 0:
            a = tl.load(HALO + a_index + a_offset)
        else:
            a = tl.load(HALO + a_index + a_offset, mask=valid_m[:, None], other=0)
        b = tl.load(PACKED + b_index + b_offset)
        acc = tl.dot(a, b, acc)

        if SHARDS_PER_PLANE == 3:
            a_offset += BK
        else:
            row_end = step == row_last
            if SHARDS_PER_PLANE == 0:
                plane_end = (step == 3 * ROW_STEPS - 1) | (step == 6 * ROW_STEPS - 1)
                advance = tl.where(plane_end, PLANE_ADVANCE, ROW_ADVANCE)
            else:
                advance = ROW_ADVANCE
            a_offset += tl.where(row_end, advance, BK)
            row_last += tl.where(row_end, ROW_STEPS, 0)
        b_offset += BK * C

    pixel_channel = m[:, None] * C + n[None, :]
    if SHARDS_PER_PLANE == 0:
        dst = (batch * D + z) * S * C + pixel_channel
        _store_output(acc, OUT, BIAS, RESIDUAL, dst, n[None, :], valid_m[:, None])
    else:
        dst = (shard * BATCHES + batch) * S * C + pixel_channel
        tl.store(PARTIAL + dst, acc, mask=valid_m[:, None])


@triton.jit
def _merge_live_shards(
    PARTIAL,
    OUT,
    BIAS,
    RESIDUAL,
    C: tl.constexpr,
    D: tl.constexpr,
    BATCHES: tl.constexpr,
    FRAME_ELEMENTS: tl.constexpr,
    SHARDS_PER_PLANE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    z = tl.program_id(1)
    batch = tl.program_id(2)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < FRAME_ELEMENTS

    first_shard = _first_live_plane(z) * SHARDS_PER_PLANE
    count = tl.minimum(z + 1, 3) * SHARDS_PER_PLANE
    src = (first_shard * BATCHES + batch) * FRAME_ELEMENTS + i
    acc = tl.load(PARTIAL + src, mask=valid, other=0)
    for shard in tl.range(1, count):
        offset = shard * BATCHES * FRAME_ELEMENTS
        acc += tl.load(PARTIAL + src + offset, mask=valid, other=0)

    dst = (batch * D + z) * FRAME_ELEMENTS + i
    _store_output(acc, OUT, BIAS, RESIDUAL, dst, i % C, valid)


def run(x, packed, bias, residual, config):
    """Run BF16 causal Conv3d, with optional BF16 bias and residual."""
    batches, channels, depth, height, width = x.shape
    if channels not in (128, 256, 512) or x.dtype != torch.bfloat16:
        raise ValueError(
            "Expected a BF16 NCDHW activation with 128, 256 or 512 channels"
        )
    if depth < 1 or min(height, width) < 2:
        raise ValueError("Expected positive depth and spatial sizes of at least two")
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        raise ValueError("Expected channels_last_3d activation storage")

    bm = config["BM"]
    bn = config["BN"]
    bk = config["BK"]
    warps = config["warps"]
    group = config["group"]

    frame_tiles = triton.cdiv(height * width, bm) * (channels // bn)
    frame_elements = height * width * channels
    live_planes = 3 * depth - min(depth + 1, 3)
    block = 1024

    with torch.cuda.device(x.device):
        arch = triton.runtime.driver.active.get_current_target().arch
        target_workgroups = 256 if arch == "gfx950" else 288
        shards_per_plane = 0
        if batches * frame_tiles * depth < target_workgroups:
            plane_workgroups = batches * frame_tiles * live_planes
            shards_per_plane = 1 if plane_workgroups >= target_workgroups else 3

        out = torch.empty_like(x, memory_format=torch.channels_last_3d)
        halo = torch.empty(
            (batches, depth, height + 2, width + 2, channels),
            device=x.device,
            dtype=torch.bfloat16,
        )
        if bias is not None:
            bias = bias.contiguous()
        if residual is not None:
            residual = residual.contiguous(memory_format=torch.channels_last_3d)

        partial = None
        if shards_per_plane:
            shard_count = live_planes * shards_per_plane
            if shard_count * batches * frame_elements >= 2**31:
                raise ValueError("shard buffer exceeds supported indexing")
            partial = torch.empty(
                (shard_count, batches, frame_elements),
                device=x.device,
                dtype=torch.float32,
            )
            grid = (frame_tiles, shard_count, batches)
        else:
            grid = (frame_tiles * depth, 1, batches)

        _spatial_halo[(triton.cdiv(halo.numel(), block),)](
            x,
            halo,
            channels,
            depth,
            height,
            width,
            halo.numel(),
            block,
            num_warps=4,
        )
        _live_conv[grid](
            halo,
            packed,
            out,
            partial,
            bias,
            residual,
            channels,
            depth,
            height,
            width,
            batches,
            bm,
            bn,
            bk,
            group,
            shards_per_plane,
            num_warps=warps,
            num_stages=1 if bn == 256 and arch != "gfx950" else 2,
            **({"matrix_instr_nonkdim": 16} if arch in ("gfx950", "gfx942") else {}),
        )

        if shards_per_plane:
            _merge_live_shards[(triton.cdiv(frame_elements, block), depth, batches)](
                partial,
                out,
                bias,
                residual,
                channels,
                depth,
                batches,
                frame_elements,
                shards_per_plane,
                block,
                num_warps=4,
            )

    return out
