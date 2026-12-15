"""candidate.py

Stream one filter row at a time through the original packed BF16 reduction.
Each inner loop advances A and B affinely across three horizontal taps.
Short volumes interleave temporal regions in one dispatch. Larger volumes
launch uniform temporal regions so the live tap bounds are compile-time constants.

Falsifier
Compare every output against the incumbent reference before timing, including
both caller settings and D=1 and D=3 in both modes. Then alternate against the
December 5 original with padding included. The performance target is a 3%
caller gain on at least one of pilot_short, pilot_frame, or pika_mid and a
3% gain on pilot_full, evaluated separately on each architecture. An upper
95% confidence bound below 3% for all three short cases or for pilot_full
falsifies the corresponding target. To isolate the row-strip mechanism, hold
preparation, tiles, and dispatch fixed and restore the original flattened K
loop. If the strip loop does not reduce exposed address-generation cost, a
caller gain alone does not establish that mechanism.

The variant tiles and dispatch cutoff are unmeasured. GPU validation is pending.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _reflect_space(X, P, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.program_id(1)
    y = e // (512 * (W + 2))
    x = (e // 512) % (W + 2)
    c = e % 512
    sy = tl.where(y == 0, 1, tl.where(y == H + 1, H - 2, y - 1))
    sx = tl.where(x == 0, 1, tl.where(x == W + 1, W - 2, x - 1))
    value = tl.load(X + ((z * H + sy) * W + sx) * 512 + c, y < H + 2, 0)
    tl.store(P + z * (H + 2) * (W + 2) * 512 + e, value, y < H + 2)


@triton.jit
def _filter_rows(
    P, B, z, p, n, valid,
    H: tl.constexpr, W: tl.constexpr, PIKA: tl.constexpr,
    FIRST: tl.constexpr, LIVE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    PW: tl.constexpr = W + 2
    PLANE: tl.constexpr = (H + 2) * PW
    k = tl.arange(0, BK)
    if PIKA:
        first_z = z + FIRST - 2  # Reflect staging contains only live frames.
    else:
        first_z = z + FIRST      # The incumbent stores a leading zero plane.

    spatial = (p // W) * PW + p % W
    a_lane = (first_z * PLANE + spatial[:, None]) * 512 + k[None, :]
    b_lane = ((k // 32) * (512 * 32) + k % 32)[:, None] + n[None, :] * 32
    acc = tl.full((BM, BN), 0, tl.float32)

    for row in range(3 * LIVE):
        a_row = P + (a_lane + ((row // 3) * PLANE + (row % 3) * PW) * 512)
        b_row = B + (b_lane + (3 * FIRST + row) * (3 * 512 * 512))
        for chunk in tl.range(0, 3 * 512 // BK, loop_unroll_factor=UNROLL):
            a_ptr = a_row + chunk * BK
            if (H * W) % BM == 0:
                a = tl.load(a_ptr)
            else:
                a = tl.load(a_ptr, mask=valid[:, None], other=0)
            b = tl.load(b_row + chunk * (BK * 512))
            acc = tl.dot(a, b, acc)

    return acc


@triton.jit
def _conv(
    P, B, Bias, Residual, Y,
    D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    PIKA: tl.constexpr, Z0: tl.constexpr, FIRST: tl.constexpr, LIVE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, UNROLL: tl.constexpr,
    ADD_BIAS: tl.constexpr, BS: tl.constexpr, ADD_RESIDUAL: tl.constexpr,
    RC: tl.constexpr, RD: tl.constexpr, RH: tl.constexpr, RW: tl.constexpr,
):
    HW: tl.constexpr = H * W
    MT: tl.constexpr = tl.cdiv(HW, BM)
    NT: tl.constexpr = 512 // BN
    pid = tl.program_id(0)
    if LIVE == 0:
        z = D - 1 - pid % D
        pid = pid // D
    else:
        z = Z0 + tl.program_id(1)

    # Keep nearby spatial tiles on the same weight slice.
    group = pid // (8 * NT)
    within = pid % (8 * NT)
    m = within % 8
    n_tile = within // 8
    if MT % 8 != 0:
        tail = group == MT // 8
        m = tl.where(tail, within % (MT % 8), m)
        n_tile = tl.where(tail, within // (MT % 8), n_tile)

    p = (group * 8 + m) * BM + tl.arange(0, BM)
    n = n_tile * BN + tl.arange(0, BN)
    valid = p < HW

    if LIVE != 0:
        acc = _filter_rows(P, B, z, p, n, valid, H, W, PIKA,
                           FIRST, LIVE, BM, BN, BK, UNROLL)
    elif z == 0:
        if PIKA:
            acc = _filter_rows(P, B, z, p, n, valid, H, W, PIKA,
                               2, 1, BM, BN, BK, UNROLL)
        else:
            acc = _filter_rows(P, B, z, p, n, valid, H, W, PIKA,
                               1, 2, BM, BN, BK, UNROLL)
    elif (PIKA & (z == 1)) | ((not PIKA) & (z == D - 1)):
        if PIKA:
            acc = _filter_rows(P, B, z, p, n, valid, H, W, PIKA,
                               1, 2, BM, BN, BK, UNROLL)
        else:
            acc = _filter_rows(P, B, z, p, n, valid, H, W, PIKA,
                               0, 2, BM, BN, BK, UNROLL)
    else:
        acc = _filter_rows(P, B, z, p, n, valid, H, W, PIKA,
                           0, 3, BM, BN, BK, UNROLL)

    if ADD_BIAS:
        acc = acc + tl.load(Bias + n * BS).to(tl.float32)[None, :]
    if ADD_RESIDUAL:
        r = z * RD + (p // W) * RH + (p % W) * RW
        acc = acc + tl.load(Residual + r[:, None] + n[None, :] * RC,
                            mask=valid[:, None], other=0).to(tl.float32)
    dst = ((z * HW + p[:, None]) * 512) + n[None, :]
    tl.store(Y + dst, acc.to(tl.bfloat16), mask=valid[:, None])


def run(arch, mode, caller, x, weight, bias, residual, variant):
    if variant not in (0, 1, 2):
        raise ValueError("variant must be 0, 1, or 2")
    if mode not in ("pilot", "pika"):
        raise ValueError("mode must be pilot or pika")
    _, _, d, h, w = x.shape
    pika = mode == "pika"
    if pika and min(h, w) < 2:
        raise ValueError("reflect padding requires height and width of at least two")

    short = d * h * w <= 8192
    tiles = (
        ((32, 64, 64, 2, 1), (16, 64, 64, 2, 2), (32, 32, 64, 2, 2))
        if short else
        ((64, 128, 64, 4, 1), (64, 128, 64, 4, 2), (128, 64, 64, 4, 2))
    )
    bm, bn, bk, warps, unroll = tiles[variant]

    # Region entries are output start, output count, first weight plane, live planes.
    if d == 1:
        regions = ((0, 1, 2 if pika else 1, 1),)
    elif short:
        regions = ((0, 1, 0, 0),)
    elif pika:
        regions = ((2, d - 2, 0, 3), (1, 1, 1, 2), (0, 1, 2, 1))
    else:
        regions = ((1, d - 2, 0, 3), (0, 1, 1, 2), (d - 1, 1, 0, 2))

    with torch.cuda.device(x.device):
        if pika:
            padded = torch.empty((d, h + 2, w + 2, 512),
                                 dtype=x.dtype, device=x.device)
            _reflect_space[(triton.cdiv((h + 2) * (w + 2) * 512, 2048), d)](
                x, padded, h, w, 2048, num_warps=4,
            )
        else:
            try:
                from family import n1
            except ImportError:
                import n1
            padded = n1._empty_padded(x)
            n1._materialize(x, n1._stats(x) if caller else None, padded, True)

        bias = bias.reshape(512) if pika and caller and bias is not None else None
        residual = residual if pika and caller else None
        bs = bias.stride(0) if bias is not None else 0
        rs = residual.stride()[1:] if residual is not None else (0, 0, 0, 0)
        out = torch.empty_like(x, memory_format=torch.channels_last_3d)
        spatial_channels = triton.cdiv(h * w, bm) * (512 // bn)

        for z0, planes, first, live in regions:
            if planes:
                grid = (spatial_channels * (d if live == 0 else 1), planes)
                _conv[grid](
                    padded, weight, bias, residual, out,
                    d, h, w, pika, z0, first, live, bm, bn, bk, unroll,
                    bias is not None, bs, residual is not None, *rs,
                    num_warps=warps, num_stages=2,
                )

    return out
