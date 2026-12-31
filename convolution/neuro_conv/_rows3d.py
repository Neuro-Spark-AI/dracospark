import torch
import triton
import triton.language as tl

from ._causal3d import _spatial_halo


@triton.jit
def _filter_rows(
    P,
    B,
    z,
    p,
    n,
    valid,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    FIRST: tl.constexpr,
    LIVE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    PW: tl.constexpr = W + 2
    PLANE: tl.constexpr = (H + 2) * PW
    k = tl.arange(0, BK)
    first_z = z + FIRST - 2
    spatial = (p // W) * PW + p % W
    a_lane = (first_z * PLANE + spatial[:, None]) * C + k[None, :]
    b_lane = ((k // 32) * (C * 32) + k % 32)[:, None] + n[None, :] * 32
    acc = tl.full((BM, BN), 0, tl.float32)

    for row in range(3 * LIVE):
        a_row = P + (a_lane + ((row // 3) * PLANE + (row % 3) * PW) * C)
        b_row = B + (b_lane + (3 * FIRST + row) * (3 * C * C))
        for chunk in tl.range(0, 3 * C // BK, loop_unroll_factor=UNROLL):
            a_ptr = a_row + chunk * BK
            if (H * W) % BM == 0:
                a = tl.load(a_ptr)
            else:
                a = tl.load(a_ptr, mask=valid[:, None], other=0)
            b = tl.load(b_row + chunk * (BK * C))
            acc = tl.dot(a, b, acc)

    return acc


@triton.jit
def _conv(
    P,
    B,
    Bias,
    Residual,
    Y,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    Z0: tl.constexpr,
    FIRST: tl.constexpr,
    LIVE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    UNROLL: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    BS: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    RC: tl.constexpr,
    RD: tl.constexpr,
    RH: tl.constexpr,
    RW: tl.constexpr,
):
    HW: tl.constexpr = H * W
    MT: tl.constexpr = (HW + BM - 1) // BM
    NT: tl.constexpr = C // BN
    pid = tl.program_id(0)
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

    acc = _filter_rows(P, B, z, p, n, valid, H, W, C, FIRST, LIVE, BM, BN, BK, UNROLL)

    if ADD_BIAS:
        acc = acc + tl.load(Bias + n * BS).to(tl.float32)[None, :]
    if ADD_RESIDUAL:
        r = z * RD + (p // W) * RH + (p % W) * RW
        acc = acc + tl.load(
            Residual + r[:, None] + n[None, :] * RC, mask=valid[:, None], other=0
        ).to(tl.float32)
    dst = ((z * HW + p[:, None]) * C) + n[None, :]
    tl.store(Y + dst, acc.to(tl.bfloat16), mask=valid[:, None])


def run(x, weight, bias, residual):
    _, c, d, h, w = x.shape
    halo = torch.empty((d, h + 2, w + 2, c), dtype=x.dtype, device=x.device)
    _spatial_halo[(triton.cdiv(halo.numel(), 1024),)](
        x, halo, c, d, h, w, halo.numel(), 1024, num_warps=4
    )
    out = torch.empty_like(x)
    strides = residual.stride()[1:] if residual is not None else (0, 0, 0, 0)
    for z0, planes, first, live in ((2, d - 2, 0, 3), (1, 1, 1, 2), (0, 1, 2, 1)):
        grid = (triton.cdiv(h * w, 64) * (c // 128), planes)
        _conv[grid](
            halo,
            weight,
            bias,
            residual,
            out,
            d,
            h,
            w,
            c,
            z0,
            first,
            live,
            64,
            128,
            64,
            1,
            bias is not None,
            1,
            residual is not None,
            *strides,
            num_warps=4,
            num_stages=2,
        )
    return out
