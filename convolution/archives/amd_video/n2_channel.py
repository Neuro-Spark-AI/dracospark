import triton
import triton.language as tl

@triton.jit
def _conv_gemm(
    P, B, Y, BIAS, RES, C: tl.constexpr,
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
    NT: tl.constexpr = C // BN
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
    out_z = region_plane + DEPTH_TAPS - 1
    first_weight_tap = (3 - DEPTH_TAPS) * 9
    first_padded_z = out_z + (3 - DEPTH_TAPS)

    py = p // W
    px = p % W
    p_plane = P + ((batch * (D + 2) + first_padded_z) * PAD_PLANE) * C
    a_index = (py * PW + px)[:, None] * C + k[None, :]

    # B is [tap, input block of 32, output channel, input lane].
    b_first = B + first_weight_tap * (C * C)
    b_k = (k // 32) * (C * 32) + k % 32
    b_index = b_k[:, None] + (n * 32)[None, :]

    ROW_STEPS: tl.constexpr = 3 * C // BK
    ROW_GAP: tl.constexpr = (PW - 3) * C
    PLANE_GAP: tl.constexpr = (PAD_PLANE - 3 * PW) * C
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
            b_offset = (step // 2) * (C * 32) + (step % 2) * 16
        else:
            b_offset = step * (BK * C)

        a_ptr = p_plane + (a_index + a_offset)
        b_ptr = b_first + (b_index + b_offset)
        if HW % BM == 0:
            a = tl.load(a_ptr)
        else:
            a = tl.load(a_ptr, mask=(p < HW)[:, None], other=0)
        b = tl.load(b_ptr)
        acc = tl.dot(a, b, acc)

    dst = ((batch * D + out_z) * HW + p[:, None]) * C + n[None, :]
    if BIAS is not None:
        acc += tl.load(BIAS + n).to(tl.float32)[None, :]
    if RES is not None:
        acc += tl.load(RES + dst, mask=(p < HW)[:, None], other=0).to(tl.float32)
    result = acc.to(tl.bfloat16)
    if HW % BM == 0:
        tl.store(Y + dst, result)
    else:
        tl.store(Y + dst, result, mask=(p < HW)[:, None])
