import triton
import triton.language as tl


@triton.jit
def _conv_gemm(
    P,
    B,
    Y,
    BIAS,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    DEPTH_TAPS: tl.constexpr,
    REGION_PLANES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    UNROLL: tl.constexpr,
):
    HW: tl.constexpr = H * W
    PW: tl.constexpr = W + 2
    PAD_PLANE: tl.constexpr = (H + 2) * PW
    TILES_PER_PLANE: tl.constexpr = (HW + BM - 1) // BM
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
    if BIAS is not None:
        acc += tl.load(BIAS + n).to(tl.float32)[None, :]
    result = acc.to(tl.bfloat16)
    if HW % BM == 0:
        tl.store(Y + dst, result)
    else:
        tl.store(Y + dst, result, mask=(p < HW)[:, None])
