import triton
import triton.language as tl


@triton.jit
def _conv_gemm(
    P,
    B,
    Y,
    BIAS,
    RES,
    C: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    UNROLL: tl.constexpr,
):
    S: tl.constexpr = D * H * W
    PW: tl.constexpr = W + 2
    PLANE: tl.constexpr = (H + 2) * PW
    VOLUME: tl.constexpr = (D + 2) * PLANE

    MT: tl.constexpr = (S + BM - 1) // BM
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

    m = (group * GROUP_M + local_m) * BM + tl.arange(0, BM)
    n = n_tile * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    valid_m = m < S

    x = m % W
    y = (m // W) % H
    z = m // (H * W)
    corner = (z * PLANE + y * PW + x) * C
    a_index = corner[:, None] + k[None, :]
    p_batch = P + batch * VOLUME * C

    # Packed weights are [tap, input block of 32, output channel, input lane].
    b_k = (k // 32) * (C * 32) + k % 32
    b_index = b_k[:, None] + (n * 32)[None, :]

    # The three horizontal taps occupy a contiguous run of 3 * C values.
    # Advance from the last BK slice in that run to the next tap row or plane.
    ROW_STEPS: tl.constexpr = 3 * C // BK
    ROW_ADVANCE: tl.constexpr = BK + (PW - 3) * C
    PLANE_ADVANCE: tl.constexpr = BK + (PLANE - 2 * PW - 3) * C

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
            b_offset += tl.where((step & 1) == 0, 16, C * 32 - 16)
        else:
            b_offset += BK * C

    dst = (batch * S + m[:, None]) * C + n[None, :]
    if BIAS is not None:
        acc += tl.load(BIAS + n).to(tl.float32)[None, :]
    if RES is not None:
        acc += tl.load(RES + dst, mask=valid_m[:, None], other=0).to(tl.float32)
    tl.store(Y + dst, acc.to(tl.bfloat16), mask=valid_m[:, None])
