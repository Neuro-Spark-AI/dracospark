import torch
import triton
import triton.language as tl


CONFIGS = (
    {"BM": 32, "BN": 64, "BK": 32, "warps": 4, "group": 4},
    {"BM": 32, "BN": 64, "BK": 64, "warps": 4, "group": 8},
    {"BM": 32, "BN": 128, "BK": 64, "warps": 4, "group": 8},
    {"BM": 64, "BN": 64, "BK": 64, "warps": 4, "group": 8},
    {"BM": 64, "BN": 128, "BK": 64, "warps": 4, "group": 8},
    {"BM": 128, "BN": 256, "BK": 64, "warps": 8, "group": 8},
)

_WEIGHT_SHAPE = (512, 512, 3, 3, 3)
_INPUT_SHAPE = (1, 512, 3, 32, 32)


@triton.jit
def _first_nonfinite_plane(W, FIRST):
    # Packed weights are [tap, input block of 32, cout, input lane].
    # Only the first two temporal planes can be skipped.
    n = tl.program_id(0)
    k = tl.arange(0, 16384)
    offset = (k // 32) * (512 * 32) + n * 32 + k % 32
    weight = tl.load(W + offset, k < 18 * 512, other=0)
    bits = weight.to(tl.uint16, bitcast=True)
    nonfinite = (bits & 0x7F80) == 0x7F80
    plane = tl.where(nonfinite, k // (9 * 512), 2)
    tl.store(FIRST + n, tl.min(plane, axis=0))


@triton.jit
def _conv(
    P, W, FIRST, OUT, BIAS, RES,
    D: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr, CAUSAL: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    CHILD_M: tl.constexpr, CHILD_N: tl.constexpr, GROUP_M: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    RES_C: tl.constexpr, RES_D: tl.constexpr,
    RES_H: tl.constexpr, RES_W: tl.constexpr,
):
    C: tl.constexpr = 512
    N_TILES: tl.constexpr = C // BN
    N_CHILDREN: tl.constexpr = BN // CHILD_N
    CHILDREN: tl.constexpr = (BM // CHILD_M) * N_CHILDREN
    FRAME_CTAS: tl.constexpr = tl.cdiv(H * WIDTH, BM) * N_TILES * CHILDREN
    ROW_STEPS: tl.constexpr = (3 * C) // BK
    PLANE_STEPS: tl.constexpr = 3 * ROW_STEPS
    NEXT_ROW: tl.constexpr = BK + (WIDTH + 2 - 3) * C
    NEXT_PLANE: tl.constexpr = BK + ((WIDTH+2)*(H+2) - 2*(WIDTH+2) - 3) * C

    pid = tl.program_id(0)
    frame = D - 1 - pid // FRAME_CTAS
    tile = pid % FRAME_CTAS
    parent = tile // CHILDREN
    child = tile % CHILDREN
    m_group = parent // (GROUP_M * N_TILES)
    in_group = parent % (GROUP_M * N_TILES)
    gh = tl.minimum(GROUP_M, tl.cdiv(H * WIDTH, BM) - m_group * GROUP_M)
    parent_m = m_group * GROUP_M + in_group % gh
    parent_n = in_group // gh

    m = parent_m * BM + (child // N_CHILDREN) * CHILD_M
    m = m + tl.arange(0, CHILD_M)
    n = parent_n * BN + (child % N_CHILDREN) * CHILD_N
    n = n + tl.arange(0, CHILD_N)
    k = tl.arange(0, BK)
    oh = m // WIDTH
    ow = m % WIDTH

    # Every frame's first valid temporal tap reads input frame zero.
    left: tl.constexpr = 2 if CAUSAL else 1
    first_tap_plane = tl.maximum(0, left - frame)
    stop = tl.minimum(3, D + left - frame)
    iz = frame + first_tap_plane - left
    corner = ((iz * (H + 2) + oh) * (WIDTH + 2) + ow) * C
    a_base = P + corner[:, None] + k[None, :]
    packed_k = (k // 32) * (C * 32) + k % 32
    b_base = W + packed_k[:, None] + n[None, :] * 32

    a_offset = 0
    b_offset = first_tap_plane * PLANE_STEPS * BK * C
    row_last = ROW_STEPS - 1
    acc = tl.full((CHILD_M, CHILD_N), 0, tl.float32)

    for step in range((stop - first_tap_plane) * PLANE_STEPS):
        a = tl.load(a_base + tl.multiple_of(a_offset, BK), mask=(m < H*WIDTH)[:,None], other=0)
        b = tl.load(b_base + tl.multiple_of(b_offset, BK * C))
        acc = tl.dot(a, b, acc)

        row_end = step == row_last
        plane_end = (step == PLANE_STEPS - 1) | (step == 2 * PLANE_STEPS - 1)
        jump = tl.where(plane_end, NEXT_PLANE, NEXT_ROW)
        a_offset += tl.where(row_end, jump, BK)
        b_offset += BK * C
        row_last += tl.where(row_end, ROW_STEPS, 0)

    if CAUSAL and frame < 2:
        # A skipped 0 * Inf or 0 * NaN poisons the whole output channel.
        first_nonfinite = tl.load(FIRST + n)
        acc = tl.where(first_nonfinite[None, :] < first_tap_plane, float("nan"), acc)

    if BIAS is not None:
        bias = tl.load(BIAS + n * BIAS_STRIDE).to(tl.float32)
        acc = acc + bias[None, :]

    if RES is not None:
        spatial = frame * RES_D + oh * RES_H + ow * RES_W
        offset = spatial[:, None] + n[None, :] * RES_C
        acc = acc + tl.load(RES + offset, mask=(m < H*WIDTH)[:,None], other=0).to(tl.float32)

    dst = (frame * H * WIDTH + m[:, None]) * C + n[None, :]
    tl.store(OUT + dst, acc.to(tl.bfloat16, fp_downcast_rounding="rtne"),mask=(m < H*WIDTH)[:,None])


def _child_shape(arch, bm, bn):
    child_m, child_n = bm, bn
    workgroups = (3072 // bm) * (512 // bn)
    while workgroups < 384:
        if child_n > 64 and (arch == "gfx942" or child_m == 32):
            child_n //= 2
        else:
            child_m //= 2
        workgroups *= 2
    return child_m, child_n


def prepare(w):
    """Pack static BF16 weights and encode the first nonfinite tap plane."""
    if tuple(w.shape) != _WEIGHT_SHAPE or w.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 weights of shape (512, 512, 3, 3, 3)")
    if not w.is_cuda:
        raise ValueError("Expected weights on the active ROCm device")

    weight = (
        w.permute(2, 3, 4, 0, 1)
        .reshape(27, 512, 16, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    first = torch.empty((512,), dtype=torch.int32, device=w.device)
    _first_nonfinite_plane[(512,)](weight, first, num_warps=4)
    return weight, first
