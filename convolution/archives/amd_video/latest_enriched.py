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
def _pad_spatial(X, P):
    # Four complete NDHWC pixels per program. The grid covers 3*34*34 pixels.
    i = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    pixel = i // 512
    frame = pixel // (34 * 34)
    h = (pixel // 34) % 34
    w = pixel % 34
    h = tl.where(h == 0, 1, tl.where(h == 33, 30, h - 1))
    w = tl.where(w == 0, 1, tl.where(w == 33, 30, w - 1))
    source = ((frame * 32 + h) * 32 + w) * 512 + i % 512
    tl.store(P + i, tl.load(X + source))


@triton.jit
def _conv(
    P, W, FIRST, OUT, BIAS, RES,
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
    FRAME_CTAS: tl.constexpr = (1024 // BM) * N_TILES * CHILDREN
    ROW_STEPS: tl.constexpr = (3 * C) // BK
    PLANE_STEPS: tl.constexpr = 3 * ROW_STEPS
    NEXT_ROW: tl.constexpr = BK + (34 - 3) * C
    NEXT_PLANE: tl.constexpr = BK + (34 * 34 - 2 * 34 - 3) * C

    pid = tl.program_id(0)
    frame = 2 - pid // FRAME_CTAS
    tile = pid % FRAME_CTAS
    parent = tile // CHILDREN
    child = tile % CHILDREN
    m_group = parent // (GROUP_M * N_TILES)
    in_group = parent % (GROUP_M * N_TILES)
    parent_m = m_group * GROUP_M + in_group % GROUP_M
    parent_n = in_group // GROUP_M

    m = parent_m * BM + (child // N_CHILDREN) * CHILD_M
    m = m + tl.arange(0, CHILD_M)
    n = parent_n * BN + (child % N_CHILDREN) * CHILD_N
    n = n + tl.arange(0, CHILD_N)
    k = tl.arange(0, BK)
    oh = m // 32
    ow = m % 32

    # Every frame's first valid temporal tap reads input frame zero.
    first_tap_plane = 2 - frame
    corner = (oh * 34 + ow) * C
    a_base = P + corner[:, None] + k[None, :]
    packed_k = (k // 32) * (C * 32) + k % 32
    b_base = W + packed_k[:, None] + n[None, :] * 32

    a_offset = 0
    b_offset = first_tap_plane * PLANE_STEPS * BK * C
    row_last = ROW_STEPS - 1
    acc = tl.full((CHILD_M, CHILD_N), 0, tl.float32)

    for step in range((frame + 1) * PLANE_STEPS):
        a = tl.load(a_base + tl.multiple_of(a_offset, BK))
        b = tl.load(b_base + tl.multiple_of(b_offset, BK * C))
        acc = tl.dot(a, b, acc)

        row_end = step == row_last
        plane_end = (step == PLANE_STEPS - 1) | (step == 2 * PLANE_STEPS - 1)
        jump = tl.where(plane_end, NEXT_PLANE, NEXT_ROW)
        a_offset += tl.where(row_end, jump, BK)
        b_offset += BK * C
        row_last += tl.where(row_end, ROW_STEPS, 0)

    if frame != 2:
        # A skipped 0 * Inf or 0 * NaN poisons the whole output channel.
        first_nonfinite = tl.load(FIRST + n)
        acc = tl.where(first_nonfinite[None, :] < first_tap_plane, float("nan"), acc)

    if BIAS is not None:
        bias = tl.load(BIAS + n * BIAS_STRIDE).to(tl.float32)
        acc = acc + bias[None, :]

    if RES is not None:
        spatial = frame * RES_D + oh * RES_H + ow * RES_W
        offset = spatial[:, None] + n[None, :] * RES_C
        acc = acc + tl.load(RES + offset).to(tl.float32)

    dst = (frame * 1024 + m[:, None]) * C + n[None, :]
    tl.store(OUT + dst, acc.to(tl.bfloat16, fp_downcast_rounding="rtne"))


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


def run(x, packed, bias, residual, config):
    """Run the fixed-shape Pika convolution on the active ROCm device."""
    if (
        tuple(x.shape) != _INPUT_SHAPE
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        raise ValueError("Expected ROCm channels-last-3d BF16 x of shape (1, 512, 3, 32, 32)")
    if config not in CONFIGS:
        raise ValueError("Expected one of the six study configurations")
    if bias is not None and (
        tuple(bias.shape) != (512,) or bias.dtype != x.dtype or bias.device != x.device
    ):
        raise ValueError("Expected a BF16 bias vector of length 512 on x.device")
    if residual is not None and (
        residual.shape != x.shape or residual.dtype != x.dtype or residual.device != x.device
    ):
        raise ValueError("Expected a BF16 residual matching x in shape and device")

    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "hip" or target.arch not in ("gfx942", "gfx950"):
        raise ValueError("Expected an active gfx942 or gfx950 ROCm target")

    weight, first = packed
    if weight.device != x.device or first.device != x.device:
        raise ValueError("Expected packed weights on x.device")
    bm, bn, bk, warps, group = (
        config[key] for key in ("BM", "BN", "BK", "warps", "group")
    )
    child_m, child_n = _child_shape(target.arch, bm, bn)

    padded = torch.empty((3, 34, 34, 512), dtype=x.dtype, device=x.device)
    out = torch.empty_like(x, memory_format=torch.channels_last_3d)
    _pad_spatial[(3 * 34 * 34 // 4,)](x, padded, num_warps=4)

    bias_stride = 0 if bias is None else bias.stride(0)
    res_strides = (0, 0, 0, 0) if residual is None else residual.stride()[1:]
    grid = ((3072 // child_m) * (512 // child_n),)
    _conv[grid](
        padded, weight, first, out, bias, residual,
        bm, bn, bk, child_m, child_n, group,
        bias_stride, *res_strides,
        num_warps=warps, num_stages=2, matrix_instr_nonkdim=16,
    )
    return out
