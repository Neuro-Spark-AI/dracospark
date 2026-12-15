"""Single-sequence width-4 causal QKV convolution for Kimi-K3.1 Pro."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefill_kernel(
    X,
    W,
    State,
    ReadSlots,
    WriteSlots,
    Initialized,
    Out,
    Starts,
    T: tl.constexpr,
    D: tl.constexpr,
    POOL: tl.constexpr,
    XT: tl.constexpr,
    XC: tl.constexpr,
    WC: tl.constexpr,
    WH: tl.constexpr,
    SS: tl.constexpr,
    SC: tl.constexpr,
    SH: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    channel_block = tl.program_id(0)
    token_block = tl.program_id(1)
    plane = tl.program_id(2)

    c = channel_block * BC + tl.arange(0, BC)
    channel = plane * D + c
    valid_c = c < D
    t = token_block * BT + tl.arange(0, BT)
    start = 0
    length = T
    if Starts is not None:
        start = tl.maximum(0, tl.minimum(tl.load(Starts), T))
        end = tl.minimum(tl.load(Starts + 1), T)
        length = end - start
        if length <= 0:
            return
        X += start.to(tl.int64) * XT
    valid = (t[:, None] < length) & valid_c[None, :]
    out = Out + (plane.to(tl.int64) * T + start + t[:, None]) * D + c[None, :]

    dst = tl.load(WriteSlots)
    if (dst < 0) | (dst >= POOL):
        tl.store(out, 0, valid)
    else:
        x = X + channel[None, :] * XC + t[:, None].to(tl.int64) * XT
        a0 = tl.load(x - 3 * XT, valid & (t[:, None] >= 3), other=0)
        a1 = tl.load(x - 2 * XT, valid & (t[:, None] >= 2), other=0)
        a2 = tl.load(x - XT, valid & (t[:, None] >= 1), other=0)
        a3 = tl.load(x, valid, other=0)

        old0 = tl.full((BC,), 0, State.dtype.element_ty)
        old1 = tl.full((BC,), 0, State.dtype.element_ty)
        old2 = tl.full((BC,), 0, State.dtype.element_ty)
        aliases_prefix = tl.full((), False, tl.int1)
        if token_block == 0:
            src = tl.load(ReadSlots)
            has_prefix = (tl.load(Initialized) != 0) & (src >= 0) & (src < POOL)
            if has_prefix:
                prefix = State + src.to(tl.int64) * SS + channel * SC
                old0 = tl.load(prefix, valid_c, other=0)
                old1 = tl.load(prefix + SH, valid_c, other=0)
                old2 = tl.load(prefix + 2 * SH, valid_c, other=0)
                aliases_prefix = src == dst

                row = t[:, None]
                a0 = tl.where(row == 0, old0[None, :], a0)
                a0 = tl.where(row == 1, old1[None, :], a0)
                a0 = tl.where(row == 2, old2[None, :], a0)
                a1 = tl.where(row == 0, old1[None, :], a1)
                a1 = tl.where(row == 1, old2[None, :], a1)
                a2 = tl.where(row == 0, old2[None, :], a2)

        weight = W + channel * WC
        w0 = tl.load(weight, valid_c, other=0).to(tl.float32)
        w1 = tl.load(weight + WH, valid_c, other=0).to(tl.float32)
        w2 = tl.load(weight + 2 * WH, valid_c, other=0).to(tl.float32)
        w3 = tl.load(weight + 3 * WH, valid_c, other=0).to(tl.float32)

        acc = a0.to(tl.float32) * w0[None, :]
        acc = tl.fma(a1.to(tl.float32), w1[None, :], acc)
        acc = tl.fma(a2.to(tl.float32), w2[None, :], acc)
        acc = tl.fma(a3.to(tl.float32), w3[None, :], acc)
        y = acc / (1.0 + tl.exp(-acc))
        tl.store(out, y.to(State.dtype.element_ty, fp_downcast_rounding="rtne"), valid)

        if token_block == 0:
            # The output consumes the old history before any wave in this
            # program overwrites it. Every channel has exactly one such owner.
            if aliases_prefix:
                tl.debug_barrier()

            tail = State + dst.to(tl.int64) * SS + channel * SC
            for h in tl.static_range(3):
                pos = length - 3 + h
                if pos >= 0:
                    sample = tl.load(X + pos * XT + channel * XC, valid_c, other=0)
                elif pos == -2:
                    sample = old1
                else:
                    sample = old2
                tl.store(tail + h * SH, sample, valid_c)


@triton.jit
def _rolling(
    X,
    W,
    S,
    RD,
    WR,
    INIT,
    Y,
    T: tl.constexpr,
    D: tl.constexpr,
    XT: tl.constexpr,
    SS: tl.constexpr,
    SH: tl.constexpr,
    POOL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    ORDER: tl.constexpr,
    VEC: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER:
        tb = pid % (T // BT)
        cb = pid // (T // BT)
    else:
        tb = pid // (3 * D // BC)
        cb = pid % (3 * D // BC)
    plane = cb // (D // BC)
    channel = cb * BC + tl.arange(0, BC)
    x = X + tb * BT * XT + channel
    out = Y + (plane * T + tb * BT) * D + channel % D
    dst = tl.load(WR)
    if (dst < 0) | (dst >= POOL):
        for i in tl.static_range(BT):
            tl.store(out + i * D, tl.full((BC,), 0, tl.bfloat16))
    else:
        if VEC:
            idx = tl.arange(0, BC * 4)
            taps = tl.load(W + cb * BC * 4 + idx)
            even, odd = tl.split(tl.reshape(taps, (BC, 2, 2)))
            w0, w2 = tl.split(even)
            w1, w3 = tl.split(odd)
        else:
            w0 = tl.load(W + channel * 4)
            w1 = tl.load(W + channel * 4 + 1)
            w2 = tl.load(W + channel * 4 + 2)
            w3 = tl.load(W + channel * 4 + 3)
        if tb == 0:
            src = tl.load(RD)
            active = (src >= 0) & (src < POOL) & (tl.load(INIT) != 0)
            p = S + tl.maximum(src, 0).to(tl.int64) * SS + channel
            a = tl.load(p, active, other=0).to(tl.float32)
            b = tl.load(p + SH, active, other=0).to(tl.float32)
            c = tl.load(p + 2 * SH, active, other=0).to(tl.float32)
        else:
            a = tl.load(x - 3 * XT).to(tl.float32)
            b = tl.load(x - 2 * XT).to(tl.float32)
            c = tl.load(x - XT).to(tl.float32)
        for i in tl.static_range(BT):
            v = tl.load(x + i * XT).to(tl.float32)
            acc = tl.fma(v, w3, tl.fma(c, w2, tl.fma(b, w1, a * w0)))
            tl.store(out + i * D, (acc / (1.0 + tl.exp(-acc))).to(tl.bfloat16))
            a, b, c = b, c, v
        if tb == 0:
            tl.debug_barrier()
            tail = S + dst.to(tl.int64) * SS + channel
            for j in tl.static_range(3):
                tl.store(tail + j * SH, tl.load(X + (T - 3 + j) * XT + channel))


def prefill(x, weight, state, read_slot, write_slot, initialized, *, starts=None):
    """Convolve a single sequence, split Q/K/V and update its BF16 history.

    x is [T,C], weight is FP32 [C,4], state is BF16 [pool,C,3]. State lines
    must occupy disjoint storage. An invalid source supplies zero history.
    An invalid destination produces zero output and leaves the pool unchanged.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 x[T,C]")
    t, c = x.shape
    if not c or c % 3 or weight.shape != (c, 4) or weight.dtype != torch.float32:
        raise ValueError(
            "expected FP32 weight[C,4] and three equally sized channel groups"
        )
    if state.ndim != 3 or state.shape[1:] != (c, 3) or state.dtype != x.dtype:
        raise ValueError("expected BF16 state[pool,C,3]")
    if (
        state.stride(0) < (c - 1) * state.stride(1) + 2 * state.stride(2) + 1
        and state.size(0) > 1
    ):
        raise ValueError("state lines must be disjoint")
    if not (
        state.stride(1) == 1
        and state.stride(2) >= c
        or state.stride(2) == 1
        and state.stride(1) >= 3
    ):
        raise ValueError("expected channel-contiguous or history-contiguous state")
    if any(
        a.shape != (1,) or a.dtype not in (torch.int32, torch.int64)
        for a in (read_slot, write_slot)
    ):
        raise ValueError("expected one integer read and write slot")
    if initialized.shape != (1,) or initialized.dtype not in (torch.bool, torch.uint8):
        raise ValueError("expected one boolean or uint8 prefix flag")
    if any(
        a.device != x.device or a.layout != torch.strided
        for a in (x, weight, state, read_slot, write_slot, initialized)
    ):
        raise ValueError("all inputs must be strided tensors on one device")
    if (
        max(
            t * x.stride(0),
            c * max(x.stride(1), weight.stride(0), state.stride(1)),
            2 * state.stride(2),
        )
        >= 2**31
    ):
        raise ValueError("sequence exceeds supported indexing range")
    if not x.is_cuda:
        raise ValueError("expected a GPU activation")
    if starts is not None and (
        starts.shape != (2,)
        or starts.device != x.device
        or starts.dtype not in (torch.int32, torch.int64)
        or not starts.is_contiguous()
    ):
        raise ValueError(
            "starts must be two contiguous integer offsets on the input device"
        )
    if (
        torch.version.hip
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or t not in (128, 1024)
        or c not in (3072, 4608, 6144)
        or starts is not None
        or x.stride(1) != 1
        or not weight.is_contiguous()
        or not state.transpose(1, 2).is_contiguous()
        or state.size(0) == 0
        or state.numel() >= 2**31
    ):
        raise ValueError(
            "requires SM103 single-sequence prefill with channel-contiguous state"
        )
    d = c // 3
    out = torch.empty((3, t, d), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        if t == 128:
            _prefill_kernel[(d // 128, t // 8, 3)](
                x,
                weight,
                state,
                read_slot,
                write_slot,
                initialized,
                out,
                None,
                t,
                d,
                state.size(0),
                *x.stride(),
                *weight.stride(),
                *state.stride(),
                8,
                128,
                num_warps=4,
            )
        else:
            _rolling[(3 * (d // 256) * (t // 8),)](
                x,
                weight,
                state,
                read_slot,
                write_slot,
                initialized,
                out,
                t,
                d,
                x.stride(0),
                state.stride(0),
                state.stride(2),
                state.size(0),
                8,
                256,
                1,
                1,
                num_warps=4,
            )
    return out.unbind(0)
