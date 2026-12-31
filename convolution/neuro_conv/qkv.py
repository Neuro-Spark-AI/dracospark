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


# The experimental eager ATOM path avoids re-specializing a warmed launch.
# Limit memory in processes that alternate many state-pool layouts.
_LAUNCHERS = {}


def prefill(
    x,
    weight,
    state,
    read_slot,
    write_slot,
    initialized,
    *,
    starts=None,
    cache_launcher=False,
):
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
    d = c // 3
    out = torch.empty((3, t, d), device=x.device, dtype=x.dtype)
    bt, bc, warps = (
        (4, 64, 1) if t <= 128 else ((8, 256, 4) if t <= 512 else (16, 256, 4))
    )
    if (
        t == 1024
        and c in (3072, 6144)
        and torch.version.hip
        and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
        == "gfx950"
    ):
        bt = 8
    if t:
        with torch.cuda.device(x.device):
            grid = (triton.cdiv(d, bc), triton.cdiv(t, bt), 3)
            dynamic = (
                x,
                weight,
                state,
                read_slot,
                write_slot,
                initialized,
                out,
                starts,
            )
            fixed = (
                t,
                d,
                state.size(0),
                *x.stride(),
                *weight.stride(),
                *state.stride(),
                bt,
                bc,
            )
            if cache_launcher:
                # Pointer alignment participates in Triton specialization. The
                # stream is chosen by CompiledKernel at invocation time.
                pointers = tuple(
                    (a.dtype, a.data_ptr() % 128) if a is not None else None
                    for a in dynamic
                )
                key = (x.device, pointers, fixed, warps)
                runner = _LAUNCHERS.get(key)
                if runner is None and len(_LAUNCHERS) < 64:
                    runner = _prefill_kernel.warmup(
                        *dynamic, *fixed, grid=grid, num_warps=warps
                    )[grid]
                    _LAUNCHERS[key] = runner
                if runner is not None:
                    runner(*dynamic, *fixed)
                    return out.unbind(0)
            _prefill_kernel[grid](*dynamic, *fixed, num_warps=warps)
    return out.unbind(0)
