# Correctness checked with the Triton CPU interpreter. gfx950 execution is unverified.
import torch
import triton
import triton.language as tl


@triton.jit
def _convolve_chunks(
    X, W, State, ReadSlots, WriteSlots, Starts, Initialized,
    Batch, Chunk, PrefixTail, Output,
    T: tl.constexpr, D: tl.constexpr, NSEQ: tl.constexpr,
    SX: tl.constexpr, WC: tl.constexpr, WT: tl.constexpr,
    SS: tl.constexpr, SC: tl.constexpr, SH: tl.constexpr,
    SR: tl.constexpr, SW: tl.constexpr, SO: tl.constexpr, SI: tl.constexpr,
    SB: tl.constexpr, SK: tl.constexpr, BLOCK_C: tl.constexpr,
):
    work = tl.program_id(0)
    seq = tl.load(Batch + work * SB)
    chunk = tl.load(Chunk + work * SK)
    if (seq >= 0) & (seq < NSEQ) & (chunk >= 0):
        begin = tl.load(Starts + seq * SO)
        end = tl.load(Starts + (seq + 1) * SO)
        length = end - begin
        chunk_begin = chunk * 8
        if chunk_begin < length:
            part = tl.program_id(2)
            c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
            channel = part * D + c
            valid_c = c < D
            token = chunk_begin + tl.arange(0, 8)
            valid_token = token < length

            out = tl.full((8, BLOCK_C), 0, tl.float32)
            dst = tl.load(WriteSlots + seq * SW)
            if dst >= 0:
                src = tl.full((), 0, tl.int32)
                use_prefix = tl.full((), False, tl.int1)
                if chunk == 0:
                    src = tl.load(ReadSlots + seq * SR)
                    use_prefix = tl.load(Initialized + seq * SI).to(tl.int1) & (src >= 0)
                state_row = State + src.to(tl.int64) * SS + channel * SC

                # These two history positions can survive a one- or two-token
                # append. Save them while every prefix slot is still intact.
                if use_prefix & (length < 3):
                    h = 1 + tl.arange(0, 2)
                    saved = tl.load(
                        state_row[None, :] + h[:, None] * SH,
                        mask=valid_c[None, :],
                        other=0,
                    )
                    tl.store(
                        PrefixTail + (seq.to(tl.int64) * 2 + h[:, None] - 1) * (3 * D)
                        + channel[None, :],
                        saved,
                        mask=valid_c[None, :],
                    )

                weights = W + channel * WC
                for tap in tl.static_range(4):
                    pos = token + tap - 3
                    raw = tl.load(
                        X + (begin.to(tl.int64) + pos[:, None]) * SX + channel[None, :],
                        mask=(valid_token & (pos >= 0))[:, None] & valid_c[None, :],
                        other=0,
                    ).to(State.dtype.element_ty).to(tl.float32)
                    if tap < 3:
                        prior = tl.load(
                            state_row[None, :] + (pos[:, None] + 3) * SH,
                            mask=(use_prefix & valid_token & (pos < 0))[:, None]
                            & valid_c[None, :],
                            other=0,
                        ).to(tl.float32)
                        raw = tl.where(pos[:, None] < 0, prior, raw)
                    weight = tl.load(weights + tap * WT, mask=valid_c, other=0)
                    weight = weight.to(tl.float32)
                    if tap == 0:
                        out = raw * weight[None, :]
                    else:
                        out = tl.fma(raw, weight[None, :], out)
                out = out / (1.0 + tl.exp(-out))

            output_offset = (
                (part.to(tl.int64) * T + begin + token[:, None]) * D + c[None, :]
            )
            tl.store(
                Output + output_offset,
                out.to(Output.dtype.element_ty),
                mask=valid_token[:, None] & valid_c[None, :],
            )


@triton.jit
def _write_state_tail(
    X, State, ReadSlots, WriteSlots, Starts, Initialized, PrefixTail,
    C: tl.constexpr, SX: tl.constexpr,
    SS: tl.constexpr, SC: tl.constexpr, SH: tl.constexpr,
    SR: tl.constexpr, SW: tl.constexpr, SO: tl.constexpr, SI: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    seq = tl.program_id(0)
    dst = tl.load(WriteSlots + seq * SW)
    begin = tl.load(Starts + seq * SO)
    end = tl.load(Starts + (seq + 1) * SO)
    length = end - begin
    if (dst >= 0) & (length > 0):
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        age = tl.arange(0, 4)
        pos = length - 3 + age
        valid = (age < 3)[:, None] & (c < C)[None, :]
        raw = tl.load(
            X + (end.to(tl.int64) - 3 + age[:, None]) * SX + c[None, :],
            mask=valid & (pos >= 0)[:, None],
            other=0,
        )
        if length < 3:
            src = tl.load(ReadSlots + seq * SR)
            use_prefix = tl.load(Initialized + seq * SI).to(tl.int1) & (src >= 0)
            old = tl.load(
                PrefixTail + (seq.to(tl.int64) * 2 + pos[:, None] + 2) * C + c[None, :],
                mask=valid & (pos < 0)[:, None] & use_prefix,
                other=0,
            )
            raw = tl.where(pos[:, None] < 0, old, raw)
        tl.store(
            State + dst.to(tl.int64) * SS + c[None, :] * SC + age[:, None] * SH,
            raw,
            mask=valid,
        )


def prefill(x, w, state, read_slots, write_slots, starts, initialized, tile=0, *, metadata):
    """Return contiguous BF16 Q, K and V and update the raw cache in place.

    starts partitions all T rows. Negative write slots produce zero output and
    skip the update. Empty sequences leave their slots untouched. Active write
    slots are unique. Read slots can refer to any pre-launch prefix, including
    a prefix shared by several sequences.
    """
    if tile not in (0, 1):
        raise ValueError("tile must be 0 or 1")
    t, c = x.shape
    if c <= 0 or c % 3 or x.stride(1) != 1:
        raise ValueError("x must have unit feature stride and C a positive multiple of 3")
    if w.shape != (c, 4) or state.ndim != 3 or state.shape[1:] != (c, 3):
        raise ValueError("w and state must have shapes [C, 4] and [pool, C, 3]")
    if any(t.dtype not in (torch.bfloat16, torch.float16, torch.float32) for t in (x, w, state)):
        raise ValueError("unsupported convolution dtype")

    d = c // 3
    output = torch.empty((3, t, d), device=x.device, dtype=state.dtype)
    if t == 0:
        return tuple(output.unbind(0))

    nseq = starts.numel() - 1
    nwork = metadata.nums_dict[8]["tot"]
    batch = metadata.batch_ptr
    chunks = metadata.token_chunk_offset_ptr
    if nseq <= 0 or not 0 < nwork <= min(batch.numel(), chunks.numel()):
        raise ValueError("expected scheduler work for the packed tokens")

    block_c, warps = ((64, 2), (128, 4))[tile]
    slot_strides = (
        read_slots.stride(0), write_slots.stride(0), starts.stride(0), initialized.stride(0)
    )
    prefix_tail = torch.empty((nseq, 2, c), device=x.device, dtype=state.dtype)
    _convolve_chunks[(nwork, triton.cdiv(d, block_c), 3)](
        x, w, state, read_slots, write_slots, starts, initialized,
        batch, chunks, prefix_tail, output,
        t, d, nseq,
        x.stride(0), *w.stride(), *state.stride(), *slot_strides,
        batch.stride(0), chunks.stride(0), block_c, num_warps=warps,
    )
    # The current stream orders all prefix reads before any state update.
    _write_state_tail[(nseq, triton.cdiv(c, block_c))](
        x, state, read_slots, write_slots, starts, initialized, prefix_tail,
        c, x.stride(0), *state.stride(), *slot_strides,
        block_c, num_warps=warps,
    )
    return tuple(output.unbind(0))
