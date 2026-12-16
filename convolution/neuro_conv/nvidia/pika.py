"""Prepared cuDNN plans for the measured B300 causal-video shapes."""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl


@triton.jit
def _spatial_halo(
    X,
    HALO,
    C: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    PW: tl.constexpr = W + 2
    PH: tl.constexpr = H + 2

    dst = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pixel = dst // C
    frame = pixel // (PH * PW)
    py = (pixel // PW) % PH - 1
    px = pixel % PW - 1
    iy = tl.where(py < 0, 1, tl.where(py >= H, H - 2, py))
    ix = tl.where(px < 0, 1, tl.where(px >= W, W - 2, px))

    src = ((frame * H + iy) * W + ix) * C + dst % C
    valid = dst < ELEMENTS
    value = tl.load(X + src, mask=valid, other=0)
    tl.store(HALO + dst, value, mask=valid)


_LAYOUT = torch.channels_last_3d
# Verified cuDNN 9.21.1 engines. Validate the name because plan indices can move.
_PLANS = {
    (1, 512, 3, 32, 32): (3, "eng9_k24=13"),
    (1, 512, 5, 48, 80): (4, "eng9_k24=13"),
    (1, 128, 5, 256, 256): (1, "eng9_k24=14"),
    (1, 256, 5, 128, 128): (4, "eng9_k24=0"),
}


@contextmanager
def prepared(x, weight, bias, residual):
    """Prepare on one stream. Call the yielded function with matching live tensors."""
    shape = tuple(x.shape)
    if (
        shape not in _PLANS
        or not x.is_cuda
        or torch.version.hip
        or torch.cuda.get_device_capability(x.device) != (10, 3)
    ):
        raise ValueError("unsupported B300 video shape or device")
    n, c, d, h, w = shape
    if (
        weight.shape != (c, c, 3, 3, 3)
        or bias.shape != (c,)
        or not bias.is_contiguous()
        or any(
            t.dtype != torch.bfloat16 or t.device != x.device
            for t in (x, weight, bias, residual)
        )
    ):
        raise ValueError(
            "expected matching BF16 input, static filter, bias and residual"
        )

    def check(t):
        if (
            tuple(t.shape) != shape
            or t.dtype != x.dtype
            or t.device != x.device
            or not t.is_contiguous(memory_format=_LAYOUT)
        ):
            raise ValueError(
                "shape, dtype, device and NDHWC storage must match the plan"
            )

    check(x)
    check(residual)
    device = x.device
    import cudnn

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        handle = cudnn.create_handle()
        try:
            cudnn.set_stream(handle, stream.cuda_stream)
            graph = cudnn.pygraph(
                handle=handle,
                io_data_type=cudnn.data_type.BFLOAT16,
                intermediate_data_type=cudnn.data_type.FLOAT,
                compute_data_type=cudnn.data_type.FLOAT,
            )
            filt = weight.contiguous(memory_format=_LAYOUT)
            b = bias.view(1, -1, 1, 1, 1)

            def halo():
                return torch.empty(
                    (n, c, d, h + 2, w + 2),
                    device=device,
                    dtype=x.dtype,
                    memory_format=_LAYOUT,
                )

            px, pw, pb, pr = [graph.tensor_like(t) for t in (halo(), filt, b, residual)]
            conv = graph.conv_fprop(
                image=px,
                weight=pw,
                pre_padding=[2, 0, 0],
                post_padding=[0] * 3,
                stride=[1] * 3,
                dilation=[1] * 3,
            )
            y = graph.add(graph.add(conv, pb), pr)
            y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_stride(
                list(x.stride())
            )
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans(
                [cudnn.heur_mode.A, cudnn.heur_mode.B, cudnn.heur_mode.FALLBACK]
            )
            graph.check_support()
            index, name = _PLANS[shape]
            graph.build_plan_at_index(index)
            size = graph.get_workspace_size_plan_at_index(index)
            if graph.get_plan_name_at_index(index) != name or size != 0:
                raise RuntimeError(f"qualified cuDNN plan {name} unavailable")
            space = torch.empty(size, dtype=torch.uint8, device=device)

            def run(activation, skip):
                check(activation)
                check(skip)
                if torch.cuda.current_stream(device) != stream:
                    raise RuntimeError("use the stream on which the plan was built")
                p = halo()
                _spatial_halo[(triton.cdiv(p.numel(), 1024),)](
                    activation, p, c, d, h, w, p.numel(), 1024, num_warps=4
                )
                out = torch.empty_like(activation)
                graph.execute_plan_at_index(
                    {px: p, pw: filt, pb: b, pr: skip, y: out},
                    space,
                    index,
                    handle=handle,
                )
                return out

            yield run
        finally:
            cudnn.destroy_handle(handle)
