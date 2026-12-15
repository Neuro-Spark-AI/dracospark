import torch


def architecture(x):
    if x.device.type != "cuda":
        raise ValueError("expected a CUDA or ROCm GPU tensor")
    props = torch.cuda.get_device_properties(x.device)
    if torch.version.hip:
        return props.gcnArchName.split(":")[0]
    if props.major < 8:
        raise ValueError(
            "BF16 convolutions require CUDA compute capability 8.0 or later"
        )
    return "cuda"
