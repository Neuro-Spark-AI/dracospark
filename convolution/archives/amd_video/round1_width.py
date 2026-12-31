from channels import original, base_config


def run(arch, mode, caller, x, weight, bias, residual, variant):
    if variant not in (0, 1, 2):
        raise ValueError("variant must be 0, 1, or 2")

    cu_count, winner, alternate = {
        "gfx942": (304, "dense", "edge"),
        "gfx950": (256, "edge", "dense"),
    }[arch]

    cfg = base_config(arch)
    _, _, depth, height, width = x.shape
    rows = depth * height * width

    def workgroups(bm, bn):
        return ((rows + bm - 1) // bm) * (x.shape[1] // min(x.shape[1],bn))

    if workgroups(cfg["BM"], cfg["BN"]) < cu_count:
        # Keep the largest tile that meets the grid target, or use the smallest.
        target = cu_count if variant < 2 else cu_count // 2
        tiles = (
            (cfg["BM"], cfg["BN"], cfg["num_warps"]),
            (128, 128, 4),
            (64, 128, 4),
            (64, 64, 4),
            (32, 64, 4),
        )
        for bm, bn, warps in tiles:
            if workgroups(bm, bn) >= target:
                break
        cfg.update(BM=bm, BN=bn, num_warps=warps, GROUP_M=4,
                   matrix_instr_nonkdim=16)
    else:
        cfg.update(GROUP_M=16 if arch == "gfx942" else 8,
                   matrix_instr_nonkdim=32 if variant == 2 else 16)

    implementation = alternate if variant == 1 else winner
    return original(arch, mode, caller, x, weight, bias, residual, cfg,
                    implementation)
