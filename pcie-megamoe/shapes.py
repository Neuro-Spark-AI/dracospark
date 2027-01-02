from dataclasses import dataclass

import torch as t


@dataclass(frozen=True)
class Spec:
    world: int
    h: int
    i: int
    e: int
    k: int
    limit: float
    factor: float
    layer: int = 3


models = {
    "glm53": Spec(8, 6144, 2048, 256, 8, 0, 2.5),
    "glm53flash": Spec(8, 4096, 2048, 288, 8, 10, 2.5),
    "qwen38": Spec(4, 2560, 640, 512, 10, 0, 1.0),
    "dsv41": Spec(8, 5120, 2304, 384, 6, 10, 1.5, 7),
}
routes = ["uniform", "balanced", "hot", "ragged"]
ms = [8, 4, 16, 32, 64, 128, 256, 2048, 4096]


def batch(s, m, sample, rank, route):
    base = 20261215 + m * 104729 + sample
    rng = t.Generator().manual_seed(base + rank * 4099)
    x = t.randn(m, s.h, generator=rng).bfloat16()
    scores = t.randn(m, s.k, generator=rng).softmax(1)
    if route == "balanced":
        perm = t.randperm(s.e, generator=t.Generator().manual_seed(base))
        ids = perm[(t.arange(m * s.k) + rank * m * s.k) % s.e].view(m, s.k)
    else:
        g = -(-t.rand(m, s.e, generator=rng).log()).log()
        if route == "hot":
            g -= 1.1 * t.arange(1, s.e + 1).float().log()
        ids = g.topk(s.k).indices
        if route == "ragged":
            end = m * rank // (s.world - 1)
            ids[end:] = -1
            x[end:] = 0
            scores[end:] = 0
    return x, ids.int(), scores
