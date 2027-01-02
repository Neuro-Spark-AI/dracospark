"""DeepSeek shared expert. Native E4M3 bytes, K32 MX activations."""

import torch as t
import triton as tr
import triton.language as tl


@tr.jit
def quant(x, q, s, K: tl.constexpr):
    block = tl.program_id(0)
    j = tl.arange(0, 512)
    data = tl.load(x + block * 512 + j, mask=block * 512 + j < K, other=0.0).to(tl.float32)
    z = tl.reshape(data, (16, 32))
    exp = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(z), 1) / 448.0, 1.0e-10)))
    tl.store(
        s + block * 16 + tl.arange(0, 16), exp + 127, mask=block * 16 + tl.arange(0, 16) < K // 32
    )
    scaled = tl.reshape(z * tl.exp2(-exp)[:, None], (512,))
    tl.store(q + block * 512 + j, scaled.to(tl.float8e4nv), mask=block * 512 + j < K)


@tr.jit
def linear(
    X,
    S,
    W,
    V,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // 128):
        k = i * 128 + tl.arange(0, 128)
        j = i * 4 + tl.arange(0, 4)
        x = tl.load(X + m[:, None] * K + k[None, :], mask=m[:, None] < M, other=0.0)
        w = tl.load(W + n[:, None] * K + k[None, :])
        sx = tl.load(S + m[:, None] * (K // 32) + j[None, :], mask=m[:, None] < M, other=127)
        sw = tl.load(V + (n[:, None] // 32) * (K // 32) + j[None, :])
        acc = tl.dot_scaled(x, sx, "e4m3", tl.trans(w), sw, "e4m3", acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc, mask=m[:, None] < M)


class FP8:
    def __init__(self, w):
        self.w = w

    def mm(self, x, w, v):
        m, k = x.shape
        n = w.size(0)
        q = t.empty_like(x, dtype=t.float8_e4m3fn)
        y = t.empty((m, n), device="cuda", dtype=t.bfloat16)
        s = t.empty((m, k // 32), device="cuda", dtype=t.uint8)
        quant[(tr.cdiv(m * k, 512),)](x, q, s, m * k)
        bm = 16 if m <= 16 else 32 if m <= 32 else 64
        linear[(tr.cdiv(m, bm), n // 64)](
            q, s, w.view(t.float8_e4m3fn), v, y, m, n, k, bm, 64, num_warps=4, num_stages=3
        )
        return y

    def __call__(self, x):
        g, u = self.mm(x, *self.w[:2]).chunk(2, 1)
        return self.mm(t.nn.functional.silu(g.clamp_max(10)) * u.clamp(-10, 10), *self.w[2:])
