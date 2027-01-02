import torch as t


def pack(w, first):
    # K32 fragments, bytes for k+0..3 in low nibbles, k+16..19 in high nibbles.
    payload, scale = w
    E, N, K2 = payload.shape

    def tiles(v):
        if first:
            return (
                v.view(len(v), 2, N // 64, 32, -1).transpose(1, 2).reshape(len(v), N // 64, 64, -1)
            )
        return v.view(len(v), N // 64, 64, -1)

    def reorder(a):
        z = tiles(a).view(len(a), N // 64, 4, 2, 8, K2 // 64, 4, 2, 4, 2)
        z = z.permute(0, 1, 5, 2, 6, 4, 8, 3, 9, 7).contiguous()
        lo, hi = z.unbind(-1)
        p = t.stack([(lo & 15) | (hi << 4), (lo >> 4) | (hi & 240)], -1).contiguous()
        x, y = p.unbind(-1)
        restored = t.stack([(x & 15) | (y << 4), (x >> 4) | (y & 240)], -1)
        assert t.equal(restored, z)
        return p

    parts = []
    for a in payload.split(4):
        parts.append(reorder(a))
    sw = tiles(scale).view(E, N // 64, 64, -1, 4).transpose(2, 3).contiguous()
    assert t.equal(sw.transpose(2, 3).flatten(-2), tiles(scale))
    return t.cat(parts), sw


def both(w):
    return *pack(w[:2], True), *pack(w[2:], False)
