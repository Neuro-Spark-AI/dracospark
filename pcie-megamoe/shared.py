import torch.nn.functional as F

from common import C, V, check, library_path, t


def unquant(w, s):
    c = t.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
    z = t.empty((w.size(0), w.size(1) * 2), device="cuda")
    z[:, 0::2] = c[(w & 15).int()]
    z[:, 1::2] = c[(w >> 4).int()]
    return (z.view(*s.shape, 32) * t.exp2(s.float().unsqueeze(-1) - 127)).flatten(1).bfloat16()


class Shared:
    def __init__(self, w):
        self.s = w.s
        self.g = w.gate
        self.ds = w.s.layer == 7
        if not self.ds:
            self.a, self.b = (unquant(a, b) for a, b in zip(w.sh[::2], w.sh[1::2]))
        else:
            from shared8 import FP8

            self.fp = FP8(w.sh)

    def __call__(self, x):
        if self.ds:
            return self.fp(x)
        g, u = F.linear(x, self.a).chunk(2, 1)
        limit = self.s.limit
        if limit:
            g = g.clamp_max(limit)
            u = u.clamp(-limit, limit)
        z = F.linear(F.silu(g) * u, self.b)
        if self.g is not None:
            z = z * F.linear(x, self.g).sigmoid()
        return z


class Shared4:
    def __init__(self, w):
        self.lib = library_path("./shared4.so")
        self.limit = w.s.limit
        self.gate = w.gate
        self.h = w.s.h
        self.i = w.s.i

        def pack(b, s):
            n, k = s.shape
            a = b.view(n // 64, 64, k, 16).transpose(1, 2).reshape(n // 64, k, 1024)
            z = s.view(n // 64, 64, k).transpose(1, 2)
            tile = t.cat((a, z), dim=-1)
            assert t.equal(
                tile[:, :, :1024].view(n // 64, k, 64, 16).transpose(1, 2).reshape_as(b), b
            )
            assert t.equal(tile[:, :, 1024:].transpose(1, 2).reshape_as(s), s)
            return tile.flatten()

        a = pack(*w.sh[:2])
        b = pack(*w.sh[2:])
        self.slab = t.cat((a, b))
        self.split = a.numel()
        self.bound = set()

    def bind(self, s):
        if s.cuda_stream not in self.bound:
            assert not t.cuda.is_current_stream_capturing()
            rc = self.lib.persist(
                V(self.slab.data_ptr()), C.c_size_t(self.slab.numel()), V(s.cuda_stream)
            )
            if rc:
                raise RuntimeError(f"L2 persist request failed {rc}")
            self.bound.add(s.cuda_stream)

    def mm(self, x, n, offset):
        y = t.empty((len(x), n), device=x.device, dtype=x.dtype)
        check(
            self.lib.shmm(
                V(x.data_ptr()),
                V(self.slab.data_ptr() + offset),
                V(y.data_ptr()),
                len(x),
                x.size(1),
                n,
                V(t.cuda.current_stream().cuda_stream),
            )
        )
        return y

    def __call__(self, x):
        self.bind(t.cuda.current_stream())
        g, u = self.mm(x, 2 * self.i, 0).chunk(2, 1)
        if self.limit:
            g = g.clamp_max(self.limit)
            u = u.clamp(-self.limit, self.limit)
        z = self.mm(F.silu(g) * u, self.h, self.split)
        if self.gate is not None:
            z = z * F.linear(x, self.gate).sigmoid()
        return z
