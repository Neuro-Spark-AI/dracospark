"""Independent FP32 oracle and graph acceptance. No candidate imports."""

import math
import statistics

import torch as t
import torch.distributed as dist
import torch.nn.functional as F


def unpack(x, s):
    b = x.view(t.uint8)
    u = t.stack((b % 16, b // 16), dim=-1).flatten(-2).long()
    lut = t.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    sf = t.exp2(s.view(t.uint8).float() - 127)
    return t.where(u < 8, 1.0, -1.0) * lut[u % 8] * sf.repeat_interleave(32, -1)


def decode(w):
    out = []
    for b, s in zip(w[::2], w[1::2]):
        if b.shape[-1] == s.shape[-1] * 32:
            out.append(
                b.view(t.float8_e4m3fn).float()
                * t.exp2(s.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
            )
        elif b.ndim == 3:
            dst = t.empty((*b.shape[:-1], 2 * b.shape[-1]), device=b.device)
            for i in range(0, len(b), 4):
                dst[i : i + 4] = unpack(b[i : i + 4], s[i : i + 4])
            out.append(dst)
        else:
            out.append(unpack(b, s))
    return tuple(out)


def requant(x):
    z = x.float().unflatten(-1, (-1, 32))
    scale = t.exp2((z.abs().amax(-1, True) / 448).clamp_min(1e-10).log2().ceil().clamp(-127, 127))
    return ((z / scale).clamp(-448, 448).to(t.float8_e4m3fn).float() * scale).flatten(-2)


def linear_pair(x, a, b, limit, score=1.0, rounded=False):
    u = F.linear(requant(x) if rounded else x.float(), a)
    if rounded:
        u = u.bfloat16().float()
    gate, up = u.chunk(2, -1)
    if limit:
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    act = F.silu(gate) * up * score
    y = F.linear(requant(act) if rounded else act, b)
    return y.bfloat16().float() if rounded else y


def slots(batch, weights, offset, limit, rounded=False):
    x, ids, scores = batch
    out = t.zeros((*ids.shape, x.shape[-1]), device=x.device)
    ids_cpu = ids.cpu()
    for j, (a, b) in enumerate(zip(*weights)):
        rows, k = (ids_cpu == offset + j).nonzero(as_tuple=True)
        if not len(rows):
            continue
        rows = rows.to(x.device)
        k = k.to(x.device)
        out[rows, k] = linear_pair(x[rows], a, b, limit, scores[rows, k, None], rounded)
    return out


def ordered(ys):
    acc = t.zeros_like(ys[:, 0])
    for i in range(ys.shape[1]):
        acc += ys[:, i]
    return acc


class Oracle:
    def __init__(self, w):
        self.weights = decode(w.w)
        self.shared = decode(w.sh)
        self.gate = w.gate
        self.s = w.s

    def run(self, data):
        def collect(z):
            out = t.empty(
                (len(z) * dist.get_world_size(), *z.shape[1:]), device=z.device, dtype=z.dtype
            )
            dist.all_gather_into_tensor(out, z)
            return out

        all_data = tuple(map(collect, data))
        m = len(data[0])
        s = self.s
        tmp = slots(all_data, self.weights, dist.get_rank() * len(self.weights[0]), s.limit)
        # Each global slot has a single owner. Communicate before summing slots.
        local = t.empty_like(tmp[:m])
        dist.reduce_scatter_tensor(local, tmp)
        routed = ordered(local)
        shared = linear_pair(data[0], *self.shared, s.limit)
        if self.gate is not None:
            shared *= F.linear(data[0].float(), self.gate.float()).sigmoid()
        return (routed, shared, routed + shared), all_data[1]


def error(out, ref):
    x, y = out.float(), ref.float()
    delta = x - y
    stats = t.stack([delta.norm(), y.norm(), x.norm(), (x * y).sum(), delta.abs().amax()]).tolist()
    d, b, a, dot, mx = stats
    if not all(map(math.isfinite, stats)):
        return [1e30, -1.0, 1e30]
    if b == 0:
        return [0.0, 1.0, 0.0] if a == 0 else [1e30, 0.0, mx]
    return [d / b, min(1.0, dot / (a * b)) if a else 0.0, mx]


def acceptable(stats, strict):
    return stats[0] <= (0.015 if strict else 0.08) and stats[1] >= (0.9998 if strict else 0.996)


def copy(dst, data):
    for z, y in zip(dst, data):
        z.copy_(y)


def capture(op, buf):
    for _ in range(3):
        op(*buf)
    t.cuda.synchronize()
    dist.barrier()
    g = t.cuda.CUDAGraph()
    with t.cuda.graph(g, stream=t.cuda.current_stream()):
        out = op(*buf)
    return g, out


def validate(op, buf, samples, refs, strict=True):
    flags = dict.fromkeys(
        "eager forward reverse empty_restore finite padding_zero sum_exact exactly_once replay_stable".split(),
        True,
    )
    metrics = [[0, 1, 0] for _ in range(3)]
    stored = {}

    def inspect(out, i, stage):
        a, b, c = out
        x, ids, sc = samples[i]
        pad = (ids < 0).all(1) & (x == 0).all(1)
        flags["finite"] &= all(bool(z.isfinite().all()) for z in out)
        flags["padding_zero"] &= all(not bool(z[pad].count_nonzero()) for z in out)
        flags["sum_exact"] &= t.equal(a + b, c)
        flags["exactly_once"] &= bool(op.audit(refs[i][1], ids))
        for j, (z, y) in enumerate(zip(out, refs[i][0])):
            err = error(z, y)
            flags[stage] &= acceptable(err, j == 1 and strict)
            prev = metrics[j]
            metrics[j] = [max(prev[0], err[0]), min(prev[1], err[1]), max(prev[2], err[2])]
        if i in stored:
            flags["replay_stable"] &= all(t.equal(z, p) for z, p in zip(out, stored[i]))
        else:
            stored[i] = [z.clone() for z in out]

    copy(buf, samples[0])
    inspect(op(*buf), 0, "eager")
    g, out = capture(op, buf)
    for stage, seq in [("forward", [0, 1]), ("reverse", [1, 0]), ("empty_restore", [2, 0])]:
        for i in seq:
            copy(buf, samples[i])
            g.replay()
            inspect(out, i, stage)
    return g, out, dict(flags=flags, metrics=metrics, val_ok=all(flags.values())), stored


def percentile(arr, q):
    v = sorted(arr)
    p = (len(v) - 1) * q
    i = int(p)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (p - i)


def timing(graphs, group, windows=20, reps=16):
    names = list(graphs)
    a, b = [t.cuda.Event(enable_timing=True) for _ in range(2)]
    durations = {n: [] for n in names}
    for n in names:
        for _ in range(10):
            graphs[n].replay()
    t.cuda.synchronize()
    for j in range(windows):
        k = j % len(names)
        for n in names[k:] + names[:k]:
            dist.barrier(group)
            a.record()
            for _ in range(reps):
                graphs[n].replay()
            b.record()
            b.synchronize()
            durations[n].append(a.elapsed_time(b) * 1000 / reps)
    per_rank = [None] * dist.get_world_size()
    dist.all_gather_object(per_rank, durations, group=group)
    report = {}
    for n in names:
        v = list(map(max, zip(*(x[n] for x in per_rank))))
        report[n] = dict(p50=percentile(v, 0.5), p95=percentile(v, 0.95), windows=v)
    for n in names[1:]:
        v = report[n]
        u = report[names[0]]
        diff = [b - a for a, b in zip(u["windows"], v["windows"])]
        v.update(
            saving=100 * (1 - u["p50"] / v["p50"]),
            wins=sum(x > 0 for x in diff),
            paired=statistics.median(diff),
        )
    return report, per_rank


def unit():
    t.manual_seed(52)
    v = t.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2, dtype=t.uint8)
    u = unpack(v.view(t.int8), t.tensor([127], dtype=t.uint8))
    assert u[:16].tolist() == [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    assert unpack(v, t.tensor([0], dtype=t.uint8))[2].item() == 2**-127
    assert unpack(v, t.tensor([254], dtype=t.uint8))[2].item() == 2**127
    q = t.tensor([448.0, -448.0, 0.0, 1.0625] * 8 + [0.0] * 32)
    assert requant(q).tolist() == [448.0, -448.0, 0.0, 1.0] * 8 + [0.0] * 32
    m, h, i = 4, 64, 32

    def gen(n, k):
        return t.randint(256, (n, k // 2), dtype=t.uint8), t.full((n, k // 32), 123, dtype=t.uint8)

    weights = [decode((*gen(2 * i, h), *gen(h, i))) for _ in range(5)]
    a, b = (t.stack(z) for z in zip(*weights[:4]))
    ids = t.tensor([[0, 2], [3, 1], [1, -1], [-1, -1]] * 2)
    scores = t.rand(2 * m, 2)
    scores[0, 0] = 0
    x = t.randn(2 * m, h).bfloat16() * 3
    x[3::4] = 0
    y = sum(
        slots((x, ids, scores), (a[r * 2 : r * 2 + 2], b[r * 2 : r * 2 + 2]), r * 2, 1)
        for r in (0, 1)
    )
    for j in range(m * 2):
        for k in range(2):
            e = ids[j, k]
            if e < 0 or scores[j, k] == 0:
                assert not y[j, k].any()
                continue
            g, u = (a[e] @ x[j].float()).chunk(2)
            g = t.minimum(g, t.ones_like(g))
            ref = b[e] @ (g * g.sigmoid() * u.clip(-1, 1) * scores[j, k])
            t.testing.assert_close(ref, y[j, k], atol=2e-6, rtol=1e-5)
    shared = linear_pair(x, *weights[-1], 1)
    assert not (ordered(y) + shared)[3::4].any()
    assert not linear_pair(x, *weights[-1], 1, rounded=True).isnan().any()
    assert percentile([1, 2, 3, 4], 0.5) == 2.5 and percentile(range(20), 0.95) == 18.05
    print("PASS M4 H64 I32 2 simulated ranks, 4 routed + 1 shared")


if __name__ == "__main__":
    unit()
