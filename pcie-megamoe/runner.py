from common import IPC, C, V, check, dist, library_path, t
from packing import both


class Args(C.Structure):
    _fields_ = (
        [("peer", V * 8)]
        + [(k, C.c_int) for k in "H I W R K E M T P limit priority reserved ring small cut".split()]
        + [
            (k, V)
            for k in "x ids score out w1 s1 w2 s2 state idx queue count jobs hidden temp ts local".split()
        ]
        + [(k, C.c_int) for k in "ordered access percent lead burst pre swizzle fc2 serial".split()]
    )


class Mega:
    def __init__(self, w, shared, m, group, config, reuse=None, diag=False):
        self.s = s = w.s
        self.shared = shared
        self.cfg = config
        factor = config.get("bundle", 1)
        assert factor in (1, 2, 4) and (
            factor == 1
            or m <= 8
            and (config["pf"] == 2 or config.get("span"))
            and config["async_scale"]
        )
        self.physical = config["B"] * factor
        self.lib = library_path(config["library"] + ".so")
        check(self.lib.preload(V(t.cuda.current_stream().cuda_stream)))
        self.sender = self.lib
        if config.get("span") and m > 8:
            self.sender = library_path("./" + config.get("sender6", "phase") + ".so")
            check(self.sender.preload(V(t.cuda.current_stream().cuda_stream)))
        self.other = t.cuda.Stream(priority=-1)
        self.comm = t.cuda.Stream(priority=-1)
        self.args = a = Args()
        a.H = s.h
        a.I = s.i
        a.W = s.world
        a.R = dist.get_rank()
        a.K = s.k
        a.E = s.e // s.world
        a.M = m
        a.T = config["wave"]
        assert m % a.T == 0 and (a.T == m or m >= 2048)
        if config.get("span"):
            assert (
                m <= 256 and self.physical >= 16 and (config.get("short") or config.get("interval"))
            )
            a.lead = config["stripe"]
        if config.get("wide") or config.get("duo"):
            assert m >= 2048 and config["pf"] == 1 and config["serial"]
            a.lead = config["stripe"]
        a.serial = config.get("serial", 0)
        assert not a.serial or config["burst"] == 1
        a.small = config["groups"]
        a.cut = config["comm"]
        if config.get("interval"):
            assert (
                config["phased"]
                and (config["pf"] == 2 or config.get("span"))
                and config["async_scale"]
            )
            assert 0 < config["interval"] < config["P"]
            if not config.get("span"):
                check(self.lib.load_interval(V(t.cuda.current_stream().cuda_stream)))
            a.small = config["interval"]
        a.ring = 7 if config.get("phased") else 4 if m >= 2048 else 5 if config["early"] else 1
        a.reserved = config["comm"] if config["early"] or config.get("phased") else 0
        a.P = config["P"]
        a.limit = s.limit
        a.priority = config["priority"]
        assert config["swizzle"] > 0 and a.P in ((1,) if m <= 8 or m >= 2048 else (4, 8))
        assert config["B"] in ((8,) if m <= 8 else (64,) if m >= 2048 else (16, 32, 64))
        if config.get("short"):
            assert m <= 8 and not config["early"] and config["comm"] <= config["blocks"]
            a.ring = config["ret"]
            a.reserved = 0
        assert m > 8 or config.get("short") or a.reserved and config["blocks"] >= a.reserved
        assert not (config["pre"] and a.reserved and a.ring != 7)
        for field in "ordered access percent burst pre swizzle fc2 serial".split():
            setattr(a, field, config[field])
        self.residency = (
            self.lib.occupancy(self.physical, int(m <= 8))
            if config.get("span")
            else self.lib.residency(self.physical)
            if config.get("interval")
            else self.lib.occupancy(self.physical, int(m >= 2048))
        )
        sm = t.cuda.get_device_properties(a.R).multi_processor_count
        assert (
            0
            < config["blocks"]
            + a.reserved
            + (a.cut + (0 if a.serial else a.small) if m >= 2048 else 0)
            < self.residency * sm
        ), (self.residency, config)
        n = s.world * a.T
        slots = n * s.k
        size = 512 + 8 * slots + n * (s.h + s.h // 32) + (s.world if a.pre else s.k) * a.T * s.h * 2
        self.ipc = IPC(size * 2 + (s.world * m * s.h * 2 if m >= 2048 else 0), group)
        for j, p in enumerate(self.ipc.peers):
            a.peer[j] = p.value
        self.packs = both(w.w) if reuse is None else reuse
        a.w1, a.s1, a.w2, a.s2 = [z.data_ptr() for z in self.packs]
        self.pool = {}

        def reserve(name, shape, dtype=t.int):
            z = self.pool[name] = t.zeros(shape, dtype=dtype, device="cuda")
            setattr(a, name, z.data_ptr())

        reserve("out", (m, s.h), t.bfloat16)
        reserve("state", 16)
        reserve("idx", a.E * n)
        reserve(
            "jobs",
            (slots * (3 if factor > 1 or config.get("micro") or config.get("short") else 1), 4),
        )
        reserve(
            "queue",
            slots * (8 if factor > 1 or config.get("micro") or config.get("short") else 4) + a.E,
        )
        reserve("count", (s.world * m, s.k))
        reserve("hidden", (slots, s.i + (s.i // 32 + 15) // 16 * 16), t.uint8)
        reserve("local", (a.M, s.h + s.h // 32 + 8), t.uint8)
        reserve("temp", (slots * (2 if m >= 2048 else 1), s.h), t.bfloat16)
        if diag:
            reserve("ts", 8, t.int64)
        t.cuda.synchronize()
        dist.barrier(group)

    def __call__(self, x, ids, score):
        a = self.args
        cfg = self.cfg
        a.x = x.data_ptr()
        a.ids = ids.data_ptr()
        a.score = score.data_ptr()
        cur = t.cuda.current_stream()
        # The previous call joined both streams. Reset local grid barriers
        # before the next fork. Leave peer epochs and acknowledgements intact.
        self.pool["state"][2:12].zero_()
        self.other.wait_stream(cur)
        if 8 < a.M < 2048:
            self.comm.wait_stream(cur)
        if not cfg["after"] and not cfg.get("late"):
            with t.cuda.stream(self.other):
                sh = self.shared(x)
        if cfg.get("phased"):
            # Phase p+1 may overlap compute p. Every wait is a graph edge,
            # with no persistent cross-stream producer/consumer wait cycle.
            for p in range(a.P):
                a.cut = p
                check(self.sender.dispatch_part(C.byref(a), cfg["comm"], V(self.comm.cuda_stream)))
                if cfg.get("interval") and p not in (a.small - 1, a.P - 1):
                    continue
                cur.wait_stream(self.comm)
                compute = (
                    self.lib.compute_interval if cfg.get("interval") else self.lib.compute_part
                )
                check(compute(C.byref(a), cfg["blocks"], self.physical, V(cur.cuda_stream)))
        else:
            check(
                self.lib.launch(
                    C.byref(a),
                    cfg["blocks"],
                    cfg["comm"],
                    self.physical,
                    V(cur.cuda_stream),
                    V(self.comm.cuda_stream),
                )
            )
        if cfg["after"] or cfg.get("late"):
            if cfg["after"]:
                self.other.wait_stream(self.comm)
            with t.cuda.stream(self.other):
                sh = self.shared(x)
        if 8 < a.M < 2048:
            cur.wait_stream(self.comm)
        if a.ts:
            self.lib.stamp(V(a.ts), V(self.other.cuda_stream))
        cur.wait_stream(self.other)
        y = self.pool["out"]
        return y, sh, y + sh

    def audit(self, ids, local):
        a = self.args
        counts = self.pool["count"].view(-1, a.W, a.T, a.K).transpose(0, 1).reshape_as(ids)
        return t.equal(counts, ((ids >= a.R * a.E) & (ids < (a.R + 1) * a.E)).int())

    def close(self):
        self.ipc.close()
