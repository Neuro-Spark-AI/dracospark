import ctypes as C
import os
import pathlib
from datetime import timedelta

import torch as t
import torch.distributed as dist

V = C.c_void_p


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA error {rc}")


def init(backend="gloo"):
    r = int(os.environ["LOCAL_RANK"])
    t.cuda.set_device(r)
    t.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(backend, timeout=timedelta(seconds=360))
    return r, dist.get_world_size()


def gather(item, group=None):
    buf = [None] * dist.get_world_size()
    dist.all_gather_object(buf, item, group=group)
    return buf


def library_path(name):
    return C.CDLL(str(pathlib.Path(__file__).resolve().with_name(pathlib.Path(name).name)))


class IPC:
    def __init__(self, size, group=None):
        self.lib = L = library_path("probe.so")
        p = V()
        check(L.alloc(C.byref(p), C.c_size_t(size)))
        t.cuda.synchronize()
        h = C.create_string_buffer(64)
        check(L.handle(h, p))
        self.rank = dist.get_rank()
        self.peers = []
        for i, a in enumerate(gather(h.raw, group)):
            q = V()
            if i == self.rank:
                q = p
            else:
                check(L.openmem(C.byref(q), a))
            self.peers.append(q)
        self.local = p
        self.group = group

    def close(self):
        t.cuda.synchronize()
        dist.barrier(self.group)
        for i, p in enumerate(self.peers):
            if i != self.rank:
                check(self.lib.closemem(p))
        dist.barrier(self.group)
        check(self.lib.release(self.local))
