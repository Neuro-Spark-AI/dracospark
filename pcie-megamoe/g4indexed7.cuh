#include "pipe6.cuh"
#include <cuda/atomic>
using Atomic = cuda::atomic_ref<int, cuda::thread_scope_device>;
struct State {
  int producer, consumer, barD, barC;
  int retired, arrived, epibar;
  int chunks, fc1_next, fc2_next, tail, txbar, phase_done, returned;
};
struct Box {
  int ready[8][8], result[8], consumed[8];
};
struct Job {
  int e, start, n, done;
};
// A bundle carries independent <=8-row MMA fragments of one expert through
// the same K pipeline. The header stores the shared N-tile completion count.
// Each fragment has its own start, extent and entry in the FC2 ready queue.
struct Fragment8 {
  int start, n;
};
struct Args {
  u8 *peer[8];
  int H, I, W, R, K, E, M, T, P, limit, priority, reserved, ring, small, cut;
  const bf *x;
  const int *ids;
  const float *score;
  bf *out;
  Matrix w1, w2;
  State *s;
  int *list, *queue, *count;
  Job *jobs;
  u8 *hidden;
  bf *temp;
  unsigned long long *ts;
  u8 *local;
  int ordered, access, percent, lead, burst;
  int pre, swizzle, fc2, serial;
};
D unsigned long long timer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
D void mark(const Args &a, int step) {
  if (a.ts && !(threadIdx.x | blockIdx.x)) a.ts[step] = timer();
}
D void signal(int *p, int v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
D int read(int *p) {
  int v;
  asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
D void wait(int *p, int v) {
  while (read(p) < v) __nanosleep(32);
}
D void grid(int *bar, int width) {
  __syncthreads();
  if (!threadIdx.x) {
    Atomic g(*bar);
    int done = (g.fetch_add(1, cuda::memory_order_acq_rel) / width + 1) * width;
    while (g.load(cuda::memory_order_acquire) < done) __nanosleep(32);
  }
  __syncthreads();
}
struct View {
  Box *box;
  int *id;
  float *score;
  u8 *act;
  bf *ret;
  D View(const Args &a, int r, int gen) {
    int n = a.W * a.T, slots = n * a.K, rows = a.pre ? a.W : a.K;
    size_t bytes = 512 + slots * 8 + size_t(n) * (a.H + a.H / 32) + size_t(rows) * a.T * a.H * 2;
    auto base = a.peer[r] + (gen & 1) * bytes;
    box = (Box *)base;
    id = (int *)(base + 512);
    score = (float *)(id + slots);
    act = (u8 *)(score + slots);
    ret = (bf *)(act + n * (a.H + a.H / 32));
  }
};
D int compute_width(const Args &a) {
  return gridDim.x - a.reserved - (a.M >= 2048 ? a.cut + (a.serial ? 0 : a.small) : 0);
}
D bf *contribution(const Args &a, int dst, int w) {
  int rows = a.W * a.T;
  size_t bytes = 512 + rows * a.K * 8 + size_t(rows) * (a.H + a.H / 32) + size_t(rows) * a.H * 2;
  return (bf *)(a.peer[dst] + 2 * bytes) + w * a.T * a.H;
}
D int start_epoch(int *p) {
  __shared__ int ep;
  if (threadIdx.x == 0) ep = *p + 1;
  __syncthreads();
  return ep;
}
D bf *temporary(const Args &a, int gen) {
  return a.temp + (a.ring == 4 && (gen & 1) ? a.W * a.K * a.T * a.H : 0);
}
// Bit-interleaved split or a larger first phase, fixed for every replay.
D int phase_of(const Args &a, int e) {
  if (a.P == 1) return 0;
  if (a.lead == 0) return e & (a.P - 1);
  if (a.lead > 4) return (e & 7) >= a.lead;
  if (a.lead > 0) return (e & 3) >= a.lead;
  return (e * 4 / a.E) >= -a.lead;
}
// Every step is a permutation. A non-contiguous rank order spreads
// cross-socket pairs over steps. PHB-only EP4 can rotate or use XOR.
D int move6(int R, int z, int W, int mode) {
  if (mode == 1) return R ^ (z & (W - 1));
  if (W == 8 && mode == 2) {
    // rank order [0,1,4,2,5,6,3,7], inverse [0,1,3,6,2,4,5,7]
    int i = (0x75426310u >> (4 * R)) & 7;
    return (0x73652410u >> (4 * ((i + z) & 7))) & 7;
  }
  return (R + z) & (W - 1);
}
D void publish(const Args &a, int gen, int w, int phase, int *bar, int b, int width) {
  int t = threadIdx.x;
  int M = a.T, H = a.H, K = a.K, R = a.R, W = a.W, E = a.E;
  View here(a, R, gen);
  if (!phase) {
    if (!b && t < W && gen > 2) wait(&here.box->consumed[t], gen - 2);
    if (gen > 2) grid(bar, width);
  }

  int stride = H + H / 32;
  if (!phase) {
    // The first two CTAs each carry one warp per destination. Overlap with local quantization.
    if (b < 2 && (!a.serial || a.M < 2048)) {
      int dst = 4 * b + t / 32;
      if (dst < W) {
        View p(a, dst, gen);
        for (int j = t % 32; j < M * K; j += 32) {
          p.id[R * M * K + j] = a.ids[w * M * K + j];
          p.score[R * M * K + j] = a.score[w * M * K + j];
        }
      }
    }
    if (a.M < 2048)
      for (int i = b * 128 + t; i < M * (H / 4); i += width * 128) {
        int m = i / (H / 4);
        quant_input(a.x + (w * M + m) * H, a.local + m * stride, H, i % (H / 4));
      }
    grid(bar, width);
  }
  int cols = (stride + 4095) / 4096;
  // Quantize once. Record the phase of the first delivery to each peer.
  int teams = a.percent, team = b % teams, first = b / teams, step = 1 + (width - 1 - team) / teams;
  for (int z = 1; z <= W / teams; z++) {
    if (a.M >= 2048 && a.serial) {
      int dst = R ^ ((z % (W / teams)) + team * (W / teams));
      View p(a, dst, gen);
      for (int i = first * 128 + t; i < M * K && t < 128; i += step * 128) {
        p.id[R * M * K + i] = a.ids[w * M * K + i];
        p.score[R * M * K + i] = a.score[w * M * K + i];
      }
    }
    for (int j = first; j < M * cols; j += step) {
      int m = j / cols, off = (j % cols) * 4096 + 16 * t;
      if (off >= stride) continue;
      auto ptr = a.local + (w * M + m) * stride + off;
      int dest = 0, prior = 0;
      if (a.M >= 2048)
        dest = a.local[a.M * stride + w * M + m];
      else
        for (int i = 0; i < K; i++) {
          int e = a.ids[(w * M + m) * K + i];
          if (e < 0) continue;
          int p = phase_of(a, e % E), bit = 1 << (e / E);
          if (p == phase) dest |= bit;
          if (p < phase) prior |= bit;
        }
      for (int i = z; i < min(W + 1, z + a.burst); i++) {
        int dst = R ^ ((i % (W / teams)) + team * (W / teams));
        if ((dest & ~prior) & (1 << dst))
          *(uint4 *)(View(a, dst, gen).act + (R * M + m) * stride + off) = *(uint4 *)ptr;
      }
    }
    grid(bar, width);
  }
  if (!b && t < W) {
    __threadfence_system();
    signal(&View(a, t, gen).box->ready[phase][R], gen);
  }
}
template <int B>
D void index_jobs(const Args &a, View loc, int gen) {
  int t = threadIdx.x, l = t % 32, width = compute_width(a);
  if (!blockIdx.x) {
    if (t < a.W) wait(&loc.box->ready[0][t], gen);
    if (!t) {
      a.s->chunks = 0;
      a.s->fc1_next = 0;
      a.s->fc2_next = 0;
      a.s->tail = 0;
    }
  }
  int rows = a.W * a.T, n = rows * a.K;
  int *counts = a.queue + 2 * n;
  if (blockIdx.x == 0 && t < a.E) counts[t] = 0;
  grid(&a.s->barC, width);
  mark(a, 1);
#ifdef PACK_MASKS
  // Keep both generations separate. The consumer may be retiring g-1
  // while the indexer prepares g. This range excludes queues and counts.
  for (int m = blockIdx.x * blockDim.x + t; m < rows; m += blockDim.x * width) {
    int bits = 0;
    for (int k = 0; k < a.K; k++) {
      int e = loc.id[m * a.K + k] - a.R * a.E;
      if ((unsigned)e < a.E) {
        bits |= 1 << k;
        int j = atomicAdd(counts + e, 1);
        a.list[e * rows + j] = m * a.K + k;
      }
    }
    a.queue[n + (gen & 1) * rows + m] = bits;
  }
#endif
  grid(&a.s->barC, width);
  for (int e = 4 * blockIdx.x + t / 32; e < a.E && t < 128; e += width * 4) {
    int size = counts[e];
    if (!size) continue;
    int pos = 0, p = phase_of(a, e);
    for (int i = l; i < a.E; i += 32) {
      int peer = counts[i], q = phase_of(a, i);
      if (q < p || (q == p && (a.ordered == 2 ? i < e : (peer > size || (peer == size && i < e)))))
        pos += (peer + B - 1) / B;
    }
    pos = __reduce_add_sync(0xffffffff, pos);
    int chunks = (size + B - 1) / B;
    if (!l) atomicMax(&a.s->chunks, pos + chunks);
    for (int k = l; k < chunks; k += 32) {
      a.jobs[pos + k] = {e, e * rows + k * B, min(B, size - k * B), 0};
#ifdef PACK_EIGHT
      auto frag = (Fragment8 *)(a.jobs + n) + (pos + k) * (B / 8);
#pragma unroll
      for (int i = 0; i < B / 8; i++)
        frag[i] = {e * rows + k * B + 8 * i, max(0, min(8, size - k * B - i * 8))};
#endif
      int r = k % a.swizzle;
      a.queue[3 * n + pos + k] = r * 256 + min(a.swizzle, chunks - k + r);
    }
  }
  grid(&a.s->barC, width);
}
template <int B, bool staged = false>
D void process(const Args &a, View loc, int gen, int w, Scratch<B> &sm) {
  int t = threadIdx.x, H = a.H, I = a.I, K = a.K;
  int L = I / 32, N = H / 64;
  __shared__ int task;
  int end = a.s->chunks;
  // A consumer may reserve an FC2 tile as soon as its chunk is published.
  // Publication is release-ordered after the last FC1 tile for that chunk.
  while (true) {
    if (t == 0) {
      int ticket = -1;
      if (a.priority && int(blockIdx.x) < a.fc2) {
        int k = atomicAdd(&a.s->fc2_next, 0);
        while (k < Atomic(a.s->tail).load(cuda::memory_order_acquire) * N) {
          int prev = atomicCAS(&a.s->fc2_next, k, k + 1);
          if (prev == k) {
            ticket = k;
            break;
          }
          break;
        }
      }
      if (ticket < 0) {
        int i = atomicAdd(&a.s->fc1_next, 1);
        if (i < end * L)
          ticket = -(i + 2);
        else
          ticket = atomicAdd(&a.s->fc2_next, 1);
      }
      task = ticket;
    }
    __syncthreads();
    int job = task;
    if (job >= end * N) break;
    if (job < 0) {
      int id = (-job - 2) / L, col = (-job - 2) % L;
      if (a.swizzle > 1) {
        int info = a.queue[3 * a.W * a.T * K + id], span = info & 255, r = info >> 8;
        int v = r * L + col;
        id += v % span - r;
        col = v / span;
      }
      Job &j = a.jobs[id];
      Chunk c{j.e, j.n, a.list + j.start};
      // Only a chunk in an as-yet undelivered phase waits. Other CTAs
      // can still take FC2 tiles from the ready queue.
      if (!staged && a.P > 1) {
        int phase = phase_of(a, j.e);
        if (phase && t < a.W) wait(&loc.box->ready[phase][t], gen);
        __syncthreads();
      }
      dot<B>(sm, a.w1, j.e * L + col, H, loc.act, c, K);
      activate(sm, c, col, I, a.limit, loc.score, a.hidden);
      __syncthreads();
      if (!t && Atomic(j.done).fetch_add(1, cuda::memory_order_acq_rel) == L - 1) {
        int q = atomicAdd(&a.s->tail, 1);
        if (a.ts && q == end - 1) a.ts[5] = timer();
#ifdef PACK_EIGHT
        int n = a.W * a.T * K;
        auto frag = (Fragment8 *)(a.jobs + n) + id * (B / 8);
#pragma unroll
        for (int i = 0; i < B / 8; i++)
          a.queue[4 * n + q * (B / 8) + i] = frag[i].n ? 1 + id * (B / 8) + i : 0;
#endif
        Atomic(a.queue[q]).store(id + 1, cuda::memory_order_release);
      }
    } else {
      int q = job / N, col = job % N;
      int id;
      while (!(id = Atomic(a.queue[q]).load(cuda::memory_order_acquire))) __nanosleep(64);
      Job &j = a.jobs[id - 1];
      Chunk c{j.e, j.n, a.list + j.start};
#ifdef PACK_EIGHT
      int n = a.W * a.T * K;
      auto frag = (Fragment8 *)(a.jobs + n);
      int first = a.queue[4 * n + q * (B / 8)] - 1;
      c.ids = a.list + frag[first].start;
      c.n = frag[first].n;
#pragma unroll
      for (int i = 1; i < B / 8; i++) {
        int fid = a.queue[4 * n + q * (B / 8) + i];
        if (fid) c.n += frag[fid - 1].n;
      }
#endif
      dot<B>(sm, a.w2, c.e * N + col, I, a.hidden, c, 1);
      int f = (t % 8) * 8;
#pragma unroll
      for (int first = 0; first < B; first += 16) {
        int r = t / 8 + first;
        if (r < c.n && r < B) {
          int i = c.ids[r], dst = i / (a.T * K), slot = i % (a.T * K);
          bf *y = !a.pre && a.ring < 2 ? View(a, dst, gen).ret + slot * H
                                       : temporary(a, gen) + size_t(i) * H;
          *(uint4 *)(y + col * 64 + f) = extract(sm, r, f);
          if (!col && !f) atomicAdd(a.count + w * a.W * a.T * K + i, 1);
        }
      }
      if (a.reserved && (!staged || a.M <= 8)) {
        __syncthreads();
        if (!t) Atomic(j.done).fetch_add(1, cuda::memory_order_acq_rel);
      }
    }
    __syncthreads();
  }
  grid(&a.s->barC, compute_width(a));
  for (int i = blockIdx.x * 128 + t; i < end; i += 128 * (compute_width(a))) a.queue[i] = 0;
  // Next index barrier or combine barrier covers queue clearing.
}
// FC2 epilogue. Only complete rows of the current epoch are visible here.
// Load each locally owned BF16 slot in source order, accumulate in FP32,
// convert once and issue exactly one contiguous partial row per source and rank.
D void epilogue(const Args &a, View loc, int gen, int w, int b, int width, int *bar) {
  int t = threadIdx.x, H = a.H, K = a.K, T = a.T, R = a.R;
  if (a.reserved) {
    if (!b && !t)
      while (Atomic(a.s->returned).load(cuda::memory_order_acquire) < gen) __nanosleep(32);
    if (!b) __syncthreads();
  }
  if (a.pre && a.ring != 7) {
#ifdef PACK_MASKS
    int rows = T * a.W, cols = (H + 2047) / 2048;
    int *mask = a.queue + rows * (K + (gen & 1));
    // Consecutive 256-thread CTAs stream 4 KiB each. Only the local
    // slots are read, in ascending original order, including zero scores.
    int teams = a.percent, team = b % teams, first = b / teams,
        step = 1 + (width - 1 - team) / teams;
    for (int z = 1; z <= a.W / teams; z++) {
      int dst = R ^ ((z % (a.W / teams)) + team * (a.W / teams));
      bf *ret = contribution(a, dst, w) + size_t(R) * a.M * H;
      for (int k = first; k < T * cols; k += step) {
        int m = k / cols, off = k % cols * 2048 + 8 * t;
        int row = m + T * dst, bits = mask[row];
        if (!bits || off >= H) continue;
        auto src = temporary(a, gen) + size_t(row * K) * H + off;
        float sum[8] = {};
        while (bits) {
          int slot = __ffs(bits) - 1;
          uint4 x = *(uint4 *)(src + slot * H);
#pragma unroll
          for (int i = 0; i < 8; i++) sum[i] += float(((bf *)&x)[i]);
          bits &= bits - 1;
        }
        uint4 y;
#pragma unroll
        for (int i = 0; i < 4; i++)
          ((__nv_bfloat162 *)&y)[i] = __floats2bfloat162_rn(sum[2 * i], sum[2 * i + 1]);
        *(uint4 *)(ret + m * H + off) = y;
      }
      grid(bar, width);
    }
  }
#else
    int steps = a.W;
    for (int z = 1; z <= steps; z++) {
      int num = T * a.W / steps;
      for (int k = b * 128 + t; k < num * (H / 8) && t < 128; k += (width) * 128) {
        int m = k / (H / 8) + T * ((R + z) % a.W), off = k % (H / 8) * 8;
        float sum[8] = {};
        bool hit = false;
        for (int i = 0; i < K; i++) {
          int e = loc.id[m * K + i];
          if (e >= 0 && e / a.E == R) {
            hit = true;
            uint4 x = *(uint4 *)(temporary(a, gen) + (m * K + i) * H + off);
#pragma unroll
            for (int j = 0; j < 8; j++) sum[j] += float(((bf *)&x)[j]);
          }
        }
        if (hit) {
          uint4 x;
#pragma unroll
          for (int j = 0; j < 8; j++) ((bf *)&x)[j] = bf(sum[j]);
          bf *out = a.M >= 2048 ? contribution(a, m / T, w) + R * a.M * H
                                : View(a, m / T, gen).ret + R * T * H;
          *(uint4 *)(out + (m % T) * H + off) = x;
        }
      }
      grid(bar, width);
    }
  }
#endif
  if (a.ts && !(b | t)) a.ts[6] = timer();
  if (!b && t < a.W) {
    __threadfence_system();
    signal(&View(a, t, gen).box->result[R], gen);
    wait(&loc.box->result[t], gen);
  }
  grid(bar, width);
  if (a.M < 2048)
    for (int k = b * 128 + t; k < T * (H / 8); k += (width) * 128) {
      int m = k / (H / 8), off = k % (H / 8) * 8;
      float sum[8] = {};
      int mask = 0;
      for (int i = 0; i < K; i++) {
        int e = a.ids[(w * T + m) * K + i];
        if (e < 0) continue;
        int rank = e / a.E;
        if (a.pre && (mask & (1 << rank))) continue;
        mask |= 1 << rank;
        int idx = a.pre ? rank * T + m : m * K + i;
        uint4 x = *(uint4 *)(loc.ret + idx * H + off);
#pragma unroll
        for (int j = 0; j < 8; j++) sum[j] += float(((bf *)&x)[j]);
      }
      uint4 x;
#pragma unroll
      for (int j = 0; j < 8; j++) ((bf *)&x)[j] = bf(sum[j]);
      *(uint4 *)(a.out + (w * T + m) * H + off) = x;
    }
  grid(bar, width);
  if (!b && t < a.W) signal(&View(a, t, gen).box->consumed[R], gen);
}
// A prefix of jobs can be sent before the rest of FC2 drains. Only the
// return group waits for job publication. Compute owns all math counters.

template <int B>
D void early(const Args &a, int g, int b) {
  int t = threadIdx.x, T = a.T, K = a.K, H = a.H, W = a.W, R = a.R;
  int cols = (H + 1023) / 1024;
  if (!b && !t)
    while (Atomic(a.s->phase_done).load(cuda::memory_order_acquire) < g * a.P) __nanosleep(48);
  grid(&a.s->txbar, a.reserved);
  int end = a.s->chunks;
  int stride = max(1, (end * a.percent + 99) / 100);
  int *group = a.queue + W * T * K;
  for (int i = b * 128 + t; i < W * T * K; i += 128 * a.reserved) group[i] = -1;
  grid(&a.s->txbar, a.reserved);
  for (int i = b * 128 + t; i < end * B; i += 128 * a.reserved) {
    Job j = a.jobs[i / B];
    if (i % B < j.n) group[a.list[j.start + i % B]] = i / B / stride;
  }
  View self(a, R, g);
  for (int base = 0; base < end; base += stride) {
    int size = min(stride, end - base);
    for (int j = b * 128 + t; j < size; j += 128 * a.reserved) {
      int want = a.I / 32 + H / 64;
      while (Atomic(a.jobs[base + j].done).load(cuda::memory_order_acquire) < want)
        __nanosleep(128);
    }
    grid(&a.s->txbar, a.reserved);
    for (int z = 1; z <= W; z++) {
      int dst = (R + z) % W;
      View peer(a, dst, g);
      for (int k = b; k < T * K * cols; k += a.reserved) {
        int idx = k / cols, off = k % cols * 1024 + 8 * t, i = dst * T * K + idx;
        if (off < H && group[i] == base / stride)
          *(uint4 *)(peer.ret + idx * H + off) = *(uint4 *)(a.temp + i * H + off);
      }
      grid(&a.s->txbar, a.reserved);
    }
  }
  if (!b && !t) Atomic(a.s->returned).store(g, cuda::memory_order_release);
}
template <int B>
__global__ void persistent(const __grid_constant__ Args a) {
  if (!a.M) return;
  __shared__ Scratch<B> sm;
  int g = start_epoch(&a.s->consumer);
  int width = compute_width(a);
  mark(a, 0);
  if (blockIdx.x < a.reserved) publish(a, g, 0, 0, &a.s->barD, blockIdx.x, a.reserved);
  if (blockIdx.x >= width) {
    early<B>(a, g, blockIdx.x - width);
    return;
  }
  mark(a, 2);
  for (int i = blockIdx.x * 128 + threadIdx.x; i < a.W * a.T * a.K; i += 128 * width)
    a.count[i] = 0;
  View loc(a, a.R, g);
  index_jobs<B>(a, loc, g);
  if (!(threadIdx.x | blockIdx.x)) Atomic(a.s->phase_done).store(g, cuda::memory_order_release);
  process<B>(a, loc, g, 0, sm);
  mark(a, 3);
  epilogue(a, loc, g, 0, blockIdx.x, width, &a.s->barC);
  if (!(threadIdx.x | blockIdx.x)) a.s->consumer = g;
  mark(a, 4);
}
__global__ void dispatch(const __grid_constant__ Args a) {
  if (!a.M) return;
  int g = start_epoch(&a.s->producer);
  for (int w = 0; w < a.M / a.T; w++, g++) {
    for (int p = 0; p < a.P; p++) publish(a, g, w, p, &a.s->barD, blockIdx.x, gridDim.x);
  }
  if (!(threadIdx.x | blockIdx.x)) a.s->producer = g - 1;
  mark(a, 2);
}
template <int B, bool large>
__global__ void grouped(const __grid_constant__ Args a) {
  if (!a.M) return;
  __shared__ Scratch<B> sm;
  int width = compute_width(a);
  int g = start_epoch(&a.s->consumer);
  mark(a, 0);
  if constexpr (large) {
    if (a.serial && blockIdx.x >= width) {
      // A single bounded PCIe pool alternates the transfer for w+1
      // and the FC2 epilogue for w. Neither blocks the grouped scheduler.
      int b = blockIdx.x - width, waves = a.M / a.T;
      for (int w = 0; w <= waves; w++) {
        if (w < waves) {
          publish(a, g + w, w, 0, &a.s->barD, b, a.cut);
          if (w == waves - 1 && a.ts && !(b | threadIdx.x)) a.ts[2] = timer();
        }
        if (w) {
          int ep = g + w - 1;
          if (!threadIdx.x)
            while (Atomic(a.s->arrived).load(cuda::memory_order_acquire) < ep) __nanosleep(48);
          __syncthreads();
          epilogue(a, View(a, a.R, ep), ep, w - 1, b, a.cut, &a.s->barD);
        }
      }
      return;
    }
    if (blockIdx.x >= width + a.cut) {
      int b = blockIdx.x - width - a.cut;
      for (int w = 0; w < a.M / a.T; w++, g++) {
        if (!threadIdx.x)
          while (Atomic(a.s->arrived).load(cuda::memory_order_acquire) < g) __nanosleep(64);
        __syncthreads();
        epilogue(a, View(a, a.R, g), g, w, b, a.small, &a.s->epibar);
      }
      return;
    }
    if (blockIdx.x >= width) {
      for (int w = 0; w < a.M / a.T; w++, g++)
        publish(a, g, w, 0, &a.s->barD, blockIdx.x - width, a.cut);
      if (a.ts && blockIdx.x == width && !threadIdx.x) a.ts[2] = timer();
      return;
    }
  }
  if (blockIdx.x >= width) {
    early<B>(a, g, blockIdx.x - width);
    return;
  }
  for (int w = 0; w < a.M / a.T; w++, g++) {
    View loc(a, a.R, g);
    int slots = a.W * a.T * a.K;
    for (int i = blockIdx.x * 128 + threadIdx.x; i < slots; i += 128 * width)
      a.count[w * slots + i] = 0;
    index_jobs<B>(a, loc, g);
    if (a.reserved && !(threadIdx.x | blockIdx.x))
      Atomic(a.s->phase_done).store(g * a.P, cuda::memory_order_release);
    process<B>(a, loc, g, w, sm);
    mark(a, 3);
    if constexpr (large) {
      if (!(threadIdx.x | blockIdx.x)) Atomic(a.s->arrived).store(g, cuda::memory_order_release);
    } else {
      epilogue(a, loc, g, w, blockIdx.x, width, &a.s->barC);
      mark(a, 4);
    }
  }
  if (!(threadIdx.x | blockIdx.x)) a.s->consumer = g - 1;
}
// The three large-M launches have no circular inter-stream dependencies.
// Quantize once, use one bounded grid for the three concurrent wave roles,
// then sum the globally visible BF16 partials on each original source.
__global__ void prepare(const __grid_constant__ Args a) {
  int H = a.H, stride = H + H / 32;
  for (int k = blockIdx.x * 128 + threadIdx.x; k < a.M * (H / 4); k += gridDim.x * 128) {
    int m = k / (H / 4);
    quant_input(a.x + m * H, a.local + m * stride, H, k % (H / 4));
    if (k % (H / 4) == 0) {
      int mask = 0;
      for (int i = 0; i < a.K; i++) {
        int e = a.ids[m * a.K + i];
        if (e >= 0) mask |= 1 << (e / a.E);
      }
      a.local[a.M * stride + m] = mask;
    }
  }
}
__global__ void reduce_source(const __grid_constant__ Args a) {
  int H = a.H;
  for (int k = blockIdx.x * 128 + threadIdx.x; k < a.M * (H / 8); k += gridDim.x * 128) {
    int m = k / (H / 8), off = k % (H / 8) * 8, mask = 0;
    float sum[8] = {};
    for (int i = 0; i < a.K; i++) {
      int e = a.ids[m * a.K + i];
      if (e < 0) continue;
      int owner = e / a.E;
      if (mask & (1 << owner)) continue;
      mask |= 1 << owner;
      uint4 x = *(uint4 *)(contribution(a, a.R, 0) + (owner * a.M + m) * H + off);
#pragma unroll
      for (int j = 0; j < 8; j++) sum[j] += float(((bf *)&x)[j]);
    }
    uint4 x;
#pragma unroll
    for (int j = 0; j < 8; j++) ((bf *)&x)[j] = bf(sum[j]);
    *(uint4 *)(a.out + m * H + off) = x;
  }
  mark(a, 4);
}
template <int B>
int submit(Args *a, int blocks, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks + a->reserved);
  cfg.blockDim = dim3(128);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  if (a->access) {
    attr.id = cudaLaunchAttributeAccessPolicyWindow;
    size_t len = size_t(a->H) * a->I * a->E;
    size_t bytes = min(len, size_t(a->access) * 1024 * 1024);
    attr.val.accessPolicyWindow = {const_cast<u8 *>(a->w1.a), bytes, 1.0f,
                                   cudaAccessPropertyPersisting, cudaAccessPropertyNormal};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
#ifdef PACK_EIGHT
  return cudaLaunchKernelEx(&cfg, persistent<B>, *a);
#else
  if constexpr (B == 8)
    return cudaLaunchKernelEx(&cfg, persistent<B>, *a);
  else {
    if constexpr (B == 64)
      if (a->M >= 2048) return cudaLaunchKernelEx(&cfg, grouped<64, true>, *a);
    return cudaLaunchKernelEx(&cfg, grouped<B, false>, *a);
  }
#endif
}
#ifndef SPECIAL_PROGRAM
extern "C" int launch(Args *a, int blocks, int comm, int B, cudaStream_t calc, cudaStream_t disp) {
#ifdef PACK_EIGHT
  if (a->M > 8) return 1;
  return B == 16 ? submit<16>(a, blocks, calc) : submit<32>(a, blocks, calc);
#else
  if (a->M >= 2048) {
    prepare<<<blocks * 4, 128, 0, calc>>>(*a);
    int e = submit<64>(a, blocks + a->cut + (a->serial ? 0 : a->small), calc);
    if (e) return e;
    reduce_source<<<blocks * 4, 128, 0, calc>>>(*a);
    return cudaGetLastError();
  }
  if (a->M > 8) dispatch<<<comm, 128, 0, disp>>>(*a);

  if (B == 64) return submit<64>(a, blocks, calc);
  if (B == 8) return submit<8>(a, blocks, calc);
  if (B == 16) return submit<16>(a, blocks, calc);
  if (B == 32) return submit<32>(a, blocks, calc);
  return 1;
#endif
}
extern "C" int occupancy(int b, int fused) {
  int n = 0;
#ifdef PACK_EIGHT
  if (b == 16) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, persistent<16>, 128, 0);
  if (b == 32) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, persistent<32>, 128, 0);
#else
  if (b == 8) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, persistent<8>, 128, 0);
  if (b == 16) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, grouped<16, false>, 128, 0);
  if (b == 32) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, grouped<32, false>, 128, 0);
  if (b == 64)
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &n, fused ? grouped<64, true> : grouped<64, false>, 128, 0);
#endif
  return n;
}
#endif
__global__ void timestamp(unsigned long long *z) { z[7] = timer(); }
extern "C" void stamp(unsigned long long *z, cudaStream_t s) { timestamp<<<1, 1, 0, s>>>(z); }

// Force module, parameter space and entry-point initialization before any
// long-lived launch can wait for work from another stream.
#ifndef SPECIAL_PROGRAM
extern "C" int preload(cudaStream_t s) {
  Args a{};
#ifdef PACK_EIGHT
  persistent<16><<<1, 128, 0, s>>>(a);
  persistent<32><<<1, 128, 0, s>>>(a);
#else
  dispatch<<<1, 128, 0, s>>>(a);

  grouped<64, true><<<1, 128, 0, s>>>(a);
  grouped<16, false><<<1, 128, 0, s>>>(a);
  grouped<32, false><<<1, 128, 0, s>>>(a);
  grouped<64, false><<<1, 128, 0, s>>>(a);
  persistent<8><<<1, 128, 0, s>>>(a);
#endif
  return cudaStreamSynchronize(s);
}
#endif
