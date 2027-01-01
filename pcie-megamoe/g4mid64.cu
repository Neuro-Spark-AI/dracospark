// Each dispatch stage has a disjoint set of experts. Accumulate jobs from
// adjacent stages into one FC1 queue, and one ready queue in each interval.
// The return CTAs drain the preceding interval, then the remaining rows.
// Send a reduced row as soon as its final contributing phase retires.
#define SPECIAL_PROGRAM 1
#include "tiers.cuh"

__global__ void phased_dispatch(const __grid_constant__ Args a) {
  if (!a.M) return;
  int g = start_epoch(&a.s->producer);
  int b = blockIdx.x, t = threadIdx.x, W = a.W, H = a.H, R = a.R, M = a.M, K = a.K;
  int width = gridDim.x, stride = H + H / 32;
  View loc(a, R, g);
  u8 *masks = a.local + M * stride;
  if (!a.cut) {
    if (g > 2) {
      if (!b && t < W) wait(&loc.box->consumed[t], g - 2);
      grid(&a.s->barD, width);
    }

    if (b < 2) {
      int dst = 4 * b + t / 32;
      if (dst < W) {
        View p(a, dst, g);
        for (int j = t % 32; j < M * K; j += 32) {
          p.id[R * M * K + j] = a.ids[j];
          p.score[R * M * K + j] = a.score[j];
        }
      }
    }
    for (int j = b * 128 + t; j < M * a.P; j += 128 * width) {
      int m = j / a.P, p = j % a.P, here = 0, prior = 0;
      for (int i = 0; i < K; i++) {
        int e = a.ids[m * K + i];
        if (e < 0) continue;
        int z = (e % a.E) & (a.P - 1), bit = 1 << (e / a.E);
        if (z == p) here |= bit;
        if (z < p) prior |= bit;
      }
      masks[j] = here & ~prior;
    }
    for (int i = b * 128 + t; i < M * (H / 4); i += width * 128) {
      int m = i / (H / 4);
      quant_input(a.x + m * H, a.local + m * stride, H, i % (H / 4));
    }
    grid(&a.s->barD, width);
  }
  for (int phase = a.cut; phase <= a.cut; phase++) {
    int teams = a.percent, team = b % teams, first = b / teams,
        step = 1 + (width - 1 - team) / teams;
    for (int z = 1; z <= W / teams; z++) {
      int dst = R ^ ((z % (W / teams)) + team * (W / teams));
      View peer(a, dst, g);
      for (int j = first; j < M * ((stride + 2047) / 2048); j += step) {
        int m = j / ((stride + 2047) / 2048), off = j % ((stride + 2047) / 2048) * 2048 + 16 * t;
        if (off < stride && (masks[m * a.P + phase] & (1 << dst)))
          *(uint4 *)(peer.act + (R * M + m) * stride + off) =
              *(uint4 *)(a.local + m * stride + off);
      }
      grid(&a.s->barD, width);
    }
    if (!b && t < W) {
      __threadfence_system();
      signal(&View(a, t, g).box->ready[phase][R], g);
    }
  }
  if (a.cut == a.P - 1) {
    if (!(t | b)) a.s->producer = g;
    mark(a, 2);
  }
}
D void send_phase(const Args &a, int b, int gen) {
  int t = threadIdx.x, W = a.W, T = a.M, K = a.K, H = a.H, R = a.R;
  View loc(a, R, gen);
  int *last = a.queue + 2 * W * T * K;
  for (int p = max(0, a.cut - 1); p < min(a.P, a.cut + int(a.cut == a.P - 1)); p++) {
    int want = (gen - 1) * a.P + p + 1;
    if (!t)
      while (Atomic(a.s->phase_done).load(cuda::memory_order_acquire) < want) __nanosleep(48);
    __syncthreads();
    for (int z = 1; z <= W; z++) {
      int dst = (R ^ (z & (W - 1))), cols = (H + 1023) / 1024;
      View peer(a, dst, gen);
      for (int j = b; j < T * (a.pre ? 1 : K) * cols; j += a.reserved) {
        int id = j / cols, off = j % cols * 1024 + 8 * t;
        if (off >= H) continue;
        if (!a.pre) {
          int i = dst * T * K + id, e = loc.id[i] - R * a.E;
          if ((unsigned)e < a.E && (e & (a.P - 1)) == p)
            *(uint4 *)(peer.ret + id * H + off) = *(uint4 *)(a.temp + size_t(i) * H + off);
        } else {
          int r = dst * T + id, meta = last[r];
          if ((meta >> 16) != p) continue;
          U mask = meta & 65535;
          float sum[8] = {};
          while (mask) {
            int k = __ffs(mask) - 1;
            uint4 x = *(uint4 *)(a.temp + size_t(r * K + k) * H + off);
#pragma unroll
            for (int l = 0; l < 8; l++) sum[l] += float(((bf *)&x)[l]);
            mask &= mask - 1;
          }
          uint4 y;
#pragma unroll
          for (int l = 0; l < 8; l++) ((bf *)&y)[l] = bf(sum[l]);
          *(uint4 *)(peer.ret + (R * T + id) * H + off) = y;
        }
      }
      grid(&a.s->txbar, a.reserved);
    }
  }
  if (a.cut == a.P - 1 && !(t | b)) Atomic(a.s->returned).store(gen, cuda::memory_order_release);
}
template <int B>
__global__ void phased(const __grid_constant__ Args a) {
  if (!a.M) return;
  __shared__ Scratch<B> sm;
  int t = threadIdx.x, b = blockIdx.x, g = start_epoch(&a.s->consumer),
      width = gridDim.x - a.reserved;
  if (b >= width) {
    send_phase(a, b - width, g);
    return;
  }
  int rows = a.M * a.W, n = rows * a.K;
  View loc(a, a.R, g);
  if (!a.cut) {
    mark(a, 0);
    for (int i = b * 128 + t; i < n; i += width * 128) a.count[i] = 0;
  }
  for (int p = a.cut; p <= a.cut; p++) {
    if (!b) {
      if (t < a.W) wait(&loc.box->ready[p][t], g);
      if (!t) {
        a.s->chunks = 0;
        a.s->tail = 0;
        a.s->fc1_next = 0;
        a.s->fc2_next = 0;
      }
    }
    grid(&a.s->barC, width);
    if (!p) mark(a, 1);
    if (!p && a.pre) {
      int *last = a.queue + 2 * n;
      for (int i = b * 128 + t; i < rows; i += width * 128) {
        int high = -1, mask = 0;
        for (int k = 0; k < a.K; k++) {
          int e = loc.id[i * a.K + k] - a.R * a.E;
          if ((unsigned)e < a.E) {
            high = max(high, e & (a.P - 1));
            mask |= 1 << k;
          }
        }
        last[i] = high * 65536 + mask;
      }
    }
    int l = t % 32;
    for (int e = p + (b * 4 + t / 32) * a.P; e < a.E; e += width * 4 * a.P) {
      int size = 0;
      for (int base = 0; base < n; base += 32) {
        int j = base + l;
        bool hit = j < n && loc.id[j] == a.R * a.E + e;
        U mask = __ballot_sync(~0, hit);
        if (hit) a.list[e * rows + size + __popc(mask & ((1u << l) - 1))] = j;
        size += __popc(mask);
      }
      if (size) {
        int chunks = (size + B - 1) / B;
        int pos = l ? 0 : atomicAdd(&a.s->chunks, chunks);
        pos = __shfl_sync(~0, pos, 0);
        for (int k = l; k < chunks; k += 32) {
          a.jobs[pos + k] = {e, e * rows + k * B, min(B, size - k * B), 0};
          int v = k % a.swizzle;
          if (a.swizzle > 1) a.queue[3 * n + pos + k] = v * 256 + min(a.swizzle, chunks - k + v);
        }
      }
    }
    grid(&a.s->barC, width);
    process<B, true>(a, loc, g, 0, sm);
    if (!(b | t)) Atomic(a.s->phase_done).store((g - 1) * a.P + p + 1, cuda::memory_order_release);
  }
  if (a.cut != a.P - 1) return;
  mark(a, 3);
  epilogue(a, loc, g, 0, b, width, &a.s->barC);
  mark(a, 4);
  if (!(b | t)) a.s->consumer = g;
}
extern "C" int dispatch_part(Args *a, int comm, cudaStream_t disp) {
  phased_dispatch<<<comm, 128, 0, disp>>>(*a);
  return cudaGetLastError();
}
extern "C" int compute_part(Args *a, int blocks, int B, cudaStream_t calc) {
  int width = blocks + a->reserved;
  if (B == 16)
    phased<16><<<width, 128, 0, calc>>>(*a);
  else if (B == 32)
    phased<32><<<width, 128, 0, calc>>>(*a);
  else
    phased<64><<<width, 128, 0, calc>>>(*a);
  return cudaGetLastError();
}
extern "C" int occupancy(int b, int fused) {
  int n = 0;
  if (b == 16) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, phased<16>, 128, 0);
  if (b == 32) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, phased<32>, 128, 0);
  if (b == 64) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, phased<64>, 128, 0);
  return n;
}
extern "C" int preload(cudaStream_t s) {
  Args a{};
  phased_dispatch<<<1, 128, 0, s>>>(a);
  phased<16><<<1, 128, 0, s>>>(a);
  phased<32><<<1, 128, 0, s>>>(a);
  phased<64><<<1, 128, 0, s>>>(a);
  return cudaStreamSynchronize(s);
}

D void send_interval(const Args &a, View loc, int b, int g) {
  if (a.cut != a.P - 1) return;
  int t = threadIdx.x, W = a.W, R = a.R, M = a.M, K = a.K, H = a.H, cols = (H + 1023) / 1024;
  int n = W * M * K;
  int *meta = a.queue + 2 * n + 2 * W;
  int *length = a.queue + n;
  int *order = length + 2 * W;
  for (int j = 0; j < 2; j++) {
    if (!t)
      while (Atomic(a.s->phase_done).load(cuda::memory_order_acquire) < 2 * g - 1 + j)
        __nanosleep(32);
    __syncthreads();
    int teams = a.percent, team = b % teams, first = b / teams,
        step = 1 + (a.reserved - 1 - team) / teams;
    for (int z = 1; z <= W / teams; z++) {
      int dst = R ^ ((z % (W / teams)) + team * (W / teams));
      View p(a, dst, g);
      int q = j * W + dst;
      int count = length[q];
      for (int k = first; k < count * cols; k += step) {
        int m = order[dst * M * K + (j ? M * K - 1 - k / cols : k / cols)],
            off = k % cols * 1024 + 8 * t;
        if (off >= H) continue;
        if (a.pre) {
          int row = dst * M + m, word = meta[row];

          U bits = word & 65535;
          float s[8] = {};
          while (bits) {
            int l = __ffs(bits) - 1;
            uint4 v = *(uint4 *)(a.temp + size_t(row * K + l) * H + off);
#pragma unroll
            for (int i = 0; i < 8; i++) s[i] += float(((bf *)&v)[i]);
            bits &= bits - 1;
          }
          uint4 y;
#pragma unroll
          for (int i = 0; i < 8; i++) ((bf *)&y)[i] = bf(s[i]);
          *(uint4 *)(p.ret + (R * M + m) * H + off) = y;
        } else {
          int slot = dst * M * K + m;
          *(uint4 *)(p.ret + m * H + off) = *(uint4 *)(a.temp + size_t(slot) * H + off);
        }
      }
      grid(&a.s->txbar, a.reserved);
    }
  }
  if (!(b | t)) Atomic(a.s->returned).store(g, cuda::memory_order_release);
}
template <int B>
__global__ void interval(const __grid_constant__ Args a) {
  if (!a.M) return;
  __shared__ Scratch<B> sm;
  int t = threadIdx.x, b = blockIdx.x, g = start_epoch(&a.s->consumer), width = compute_width(a);
  int rows = a.M * a.W, n = rows * a.K, part = a.cut == a.P - 1;
  View loc(a, a.R, g);
  if (b >= width) {
    send_interval(a, loc, b - width, g);
    return;
  }
  if (!part) {
    mark(a, 0);
    for (int i = b * 128 + t; i < n; i += width * 128) a.count[i] = 0;
  }
  if (!b) {
    if (t < a.W) wait(&loc.box->ready[a.cut][t], g);
    if (!t) {
      a.s->chunks = 0;
      a.s->tail = 0;
      a.s->fc1_next = 0;
      a.s->fc2_next = 0;
    }
  }
  // n >= 2*W+rows+E for every mid-sized plan in this matrix.
  int *counts = a.queue + 2 * n + 2 * a.W + rows;
  if (!part && !b && t < 2 * a.W) a.queue[n + t] = 0;
  if (!part && !b && t < a.E) counts[t] = 0;
  grid(&a.s->barC, width);
  if (!part) mark(a, 1);
  if (!part)
    for (int i = b * blockDim.x + t; i < n; i += width * blockDim.x) {
      int e = loc.id[i] - a.R * a.E;
      if ((unsigned)e < a.E) {
        int k = atomicAdd(counts + e, 1);
        a.list[e * rows + k] = i;
      }
    }
  if (!part) {
    int *length = a.queue + n;
    int *order = length + 2 * a.W;
    // Reserve exactly n entries, with lengths in separate scratch.
    // The live metadata starts at 2*n + 2*W.
    if (a.pre) {
      int *last = a.queue + 2 * n + 2 * a.W;
      for (int i = b * 128 + t; i < rows; i += width * 128) {
        int high = -1, mask = 0;
        for (int k = 0; k < a.K; k++) {
          int e = loc.id[i * a.K + k] - a.R * a.E;
          if ((unsigned)e < a.E) {
            high = max(high, int((e & (a.P - 1)) >= a.small));
            mask |= 1 << k;
          }
        }
        last[i] = high * 65536 + mask;
        if (mask) {
          int dst = i / a.M;
          int p = atomicAdd(length + high * a.W + dst, 1);
          order[dst * a.M * a.K + (high ? a.M * a.K - 1 - p : p)] = i % a.M;
        }
      }
    } else {
      for (int i = b * blockDim.x + t; i < n; i += width * blockDim.x) {
        int e = loc.id[i] - a.R * a.E;
        if ((unsigned)e >= a.E) continue;
        int dst = i / (a.M * a.K), part = (e & (a.P - 1)) >= a.small;
        int p = atomicAdd(length + part * a.W + dst, 1);
        order[dst * a.M * a.K + (part ? a.M * a.K - 1 - p : p)] = i % (a.M * a.K);
      }
    }
  }
  if (!part) grid(&a.s->barC, width);
  int l = t % 32;
  for (int e = (b * 4 + t / 32); e < a.E; e += width * 4) {
    int phase = e & (a.P - 1);
    if (int(phase >= a.small) != part) continue;
    int size = counts[e];
    if (!size) continue;
    int chunks = (size + B - 1) / B;
    int pos = l ? 0 : atomicAdd(&a.s->chunks, chunks);
    pos = __shfl_sync(~0, pos, 0);
    for (int k = l; k < chunks; k += 32) {
      a.jobs[pos + k] = {e, e * rows + k * B, min(B, size - k * B), 0};
      int v = k % a.swizzle;
      if (a.swizzle > 1) a.queue[3 * n + pos + k] = v * 256 + min(a.swizzle, chunks - k + v);
    }
  }
  grid(&a.s->barC, width);
  process<B, true>(a, loc, g, 0, sm);
  if (!(b | t)) Atomic(a.s->phase_done).store(2 * g - 1 + part, cuda::memory_order_release);
  if (!part) return;
  mark(a, 3);
  epilogue(a, loc, g, 0, b, width, &a.s->barC);
  mark(a, 4);
  if (!(b | t)) a.s->consumer = g;
}
extern "C" int compute_interval(Args *a, int blocks, int B, cudaStream_t calc) {
  int width = blocks + a->reserved;
  if (B == 16)
    interval<16><<<width, 128, 0, calc>>>(*a);
  else if (B == 32)
    interval<32><<<width, 128, 0, calc>>>(*a);
  else
    interval<64><<<width, 128, 0, calc>>>(*a);
  return cudaGetLastError();
}
extern "C" int residency(int b) {
  int n = 0;
  if (b == 16) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, interval<16>, 128, 0);
  if (b == 32) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, interval<32>, 128, 0);
  if (b == 64) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, interval<64>, 128, 0);
  return n;
}
extern "C" int load_interval(cudaStream_t s) {
  Args a{};
  interval<16><<<1, 128, 0, s>>>(a);
  interval<32><<<1, 128, 0, s>>>(a);
  interval<64><<<1, 128, 0, s>>>(a);
  return cudaStreamSynchronize(s);
}
