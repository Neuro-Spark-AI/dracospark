// Two output tiles share one activation slab. Warp groups stay independent
// on the tensor core path. Only active logical fragments are published.
// Eight warps in a CTA. Two pages fit under the static shared-memory limit.
#define SPECIAL_PROGRAM 1
#include "tiers.cuh"
template <int B>
struct alignas(16) Page128 {
  uint2 a[2][4][4][32];
  U sa[2][64];
  U x[B][36];
  U sx[B];
};
template <int B>
union alignas(16) Slab128 {
  Page128<B> pages[2];
  float z[2][B][64];
};
template <int B>
D void issue(Page128<B> &p, Matrix w, int k, int K, const u8 *x, int r0, int r1) {
  int t = threadIdx.x, half = t / 128, j = t % 128, stride = K + ((K / 32 + 15) & ~15);
  int tile = half * (K / 128) + k;
  cg((uint4 *)p.a[half] + j, (uint4 *)w.a + tile * 256 + j);
  cg((uint4 *)p.a[half] + j + 128, (uint4 *)w.a + tile * 256 + j + 128);
  if (j < 16) cg((uint4 *)p.sa[half] + j, (uint4 *)w.s + tile * 16 + j);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    int row = t / 8 + 32 * i;
    if (row >= B) continue;
    const u8 *src = x + size_t(i ? r1 : r0) * stride;
    ca((uint4 *)p.x[row] + (t % 8), src + 128 * k + (t % 8) * 16);
    if (t % 8 == 0)
      asm volatile(
          "cp.async.ca.shared.global [%0],[%1],4;" ::"r"((U)__cvta_generic_to_shared(p.sx + row)),
          "l"(src + K + 4 * k)
          : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int j, int B>
D void step128(Page128<B> &p, float (&acc)[B / 8][4]) {
  int t = threadIdx.x, l = t % 32, w = t % 128 / 32, r = l / 4, f = t / 128;
  uint2 wt = p.a[f][w][j][l];
  U sa = p.sa[f][w * 16 + r + l % 2 * 8];
#pragma unroll
  for (int n = 0; n < B / 8; n += 2) {
    U v[4];
    U ptr =
        __cvta_generic_to_shared(&p.x[n * 8 + l % 8 + 8 * (l >> 4)][8 * j + 4 * ((l >> 3) & 1)]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "r"(ptr));
    mma<j>(acc[n], wt, v[0], v[1], sa, p.sx[n * 8 + r]);
    mma<j>(acc[n + 1], wt, v[2], v[3], sa, p.sx[n * 8 + r + 8]);
  }
}
template <int B>
D void dot128(Slab128<B> &sl, Matrix w, int tile, int K, const u8 *x, Chunk c, int div) {
  int t = threadIdx.x, r = t / 8, l = t % 32;
  int i = r < c.n ? c.ids[r] / div : 0, j = r + 32 < c.n ? c.ids[r + 32] / div : 0;
  int ks = K / 128;
  w.a += size_t(tile) * ks * 8192;
  w.s += size_t(tile) * ks * 512;
  float acc[B / 8][4] = {};
  issue(sl.pages[0], w, 0, K, x, i, j);
#pragma unroll 1
  for (int k = 0; k < ks; k++) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (k + 1 < ks) issue(sl.pages[(k + 1) & 1], w, k + 1, K, x, i, j);
    auto &q = sl.pages[k & 1];
    step128<0>(q, acc);
    step128<1>(q, acc);
    step128<2>(q, acc);
    step128<3>(q, acc);
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < B / 8; n++)
#pragma unroll
    for (int h = 0; h < 4; h++)
      sl.z[t / 128][n * 8 + (l % 4) * 2 + h % 2][(t % 128 / 32) * 16 + l / 4 + (h / 2) * 8] =
          acc[n][h];
  __syncthreads();
}
template <int B>
D void activate128(Slab128<B> &sl, Chunk c, int col, int I, int limit, const float *score,
                   u8 *out) {
  int t = threadIdx.x, j = 4 * (t % 8), f = t / 128;
#pragma unroll
  for (int i = 0; i < B; i += 16) {
    int r = t % 128 / 8 + i;
    int idx = r < c.n ? c.ids[r] : 0;
    float v[4];
#pragma unroll
    for (int n = 0; n < 4; n++) {
      float g = float(bf(sl.z[f][r][j + n])), u = float(bf(sl.z[f][r][j + n + 32]));
      if (limit) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
      }
      v[n] = g / (1 + __expf(-g)) * u * score[idx];
    }
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    constexpr U active = ~0u;
#pragma unroll
    for (int k = 4; k; k /= 2) m = fmaxf(m, __shfl_xor_sync(active, m, k));
    if (r >= c.n) continue;
    int e = min(127, __float2int_ru(log2f(fmaxf(1.e-10f, m / 448.f))));
    float a = __int_as_float((127 - e) << 23);
    u8 *y = out + size_t(idx) * (I + ((I / 32 + 15) & ~15));
    if (!j) y[I + col * 2 + f] = e + 127;
    *(U *)(y + col * 64 + 32 * f + j) = cvt(v[0] * a, v[1] * a, v[2] * a, v[3] * a);
  }
}
template <int B>
D void jobs128(const Args &a, View loc, Slab128<B> &sl, int w, int gen) {
  int H = a.H, I = a.I, K = a.K, t = threadIdx.x, end = a.s->chunks, L = I / 64, N = H / 128;
  int n = a.T * a.W * K;
  __shared__ int current;
  while (true) {
    if (!t) {
      int ticket = -1;
      int count = Atomic(a.s->tail).load(cuda::memory_order_acquire),
          k = atomicAdd(&a.s->fc2_next, 0);
      int span = a.lead;
      int bound = count == end ? end : count / span * span;
      if (a.priority && int(blockIdx.x) < a.fc2 && k < bound * N &&
          atomicCAS(&a.s->fc2_next, k, k + 1) == k)
        ticket = k;
      if (ticket < 0) {
        int i = atomicAdd(&a.s->fc1_next, 1);
        ticket = i < end * L ? -i - 2 : atomicAdd(&a.s->fc2_next, 1);
      }
      current = ticket;
    }
    __syncthreads();
    int job = current;
    if (job >= end * N) break;
    if (job < 0) {
      int id = (-job - 2) / L, col = (-job - 2) % L;
      if (a.swizzle > 1) {
        int info = a.queue[3 * n + id], span = info & 255, r = info >> 8, u = r * L + col;
        id += u % span - r;
        col = u / span;
      }
      Job &j = a.jobs[id];
      Chunk c{j.e, j.n, a.list + j.start};
      dot128(sl, a.w1, c.e * L + col, H, loc.act, c, K);
      activate128(sl, c, col, I, a.limit, loc.score, a.hidden);
      __syncthreads();
      if (!t && Atomic(j.done).fetch_add(1, cuda::memory_order_acq_rel) == L - 1) {
        int q = atomicAdd(&a.s->tail, 1);
        if (a.ts && q == end - 1) a.ts[5] = timer();
        if (a.M <= 8) {
          auto frag = (Fragment8 *)(a.jobs + n) + id * (B / 8);
#pragma unroll
          for (int u = 0; u < B / 8; u++)
            a.queue[4 * n + q * (B / 8) + u] = frag[u].n ? 1 + id * (B / 8) + u : 0;
        }
        Atomic(a.queue[q]).store(id + 1, cuda::memory_order_release);
      }
    } else {
      int q = job / N, col = job % N;
      int r = q % a.lead, span = min(a.lead, end - q + r), u = r * N + col;
      q += u % span - r;
      col = u / span;
      int id;
      while (!(id = Atomic(a.queue[q]).load(cuda::memory_order_acquire))) __nanosleep(64);
      Job &j = a.jobs[id - 1];
      Chunk c{j.e, j.n, a.list + j.start};
      if (a.M <= 8) {
        auto frag = (Fragment8 *)(a.jobs + n);
        int first = a.queue[4 * n + q * (B / 8)] - 1;
        c.ids = a.list + frag[first].start;
        c.n = frag[first].n;
#pragma unroll
        for (int u = 1; u < B / 8; u++) {
          int fid = a.queue[4 * n + q * (B / 8) + u];
          if (fid) c.n += frag[fid - 1].n;
        }
      }
      dot128(sl, a.w2, c.e * N + col, I, a.hidden, c, 1);
      int off = t % 8 * 8, f = t / 128;
#pragma unroll
      for (int i = 0; i < B; i += 16) {
        int row = t % 128 / 8 + i;
        if (row < c.n) {
          int slot = c.ids[row];
          uint4 data;
#pragma unroll
          for (int l = 0; l < 4; l++)
            ((__nv_bfloat162 *)&data)[l] =
                __floats2bfloat162_rn(sl.z[f][row][off + l * 2], sl.z[f][row][off + l * 2 + 1]);
          *(uint4 *)(temporary(a, gen) + size_t(slot) * H + col * 128 + 64 * f + off) = data;
          if (!col && !off && !f) atomicAdd(a.count + w * n + slot, 1);
        }
      }
    }
    __syncthreads();
  }
  grid(&a.s->barC, compute_width(a));
  for (int i = blockIdx.x * 256 + t; i < end; i += compute_width(a) * 256) a.queue[i] = 0;
}

// All compute CTAs drain the received BF16 rows in source slot order.
D void finish_span(const Args &a, View loc, int gen, int b, int width) {
  constexpr int w = 0;
  int t = threadIdx.x, H = a.H, K = a.K, T = a.T, R = a.R;
  if (a.reserved) {
    if (!b && !t)
      while (Atomic(a.s->returned).load(cuda::memory_order_acquire) < gen) __nanosleep(32);
    if (!b) __syncthreads();
  }
  if (a.ts && !(b | t)) a.ts[6] = timer();
  if (!b && t < a.W) {
    __threadfence_system();
    signal(&View(a, t, gen).box->result[R], gen);
    wait(&loc.box->result[t], gen);
  }
  grid(&a.s->barC, width);
  if (a.M < 2048)
    for (int k = b * 256 + t; k < T * (H / 8); k += width * 256) {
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
  grid(&a.s->barC, width);
  if (!b && t < a.W) signal(&View(a, t, gen).box->consumed[R], gen);
}
D void send_interval(const Args &a, View loc, int b, int g) {
  if (a.cut != a.P - 1) return;
  int t = threadIdx.x, W = a.W, R = a.R, M = a.M, K = a.K, H = a.H, cols = (H + 2047) / 2048;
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
            off = k % cols * 2048 + 8 * t;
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
  __shared__ Slab128<B> sm;
  int t = threadIdx.x, b = blockIdx.x, g = start_epoch(&a.s->consumer), width = compute_width(a);
  int rows = a.M * a.W, n = rows * a.K, part = a.cut == a.P - 1;
  View loc(a, a.R, g);
  if (b >= width) {
    send_interval(a, loc, b - width, g);
    return;
  }
  if (!part) {
    mark(a, 0);
    for (int i = b * 256 + t; i < n; i += width * 256) a.count[i] = 0;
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
      for (int i = b * 256 + t; i < rows; i += width * 256) {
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
  for (int e = (b * 8 + t / 32); e < a.E; e += width * 8) {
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
  jobs128(a, loc, sm, 0, g);
  if (!(b | t)) Atomic(a.s->phase_done).store(2 * g - 1 + part, cuda::memory_order_release);
  if (!part) return;
  mark(a, 3);
  finish_span(a, loc, g, b, width);
  mark(a, 4);
  if (!(b | t)) a.s->consumer = g;
}
// For sparse rows compact nonempty experts directly with a single warp
// per expert. Each descriptor is a list of <=8-row fragments.
template <int B>
D void pack_rows(const Args &a, View loc, int gen) {
  int t = threadIdx.x, b = blockIdx.x, l = t % 32, width = compute_width(a), rows = a.T * a.W,
      n = rows * a.K;
  if (!b) {
    if (t < a.W) wait(&loc.box->ready[0][t], gen);
    if (!t) {
      a.s->chunks = 0;
      a.s->fc1_next = 0;
      a.s->fc2_next = 0;
      a.s->tail = 0;
    }
  }
  grid(&a.s->barC, width);
  mark(a, 1);
  for (int e = b * 8 + t / 32; e < a.E; e += width * 8) {
    int size = 0;
    for (int base = 0; base < n; base += 32) {
      int k = base + l;
      bool hit = k < n && loc.id[k] == a.R * a.E + e;
      U mask = __ballot_sync(~0, hit);
      if (hit) a.list[e * rows + size + __popc(mask & ((1u << l) - 1))] = k;
      size += __popc(mask);
    }
    if (!size) continue;
    int chunks = (size + B - 1) / B;
    int pos = l ? 0 : atomicAdd(&a.s->chunks, chunks);
    pos = __shfl_sync(~0, pos, 0);
    for (int j = l; j < chunks; j += 32) {
      a.jobs[pos + j] = {e, e * rows + j * B, min(B, size - j * B), 0};
      auto frag = (Fragment8 *)(a.jobs + n) + (pos + j) * (B / 8);
#pragma unroll
      for (int v = 0; v < B / 8; v++)
        frag[v] = {e * rows + j * B + 8 * v, max(0, min(8, size - j * B - v * 8))};
    }
  }
  grid(&a.s->barC, width);
}
template <int B>
__global__ void short_path(const __grid_constant__ Args a) {
  if (!a.M) return;
  __shared__ Slab128<B> sm;
  int b = blockIdx.x, t = threadIdx.x, H = a.H, W = a.W, R = a.R, K = a.K, T = a.T;
  int g = start_epoch(&a.s->consumer), width = gridDim.x;
  View loc(a, R, g);

  mark(a, 0);
  int stride = H + H / 32;
  if (b < a.cut) {
    if (g > 2) {
      if (!b && t < W) wait(&loc.box->consumed[t], g - 2);
      grid(&a.s->barD, a.cut);
    }
    int dst = b * 8 + t / 32;
    if (dst < W) {
      View to(a, dst, g);
      for (int j = t % 32; j < T * K; j += 32) {
        to.id[R * T * K + j] = a.ids[j];
        to.score[R * T * K + j] = a.score[j];
      }
    }
    int cols = (stride + 4095) / 4096;
    int m = b / cols, off = b % cols * 4096 + t * 16;
    int mask = 0;
    if (m < T) {
      for (int i = 0; i < K; i++) {
        int e = a.ids[m * K + i];
        if (e >= 0) mask |= 1 << (e / a.E);
      }
    }
    for (int i = b * 256 + t; i < T * (H / 4); i += a.cut * 256) {
      int row = i / (H / 4);
      quant_input(a.x + row * H, a.local + row * stride, H, i % (H / 4));
    }
    grid(&a.s->barD, a.cut);
    uint4 v;
    if (m < T && off < stride) v = *(uint4 *)(a.local + m * stride + off);
    for (int z = 1; z <= W; z++) {
      int r = (R ^ (z & (W - 1)));
      if ((mask & (1 << r)) && off < stride)
        *(uint4 *)(View(a, r, g).act + (R * T + m) * stride + off) = v;
      if (z == W || !(z % a.burst)) grid(&a.s->barD, a.cut);
    }
    if (!b && t < W) {
      __threadfence_system();
      signal(&View(a, t, g).box->ready[0][R], g);
    }
  }
  mark(a, 2);
  for (int j = b * 256 + t; j < W * T * K; j += 256 * width) a.count[j] = 0;
  pack_rows<B>(a, loc, g);

  jobs128(a, loc, sm, 0, g);
  mark(a, 3);
  if (a.ring == 2) {
    int cols = (H + 2047) / 2048;
    for (int z = 1; z <= W; z++) {
      int dst = (R ^ (z & (W - 1)));
      View peer(a, dst, g);
      for (int j = b; j < T * K * cols; j += width) {
        int id = j / cols, off = j % cols * 2048 + t * 8;
        int i = dst * T * K + id, e = loc.id[i] - a.E * R;
        if (off < H && (unsigned)e < a.E)
          *(uint4 *)(peer.ret + id * H + off) = *(uint4 *)(a.temp + size_t(i) * H + off);
      }
      if (z == W || !(z % a.burst)) grid(&a.s->barC, width);
    }
  }
  finish_span(a, loc, g, b, width);
  if (!(b | t)) a.s->consumer = g;
  mark(a, 4);
}

template <int B>
int tiny(Args *a, int blocks, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(256);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  if (a->access) {
    attr.id = cudaLaunchAttributeAccessPolicyWindow;
    size_t len = min(size_t(a->H) * a->I * a->E, size_t(a->access) << 20);
    attr.val.accessPolicyWindow = {const_cast<u8 *>(a->w1.a), len, 1.0f,
                                   cudaAccessPropertyPersisting, cudaAccessPropertyNormal};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  return cudaLaunchKernelEx(&cfg, short_path<B>, *a);
}
extern "C" int launch(Args *a, int blocks, int comm, int B, cudaStream_t calc, cudaStream_t disp) {
  if (a->M > 8 || a->ring != 2 || a->swizzle != 1 || !a->lead || a->reserved) return 1;
  return B == 16 ? tiny<16>(a, blocks, calc) : tiny<32>(a, blocks, calc);
}
extern "C" int compute_interval(Args *a, int blocks, int B, cudaStream_t calc) {
  int width = blocks + a->reserved;
  if (B == 16)
    interval<16><<<width, 256, 0, calc>>>(*a);
  else if (B == 32)
    interval<32><<<width, 256, 0, calc>>>(*a);
  else
    interval<64><<<width, 256, 0, calc>>>(*a);
  return cudaGetLastError();
}
extern "C" int occupancy(int b, int small) {
  int n = 0;
  if (small) {
    if (b == 16) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, short_path<16>, 256, 0);
    if (b == 32) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, short_path<32>, 256, 0);
  } else {
    if (b == 16) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, interval<16>, 256, 0);
    if (b == 32) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, interval<32>, 256, 0);
    if (b == 64) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, interval<64>, 256, 0);
  }
  return n;
}
extern "C" int preload(cudaStream_t s) {
  Args a{};
  short_path<16><<<1, 256, 0, s>>>(a);
  short_path<32><<<1, 256, 0, s>>>(a);
  interval<16><<<1, 256, 0, s>>>(a);
  interval<32><<<1, 256, 0, s>>>(a);
  interval<64><<<1, 256, 0, s>>>(a);
  return cudaStreamSynchronize(s);
}
