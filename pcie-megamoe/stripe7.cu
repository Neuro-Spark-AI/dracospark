#define PACK_MASKS 1
// Two 64-column projections use the same 64-row activation tile.
// Eight warps in a CTA. Two pages fit under the static shared-memory limit.
#define SPECIAL_PROGRAM 1
#include "g4indexed7.cuh"
struct alignas(16) Page128 {
  uint2 a[2][4][4][32];
  U sa[2][64];
  U x[64][36];
  U sx[64];
};
union alignas(16) Slab128 {
  Page128 pages[2];
  float z[2][64][64];
};
D void issue(Page128& p, Matrix w, int k, int K, const u8* x, int r0, int r1) {
  int t = threadIdx.x, half = t / 128, j = t % 128, stride = K + ((K / 32 + 15) & ~15);
  int tile = half * (K / 128) + k;
  cg((uint4*)p.a[half] + j, (uint4*)w.a + tile * 256 + j);
  cg((uint4*)p.a[half] + j + 128, (uint4*)w.a + tile * 256 + j + 128);
  if (j < 16) cg((uint4*)p.sa[half] + j, (uint4*)w.s + tile * 16 + j);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    int row = t / 8 + 32 * i;
    const u8* src = x + size_t(i ? r1 : r0) * stride;
    ca((uint4*)p.x[row] + (t % 8), src + 128 * k + (t % 8) * 16);
    if (t % 8 == 0)
      asm volatile(
          "cp.async.ca.shared.global [%0],[%1],4;" ::"r"((U)__cvta_generic_to_shared(p.sx + row)),
          "l"(src + K + 4 * k)
          : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int j>
D void step128(Page128& p, float (&acc)[8][4]) {
  int t = threadIdx.x, l = t % 32, w = t % 128 / 32, r = l / 4, f = t / 128;
  uint2 wt = p.a[f][w][j][l];
  U sa = p.sa[f][w * 16 + r + l % 2 * 8];
#pragma unroll
  for (int n = 0; n < 8; n += 2) {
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
D void dot128(Slab128& sl, Matrix w, int tile, int K, const u8* x, Chunk c, int div) {
  int t = threadIdx.x, r = t / 8, l = t % 32;
  int i = r < c.n ? c.ids[r] / div : 0, j = r + 32 < c.n ? c.ids[r + 32] / div : 0;
  int ks = K / 128;
  w.a += size_t(tile) * ks * 8192;
  w.s += size_t(tile) * ks * 512;
  float acc[8][4] = {};
  issue(sl.pages[0], w, 0, K, x, i, j);
#pragma unroll 1
  for (int k = 0; k < ks; k++) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (k + 1 < ks) issue(sl.pages[(k + 1) & 1], w, k + 1, K, x, i, j);
    auto& q = sl.pages[k & 1];
    step128<0>(q, acc);
    step128<1>(q, acc);
    step128<2>(q, acc);
    step128<3>(q, acc);
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int h = 0; h < 4; h++)
      sl.z[t / 128][n * 8 + (l % 4) * 2 + h % 2][(t % 128 / 32) * 16 + l / 4 + (h / 2) * 8] =
          acc[n][h];
  __syncthreads();
}
D void activate128(Slab128& sl, Chunk c, int col, int I, int limit, const float* score, u8* out) {
  int t = threadIdx.x, j = 4 * (t % 8), f = t / 128;
#pragma unroll
  for (int i = 0; i < 64; i += 16) {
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
    u8* y = out + size_t(idx) * (I + ((I / 32 + 15) & ~15));
    if (!j) y[I + col * 2 + f] = e + 127;
    *(U*)(y + col * 64 + 32 * f + j) = cvt(v[0] * a, v[1] * a, v[2] * a, v[3] * a);
  }
}
D void jobs128(const Args& a, View loc, Slab128& sl, int w, int gen) {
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
      Job& j = a.jobs[id];
      Chunk c{j.e, j.n, a.list + j.start};
      dot128(sl, a.w1, c.e * L + col, H, loc.act, c, K);
      activate128(sl, c, col, I, a.limit, loc.score, a.hidden);
      __syncthreads();
      if (!t && Atomic(j.done).fetch_add(1, cuda::memory_order_acq_rel) == L - 1) {
        int q = atomicAdd(&a.s->tail, 1);
        if (a.ts && q == end - 1) a.ts[5] = timer();
        Atomic(a.queue[q]).store(id + 1, cuda::memory_order_release);
      }
    } else {
      int q = job / N, col = job % N;
      int r = q % a.lead, span = min(a.lead, end - q + r), u = r * N + col;
      q += u % span - r;
      col = u / span;
      int id;
      while (!(id = Atomic(a.queue[q]).load(cuda::memory_order_acquire))) __nanosleep(64);
      Job& j = a.jobs[id - 1];
      Chunk c{j.e, j.n, a.list + j.start};
      dot128(sl, a.w2, c.e * N + col, I, a.hidden, c, 1);
      int off = t % 8 * 8, f = t / 128;
#pragma unroll
      for (int i = 0; i < 64; i += 16) {
        int row = t % 128 / 8 + i;
        if (row < c.n) {
          int slot = c.ids[row];
          uint4 data;
#pragma unroll
          for (int l = 0; l < 4; l++)
            ((__nv_bfloat162*)&data)[l] =
                __floats2bfloat162_rn(sl.z[f][row][off + l * 2], sl.z[f][row][off + l * 2 + 1]);
          *(uint4*)(temporary(a, gen) + size_t(slot) * H + col * 128 + 64 * f + off) = data;
          if (!col && !off && !f) atomicAdd(a.count + w * n + slot, 1);
        }
      }
    }
    __syncthreads();
  }
  grid(&a.s->barC, compute_width(a));
  for (int i = blockIdx.x * 256 + t; i < end; i += compute_width(a) * 256) a.queue[i] = 0;
}
__global__ void wave128(const __grid_constant__ Args a) {
  if (!a.M) return;
  __shared__ Slab128 sl;
  int width = compute_width(a), g = start_epoch(&a.s->consumer);
  mark(a, 0);
  if (blockIdx.x >= width) {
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
  for (int w = 0; w < a.M / a.T; w++, g++) {
    View loc(a, a.R, g);
    int slots = a.W * a.T * a.K;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < slots; i += 256 * width)
      a.count[w * slots + i] = 0;
    index_jobs<64>(a, loc, g);
    jobs128(a, loc, sl, w, g);
    mark(a, 3);
    if (!(threadIdx.x | blockIdx.x)) Atomic(a.s->arrived).store(g, cuda::memory_order_release);
  }
  if (!(threadIdx.x | blockIdx.x)) a.s->consumer = g - 1;
}
extern "C" int launch(Args* a, int blocks, int comm, int B, cudaStream_t calc, cudaStream_t disp) {
  if (a->percent < 1 || a->W % a->percent || comm < a->percent || a->burst != 1) return 1;
  if (a->M < 2048 || B != 64 || !a->serial || !a->lead) return 1;
  prepare<<<blocks * 4, 128, 0, calc>>>(*a);
  wave128<<<blocks + comm, 256, 0, calc>>>(*a);
  reduce_source<<<blocks * 4, 128, 0, calc>>>(*a);
  return cudaGetLastError();
}
extern "C" int occupancy(int b, int fused) {
  int n = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, wave128, 256, 0);
  return n;
}
extern "C" int preload(cudaStream_t s) {
  Args a{};
  wave128<<<1, 256, 0, s>>>(a);
  return cudaStreamSynchronize(s);
}
