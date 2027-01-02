#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
using bf = __nv_bfloat16;
using u8 = unsigned char;
using U = unsigned;
#define D __device__ __forceinline__
D U cvt(float a, float b, float c, float d) {
  return __nv_cvt_float2_to_fp8x2({a, b}, __NV_SATFINITE, __NV_E4M3) |
         (U(__nv_cvt_float2_to_fp8x2({c, d}, __NV_SATFINITE, __NV_E4M3)) << 16);
}
D U quant4(float a, float b, float c, float d, u8 *sf) {
  float m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
#pragma unroll
  for (int i = 4; i; i /= 2) m = fmaxf(m, __shfl_xor_sync(~0, m, i));
  int e = min(127, __float2int_ru(log2f(fmaxf(1.e-10f, m / 448.f))));
  if (!(threadIdx.x & 7)) *sf = e + 127;
  float r = __int_as_float((127 - e) << 23);
  return cvt(a * r, b * r, c * r, d * r);
}
D void quant_input(const bf *x, u8 *y, int h, int t) {
  bf a[4];
  *(uint2 *)a = ((const uint2 *)x)[t];
  ((U *)y)[t] = quant4(float(a[0]), float(a[1]), float(a[2]), float(a[3]), y + h + t / 8);
}
struct Matrix {
  const u8 *a, *s;
};
#ifndef PREFETCH
#define PREFETCH 2
#endif
static_assert(PREFETCH == 1 || PREFETCH == 2);
template <int B>
struct Tile {
  struct alignas(16) Page {
    uint2 a[4][4][32];
    U sa[64];
    U x[B][36];
    U sx[B];
  } p[PREFETCH + 1];
};
template <int B>
union Scratch {
  Tile<B> tile;
  float z[B][64];
};
D void cg(void *d, const void *s) {
#ifdef SECTOR
  // Request a full L2 line on each aligned, coalesced weight transfer.
  asm volatile(
      "cp.async.cg.shared.global.L2::256B [%0],[%1],16;" ::"r"((U)__cvta_generic_to_shared(d)),
      "l"(s)
      : "memory");
  return;
#endif
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"((U)__cvta_generic_to_shared(d)),
               "l"(s)
               : "memory");
}
D void ca(void *d, const void *s) {
  asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"((U)__cvta_generic_to_shared(d)),
               "l"(s)
               : "memory");
}
template <int B>
D void load(typename Tile<B>::Page &p, Matrix w, int k, const u8 *x, int K,
            const int (&rows)[(B + 15) / 16]) {
  int t = threadIdx.x;
  cg((uint4 *)p.a + t, (uint4 *)w.a + k * 256 + t);
  cg((uint4 *)p.a + t + 128, (uint4 *)w.a + k * 256 + t + 128);
#if SYNC_SCALE
  if (t < 16) ((uint4 *)p.sa)[t] = ((uint4 *)w.s)[k * 16 + t];
#else
  if (t < 16) cg((uint4 *)p.sa + t, (uint4 *)w.s + k * 16 + t);
#endif
#pragma unroll
  for (int j = 0; j < B; j += 16) {
    int r = j + t / 8;
    if (r < B) {
      const u8 *src = x + size_t(rows[j / 16]) * (K + ((K / 32 + 15) & ~15));
      ca((uint4 *)p.x[r] + (t % 8), src + 128 * k + (t % 8) * 16);
      if (t % 8 == 0)
        asm volatile(
            "cp.async.ca.shared.global [%0],[%1],4;" ::"r"((U)__cvta_generic_to_shared(p.sx + r)),
            "l"(src + K + 4 * k)
            : "memory");
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int byte>
D void mma(float *a, uint2 w, U x1, U x2, U sa, U sb) {
  constexpr U mask = 0x3c3c3c3c;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3."
      "f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,0},%11,{%12,0};"
      : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
      : "r"((w.x << 2) & mask), "r"((w.y << 2) & mask), "r"((w.x >> 2) & mask),
        "r"((w.y >> 2) & mask), "r"(x1), "r"(x2), "r"(sa), "r"(sb), "n"(byte));
}
template <int B, int j>
D void part(typename Tile<B>::Page &p, float (&a)[B / 8][4]) {
  int t = threadIdx.x, l = t % 32, w = t / 32, r = l / 4;
  uint2 wt = p.a[w][j][l];
  U sa = p.sa[w * 16 + r + (l % 2) * 8];
#pragma unroll
  for (int n = 0; n < B / 8; n += 2) {
    int row = r + n * 8;
    if constexpr (B == 8) {
      mma<j>(a[n], wt, p.x[row][8 * j + l % 4], p.x[row][8 * j + 4 + l % 4], sa, p.sx[row]);
    } else {
      U v[4];
      U ptr =
          __cvta_generic_to_shared(&p.x[n * 8 + l % 8 + 8 * (l >> 4)][8 * j + 4 * ((l >> 3) & 1)]);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                   : "r"(ptr));
      mma<j>(a[n], wt, v[0], v[1], sa, p.sx[row]);
      mma<j>(a[n + 1], wt, v[2], v[3], sa, p.sx[row + 8]);
    }
  }
}
struct Chunk {
  int e, n;
  int *ids;
};
template <int B>
D void dot(Scratch<B> &sm, Matrix w, int tile, int K, const u8 *x, Chunk c, int div) {
  int t = threadIdx.x, l = t % 32, r = t / 8;
  int row[(B + 15) / 16];
#pragma unroll
  for (int i = 0; i < (B + 15) / 16; i++)
    row[i] = (r + i * 16 < c.n && r + i * 16 < B) ? c.ids[r + i * 16] / div : 0;
  int ks = K / 128;
  w.a += size_t(tile) * ks * 4096;
  w.s += size_t(tile) * ks * 256;
  float a[B / 8][4] = {};
  auto &p = sm.tile.p;
  load<B>(p[0], w, 0, x, K, row);
  if constexpr (PREFETCH == 2) load<B>(p[1], w, 1, x, K, row);
#pragma unroll 1
  for (int k = 0; k < ks; k++) {
    if (PREFETCH == 2 && k + 1 < ks)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (k + PREFETCH < ks) load<B>(p[(k + PREFETCH) % (PREFETCH + 1)], w, k + PREFETCH, x, K, row);
    auto &q = p[k % (PREFETCH + 1)];
    part<B, 0>(q, a);
    part<B, 1>(q, a);
    part<B, 2>(q, a);
    part<B, 3>(q, a);
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < B / 8; n++)
#pragma unroll
    for (int j = 0; j < 4; j++)
      sm.z[n * 8 + (l % 4) * 2 + j % 2][(t / 32) * 16 + l / 4 + (j / 2) * 8] = a[n][j];
  __syncthreads();
}
template <int B>
D void activate(Scratch<B> &sm, Chunk c, int col, int I, int limit, const float *scores, u8 *out) {
  int t = threadIdx.x, j = 4 * (t % 8);
#pragma unroll
  for (int first = 0; first < B; first += 16) {
    int r = t / 8 + first;
    if (r < B) {
      int idx = r < c.n ? c.ids[r] : 0;
      float v[4];
#pragma unroll
      for (int n = 0; n < 4; n++) {
        float g = float(bf(sm.z[r][j + n])), u = float(bf(sm.z[r][j + n + 32]));
        if (limit) {
          g = fminf(g, limit);
          u = fminf(fmaxf(u, -limit), limit);
        }
        v[n] = g / (1 + __expf(-g)) * u * scores[idx];
      }
      u8 *y = out + size_t(idx) * (I + ((I / 32 + 15) & ~15));
      u8 *sf = y + I + col;
      // Zero-fill lanes have no global writes, including the scale.
      float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
      for (int i = 4; i; i /= 2) m = fmaxf(m, __shfl_xor_sync(~0, m, i));
      if (r < c.n) {
        int e = min(127, __float2int_ru(log2f(fmaxf(1.e-10f, m / 448.f))));
        if (!j) *sf = e + 127;
        float f = __int_as_float((127 - e) << 23);
        *(U *)(y + col * 32 + j) = cvt(v[0] * f, v[1] * f, v[2] * f, v[3] * f);
      }
    }
  }
}
template <int B>
D uint4 extract(Scratch<B> &sm, int row, int j) {
  uint4 a;
#pragma unroll
  for (int l = 0; l < 4; l++)
    ((__nv_bfloat162 *)&a)[l] =
        __floats2bfloat162_rn(sm.z[row][j + l * 2], sm.z[row][j + l * 2 + 1]);
  return a;
}
