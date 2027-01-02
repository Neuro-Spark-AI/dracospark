// MXFP4 shared expert, BF16 activations. K32 pages, eight stages.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
using bf = __nv_bfloat16;
using U = unsigned;
using u8 = unsigned char;
#define D __device__ __forceinline__
template <int M>
struct alignas(16) Page {
  u8 data[64][16];
  u8 scale[64];
  bf x[M][32];
};
D U pair16(u8 a, u8 sf) {
  // FP4 -> FP16 pair, then apply the exact power of two in half2.
  U b;
  U scale = __half_as_ushort(__float2half_rn(__int_as_float(U(sf) << 23))) * 0x10001u;
  asm volatile(
      "{.reg .b8 b0,b1;mov.b16 {b0,b1},%1; cvt.rn.f16x2.e2m1x2 %0,b0;}\n\tmul.rn.f16x2 %0,%0,%2;"
      : "=&r"(b)
      : "h"((unsigned short)a), "r"(scale));
  auto f = __half22float2(*(__half2 *)&b);
  auto v = __floats2bfloat162_rn(f.x, f.y);
  return *(U *)&v;
}
template <int M>
D void get(Page<M> &p, const u8 *s, const bf *x, int k, int K) {
  int t = threadIdx.x;
  if (t < 68)
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(
                     (U)__cvta_generic_to_shared((u8 *)p.data + t * 16)),
                 "l"(s + k * 1088 + 16 * t)
                 : "memory");
#pragma unroll
  for (int j = 0; j < 4 * M; j += 128) {
    int i = t + j;
    if (i < 4 * M)
      asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(
                       (U)__cvta_generic_to_shared((bf *)p.x + i * 8)),
                   "l"(x + (i / 4) * K + 32 * k + i % 4 * 8)
                   : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int M>
__global__ void gemm(const bf *x, const u8 *slab, bf *y, int K, int N) {
  constexpr int stages = 8;
  __shared__ Page<M> p[stages];
  int t = threadIdx.x, l = t % 32, row = t / 32 * 16 + l / 4;
  int ks = K / 32;
  auto a = slab + size_t(blockIdx.x) * ks * 1088;
  float acc[M / 8][4] = {};
#pragma unroll
  for (int i = 0; i < 7; i++) get(p[i], a, x, i, K);
#pragma unroll 1
  for (int i = 0; i < ks; i++) {
    if (i + 7 < ks)
      asm volatile("cp.async.wait_group 6;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (i + 7 < ks) get(p[(i + 7) & 7], a, x, i + 7, K);
    auto &q = p[i & 7];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int c = h * 8 + l % 4;
      U w0 = pair16(q.data[row][c], q.scale[row]);
      U w1 = pair16(q.data[row + 8][c], q.scale[row + 8]);
      U w2 = pair16(q.data[row][c + 4], q.scale[row]);
      U w3 = pair16(q.data[row + 8][c + 4], q.scale[row + 8]);
#pragma unroll
      for (int j = 0; j < M / 8; j++) {
        U *in = (U *)q.x[j * 8 + l / 4];
        float *v = acc[j];
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
            : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(in[c]), "r"(in[c + 4]));
      }
    }
  }
#pragma unroll
  for (int j = 0; j < M / 8; j++)
#pragma unroll
    for (int u = 0; u < 4; u++)
      y[(j * 8 + (l % 4) * 2 + u % 2) * N + blockIdx.x * 64 + row + u / 2 * 8] = bf(acc[j][u]);
}
extern "C" int shmm(const bf *x, const u8 *b, bf *y, int M, int K, int N, cudaStream_t s) {
  if (M == 16)
    gemm<16><<<N / 64, 128, 0, s>>>(x, b, y, K, N);
  else if (M == 32)
    gemm<32><<<N / 64, 128, 0, s>>>(x, b, y, K, N);
  else if (M == 64)
    gemm<64><<<N / 64, 128, 0, s>>>(x, b, y, K, N);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}
extern "C" int persist(void *p, size_t len, cudaStream_t s) {
  int d = 0, n = 0, w = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&n, cudaDevAttrMaxPersistingL2CacheSize, d);
  cudaDeviceGetAttribute(&w, cudaDevAttrMaxAccessPolicyWindowSize, d);
  if (n < len || w < len) return -1;
  if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, len) != cudaSuccess) return -2;
  cudaStreamAttrValue a = {};
  a.accessPolicyWindow = {p, len, 1.0f, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming};
  return cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &a);
}
