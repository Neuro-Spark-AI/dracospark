#include <cuda_runtime.h>
#include <cstdint>
extern "C" int handle(cudaIpcMemHandle_t *h, void *p) { return cudaIpcGetMemHandle(h, p); }
extern "C" int openmem(void **p, cudaIpcMemHandle_t *h) {
  return cudaIpcOpenMemHandle(p, *h, cudaIpcMemLazyEnablePeerAccess);
}
extern "C" int closemem(void *p) { return cudaIpcCloseMemHandle(p); }
extern "C" int alloc(void **p, size_t n) {
  auto rc = cudaMalloc(p, n);
  if (rc) return rc;
  return cudaMemset(*p, 0, n);
}
extern "C" int release(void *p) { return cudaFree(p); }
__device__ inline void send(int *p, int v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ inline int recv(int *p) {
  int v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline unsigned long long now() {
  unsigned long long v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  return v;
}
__global__ void ping(int *local, int *peer, int src, int seq, int *out) {
  auto begin = now();
  for (int i = 1; i <= 256; i++) {
    int v = seq * 1024 + i;
    if (src) {
      *((volatile int *)peer + 32) = v ^ 0x312314;
      __threadfence_system();
      send(peer, v);
    }
    while (recv(local) != v)
      if (now() - begin > 2000000000ull) {
        out[0] = -1;
        return;
      }
    if (!src) {
      if (*((volatile int *)local + 32) != (v ^ 0x312314)) out[1] = 1;
      __threadfence_system();
      send(peer, v);
    }
    if (i == 16) begin = now();
  }
  out[0] = int((now() - begin) / 240);
}
__global__ void move(uint4 *src, uint4 *dst, int n) {
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x)
    dst[i] = src[i];
}
template <int C>
__global__ void readall(const uint4 *src, int n, int *sink) {
  __shared__ uint4 buf[256];
  int t = threadIdx.x, s = 0;
  for (int i = t + blockIdx.x * 256; i < n; i += gridDim.x * 256) {
    if (C) {
      asm volatile(
          "cp.async.cg.shared.global [%0],[%1],16; cp.async.commit_group; cp.async.wait_group 0;" ::
              "r"((unsigned)__cvta_generic_to_shared(buf + t)),
          "l"(src + i)
          : "memory");
      uint4 a = buf[t];
      s += a.x ^ a.y ^ a.z ^ a.w;
    } else {
      uint4 a;
      asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
                   : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                   : "l"(src + i));
      s += a.x ^ a.y ^ a.z ^ a.w;
    }
  }
  if (C) asm volatile("cp.async.wait_all;" ::: "memory");
  for (int j = 16; j; j /= 2) s ^= __shfl_xor_sync(0xffffffff, s, j);
  if (t % 32 == 0) sink[8 * blockIdx.x + t / 32] = s;
}
extern "C" int test(int op, void *a, void *b, int n, int blocks, int *out, cudaStream_t stream) {
  if (op == 0) ping<<<1, 1, 0, stream>>>((int *)a, (int *)b, blocks, n, out);
  if (op == 1) move<<<blocks, 256, 0, stream>>>((uint4 *)a, (uint4 *)b, n / 16);
  if (op == 2) readall<1><<<blocks, 256, 0, stream>>>((uint4 *)a, n / 16, out);
  if (op == 3) readall<0><<<blocks, 256, 0, stream>>>((uint4 *)a, n / 16, out);
  return cudaGetLastError();
}
