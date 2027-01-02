#define FLEXIBLE7 1
#define COMPACT7 1
// Combined activation/mask dispatch for the 4- and 8-row source batches.
// PACK_EIGHT binds independent 8-row descriptors to one shared weight tile.
#define PACK_EIGHT 1
#define SPECIAL_PROGRAM 1
#include "tier7.cuh"
#include "return_g4.cuh"
template <int B>
__global__ void micro(const __grid_constant__ Args a) {
  if (!a.M) return;
  __shared__ Scratch<B> sm;
  int b = blockIdx.x, t = threadIdx.x, H = a.H, W = a.W, R = a.R, K = a.K, T = a.T;
  int g = start_epoch(&a.s->consumer), width = gridDim.x - a.reserved;
  View loc(a, R, g);
  if (b >= width) {
#if COMPACT7
    early7<B>(a, g, b - width);
#else
    early<B>(a, g, b - width);
#endif
    return;
  }
  mark(a, 0);
  int stride = H + H / 32;
  if (b < a.reserved) {
    if (g > 2) {
      if (!b && t < W) wait(&loc.box->consumed[t], g - 2);
      grid(&a.s->barD, a.reserved);
    }
    int dst = b * 4 + t / 32;
    if (dst < W) {
      View to(a, dst, g);
      for (int j = t % 32; j < T * K; j += 32) {
        to.id[R * T * K + j] = a.ids[j];
        to.score[R * T * K + j] = a.score[j];
      }
    }
    int cols = (stride + 2047) / 2048;
    int m = b / cols, off = b % cols * 2048 + t * 16;
    int mask = 0;
    if (m < T) {
      for (int i = 0; i < K; i++) {
        int e = a.ids[m * K + i];
        if (e >= 0) mask |= 1 << (e / a.E);
      }
    }
    for (int i = b * 128 + t; i < T * (H / 4); i += a.reserved * 128) {
      int row = i / (H / 4);
      quant_input(a.x + row * H, a.local + row * stride, H, i % (H / 4));
    }
    grid(&a.s->barD, a.reserved);
    uint4 v;
    if (m < T && off < stride) v = *(uint4*)(a.local + m * stride + off);
    for (int z = 1; z <= W; z++) {
      int r = R ^ ((z + (b % a.burst)) & (W - 1));
      if ((mask & (1 << r)) && off < stride)
        *(uint4*)(View(a, r, g).act + (R * T + m) * stride + off) = v;
      if (z == W) grid(&a.s->barD, a.reserved);
    }
    if (!b && t < W) {
      __threadfence_system();
      signal(&View(a, t, g).box->ready[0][R], g);
    }
  }
  mark(a, 2);
  for (int j = b * 128 + t; j < W * T * K; j += 128 * width) a.count[j] = 0;
  index_jobs<B>(a, loc, g);
  if (!(b | t)) Atomic(a.s->phase_done).store(g, cuda::memory_order_release);
  process<B, true>(a, loc, g, 0, sm);
  mark(a, 3);
  epilogue(a, loc, g, 0, b, width, &a.s->barC);
  if (!(b | t)) a.s->consumer = g;
  mark(a, 4);
}
template <int B>
int invoke(Args* a, int blocks, cudaStream_t s) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks + a->reserved);
  cfg.blockDim = dim3(128);
  cfg.stream = s;
  cudaLaunchAttribute attr{};
  if (a->access) {
    attr.id = cudaLaunchAttributeAccessPolicyWindow;
    size_t len = min(size_t(a->H) * a->I * a->E, size_t(a->access) << 20);
    attr.val.accessPolicyWindow = {const_cast<u8*>(a->w1.a), len, 1.0f,
                                   cudaAccessPropertyPersisting, cudaAccessPropertyNormal};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  return cudaLaunchKernelEx(&cfg, micro<B>, *a);
}
extern "C" int launch(Args* a, int blocks, int comm, int B, cudaStream_t calc, cudaStream_t disp) {
  if (a->ordered <= 0 || a->W % a->ordered || comm < a->ordered || !a->burst) return 1;
  if (a->M > 8 || comm < a->T * ((a->H + a->H / 32 + 2047) / 2048)) return 1;
  if (B == 8) return invoke<8>(a, blocks, calc);
  if (B == 16) return invoke<16>(a, blocks, calc);
  return invoke<32>(a, blocks, calc);
}
extern "C" int occupancy(int b, int fused) {
  int n = 0;
  if (b == 8) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, micro<8>, 128, 0);
  if (b == 16) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, micro<16>, 128, 0);
  if (b == 32) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, micro<32>, 128, 0);
  return n;
}
extern "C" int preload(cudaStream_t s) {
  Args a{};
  micro<8><<<1, 128, 0, s>>>(a);
  micro<16><<<1, 128, 0, s>>>(a);
  micro<32><<<1, 128, 0, s>>>(a);
  return cudaStreamSynchronize(s);
}
