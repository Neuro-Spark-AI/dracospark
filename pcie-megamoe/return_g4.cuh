// Already sorted by decreasing job size. Partition at roughly half the
// routed slots, not half the number of jobs. No route tags or host metadata.
// Both passes preserve direct BF16 slot writes. Only the return team waits.
template <int B>
D void early7(const Args &a, int g, int b) {
  int t = threadIdx.x, W = a.W, R = a.R, S = a.T * a.K, H = a.H, n = W * S;
  if (!b && !t)
    while (Atomic(a.s->phase_done).load(cuda::memory_order_acquire) < g) __nanosleep(48);
  grid(&a.s->txbar, a.reserved);
  int end = a.s->chunks;
  // [0,n) and [3n,4n) remain live in the queue. Expert sizes [2n,3n)
  // are dead once phase_done publishes the indexed jobs. PACK_EIGHT
  // reserves [4n,8n) for fragment descriptors followed by E spare words.
  int *group = a.queue + n, *order = a.queue + 2 * n, *len = a.queue + 8 * n;
  int cols = (H + 1023) / 1024;
  int cut = 0;
  // All sender CTAs derive the same split. Only thread 0 in each CTA
  // reads the histogram. The second pass may be empty.
  __shared__ int boundary;
  if (t == 0) {
    int total = 0, prefix = 0;
    for (int i = 0; i < end; i++) total += a.jobs[i].n;
    while (cut < end && prefix * 100 < total * a.percent) prefix += a.jobs[cut++].n;
    boundary = cut;
  }
  __syncthreads();
  cut = boundary;
  for (int i = b * 128 + t; i < n; i += 128 * a.reserved) group[i] = -1;
  grid(&a.s->txbar, a.reserved);
  for (int i = b * 128 + t; i < end * B; i += 128 * a.reserved) {
    int id = i / B;
    if (i % B < a.jobs[id].n) group[a.list[a.jobs[id].start + i % B]] = int(id >= cut);
  }
  grid(&a.s->txbar, a.reserved);
  // One warp per peer. Grow the two lists from opposite ends so there
  // is no extra queue space or per-token atomic allocation.
  int peer = 4 * b + t / 32, l = t % 32;
  if (peer < W) {
    int lo = 0, hi = 0;
    for (int j = 0; j < S; j += 32) {
      int idx = j + l, q = idx < S ? group[peer * S + idx] : -1;
      U low = __ballot_sync(~0, q == 0), high = __ballot_sync(~0, q == 1), before = (1u << l) - 1;
      if (q == 0) order[peer * S + lo + __popc(low & before)] = idx;
      if (q == 1) order[(peer + 1) * S - 1 - hi - __popc(high & before)] = idx;
      lo += __popc(low);
      hi += __popc(high);
    }
    if (!l) len[peer] = lo + (hi << 16);
  }
  for (int pass = 0; pass < 2; pass++) {
    int base = pass ? cut : 0, last = pass ? end : cut;
    if (base == last) continue;
    for (int j = base + b * 128 + t; j < last; j += 128 * a.reserved)
      while (Atomic(a.jobs[j].done).load(cuda::memory_order_acquire) < a.I / 32 + H / 64)
        __nanosleep(64);
    grid(&a.s->txbar, a.reserved);
    // Width need not be a multiple of the team count.
    int teams = a.ordered, team = b % teams, start = b / teams;
    int step = 1 + (a.reserved - 1 - team) / teams;
    for (int z = 1; z <= W / teams; z++) {
      int dst = R ^ ((z % (W / teams)) + team * (W / teams));
      int count = (len[dst] >> (pass * 16)) & 65535;
      View p(a, dst, g);
      for (int k = start; k < count * cols; k += step) {
        int j = pass ? S - 1 - k / cols : k / cols;
        int idx = order[dst * S + j], off = k % cols * 1024 + 8 * t;
        if (off < H)
          *(uint4 *)(p.ret + idx * H + off) = *(uint4 *)(a.temp + (dst * S + idx) * H + off);
      }
      grid(&a.s->txbar, a.reserved);
    }
  }
  if (!b && !t) Atomic(a.s->returned).store(g, cuda::memory_order_release);
}
