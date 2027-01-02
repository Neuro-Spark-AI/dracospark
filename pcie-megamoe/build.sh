#!/bin/bash
set -euo pipefail
for name in "$@"; do
  nvcc -O3 --use_fast_math -std=c++20 -gencode=arch=compute_120a,code=sm_120a -Xptxas=-v --shared -Xcompiler=-fPIC "$name.cu" -o "$name.so" 2>&1 | tee "$name.build"
  grep -q '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$name.build"
  ! grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$name.build" || exit 2
done
