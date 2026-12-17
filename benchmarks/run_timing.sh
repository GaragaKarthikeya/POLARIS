#!/usr/bin/env bash
# Build the C++ benchmark and run it 5 times pinned to one core, on an otherwise idle machine.
# The paper's numbers (benchmarks/timing.txt) were measured on an Intel Core i9-12900K, pinned to a P-core.
# usage: bash benchmarks/run_timing.sh [core] [output]
set -euo pipefail
cd "$(dirname "$0")"
CORE=${1:-0}; OUT=${2:-timing.txt}
g++ -O3 -march=native -std=c++17 bench_polaris.cpp -o bench_polaris_native
{ date; uptime; lscpu | grep "Model name"
  for i in 1 2 3 4 5; do echo "--- run $i"; taskset -c "$CORE" ./bench_polaris_native; done; } > "$OUT" 2>&1
echo "wrote $OUT"
