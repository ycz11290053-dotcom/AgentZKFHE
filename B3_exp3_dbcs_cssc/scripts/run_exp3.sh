#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:-3b}" # all | 3a | 3b
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${EXP_DIR}"

mkdir -p results build

echo "================================================================================"
echo "[B3] AgentZKFHE 1.1 Dialogue 3 Benchmark (stage=${STAGE})"
echo "Time : $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "Host : $(hostname) | CPU: $(lscpu | awk -F: '/Model name/{print $2; exit}' | xargs)"
echo "================================================================================"

cmake -S scripts -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

if [[ "${STAGE}" == "all" || "${STAGE}" == "3a" ]]; then
  echo ""
  echo "[Stage 3A] Running bench_static_dp_cssc..."
  ./build/bench_static_dp_cssc --data-dir data/prepared --out-dir results 2>&1 | tee results/run_exp3a.log
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "3b" ]]; then
  echo ""
  echo "[Stage 3B] Running bench_dynamic_ablation..."
  ./build/bench_dynamic_ablation --data-dir data/prepared --out-dir results 2>&1 | tee results/run_exp3b.log
fi

echo ""
echo "[B3 Completed] Output files under ${EXP_DIR}/results:"
ls -lh results/