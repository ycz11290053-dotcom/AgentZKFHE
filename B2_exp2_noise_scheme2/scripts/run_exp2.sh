#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${EXP_DIR}"

mkdir -p results build

LOG_FILE="${EXP_DIR}/results/run_exp2.log"
exec > >(tee "${LOG_FILE}") 2>&1

echo "================================================================================"
echo "[B2] AgentZKFHE 1.1 Dialogue 2 Full Reproduction Run"
echo "Time : $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "Host : $(hostname) | CPU: $(lscpu | awk -F: '/Model name/{print $2; exit}' | xargs)"
echo "Dir  : ${EXP_DIR}"
echo "================================================================================"

echo ""
echo "[Step 1/3] Running Script 1: Theoretical Noise Screening & Core-SVP Security..."
python3 scripts/calc_security_noise_screen.py --out-dir results

echo ""
echo "[Step 2/3] Building Script 2: SEAL 4.1.2 Noise & Scheme 2 C++ Benchmark..."
cmake -S scripts -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

echo ""
echo "[Step 3/3] Running Script 2: Full SEAL Stress, U-Curve, Folding & Anti-Poisoning..."
./build/bench_noise_scheme2 \
  --routing-trace ../B1_exp1_marl/traces/trace_routing_N64_T30.json \
  --battle-trace ../B1_exp1_marl/traces/trace_battle_N64_T30.json \
  --out-dir results \
  --poison-trials 100

echo ""
echo "================================================================================"
echo "[B2 Completed] Result files under ${EXP_DIR}/results:"
ls -lh results/
echo "================================================================================"