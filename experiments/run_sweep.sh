#!/usr/bin/env bash
# Barrido completo en paralelo (CPU). Un trabajo por (paso, velocidad, caso[, estimador]),
# cada uno con su CSV en results/parts/. Se puede relanzar: salta lo hecho.
#
# Uso:  bash experiments/run_sweep.sh [TRABAJOS_EN_PARALELO] [HILOS_POR_TRABAJO]
#   p. ej. con 64 núcleos:  bash experiments/run_sweep.sh 16 4
# Al acabar:  python experiments/merge_results.py
#             python experiments/report_step3.py
#             python experiments/report_step5.py
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${1:-4}
THREADS=${2:-4}
mkdir -p results/parts logs
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=$THREADS

CASES3="20MHz_QPSK 20MHz_16QAM 20MHz_64QAM 100MHz_QPSK 100MHz_16QAM"
CASES5="20MHz_16QAM 20MHz_64QAM 100MHz_16QAM"

{
  # Paso 3: CSI perfecta a 120, 350 y 1000 km/h (500 km/h ya está hecho)
  for v in 120 350 1000; do for c in $CASES3; do
    echo "python -W ignore experiments/step3_perfect_csi.py --speeds $v --cases $c --P 14 28 --out results/parts/step3_perfect_csi__${v}_${c}.csv > logs/step3_${v}_${c}.log 2>&1"
  done; done
  # Paso 5: LS, LMMSE ideal y LMMSE robusto; pos1 y pos3; P = 14 y 28;
  # LMMSE con 1, 2 y 3 DMRS futuros
  for v in 120 350 500; do for c in $CASES5; do for e in ls lmmse lmmse_robust; do
    echo "python -W ignore experiments/step5_ls.py --speeds $v --cases $c --dmrs 1 3 --P 14 28 --csi $e --future 1 2 3 --out results/parts/step5_ls__${v}_${c}_${e}.csv > logs/step5_${v}_${c}_${e}.log 2>&1"
  done; done; done
} > logs/jobs.txt

echo "$(wc -l < logs/jobs.txt) trabajos, $JOBS en paralelo, $THREADS hilos cada uno"
xargs -P "$JOBS" -I{} bash -c "{}" < logs/jobs.txt
echo "Terminado. Ahora: python experiments/merge_results.py"
