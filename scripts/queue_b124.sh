#!/bin/bash
# Bloques 1, 2 y 4: espera a que acabe el BLER de SRCNN/U-Net y lanza la cola.
cd ~/CNN_interleaving
export PATH=~/.conda/envs/cbi/bin:$PATH OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
PY="python -W ignore"
J=logs/jobs_b124.txt
: > $J
i=0
gpu() { echo $(( $(wc -l < $J) % 2 )); }   # alterna por número de línea (sin estado en subshell)
NETS="srcnn:20MHz_dmrs3_L14 resnet:20MHz_dmrs3_L14_resnet unet:20MHz_dmrs3_L14_unet"
MM="CDL-B:100 CDL-E:100 CDL-C:300"

# --- Doppler erróneo en el LMMSE robusto (P = 14)
for v in 350 500; do for c in 20MHz_16QAM 20MHz_64QAM; do
  echo "$PY experiments/step5_ls.py --speeds $v --cases $c --P 14 --dmrs 3 --csi lmmse_robust --future 1 3 --doppler_scale 0.5 0.8 1.2 1.5 --out results/parts/step5_ls__dop_${v}_${c}.csv > logs/b1_dop_${v}_${c}.log 2>&1" >> $J
done; done
# (las NMSE con canales no vistos ya están hechas)
# --- bloque 1: referencias clásicas con P = 7 y 21
for v in 120 350 500; do for c in 20MHz_16QAM 20MHz_64QAM; do
  echo "$PY experiments/step3_perfect_csi.py --speeds $v --cases $c --P 7 21 --out results/parts/step3_perfect_csi__p721_${v}_${c}.csv > logs/b1_perfect_${v}_${c}.log 2>&1" >> $J
  for csi in ls lmmse lmmse_robust; do
    echo "$PY experiments/step5_ls.py --speeds $v --cases $c --P 7 21 --dmrs 3 --csi $csi --future 1 2 3 --out results/parts/step5_ls__p721_${v}_${c}_${csi}.csv > logs/b1_${csi}_${v}_${c}.log 2>&1" >> $J
  done
done; done
# --- bloque 2: BLER con canales no vistos (16QAM, 350/500 km/h, P = 14)
for c in $MM; do IFS=: read ch ds <<< "$c"
  echo "$PY experiments/step3_perfect_csi.py --speeds 350 500 --cases 20MHz_16QAM --P 14 --channel $ch --delay_spread $ds --out results/parts/step3_perfect_csi__mm_${ch}_${ds}.csv > logs/mm_perfect_${ch}_${ds}.log 2>&1" >> $J
  for csi in lmmse lmmse_robust; do
    echo "$PY experiments/step5_ls.py --speeds 350 500 --cases 20MHz_16QAM --P 14 --dmrs 3 --csi $csi --future 1 3 --channel $ch --delay_spread $ds --out results/parts/step5_ls__mm_${ch}_${ds}_${csi}.csv > logs/mm_${csi}_${ch}_${ds}.log 2>&1" >> $J
  done
  for n in $NETS; do IFS=: read net model <<< "$n"
    echo "CUDA_VISIBLE_DEVICES=$(gpu) $PY experiments/step7_bler_cnn.py --model $model --speeds 350 500 --cases 20MHz_16QAM --g 2 6 --P 14 --channel $ch --delay_spread $ds --out results/parts/step7_bler_cnn__mm_${net}_${ch}_${ds}.csv > logs/mm_${net}_${ch}_${ds}.log 2>&1" >> $J
  done
done
# --- bloque 1: CNN con P = 7, 14, 21, 28 y g = 0..8 (lo ya simulado se salta)
for v in 350 500 120; do for c in 20MHz_16QAM 20MHz_64QAM; do for g in 0 1 2 3 4 6 8; do
  for n in $NETS; do IFS=: read net model <<< "$n"
    echo "CUDA_VISIBLE_DEVICES=$(gpu) $PY experiments/step7_bler_cnn.py --model $model --speeds $v --cases $c --g $g --P 7 14 21 28 --out results/parts/step7_bler_cnn__b1_${net}_${v}_${c}_g$g.csv > logs/b1_${net}_${v}_${c}_g$g.log 2>&1" >> $J
  done
done; done; done
echo "trabajos: $(wc -l < $J)"

while ! grep -q BLER_CNN2_DONE logs_bler_cnn2.out; do sleep 120; done
$PY experiments/merge_results.py > logs/merge_b124_pre.log 2>&1
echo "COLA_INICIO $(date -Is)"
xargs -P 24 -I{} bash -c "{}" < $J
$PY experiments/merge_results.py > logs/merge_b124.log 2>&1
echo "COLA_FIN $(date -Is)"
# --- bloque 4: complejidad, con la máquina libre para que los tiempos sean fiables
CUDA_VISIBLE_DEVICES=0 $PY experiments/step7_complexity.py > logs/complexity.log 2>&1
echo "B124_DONE $(date -Is)"
