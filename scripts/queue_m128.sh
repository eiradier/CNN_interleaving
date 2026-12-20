#!/bin/bash
# Reentrenamiento con delay spread aleatorio y M = 128 coeficientes DCT.
cd ~/CNN_interleaving
export PATH=~/.conda/envs/cbi/bin:$PATH OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
PY="python -W ignore"
DS="30 45 70 100 150 200 300"
DATA=20MHz_dmrs3_dsr128
echo "INICIO $(date -Is)"
# datasets regenerables con su semilla (autorizado): pos1 y delay spread aleatorio con M = 64
rm -rf ~/cbi_data/20MHz_dmrs1 ~/cbi_data/20MHz_dmrs3_dsr
echo "BORRADOS $(quota -s 2>/dev/null | tail -n 1)"

# 1) dataset (6 en paralelo: la máquina comparte CPU con los trabajos de g = 0)
J=logs/jobs_m128_data.txt; : > $J
for s in $(seq 0 23); do
  echo "CUDA_VISIBLE_DEVICES= $PY experiments/step6_dataset.py --dmrs 3 --split train --frames 1250 --shard $s --M 128 --ds_set $DS --tag _dsr128 > logs/m128_data_train_$s.log 2>&1" >> $J
done
for s in 0 1; do
  echo "CUDA_VISIBLE_DEVICES= $PY experiments/step6_dataset.py --dmrs 3 --split val --frames 1000 --shard $s --M 128 --ds_set $DS --tag _dsr128 > logs/m128_data_val_$s.log 2>&1" >> $J
done
xargs -P 6 -I{} bash -c "{}" < $J
echo "DATASET $(date -Is) $(du -sh ~/cbi_data/$DATA | cut -f1) $(quota -s 2>/dev/null | tail -n 1)"

# 2) entrenamiento, mismas configuraciones
( $PY experiments/step7_train_srcnn.py --data $DATA --arch resnet --extras --loss nmse --tag _resnet --device cuda:0 > logs/train_m128_resnet.log 2>&1 ) &
( $PY experiments/step7_train_srcnn.py --data $DATA --L_img 14 --device cuda:1 > logs/train_m128_srcnn.log 2>&1
  $PY experiments/step7_train_srcnn.py --data $DATA --arch unet --extras --loss nmse --tag _unet --device cuda:1 > logs/train_m128_unet.log 2>&1 ) &
wait
echo "ENTRENADO $(date -Is)"

# 3) NMSE y 4) BLER (16QAM, P = 14, g = 2 y 6), cuando la CPU esté libre
while ! grep -q G0_DONE logs_g0.out; do sleep 300; done
J=logs/jobs_m128_eval.txt; : > $J
NEW="${DATA}_L14 ${DATA}_L14_resnet ${DATA}_L14_unet"
k=0
for m in $NEW; do
  echo "CUDA_VISIBLE_DEVICES=$((k++ % 2)) $PY experiments/step7_eval_nmse.py --model $m --speeds 120 350 500 > logs/m128_nmse_$m.log 2>&1" >> $J
  for c in CDL-B:100 CDL-E:100 CDL-C:300 CDL-C:30; do IFS=: read ch ds <<< "$c"
    echo "CUDA_VISIBLE_DEVICES=$((k++ % 2)) $PY experiments/step7_eval_nmse.py --model $m --speeds 120 350 500 --channel $ch --delay_spread $ds --tag _mm_${ch}_${ds}ns > logs/m128_nmse_${m}_${ch}_${ds}.log 2>&1" >> $J
  done
done
for m in $NEW; do
  for c in CDL-C:100 CDL-B:100 CDL-E:100 CDL-C:300; do IFS=: read ch ds <<< "$c"
    echo "CUDA_VISIBLE_DEVICES=$((k++ % 2)) $PY experiments/step7_bler_cnn.py --model $m --speeds 350 500 --cases 20MHz_16QAM --g 2 6 --P 14 --channel $ch --delay_spread $ds --out results/parts/step7_bler_cnn__m128_${m}_${ch}_${ds}.csv > logs/m128_bler_${m}_${ch}_${ds}.log 2>&1" >> $J
  done
done
xargs -P 24 -I{} bash -c "{}" < $J
$PY experiments/merge_results.py > logs/merge_m128.log 2>&1
echo "M128_DONE $(date -Is)"
