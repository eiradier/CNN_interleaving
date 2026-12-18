#!/bin/bash
# Reentrenamiento con delay spread aleatorio. Arranca cuando termina la cola b124.
cd ~/CNN_interleaving
export PATH=~/.conda/envs/cbi/bin:$PATH OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
PY="python -W ignore"
DS="30 45 70 100 150 200 300"          # ns, log-espaciado (TR 38.901: corto 30, nominal 100, largo 300)
DATA=20MHz_dmrs3_dsr
while ! grep -q B124_DONE logs_b124.out; do sleep 300; done
echo "INICIO $(date -Is)"

# 1) dataset: 24 x 1250 tramas de entrenamiento (antes 16) y 2 x 1000 de validación, solo CPU
J=logs/jobs_dsr_data.txt; : > $J
for s in $(seq 0 23); do
  echo "CUDA_VISIBLE_DEVICES= $PY experiments/step6_dataset.py --dmrs 3 --split train --frames 1250 --shard $s --ds_set $DS --tag _dsr > logs/dsr_data_train_$s.log 2>&1" >> $J
done
for s in 0 1; do
  echo "CUDA_VISIBLE_DEVICES= $PY experiments/step6_dataset.py --dmrs 3 --split val --frames 1000 --shard $s --ds_set $DS --tag _dsr > logs/dsr_data_val_$s.log 2>&1" >> $J
done
xargs -P 24 -I{} bash -c "{}" < $J
echo "DATASET $(date -Is) $(du -sh ~/cbi_data/$DATA | cut -f1)"

# 2) entrenamiento, mismas configuraciones que los modelos originales
( $PY experiments/step7_train_srcnn.py --data $DATA --arch resnet --extras --loss nmse --tag _resnet --device cuda:0 > logs/train_dsr_resnet.log 2>&1 ) &
( $PY experiments/step7_train_srcnn.py --data $DATA --L_img 14 --device cuda:1 > logs/train_dsr_srcnn.log 2>&1
  $PY experiments/step7_train_srcnn.py --data $DATA --arch unet --extras --loss nmse --tag _unet --device cuda:1 > logs/train_dsr_unet.log 2>&1 ) &
wait
echo "ENTRENADO $(date -Is)"

# 3) NMSE (canal de referencia + no vistos + 30 ns) y 4) BLER en 16QAM, P = 14, g = 2 y 6
J=logs/jobs_dsr_eval.txt; : > $J
NEW="${DATA}_L14 ${DATA}_L14_resnet ${DATA}_L14_unet"
OLD="20MHz_dmrs3_L14 20MHz_dmrs3_L14_resnet 20MHz_dmrs3_L14_unet"
k=0
for m in $NEW; do
  echo "CUDA_VISIBLE_DEVICES=$((k++ % 2)) $PY experiments/step7_eval_nmse.py --model $m --speeds 120 350 500 > logs/dsr_nmse_$m.log 2>&1" >> $J
  for c in CDL-B:100 CDL-E:100 CDL-C:300 CDL-C:30; do IFS=: read ch ds <<< "$c"
    echo "CUDA_VISIBLE_DEVICES=$((k++ % 2)) $PY experiments/step7_eval_nmse.py --model $m --speeds 120 350 500 --channel $ch --delay_spread $ds --tag _mm_${ch}_${ds}ns > logs/dsr_nmse_${m}_${ch}_${ds}.log 2>&1" >> $J
  done
done
for m in $OLD; do
  echo "CUDA_VISIBLE_DEVICES=$((k++ % 2)) $PY experiments/step7_eval_nmse.py --model $m --speeds 120 350 500 --channel CDL-C --delay_spread 30 --tag _mm_CDL-C_30ns > logs/dsr_nmse_${m}_CDL-C_30.log 2>&1" >> $J
done
for m in $NEW; do
  for c in CDL-C:100 CDL-B:100 CDL-E:100 CDL-C:300; do IFS=: read ch ds <<< "$c"
    echo "CUDA_VISIBLE_DEVICES=$((k++ % 2)) $PY experiments/step7_bler_cnn.py --model $m --speeds 350 500 --cases 20MHz_16QAM --g 2 6 --P 14 --channel $ch --delay_spread $ds --out results/parts/step7_bler_cnn__dsr_${m}_${ch}_${ds}.csv > logs/dsr_bler_${m}_${ch}_${ds}.log 2>&1" >> $J
  done
done
xargs -P 24 -I{} bash -c "{}" < $J
$PY experiments/merge_results.py > logs/merge_dsr.log 2>&1
echo "DSR_DONE $(date -Is)"
