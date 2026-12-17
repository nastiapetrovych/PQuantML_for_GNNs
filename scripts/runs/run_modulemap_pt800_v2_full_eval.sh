#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
ENV=$PYENV
export PATH=${ENV:+$ENV/bin:}$PATH KERAS_BACKEND=torch WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
J=$SCRIPTS
D=$DATA_DIR/colliderml_modulemap_pt800
CFG=src/configs/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml
ECFG=src/configs/gnn_eval_ignn2_modulemap_pt800.yaml
FP32=$D/ignn2_pt800/frozen/ignn2_modulemap_pt800_epoch19.ckpt
QAT="$D/ignn2_pt800_qat_int8_v2/artifacts/best-i3tmpt0x-val_loss=0.004182-epoch=2.ckpt"
cd "$REPO"
echo "host: $(hostname)  start: $(date)"; nvidia-smi -L 2>/dev/null || true

echo "=== 1. physics full $(date)"
python $J/compare_int8_physics_full.py --config "$CFG" --eval-config "$ECFG" --fp32-ckpt "$FP32" --qat-ckpt "$QAT" --out $D/ignn2_pt800_v2_physics_full --splits valset testset --n-events 10000 --label "ColliderML ttbar PU200 module map, IGNN2 pT>0.8, QAT v2"

echo "=== 2. counts $(date)"
python $J/compare_int8_counts.py --config "$CFG" --fp32-ckpt "$FP32" --qat-ckpt "$QAT" --out $D/ignn2_pt800_v2_counts --splits valset testset --n-events 10000

echo "=== 3. TensorRT bench + profile $(date)"
bash $J/runs/run_bench_deploy.sh "$FP32" "$QAT" $D/ignn2_pt800_v2_deploy_bench --config "$CFG" --n-events 200 --n-timing 50 --gather-variants
bash $J/runs/run_profile_trt.sh "$FP32" $D/ignn2_pt800_v2_deploy_bench --config "$CFG"

echo "=== 4. plots $(date)"
B=$D/ignn2_pt800_v2_deploy_bench
python -I $J/plot_int8_summary.py --out $B/plots --counts $D/ignn2_pt800_v2_counts/summary.json --split testset --bench $B/bench.json --profile $B/profile_summary.json --edges 41k --label 't$\bar{\rm t}$, $p_{\rm T}$ > 0.8 GeV, module map'
echo "done: $(date)"
