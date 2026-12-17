#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
D=$DATA_DIR/colliderml_modulemap_nocut
CFG=src/configs/gnn_train_ignn2_modulemap_nocut_80k_int8_pdp50.yaml
FP32=${FP32:-$D/ignn2_h128_fp32_80k/frozen/fp32_80k_epoch4.ckpt}
QAT=${QAT:-$D/ignn2_h128_int8_pdp50_80k/frozen/int8_pdp50_bench_e0_s4000.ckpt}
B=$D/deploy_bench
echo "=== bench $(date)"
bash $J/runs/run_bench_deploy.sh "$FP32" "$QAT" $B --config "$CFG" --n-events 30 --n-timing 20 --reps 10 --gather-variants
echo "=== profile $(date)"
bash $J/runs/run_profile_trt.sh "$FP32" $B --config "$CFG"
echo "=== plots $(date)"
python -I $J/plot_int8_summary.py --out $B/plots --bench $B/bench.json --profile $B/profile_summary.json --edges 1.2M
echo "done: $(date)"
