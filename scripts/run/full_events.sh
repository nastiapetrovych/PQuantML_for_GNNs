#!/bin/bash
# Pipeline on full events (no pT cut, ~1.4M edges per event): latency of Tables II-III and track reconstruction.
# Usage: bash scripts/run/full_events.sh <step> [args]
#   train                     FP32, all 80k training events, 10 epochs (~15 h per epoch on one H100)
#   qat                       INT8 QAT fine-tuning of the FP32 model on 10k events, 3 epochs
#   track <ckpt> <tag> [w]    GNN scoring + connected components/walkthrough track building + track evaluation
#                             on the first 1000 test events -> $RUN_DIR/full_events/tb_<tag>/track/results_summary_ATLAS.txt
#   bench                     TensorRT latency / memory / profile on 30 test events (needs tensorrt)
# Checkpoints: FP32_CKPT / QAT_CKPT override; otherwise own run, else $CKPT_DIR/full_{fp32,int8_qat}.ckpt.
source "$(dirname "$0")/common.sh"
F=$CFG/full_events
S=$RUN_DIR/full_events
step=${1:?step}; shift
fp32() { echo "${FP32_CKPT:-$(pick_ckpt $S/ignn2_h128_fp32_80k full_fp32.ckpt)}"; }
qat() { echo "${QAT_CKPT:-$(pick_ckpt $S/ignn2_h128_qat_int8_ft10k full_int8_qat.ckpt)}"; }

case $step in
  train) acorn_run train $F/gnn_train_ignn2_modulemap_nocut_80k.yaml ;;
  qat) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True acorn_run train $F/gnn_qat_int8_ignn2_modulemap_nocut_80k_ft10k.yaml -c "$(fp32)" --load_only_model_parameters true ;;
  track)
    CKPT=${1:?ckpt}; TAG=${2:?tag}; W=${3:-1}  # more than 1 worker deadlocked in CCandWalk on our nodes
    OUT=$S/tb_$TAG; mkdir -p $OUT/configs
    for s in gnn_infer gnn_eval track_infer track_eval; do sed -e "s/@TAG@/$TAG/g" -e "s/@WORKERS@/$W/g" $F/tb_template_${s}_nocut.yaml > $OUT/configs/$s.yaml; done
    acorn_run infer $OUT/configs/gnn_infer.yaml -c "$CKPT"
    acorn_run eval $OUT/configs/gnn_eval.yaml -c "$CKPT" -d testset
    acorn_run infer $OUT/configs/track_infer.yaml
    acorn_run eval $OUT/configs/track_eval.yaml -d testset
    cat $OUT/track/results_summary_ATLAS.txt ;;
  bench)
    B=$S/deploy_bench
    python "$ROOT/scripts/deploy/bench_deploy.py" --config $F/gnn_qat_int8_ignn2_modulemap_nocut_80k_ft10k.yaml --fp32-ckpt "$(fp32)" --qat-ckpt "$(qat)" --out $B --n-events 30 --n-timing 20 --reps 10 --gather-variants
    python "$ROOT/scripts/deploy/profile_trt.py" --config $F/gnn_qat_int8_ignn2_modulemap_nocut_80k_ft10k.yaml --fp32-ckpt "$(fp32)" --bench-dir $B
    python "$ROOT/scripts/deploy/plot_int8_summary.py" --out $B/plots --bench $B/bench.json --profile $B/profile_summary.json --edges 1.2M ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
