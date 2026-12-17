#!/bin/bash
# Pipeline of the pT > 0.8 GeV study (Table I, Fig. 2, Tables II-III of the report).
# Usage: bash scripts/run/pt800.sh <step> [args]
#   precut <split> <chunk>  cut the full graphs to pT > 0.8 GeV, 1000 events per chunk (CPU)
#   train                   FP32 baseline, 20 epochs
#   qat1 | qat2 | qat3      INT8 QAT stages, each from the best checkpoint of the previous one
#                           (qat1 also writes the INT8 PTQ metrics: ptq_metrics.json)
#   physics                 FP32 / PTQ / QAT on the 10k test events: efficiencies, purity, AUC, broken tracks (Table I)
#   sensitivity [exp]       Fig. 2: one component / layer at a time (INT8 PTQ, FP16, 4-bit on the QAT model), 100 val events
#   sensitivity-aggr        per-layer scan with recalibrated ranges + 4-bit / FP16 aggregation, 1000 val events
#   bench                   TensorRT latency, memory and per-layer profile (Tables II-III, needs tensorrt)
# Checkpoints: FP32_CKPT / QAT_CKPT override; otherwise own run, else $CKPT_DIR/pt800_{fp32,int8_qat}.ckpt.
source "$(dirname "$0")/common.sh"
P=$CFG/pt800
S=$RUN_DIR/pt800
step=${1:?step}; shift
fp32() { echo "${FP32_CKPT:-$(pick_ckpt $S/ignn2_pt800 pt800_fp32.ckpt)}"; }
qat() { echo "${QAT_CKPT:-$(pick_ckpt $S/ignn2_pt800_qat_int8_v2 pt800_int8_qat.ckpt)}"; }

case $step in
  precut) python "$ROOT/scripts/data/precut_modulemap.py" --split "$1" --chunk "$2" --chunk-size 1000 ;;
  train) acorn_run train $P/gnn_train_ignn2_modulemap_pt800.yaml ;;
  qat1) acorn_run train $P/gnn_qat_int8_ignn2_modulemap_pt800.yaml -c "$(fp32)" --load_only_model_parameters true ;;
  qat2) acorn_run train $P/gnn_qat_int8_ignn2_modulemap_pt800_resume.yaml -c "$(best_ckpt $S/ignn2_pt800_qat_int8)" --load_only_model_parameters true ;;
  qat3) acorn_run train $P/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml -c "$(best_ckpt $S/ignn2_pt800_qat_int8_resume)" --load_only_model_parameters true ;;
  physics)
    python "$ROOT/scripts/eval/compare_int8_physics_full.py" --config $P/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml --eval-config $P/gnn_eval_ignn2_modulemap_pt800.yaml --fp32-ckpt "$(fp32)" --qat-ckpt "$(qat)" --out $S/physics_full --splits testset --n-events 10000
    python "$ROOT/scripts/eval/compare_int8_counts.py" --config $P/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml --fp32-ckpt "$(fp32)" --qat-ckpt "$(qat)" --out $S/counts --splits testset --n-events 10000 ;;
  sensitivity)
    OUT=$S/sensitivity_runs CKPT_FP32="$(fp32)" CKPT_QAT="$(qat)" DATA=$PT800_DIR bash "$ROOT/scripts/eval/sensitivity/run_sensitivity.sh" "${@:-all}"
    python "$ROOT/scripts/eval/sensitivity/make_sensitivity_map.py" $S/sensitivity_runs $S/sensitivity_runs/sensitivity_map ;;
  sensitivity-aggr)
    python "$ROOT/scripts/eval/sensitivity_scan.py" --config $P/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml --ckpt "$(qat)" --out $S/sensitivity --modes w a wa --aggr-scan --low-bits 4 --n-val 1000 --n-calib 20 "$@" ;;
  bench)
    B=$S/deploy_bench
    python "$ROOT/scripts/deploy/bench_deploy.py" --config $P/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml --fp32-ckpt "$(fp32)" --qat-ckpt "$(qat)" --out $B --n-events 200 --n-timing 50 --gather-variants
    python "$ROOT/scripts/deploy/profile_trt.py" --config $P/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml --fp32-ckpt "$(fp32)" --bench-dir $B
    python "$ROOT/scripts/deploy/plot_int8_summary.py" --out $B/plots $([ -f $S/counts/summary.json ] && echo --counts $S/counts/summary.json --split testset) --bench $B/bench.json --profile $B/profile_summary.json --edges 41k ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
