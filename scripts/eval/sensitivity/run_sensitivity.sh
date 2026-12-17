#!/bin/bash
# Usage: bash scripts/eval/sensitivity/run_sensitivity.sh {ptq|ptq_v1|ptq_layer|fp16|qat|qat_layer|schemes|all}
# Defaults from env.sh: DATA=$PT800_DIR, CKPT_FP32/CKPT_QAT=$CKPT_DIR/pt800_{fp32,int8_qat}.ckpt, OUT=$RUN_DIR/pt800/sensitivity_runs
set -eo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$REPO"
[ -f env.sh ] && source env.sh
DATA=${DATA:-${PT800_DIR:-}} CKPT_FP32=${CKPT_FP32:-${CKPT_DIR:+$CKPT_DIR/pt800_fp32.ckpt}} CKPT_QAT=${CKPT_QAT:-${CKPT_DIR:+$CKPT_DIR/pt800_int8_qat.ckpt}}
export KERAS_BACKEND=torch WANDB_MODE=offline PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
: "${CKPT_FP32:?set CKPT_FP32}" "${DATA:?set DATA}"
OUT=${OUT:-${RUN_DIR:-results}/pt800/sensitivity_runs}

V2=configs/local/pt800/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml
V1=configs/local/pt800/gnn_qat_int8_ignn2_modulemap_pt800.yaml
SCAN=(python -u scripts/eval/sensitivity/sensitivity_single.py --input-dir "$DATA" --n-calib 20 --n-val 100)
TOL='(edge|node)_network\.[0-2]\.|node_network\.7\.|edge_output_transform\.'

need_qat() { : "${CKPT_QAT:?set CKPT_QAT}"; }

run() {
    case "$1" in
    ptq)
        "${SCAN[@]}" --config $V2 --ckpt "$CKPT_FP32" --granularity group --modes wa w a --out "$OUT/fp32_int8ptq_group" ;;
    ptq_v1)
        "${SCAN[@]}" --config $V1 --ckpt "$CKPT_FP32" --granularity group --modes wa w a --out "$OUT/fp32_int8ptq_group_encinput16" ;;
    ptq_layer)
        "${SCAN[@]}" --config $V1 --ckpt "$CKPT_FP32" --granularity layer --modes wa --out "$OUT/fp32_int8ptq_layer_encinput16" ;;
    fp16)
        "${SCAN[@]}" --config $V2 --ckpt "$CKPT_FP32" --granularity group --modes fp16 --out "$OUT/fp32_fp16_group" ;;
    qat)
        need_qat
        "${SCAN[@]}" --config $V2 --ckpt "$CKPT_QAT" --fp32-ckpt "$CKPT_FP32" --bits 4 \
            --granularity group --modes wa w a float --out "$OUT/qat_int4_group" ;;
    qat_layer)
        need_qat
        "${SCAN[@]}" --config $V2 --ckpt "$CKPT_QAT" --fp32-ckpt "$CKPT_FP32" --bits 4 \
            --granularity layer --modes wa --out "$OUT/qat_int4_layer" ;;
    schemes)
        need_qat
        "${SCAN[@]}" --config $V2 --ckpt "$CKPT_QAT" --fp32-ckpt "$CKPT_FP32" --bits 4 \
            --scheme "early_W4A4=wa:$TOL" \
            --scheme "early_W4A8=w:$TOL" \
            --scheme 'early+node34_W4A4=wa:(edge|node)_network\.[0-2]\.|node_network\.[347]\.|edge_output_transform\.' \
            --scheme 'safe_W8A4=a:node_encoder\.|edge_network\.[01245]\.|node_network\.[0-57]\.|edge_decoder\.|edge_output_transform\.' \
            --out "$OUT/qat_schemes" ;;
    *) echo "unknown experiment: $1" >&2; exit 1 ;;
    esac
}

[ $# -eq 0 ] && { sed -n '2p' "$0"; exit 1; }
for e in "$@"; do
    if [ "$e" = all ]; then
        for x in ptq ptq_v1 ptq_layer fp16 qat qat_layer schemes; do run $x; done
    else
        run "$e"
    fi
done
