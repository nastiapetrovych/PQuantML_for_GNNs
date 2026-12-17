# Sensitivity analysis

Precision of one component (20 MLPs) or one linear layer (59) is changed at a time, the rest of the network is unchanged. Each variant is compared with its starting model on the same events.

| File | |
|---|---|
| `sensitivity_single.py` | scan, writes `sensitivity.csv` |
| `run_sensitivity.sh` | experiments below |
| `make_sensitivity_map.py` | Fig. 2 (sensitivity map) from the CSVs of `run_sensitivity.sh` |

## Modes

| Checkpoint | Mode | Target |
|---|---|---|
| FP32 | `wa`, `w`, `a` | weights + inputs, weights, inputs quantized (PTQ, absmax calibration) |
| FP32 | `fp16` | weights, bias, inputs, outputs rounded to FP16 |
| quantized | `wa`, `w`, `a` | lowered to `--bits` without recalibration: weights get new integer bits from their per-channel absmax, input activations keep the integer bits of the INT8 model and lose fractional bits |
| quantized | `float` | back to FP32 |
| quantized | `--scheme NAME=MODE:REGEX` | several layers together |

## Run

Inputs:
- `DATA`: module-map graphs with $p_\mathrm{T} > 0.8$ GeV (`trainset/`, `valset/`) built from [ColliderML](https://huggingface.co/datasets/CERN/ColliderML-Release-1) `ttbar_pu200`. The first 20 training and 100 validation events (sorted file names) are used.
- `CKPT_FP32`: trained with `configs/pt800/gnn_train_ignn2_modulemap_pt800.yaml`.
- `CKPT_QAT`: trained with `configs/pt800/gnn_qat_int8_ignn2_modulemap_pt800_v2.yaml`, starting from `CKPT_FP32`.

```bash
source env.sh   # DATA defaults to $PT800_DIR, checkpoints to $CKPT_DIR/pt800_{fp32,int8_qat}.ckpt
bash scripts/eval/sensitivity/run_sensitivity.sh all
python scripts/eval/sensitivity/make_sensitivity_map.py $RUN_DIR/pt800/sensitivity_runs $RUN_DIR/figures/sensitivity_map
```

| Experiment | Checkpoint | Targets, modes | Output |
|---|---|---|---|
| `ptq` | FP32 | components, INT8 `wa` `w` `a` | `fp32_int8ptq_group.csv` |
| `ptq_v1` | FP32 | same, encoder inputs 16 bit | `fp32_int8ptq_group_encinput16.csv` |
| `ptq_layer` | FP32 | layers, INT8 `wa`, encoder inputs 16 bit | `fp32_int8ptq_layer_encinput16.csv` |
| `fp16` | FP32 | components, `fp16` | `fp32_fp16_group.csv` |
| `qat` | INT8 QAT | components, 4 bit `w` `a` `wa`, `float` | `qat_int4_group.csv` |
| `qat_layer` | INT8 QAT | layers, W4A4 | `qat_int4_layer.csv` |
| `schemes` | INT8 QAT | 4 mixed schemes | `qat_schemes.csv` |
