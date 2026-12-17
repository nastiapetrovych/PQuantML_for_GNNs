import argparse
import json

import pandas as pd
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True, help="sensitivity.csv")
    ap.add_argument("--base-config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--low-bits", type=int, default=4)
    ap.add_argument("--tol-eff", type=float, default=5e-4)
    ap.add_argument("--tol-pur", type=float, default=5e-4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.scan)
    df = df[df["mode"].isin(["w", "a", "wa"])]

    def ok(mode, layer):
        r = df[(df["mode"] == mode) & (df["target"] == layer)]
        return len(r) == 1 and r["d_target_eff"].iloc[0] >= -args.tol_eff and r["d_total_pur"].iloc[0] >= -args.tol_pur

    cfg = yaml.safe_load(open(args.base_config))
    q = cfg["quantization"]
    overrides = dict(q.get("layer_overrides") or {})
    plan = {}
    for layer in dict.fromkeys(df["target"]):
        w, a = ok("w", layer), ok("a", layer)
        if w and a and not ok("wa", layer):
            a = False
        s = {}
        if w:
            s["weight_bits"] = args.low_bits
        if a:
            s["data_bits"] = args.low_bits
        if s:
            overrides[layer] = {**overrides.get(layer, {}), **s}
        plan[layer] = {"w": args.low_bits if w else q["weight_bits"], "a": args.low_bits if a else q["data_bits"]}

    q["layer_overrides"] = overrides
    cfg["stage_dir"] = args.stage_dir
    cfg["group"] = "qat_mixed"
    cfg["lr"] = args.lr
    cfg["max_epochs"] = args.epochs
    cfg["patience"] = 2
    with open(args.out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    n_w = sum(v["w"] == args.low_bits for v in plan.values())
    n_a = sum(v["a"] == args.low_bits for v in plan.values())
    print(f"{len(plan)} layers: W{args.low_bits} on {n_w}, A{args.low_bits} on {n_a}; config -> {args.out}")
    with open(args.out.replace(".yaml", "_plan.json"), "w") as f:
        json.dump({"tol_eff": args.tol_eff, "tol_pur": args.tol_pur, "layers": plan}, f, indent=1)


if __name__ == "__main__":
    main()
