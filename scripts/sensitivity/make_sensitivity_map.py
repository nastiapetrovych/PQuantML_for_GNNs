#!/usr/bin/env python
"""Usage: python make_sensitivity_map.py results/sensitivity plots/sensitivity_map"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

res, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
COMPS = (
    ["node_encoder", "edge_encoder"] + [f"{k}_network.{i}" for i in range(8) for k in ("edge", "node")] + ["edge_decoder", "edge_output_transform"]
)
LAB = {"node_encoder": "N enc", "edge_encoder": "E enc", "edge_decoder": "dec", "edge_output_transform": "out"}
for i in range(8):
    LAB[f"edge_network.{i}"] = f"E{i}"
    LAB[f"node_network.{i}"] = f"N{i}"

ptq = pd.read_csv(os.path.join(res, "fp32_int8ptq_group.csv"))
qat = pd.read_csv(os.path.join(res, "qat_int4_group.csv"))


def row(df, mode):
    d = df[df["mode"] == mode].set_index("target")
    return [-100 * d.loc[c, "d_target_eff"] for c in ["ALL"] + COMPS]


rows = {"INT8 PTQ": row(ptq, "wa"), "W4": row(qat, "w"), "A4": row(qat, "a"), "W4A4": row(qat, "wa")}
M = np.array(list(rows.values()))
cols = ["all"] + [LAB[c] for c in COMPS]

FLOOR, TOP = 0.01, 100
fig, ax = plt.subplots(figsize=(7.1, 1.55))
shown = np.clip(M, FLOOR, TOP)
im = ax.imshow(shown, cmap="Blues", norm=LogNorm(vmin=FLOOR, vmax=TOP), aspect="auto")


def fmt(v):
    if abs(v) < 0.01:
        return "0"
    if abs(v) < 1:
        return f"{v:.2f}"[1:] if v > 0 else f"{v:.2f}"
    if abs(v) < 10:
        return f"{v:.1f}"
    return f"{v:.0f}"


for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=5.5, color="white" if shown[i, j] > 3 else "#191919")
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, fontsize=6.5)
ax.xaxis.tick_top()
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{r}" for r in rows], fontsize=6.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.axvline(0.5, color="white", lw=2)
ax.axhline(0.5, color="white", lw=2)
for x in (2.5, 18.5):
    ax.axvline(x, color="white", lw=1)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("eff. loss [pp]", fontsize=6)
cb.ax.tick_params(labelsize=5.5)
cb.set_ticks([0.01, 0.1, 1, 10, 100])
cb.set_ticklabels(["≤.01", ".1", "1", "10", "100"])
fig.tight_layout(pad=0.2)
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=300)
