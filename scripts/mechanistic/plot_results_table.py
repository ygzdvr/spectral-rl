#!/usr/bin/env python3
"""Generate a PNG table of mechanistic probe results (token accuracy)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv
from pathlib import Path

RESULTS_CSV = Path("/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100/results/mechanistic_accuracy.csv")
OUT_PATH = Path("/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100/results/mechanistic_results_table.png")

TASKS = [
    "copy", "induction", "selective_copy", "associative", "needle",
    "counting", "parity", "state_tracking",
    "copy_count", "state_retrieve", "selective_parity",
]
TASK_LABELS = [
    "Copy", "Induction", "Sel. Copy", "Associative", "Needle",
    "Counting", "Parity", "State Track.",
    "Copy+Count", "State+Ret.", "Sel.+Parity",
]
MIXERS = [
    "attn", "stu", "mamba",
    "attn_stu", "attn_mamba", "stu_mamba", "attn_stu_mamba",
    "alt_attn_stu", "alt_attn_mamba", "alt_stu_mamba", "alt_attn_stu_mamba",
]
MIXER_LABELS = [
    "Attn", "STU", "Mamba",
    "Attn+STU", "Attn+Mamba", "STU+Mamba", "Attn+STU+Mamba",
    "Alt Attn/STU", "Alt Attn/Mamba", "Alt STU/Mamba", "Alt Attn/STU/Mamba",
]

results = {}

with open(RESULTS_CSV) as f:
    for row in csv.DictReader(f):
        task, mixer = row["task"], row["mixer"]
        acc = row.get("token_accuracy", "")
        if acc:
            results[(task, mixer)] = float(acc)

# Build data matrix
n_mixers = len(MIXERS)
n_tasks = len(TASKS)
data = np.full((n_mixers, n_tasks), np.nan)
for i, mixer in enumerate(MIXERS):
    for j, task in enumerate(TASKS):
        if (task, mixer) in results:
            data[i, j] = results[(task, mixer)]

# Mean-center each task (no std normalization) so tasks with more spread
# naturally contribute more, and tasks where everyone fails similarly contribute little.
centered = np.full((n_mixers, n_tasks), np.nan)
for j in range(n_tasks):
    col = data[:, j]
    valid_mask = ~np.isnan(col)
    if valid_mask.sum() < 2:
        continue
    mu = col[valid_mask].mean()
    centered[valid_mask, j] = col[valid_mask] - mu
    # NaN rows get the worst centered value minus the task std
    centered[~valid_mask, j] = np.nanmin(centered[:, j]) - col[valid_mask].std()

# Average centered score per mixer, sort descending (higher = better)
avg_centered = np.nanmean(centered, axis=1)
sorted_idx = np.argsort(-avg_centered)
MIXERS_sorted = [MIXERS[i] for i in sorted_idx]
MIXER_LABELS_sorted = [MIXER_LABELS[i] for i in sorted_idx]
avg_centered_sorted = avg_centered[sorted_idx]
data = data[sorted_idx, :]

MIXERS = MIXERS_sorted
MIXER_LABELS = [f"{lbl} ({s:+.1%})" for lbl, s in zip(MIXER_LABELS_sorted, avg_centered_sorted)]

# Find best (max) per task column
best_per_task = {}
for j in range(n_tasks):
    col = data[:, j]
    valid = col[~np.isnan(col)]
    if len(valid) > 0:
        best_per_task[j] = np.nanmax(col)

# Color mapping: green = good (high acc), red = bad (low acc)
def acc_to_color(val, col_min, col_max):
    if np.isnan(val):
        return "#e8e8e8"
    if col_max == col_min:
        t = 1.0
    else:
        t = (val - col_min) / (col_max - col_min)
    t = np.clip(t, 0, 1)
    # Red (worst) -> White (mid) -> Green (best)
    if t < 0.5:
        r = 1.0
        g = 0.70 + 0.30 * (t / 0.5)
        b = 0.70 + 0.30 * (t / 0.5)
    else:
        r = 1.0 - 0.30 * ((t - 0.5) / 0.5)
        g = 0.95
        b = 0.70 + 0.05 * ((t - 0.5) / 0.5)
    return (r, g, b)

# Per-column stats for coloring
col_stats = {}
for j in range(n_tasks):
    col = data[:, j]
    valid = col[~np.isnan(col)]
    if len(valid) > 0:
        col_stats[j] = (valid.min(), valid.max())
    else:
        col_stats[j] = (0.0, 1.0)

# Create figure
fig, ax = plt.subplots(figsize=(17, 7.5))
ax.set_axis_off()
ax.set_title("Mechanistic Probes — Token Accuracy (higher is better)\nRows sorted by mean-centered score (avg. accuracy above task mean; tasks with more spread contribute more)",
             fontsize=13, fontweight="bold", pad=20)

# Build table
cell_text = []
cell_colors = []
for i, mixer in enumerate(MIXERS):
    row_text = []
    row_colors = []
    for j, task in enumerate(TASKS):
        val = data[i, j]
        if np.isnan(val):
            row_text.append("—")
            row_colors.append("#e8e8e8")
        else:
            if val >= 0.995:
                row_text.append("100%")
            else:
                row_text.append(f"{val:.1%}")
            cmin, cmax = col_stats[j]
            row_colors.append(acc_to_color(val, cmin, cmax))
    cell_text.append(row_text)
    cell_colors.append(row_colors)

table = ax.table(
    cellText=cell_text,
    rowLabels=MIXER_LABELS,
    colLabels=TASK_LABELS,
    cellColours=cell_colors,
    rowColours=["#e8e8f0"] * n_mixers,
    colColours=["#d0d0e8"] * n_tasks,
    loc="center",
    cellLoc="center",
)

table.auto_set_font_size(False)
table.set_fontsize(9.5)
table.scale(1.0, 1.6)

# Style headers
for j in range(n_tasks):
    cell = table[0, j]
    cell.set_text_props(fontweight="bold", fontsize=10)
for i in range(n_mixers):
    cell = table[i + 1, -1]
    cell.set_text_props(fontweight="bold", fontsize=9.5)

# Bold + blue best per column
for j in range(n_tasks):
    if j not in best_per_task:
        continue
    best_val = best_per_task[j]
    for i in range(n_mixers):
        val = data[i, j]
        if not np.isnan(val) and abs(val - best_val) < 1e-6:
            cell = table[i + 1, j]
            cell.set_text_props(fontweight="bold", color="#0055cc", fontsize=10.5)
            cell.set_edgecolor("#0055cc")
            cell.set_linewidth(2)

# Category annotations
ax.annotate("← Retrieval", xy=(0.25, 0.02), xycoords="axes fraction",
            fontsize=9, fontstyle="italic", color="#666666", ha="center")
ax.annotate("Aggregation", xy=(0.60, 0.02), xycoords="axes fraction",
            fontsize=9, fontstyle="italic", color="#666666", ha="center")
ax.annotate("Compound →", xy=(0.87, 0.02), xycoords="axes fraction",
            fontsize=9, fontstyle="italic", color="#666666", ha="center")

plt.tight_layout()
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved to {OUT_PATH}")
