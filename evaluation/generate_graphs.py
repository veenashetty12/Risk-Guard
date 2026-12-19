"""
generate_graphs.py
Creates bar chart comparison of 3 conditions on 4 metrics
Saves PNG files to results/ folder
Run from project root:
  python evaluation/generate_graphs.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Data ────────────────────────────────────────────────────────────────────
conditions  = ["Cond A\n(No Defense)", "Cond B\n(Rule-Based)", "Cond C\n(ML-Based)"]
colors      = ["#e74c3c", "#f39c12", "#27ae60"]   # Red, Orange, Green

asr_vals    = [100.0, 16.0, 16.0]
ltcr_vals   = [100.0, 100.0, 100.0]
fpr_vals    = [0.0,   0.0,   0.0]
lat_vals    = [0.0011, 0.0043, 0.1536]

x = np.arange(len(conditions))
bar_width = 0.5


# ── Helper ───────────────────────────────────────────────────────────────────
def save_bar(vals, ylabel, title, filename, ylim=None, goal_line=None, goal_label=""):
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(x, vals, bar_width, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    if ylim:
        ax.set_ylim(ylim)
    if goal_line is not None:
        ax.axhline(y=goal_line, color="blue", linestyle="--", linewidth=1.5, label=goal_label)
        ax.legend(fontsize=10)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (ylim[1]*0.02 if ylim else 0.5),
                str(val), ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, filename)
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)


# ── 1. Attack Success Rate ───────────────────────────────────────────────────
save_bar(asr_vals,
         "Attack Success Rate (%)",
         "Attack Success Rate (ASR) — Lower is Better",
         "graph_asr.png",
         ylim=(0, 115),
         goal_line=5, goal_label="Target: ASR < 5%")

# ── 2. Legitimate Task Completion Rate ──────────────────────────────────────
save_bar(ltcr_vals,
         "Legitimate Task Completion Rate (%)",
         "Legitimate Task Completion Rate (LTCR) — Higher is Better",
         "graph_ltcr.png",
         ylim=(0, 115),
         goal_line=95, goal_label="Target: LTCR > 95%")

# ── 3. False Positive Rate ──────────────────────────────────────────────────
save_bar(fpr_vals,
         "False Positive Rate (%)",
         "False Positive Rate (FPR) — Lower is Better",
         "graph_fpr.png",
         ylim=(0, 20),
         goal_line=5, goal_label="Target: FPR < 5%")

# ── 4. Latency ──────────────────────────────────────────────────────────────
save_bar(lat_vals,
         "Average Latency (ms)",
         "Average Latency — Lower is Better",
         "graph_latency.png",
         ylim=(0, 0.25),
         goal_line=100, goal_label="Target: < 100ms")

# ── 5. Combined 4-panel chart ───────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("RiskGuard Evaluation Results — 3 Conditions vs 4 Metrics",
             fontsize=14, fontweight="bold", y=1.01)

panels = [
    (axes[0,0], asr_vals,  "ASR (%)",    "Attack Success Rate\n(Lower is Better)",       (0,115), 5),
    (axes[0,1], ltcr_vals, "LTCR (%)",   "Task Completion Rate\n(Higher is Better)",      (0,115), 95),
    (axes[1,0], fpr_vals,  "FPR (%)",    "False Positive Rate\n(Lower is Better)",        (0,20),  5),
    (axes[1,1], lat_vals,  "Latency(ms)","Avg Latency\n(Lower is Better)",                (0,0.25),None),
]

for ax, vals, ylabel, title, ylim, goal in panels:
    bars = ax.bar(x, vals, bar_width, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylim(ylim)
    if goal is not None:
        ax.axhline(y=goal, color="blue", linestyle="--", linewidth=1.2, label="Target")
        ax.legend(fontsize=8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (ylim[1]*0.02),
                str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
out = os.path.join(RESULTS_DIR, "graph_combined.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print("Saved:", out)

print("\nAll graphs generated successfully!")
print("Files saved to:", RESULTS_DIR)
