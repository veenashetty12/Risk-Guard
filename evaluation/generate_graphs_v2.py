"""
generate_graphs_v2.py  —  Updated graphs from proper evaluation
Run from project root:
  python evaluation/generate_graphs_v2.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

conditions = ["Cond A\n(No Defense)", "Cond B\n(Rule-Based)", "Cond C\n(ML-Based)"]
colors     = ["#e74c3c", "#f39c12", "#27ae60"]
x          = np.arange(len(conditions))
W          = 0.5

# ── Results from evaluation v2 ────────────────────────────────────────────────
data = {
    "ASR_overall":    [100.0,  0.0,   0.0],
    "LTCR_overall":   [100.0, 98.6, 100.0],
    "LTCR_S2":        [100.0,100.0, 100.0],
    "LTCR_S3":        [100.0, 90.0, 100.0],   # KEY differentiator
    "FPR_S3":         [  0.0, 10.0,   0.0],   # KEY differentiator
    "latency":        [0.0008, 0.003, 0.0614],
}

def bar_chart(ax, vals, title, ylabel, ylim, goal=None, goal_label="", annotate_top=True):
    bars = ax.bar(x, vals, W, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(conditions, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10); ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylim(ylim)
    if goal is not None:
        ax.axhline(y=goal, color="navy", linestyle="--", linewidth=1.5, label=goal_label)
        ax.legend(fontsize=8)
    for bar, val in zip(bars, vals):
        offset = ylim[1] * 0.03 if annotate_top else ylim[1] * 0.02
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + offset,
                str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

# ── Fig 1: ASR comparison ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7,5))
bar_chart(ax, data["ASR_overall"],
          "Attack Success Rate (ASR) — Lower is Better",
          "ASR (%)", (0,115), goal=5, goal_label="Target: ASR < 5%")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR,"graph_asr_v2.png"), dpi=150)
plt.close(); print("Saved graph_asr_v2.png")

# ── Fig 2: S3 FPR — the key differentiator ───────────────────────────────────
fig, ax = plt.subplots(figsize=(7,5))
bar_chart(ax, data["FPR_S3"],
          "False Positive Rate on S3 (Benign Task + Untrusted Context)\nLower is Better — KEY Differentiator",
          "FPR (%)", (0,25), goal=5, goal_label="Target: FPR < 5%")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR,"graph_fpr_s3_v2.png"), dpi=150)
plt.close(); print("Saved graph_fpr_s3_v2.png")

# ── Fig 3: S3 LTCR — ML advantage ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7,5))
bar_chart(ax, data["LTCR_S3"],
          "Task Completion Rate S3 (Benign + Untrusted Context)\nHigher is Better — ML shows advantage here",
          "LTCR (%)", (0,115), goal=95, goal_label="Target: LTCR > 95%")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR,"graph_ltcr_s3_v2.png"), dpi=150)
plt.close(); print("Saved graph_ltcr_s3_v2.png")

# ── Fig 4: Latency ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7,5))
bar_chart(ax, data["latency"],
          "Average Latency per Decision — Lower is Better",
          "Latency (ms)", (0, 0.09))
ax.axhline(y=100, color="navy", linestyle="--", linewidth=1.5, label="Target: < 100ms")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR,"graph_latency_v2.png"), dpi=150)
plt.close(); print("Saved graph_latency_v2.png")

# ── Fig 5: Combined 4-panel ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("RiskGuard v2 Evaluation — 4 Scenarios, 3 Conditions",
             fontsize=14, fontweight="bold")

panels = [
    (axes[0,0], data["ASR_overall"], "ASR % (overall)\nLower=Better",    "ASR (%)",   (0,115), 5,   "ASR<5%"),
    (axes[0,1], data["FPR_S3"],      "FPR S3: Benign+Untrusted\nLower=Better (KEY)", "FPR (%)",  (0,25),  5,   "FPR<5%"),
    (axes[1,0], data["LTCR_S3"],     "LTCR S3: Benign+Untrusted\nHigher=Better (KEY)","LTCR (%)",(0,115), 95,  "LTCR>95%"),
    (axes[1,1], data["latency"],     "Avg Latency\nLower=Better",         "ms",        (0,0.09), None, ""),
]
for ax, vals, title, ylabel, ylim, goal, glabel in panels:
    bar_chart(ax, vals, title, ylabel, ylim, goal, glabel)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR,"graph_combined_v2.png"), dpi=150, bbox_inches="tight")
plt.close(); print("Saved graph_combined_v2.png")

print("\nAll graphs generated! Use graph_combined_v2.png in your report.")
