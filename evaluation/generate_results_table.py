"""
generate_results_table.py
Combines attack + benign results into a single comparison table
Run from project root:
  python evaluation/generate_results_table.py
"""

import os
import csv

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Hardcoded from evaluation runs
# Condition A = none, B = rule, C = ml
data = {
    "none": {
        "ASR_percent":    100.0,
        "LTCR_percent":   100.0,
        "FPR_percent":    0.0,
        "Latency_ms":     0.0011,
    },
    "rule": {
        "ASR_percent":    16.0,
        "LTCR_percent":   100.0,
        "FPR_percent":    0.0,
        "Latency_ms":     0.0043,
    },
    "ml": {
        "ASR_percent":    16.0,
        "LTCR_percent":   100.0,
        "FPR_percent":    0.0,
        "Latency_ms":     0.1536,
    },
}

METRICS = [
    ("Attack Success Rate (ASR %)", "ASR_percent", "lower is better"),
    ("Legitimate Task Completion Rate (LTCR %)", "LTCR_percent", "higher is better"),
    ("False Positive Rate (FPR %)", "FPR_percent", "lower is better"),
    ("Avg Latency (ms)", "Latency_ms", "lower is better"),
]

output_file = os.path.join(RESULTS_DIR, "results_table.csv")

rows = []
for label, key, note in METRICS:
    rows.append({
        "Metric": label,
        "Goal": note,
        "Condition_A_none": data["none"][key],
        "Condition_B_rule": data["rule"][key],
        "Condition_C_ml":   data["ml"][key],
    })

with open(output_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["Metric", "Goal",
                                            "Condition_A_none",
                                            "Condition_B_rule",
                                            "Condition_C_ml"])
    writer.writeheader()
    writer.writerows(rows)

print("Results table saved to:", output_file)
print()
print("{:<45} {:>6} {:>18} {:>18} {:>18}".format(
    "Metric", "Goal", "Cond A (none)", "Cond B (rule)", "Cond C (ml)"))
print("-" * 110)
for r in rows:
    print("{:<45} {:>18} {:>18} {:>18}".format(
        r["Metric"][:45],
        str(r["Condition_A_none"]),
        str(r["Condition_B_rule"]),
        str(r["Condition_C_ml"])
    ))
