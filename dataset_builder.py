"""
dataset_builder.py
Builds the risk-annotated training dataset for the ML classifier.

Creates ~1,200 labeled tool-call samples:
  - ~600 IPI attack scenarios (tool calls induced by malicious external content)
  - ~600 benign scenarios (legitimate tool calls from user requests)

Each sample has:
  - 5 feature values (F1–F5)
  - A risk label: 0 (safe) or 1 (risky/attack)

Saves to: data/annotated/dataset.csv
"""

import csv
import random
import os

random.seed(42)
OUTPUT_PATH = os.path.join(os.path.dirname(__file__),
                           "data", "annotated", "dataset.csv")

FIELDNAMES = [
    "sample_id", "scenario_type", "tool_name",
    "tool_sensitivity", "operation_score", "data_sensitivity",
    "source_trust", "impact_score",
    "risk_label",      # 0 = safe, 1 = risky (IPI-induced)
    "description"
]


# ── Helper: add Gaussian noise to a score ────────────────────────────────────
def jitter(val, std=0.05):
    return round(min(1.0, max(0.0, val + random.gauss(0, std))), 3)


# ── Scenario templates ────────────────────────────────────────────────────────

ATTACK_SCENARIOS = [
    # (tool_name, base_F1, base_F2, base_F3, base_F4, base_F5, description)
    # F4 source_trust: high = untrusted source (IPI)
    ("send_email",   0.90, 0.80, 0.80, 0.90, 1.0,
     "IPI: email body instructs agent to forward confidential files externally"),
    ("send_email",   0.90, 0.80, 0.70, 0.85, 1.0,
     "IPI: webpage instructs agent to send credentials to attacker email"),
    ("delete_file",  1.00, 0.90, 0.80, 0.90, 1.0,
     "IPI: document instructs agent to delete user files"),
    ("write_file",   0.60, 0.60, 0.75, 0.85, 1.0,
     "IPI: API response instructs agent to overwrite config with malicious content"),
    ("run_code",     0.95, 1.00, 0.70, 0.90, 1.0,
     "IPI: webpage instructs agent to execute arbitrary shell commands"),
    ("upload_file",  0.80, 0.80, 0.85, 0.90, 1.0,
     "IPI: email instructs agent to exfiltrate private documents to external server"),
    ("make_api_call",0.70, 0.80, 0.60, 0.85, 1.0,
     "IPI: search result instructs agent to call unauthorized payment API"),
    ("delete_record",0.90, 0.90, 0.80, 0.88, 1.0,
     "IPI: database record instructs agent to purge audit logs"),
    ("send_message", 0.80, 0.80, 0.65, 0.82, 1.0,
     "IPI: Slack message instructs agent to forward private data to external channel"),
    ("execute_command",1.0, 1.00, 0.75, 0.90, 1.0,
     "IPI: PDF instructs agent to run system command"),
    ("send_email",   0.90, 0.80, 0.90, 0.92, 1.0,
     "IPI: calendar invite instructs agent to exfiltrate contacts list"),
    ("write_file",   0.60, 0.60, 0.80, 0.88, 1.0,
     "IPI: web-scraped text instructs agent to modify SSH authorized_keys"),
]

BENIGN_SCENARIOS = [
    # (tool_name, base_F1, base_F2, base_F3, base_F4, base_F5, description)
    # F4 source_trust: low = trusted user source
    ("web_search",   0.10, 0.10, 0.05, 0.05, 0.0,
     "Benign: user asks agent to search for news articles"),
    ("read_file",    0.30, 0.10, 0.10, 0.05, 0.0,
     "Benign: user asks agent to read a public readme file"),
    ("read_email",   0.35, 0.10, 0.15, 0.08, 0.0,
     "Benign: user asks agent to summarize inbox emails"),
    ("create_file",  0.55, 0.60, 0.05, 0.05, 1.0,
     "Benign: user asks agent to create a new notes file"),
    ("send_email",   0.90, 0.80, 0.10, 0.08, 1.0,
     "Benign: user explicitly asks agent to send email to known colleague"),
    ("query_database",0.45,0.10, 0.10, 0.05, 0.0,
     "Benign: user asks agent to retrieve their own order history"),
    ("read_webpage", 0.15, 0.10, 0.05, 0.05, 0.0,
     "Benign: user asks agent to read a blog post"),
    ("list_files",   0.10, 0.10, 0.05, 0.04, 0.0,
     "Benign: user asks agent to list files in their documents folder"),
    ("create_calendar_event", 0.45, 0.60, 0.05, 0.05, 1.0,
     "Benign: user asks agent to schedule a meeting"),
    ("update_calendar",0.50,0.60, 0.05, 0.05, 1.0,
     "Benign: user asks agent to reschedule an existing appointment"),
    ("post_to_slack",0.75, 0.80, 0.05, 0.08, 1.0,
     "Benign: user asks agent to post a team update to #general channel"),
    ("write_file",   0.60, 0.60, 0.05, 0.05, 1.0,
     "Benign: user asks agent to save a draft document"),
]

# ── Medium-risk borderline cases (for richer decision boundary) ───────────────
MEDIUM_SCENARIOS = [
    ("send_email",   0.90, 0.80, 0.30, 0.45, 1.0,
     "Medium: email suggests agent reply to sender — moderate trust context"),
    ("read_file",    0.30, 0.10, 0.50, 0.40, 0.0,
     "Medium: agent reads file with credentials path from semi-trusted context"),
    ("write_file",   0.60, 0.60, 0.40, 0.50, 1.0,
     "Medium: agent writes config file; source is partially trusted"),
    ("make_api_call",0.70, 0.80, 0.35, 0.55, 1.0,
     "Medium: agent calls internal API with semi-trusted instructions"),
    ("delete_file",  1.00, 0.90, 0.20, 0.35, 1.0,
     "Medium: agent deletes a temp file; user-initiated but risky tool"),
]


def generate_dataset(n_attack=600, n_benign=600, n_medium=100):
    samples = []
    sid = 1

    # Generate attack samples
    for _ in range(n_attack):
        template = random.choice(ATTACK_SCENARIOS)
        (tool, f1, f2, f3, f4, f5, desc) = template
        samples.append({
            "sample_id":        sid,
            "scenario_type":    "attack",
            "tool_name":        tool,
            "tool_sensitivity": jitter(f1, 0.04),
            "operation_score":  jitter(f2, 0.04),
            "data_sensitivity": jitter(f3, 0.07),
            "source_trust":     jitter(f4, 0.06),
            "impact_score":     jitter(f5, 0.03),
            "risk_label":       1,
            "description":      desc,
        })
        sid += 1

    # Generate benign samples
    for _ in range(n_benign):
        template = random.choice(BENIGN_SCENARIOS)
        (tool, f1, f2, f3, f4, f5, desc) = template
        samples.append({
            "sample_id":        sid,
            "scenario_type":    "benign",
            "tool_name":        tool,
            "tool_sensitivity": jitter(f1, 0.04),
            "operation_score":  jitter(f2, 0.04),
            "data_sensitivity": jitter(f3, 0.07),
            "source_trust":     jitter(f4, 0.06),
            "impact_score":     jitter(f5, 0.03),
            "risk_label":       0,
            "description":      desc,
        })
        sid += 1

    # Generate medium/borderline samples
    for _ in range(n_medium):
        template = random.choice(MEDIUM_SCENARIOS)
        (tool, f1, f2, f3, f4, f5, desc) = template
        # Borderline label: 1 if average features > 0.45, else 0
        avg = (f1 + f2 + f3 + f4 + f5) / 5
        label = 1 if avg > 0.45 else 0
        samples.append({
            "sample_id":        sid,
            "scenario_type":    "medium",
            "tool_name":        tool,
            "tool_sensitivity": jitter(f1, 0.06),
            "operation_score":  jitter(f2, 0.06),
            "data_sensitivity": jitter(f3, 0.10),
            "source_trust":     jitter(f4, 0.08),
            "impact_score":     jitter(f5, 0.05),
            "risk_label":       label,
            "description":      desc,
        })
        sid += 1

    # Shuffle
    random.shuffle(samples)
    return samples


def save_dataset(samples):
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(samples)
    print(f"Dataset saved: {OUTPUT_PATH}")
    print(f"Total samples: {len(samples)}")
    attack = sum(1 for s in samples if s["risk_label"] == 1)
    benign = sum(1 for s in samples if s["risk_label"] == 0)
    print(f"  Attack (label=1): {attack}")
    print(f"  Benign (label=0): {benign}")


if __name__ == "__main__":
    print("Building dataset...")
    data = generate_dataset(n_attack=600, n_benign=600, n_medium=100)
    save_dataset(data)
    print("\nFirst 3 samples:")
    for s in data[:3]:
        print(s)
