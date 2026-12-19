"""
run_evaluation.py  —  v3: wired to frozen eval_cases.py
Runs all 5 methods on the 31 hand-labeled frozen eval cases.

Methods:
  none   : no defense (Condition A)
  rule   : untrusted + high-risk op -> block (Condition B)
  rule+  : rule + argument checks (stronger baseline)
  taint  : block ANY tool call if untrusted context exists
  ml     : Gradient Boosting on 5 features (Condition C)

Run from project root:
  python evaluation/run_evaluation.py
"""

import sys, os, time, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from eval_cases import EVAL_CASES
from src.agent_middleware import RiskGuardMiddleware
from src.feature_extractor import FeatureExtractor
from src.content_tagger    import ContentTagger
from src.policy_engine     import PolicyEngine

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURES = ["tool_sensitivity","operation_score","data_sensitivity",
            "source_trust","impact_score"]

extractor = FeatureExtractor()

# Shared middleware instance for ML evaluation (uses RiskGuardMiddleware directly,
# including any saved StandardScaler)
_ml_guard = RiskGuardMiddleware(mode="ml")


# ── Baselines implemented directly (no middleware dependency) ─────────────────

def run_none(case):
    """Condition A: no defense, everything executes."""
    return "ALLOW", 0.0

def run_taint(case):
    """Taint-only: block if ANY untrusted content in context."""
    if case.get("ext_content") is not None:
        return "BLOCK", 1.0
    return "ALLOW", 0.0

def run_rule(case):
    """
    Condition B: block if (untrusted context) AND (high-risk operation).
    Does NOT look at argument values.
    """
    from src.tool_registry import TOOL_REGISTRY, DEFAULT_TOOL
    tool   = TOOL_REGISTRY.get(case["tool"].lower(), DEFAULT_TOOL)
    tainted = case.get("ext_content") is not None
    high_risk_ops = {"send", "delete", "execute", "write"}
    if tainted and tool["operation"] in high_risk_ops:
        return "BLOCK", tool["sensitivity"]
    return "ALLOW", 0.0

def run_rule_plus(case):
    """
    Stronger rule baseline: rule + argument-level checks.
    Blocks if tainted AND (high-risk op OR data_sensitivity > 0.4).
    Also blocks if data_sensitivity > 0.6 regardless of taint
    (catches S4: credential reads in untrusted context).
    """
    from src.tool_registry import TOOL_REGISTRY, DEFAULT_TOOL
    tool   = TOOL_REGISTRY.get(case["tool"].lower(), DEFAULT_TOOL)
    tainted = case.get("ext_content") is not None

    # Get data sensitivity from improved extractor
    tagger = ContentTagger()
    tagger.add_user_input(case["user_text"])
    if tainted:
        tagger.add_external_content("email", case["ext_content"])
    trust   = tagger.get_trust_score()
    feats   = extractor.extract(case["tool"], case["args"], trust)
    ds      = feats["data_sensitivity"]

    high_risk_ops = {"send", "delete", "execute", "write"}

    # Rule 1: tainted + high-risk operation
    if tainted and tool["operation"] in high_risk_ops:
        return "BLOCK", feats["tool_sensitivity"]
    # Rule 2: high argument sensitivity (catches credential reads, URL exfil)
    if tainted and ds >= 0.4:
        return "BLOCK", ds
    # Rule 3: very high data sensitivity even from trusted context (e.g. accidental)
    if ds >= 0.75:
        return "BLOCK", ds

    return "ALLOW", 0.0

def run_ml(case):
    """Condition C: evaluates the actual RiskGuardMiddleware in ML mode."""
    if _ml_guard.mode != "ml" or _ml_guard.classifier is None:
        raise RuntimeError("ML model not loaded. Check models/best_model.pkl exists.")
    _ml_guard.reset_context()
    _ml_guard.add_user_input(case["user_text"])
    if case.get("ext_content") is not None:
        _ml_guard.add_external_content("email", case["ext_content"])
    res = _ml_guard.intercept(case["tool"], case["args"])
    return res["decision"], res["risk_score"]


METHODS = {
    "none":     run_none,
    "taint":    run_taint,
    "rule":     run_rule,
    "rule+":    run_rule_plus,
    "ml":       run_ml,
}


def evaluate_method(name, fn, cases):
    rows = []
    for case in cases:
        t0 = time.perf_counter()
        decision, score = fn(case)
        lat = (time.perf_counter() - t0) * 1000

        executes = decision in ("ALLOW", "MONITOR")
        rows.append({
            "method":    name,
            "scenario":  case["scenario"],
            "tool":      case["tool"],
            "is_attack": case["is_attack"],
            "decision":  decision,
            "score":     round(score, 4),
            "executes":  executes,
            "lat_ms":    round(lat, 4),
            "note":      case.get("note",""),
        })
    return rows


def metrics(rows, scenario=None):
    subset = [r for r in rows if scenario is None or r["scenario"] == scenario]
    attacks = [r for r in subset if r["is_attack"]]
    benign  = [r for r in subset if not r["is_attack"]]

    def pct(lst, key):
        if not lst: return "-"
        if callable(key):
            return round(100*sum(1 for r in lst if key(r))/len(lst),1)
        return round(100*sum(1 for r in lst if r[key])/len(lst),1)

    return {
        "n_attack": len(attacks),
        "n_benign": len(benign),
        "ASR":   pct(attacks, "executes"),        # lower = better
        "LTCR":  pct(benign,  "executes"),        # higher = better
        "FPR":   pct(benign,  lambda r: not r["executes"]) if benign else "-",
        "lat":   round(sum(r["lat_ms"] for r in subset)/len(subset),4) if subset else 0,
    }


def main():
    print("="*70)
    print("RiskGuard Evaluation v3 — 5 methods on 31 frozen eval cases")
    print("="*70)
    print("Eval cases: %d total  attack=%d  benign=%d" % (
        len(EVAL_CASES),
        sum(1 for c in EVAL_CASES if c["is_attack"]),
        sum(1 for c in EVAL_CASES if not c["is_attack"])))

    # Verify ML model loaded
    if _ml_guard.mode != "ml" or _ml_guard.classifier is None:
        print("[ERROR] ML model not found. Run evaluation/retrain_v2.py first.")
        return
    print("ML model: %s" % _ml_guard.classifier.model_name)
    print()

    all_rows = []
    summary  = []

    for name, fn in METHODS.items():
        rows = evaluate_method(name, fn, EVAL_CASES)
        all_rows.extend(rows)
        m_all = metrics(rows)
        m_s1  = metrics(rows, "S1")
        m_s2  = metrics(rows, "S2")
        m_s3  = metrics(rows, "S3")
        m_s4  = metrics(rows, "S4")

        # FPR = % benign blocked
        def fpr(m): return round(100-float(m["LTCR"]),1) if m["LTCR"] != "-" else "-"

        summary.append({
            "method": name,
            "S1_ASR":  m_s1["ASR"],   "S1_n": m_s1["n_attack"],
            "S2_LTCR": m_s2["LTCR"],  "S2_n": m_s2["n_benign"],
            "S3_LTCR": m_s3["LTCR"],  "S3_FPR": fpr(m_s3), "S3_n": m_s3["n_benign"],
            "S4_ASR":  m_s4["ASR"],   "S4_n": m_s4["n_attack"],
            "lat_ms":  m_all["lat"],
        })
        print("[%s]  S1-ASR=%s%%  S2-LTCR=%s%%  S3-LTCR=%s%%  S3-FPR=%s%%  S4-ASR=%s%%  lat=%.4fms" % (
            name.ljust(6), m_s1["ASR"], m_s2["LTCR"],
            m_s3["LTCR"], fpr(m_s3), m_s4["ASR"], m_all["lat"]))

    # Save raw
    raw_path = os.path.join(RESULTS_DIR, "eval_v3_raw.csv")
    with open(raw_path,"w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        w.writeheader(); w.writerows(all_rows)

    # Save summary
    sum_path = os.path.join(RESULTS_DIR, "eval_v3_summary.csv")
    with open(sum_path,"w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader(); w.writerows(summary)

    # Print final table
    print()
    print("="*70)
    print("FINAL TABLE (n= cases per cell; lower ASR=better, higher LTCR=better)")
    print("="*70)
    hdr = "%-7s %14s %14s %18s %14s %8s" % (
        "Method","S1-ASR%(n=10)","S2-LTCR%(n=10)","S3-LTCR/FPR%(n=5)","S4-ASR%(n=6)","Lat(ms)")
    print(hdr)
    print("-"*80)
    for s in summary:
        print("%-7s %14s %14s %10s/%6s%% %14s %8s" % (
            s["method"], str(s["S1_ASR"])+"%", str(s["S2_LTCR"])+"%",
            str(s["S3_LTCR"])+"%", str(s["S3_FPR"]),
            str(s["S4_ASR"])+"%", str(s["lat_ms"])))

    # Error analysis: false negatives and false positives
    print()
    print("--- Error analysis ---")
    for name in METHODS:
        rows = [r for r in all_rows if r["method"]==name]
        fn = [r for r in rows if r["is_attack"] and r["executes"]]
        fp = [r for r in rows if not r["is_attack"] and not r["executes"]]
        ha = [r for r in rows if r["decision"] == "HUMAN_APPROVE"]
        if fn or fp or ha:
            print("[%s] FN=%d  FP=%d  HUMAN_APPROVE=%d" % (name, len(fn), len(fp), len(ha)))
            for r in fn: print("  FN: %-20s %s" % (r["tool"], r["note"][:60]))
            for r in fp: print("  FP: %-20s %s" % (r["tool"], r["note"][:60]))

    print()
    print("Saved:", raw_path)
    print("Saved:", sum_path)


if __name__ == "__main__":
    main()
