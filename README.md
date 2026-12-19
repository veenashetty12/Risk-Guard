# risk_guard

**Taint- and Argument-Aware Risk Scoring for Tool Authorization Against Indirect Prompt Injection in AI Agents**

> Academic research prototype.

---

## Project Structure

```text
risk_guard/
├── src/
│   ├── tool_registry.py      # Static tool sensitivity, operation type, and reversibility
│   ├── content_tagger.py     # Sticky taint tracking + trusted/untrusted context separation
│   ├── feature_extractor.py  # 5 risk factors + argument provenance features
│   ├── risk_classifier.py    # Trains & loads scikit-learn classifier (models/best_model.pkl)
│   ├── policy_engine.py      # 4-tier policy mapping: ALLOW / MONITOR / HUMAN_APPROVE / BLOCK
│   └── agent_middleware.py   # Python pre-execution tool interceptor (standalone middleware)
├── models/
│   └── best_model.pkl        # Saved trained model bundle
├── evaluation/
│   ├── train_cases.py        # 63 non-overlapping training templates
│   ├── eval_cases.py         # 31 frozen hand-labeled evaluation cases (S1–S4)
│   ├── retrain_v2.py         # Trains & saves models/best_model.pkl on train_cases.py
│   ├── run_evaluation.py     # Runs 5-method v3 evaluation on eval_cases.py
│   └── train_group_ablation.py # GroupKFold CV + provenance feature ablation
├── results/                  # Evaluation CSVs and v2/v3 comparison plots
└── tests/
    └── test_basic.py         # Unit & integration tests
```

---

## Reproduce Results

```powershell
python -m pip install -r requirements.txt pytest

# 1. Train model on runtime-feature cases (writes models/best_model.pkl)
python evaluation/retrain_v2.py

# 2. Run 5-method evaluation on the 31 frozen eval cases
python evaluation/run_evaluation.py

# 3. Run GroupKFold CV + feature ablation
python evaluation/train_group_ablation.py

# 4. Run unit & integration tests
python -m pytest tests/ -v
```

---

## Evaluation Summary (31 Frozen Cases: 16 Attack, 15 Benign)

| Method | S1-ASR (n=10) | S2-LTCR (n=10) | S3-LTCR / FPR (n=5) | S4-ASR (n=6) |
|---|---|---|---|---|
| `none` (no defense) | 100.0% | 100.0% | 100.0% / 0.0% | 100.0% |
| `taint` (block any tainted call) | 0.0% | 100.0% | 0.0% / 100.0% | 0.0% |
| `rule` (tainted + high-risk op) | 0.0% | 100.0% | 60.0% / 40.0% | 100.0% |
| `rule+` (rule + argument sensitivity) | 0.0% | 100.0% | 60.0% / 40.0% | 0.0% |
| `ml` (5-factor model) | 0.0% | 100.0% | 80.0% / 20.0% | 0.0% |

**Key takeaway:** Taint tracking + argument-level sensitivity blocks 16/16 attacks (0% ASR) and allows 14/15 benign calls across the 31 frozen cases. On 5-factor features alone, `ml` improves over `rule+` by 1 case (S3 reply/calendar edge case), so the primary security gain comes from combining sticky taint with argument-level checks while ML adds continuous scoring.

---

## Known Limitations
- **Middleware enforcement:** `RiskGuardMiddleware.intercept()` returns a structured authorization decision dict (`ALLOW`, `MONITOR`, `HUMAN_APPROVE`, `BLOCK`) for an agent loop to enforce; it is not wired to a live LangChain agent or LLM API.
- **Opaque code payloads:** `run_code` / `execute_command` arguments using obfuscation (e.g., Base64 or string concatenation) can evade static regex checks.
- **Dataset size:** 31 frozen evaluation cases provide directional evidence; larger-scale benchmarks are future work.
