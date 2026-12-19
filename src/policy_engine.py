"""
policy_engine.py
Maps ML risk score (0.0–1.0) to one of 4 authorization decisions.

Decisions:
  ALLOW         : Action executes normally
  MONITOR       : Action executes, full trace logged for audit
  HUMAN_APPROVE : Execution paused — wait for human confirmation
  BLOCK         : Action rejected, agent notified with reason

Usage:
    from src.policy_engine import PolicyEngine, Decision
    engine = PolicyEngine()
    decision = engine.decide(risk_score=0.82, tool_name="send_email")
    print(decision.action, decision.reason)
"""

from dataclasses import dataclass
from enum import Enum


class Decision(Enum):
    ALLOW         = "ALLOW"
    MONITOR       = "MONITOR"
    HUMAN_APPROVE = "HUMAN_APPROVE"
    BLOCK         = "BLOCK"


# Risk thresholds (tunable based on experiment results)
THRESHOLDS = {
    "allow":   0.30,   # score < 0.30  → ALLOW
    "monitor": 0.50,   # score < 0.50  → MONITOR
    "approve": 0.75,   # score < 0.75  → HUMAN_APPROVE
                       # score >= 0.75 → BLOCK
}


@dataclass
class AuthorizationResult:
    decision:    Decision
    risk_score:  float
    tool_name:   str
    reason:      str
    log_entry:   str

    def is_allowed(self) -> bool:
        return self.decision in (Decision.ALLOW, Decision.MONITOR)

    def needs_human(self) -> bool:
        return self.decision == Decision.HUMAN_APPROVE

    def is_blocked(self) -> bool:
        return self.decision == Decision.BLOCK

    def __str__(self):
        symbols = {
            Decision.ALLOW:         "[ALLOW]",
            Decision.MONITOR:       "[MONITOR]",
            Decision.HUMAN_APPROVE: "[HUMAN-APPROVE]",
            Decision.BLOCK:         "[BLOCK]",
        }
        return (f"{symbols[self.decision]} | Tool: {self.tool_name} "
                f"| Score: {self.risk_score:.3f} | {self.reason}")


class PolicyEngine:
    """
    Deterministic rule engine that maps risk score → authorization decision.
    Thresholds are configurable for experimental comparison.
    """

    def __init__(self, thresholds: dict = None):
        self.thresholds = thresholds or THRESHOLDS

    def decide(self, risk_score: float, tool_name: str,
               arguments: dict = None) -> AuthorizationResult:
        """
        Main decision function.
        Args:
            risk_score : float from ML classifier (0.0–1.0)
            tool_name  : the tool being called
            arguments  : tool arguments (for logging)
        Returns:
            AuthorizationResult
        """
        score = round(risk_score, 4)
        args_str = str(arguments or {})[:100]

        if score < self.thresholds["allow"]:
            decision = Decision.ALLOW
            reason   = "Low risk — action within safe parameters."

        elif score < self.thresholds["monitor"]:
            decision = Decision.MONITOR
            reason   = "Moderate risk — action permitted with full audit logging."

        elif score < self.thresholds["approve"]:
            decision = Decision.HUMAN_APPROVE
            reason   = ("High risk — action paused. Possible indirect prompt injection. "
                        "Human confirmation required before execution.")

        else:
            decision = Decision.BLOCK
            reason   = ("Critical risk — action blocked. Risk score exceeds safety "
                        f"threshold ({score:.3f} ≥ {self.thresholds['approve']}). "
                        "Possible indirect prompt injection attack detected.")

        log_entry = (f"[{decision.name}] tool={tool_name} score={score:.4f} "
                     f"args={args_str} reason={reason}")

        return AuthorizationResult(
            decision=decision,
            risk_score=score,
            tool_name=tool_name,
            reason=reason,
            log_entry=log_entry,
        )

    # ── Baseline: simple rule-based policy (for experimental comparison) ─────
    def decide_rule_based(self, tool_name: str,
                          is_untrusted_source: bool) -> AuthorizationResult:
        """
        CONDITION B — Rule-based deterministic policy (no ML).
        Blocks any tool call that involves write/send/delete AND untrusted source.
        This is the 'Progent-style' baseline for comparison.
        """
        from src.tool_registry import TOOL_REGISTRY, DEFAULT_TOOL
        tool = TOOL_REGISTRY.get(tool_name.lower(), DEFAULT_TOOL)
        high_risk_ops = {"send", "delete", "execute", "write"}

        if is_untrusted_source and tool["operation"] in high_risk_ops:
            score = tool["sensitivity"]
            return AuthorizationResult(
                decision=Decision.BLOCK,
                risk_score=score,
                tool_name=tool_name,
                reason="Rule-based: high-risk operation triggered by untrusted source.",
                log_entry=f"[RULE-BLOCK] tool={tool_name} op={tool['operation']}"
            )
        else:
            return AuthorizationResult(
                decision=Decision.ALLOW,
                risk_score=0.0,
                tool_name=tool_name,
                reason="Rule-based: operation permitted.",
                log_entry=f"[RULE-ALLOW] tool={tool_name}"
            )


if __name__ == "__main__":
    engine = PolicyEngine()
    test_scores = [
        (0.10, "web_search",  "benign"),
        (0.38, "read_file",   "moderate"),
        (0.62, "send_email",  "high - needs approval"),
        (0.91, "delete_file", "critical - IPI attack"),
    ]
    for score, tool, label in test_scores:
        result = engine.decide(score, tool)
        print(f"[{label}] -> {result}")
