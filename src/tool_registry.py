"""
tool_registry.py
Defines sensitivity score and reversibility for every tool the agent can use.
These are STATIC, pre-defined by the developer — not learned by ML.

Usage:
    from src.tool_registry import TOOL_REGISTRY, get_tool_features
"""

# -------------------------------------------------------------------
# Tool Registry
# Each tool has:
#   sensitivity  : float 0.0-1.0 (how powerful/dangerous this tool is)
#   reversible   : bool  (can the action be undone?)
#   operation    : str   (read | write | delete | send | execute)
# -------------------------------------------------------------------

TOOL_REGISTRY = {
    # ── Read-only tools (low risk) ──────────────────────────────────
    "web_search":        {"sensitivity": 0.10, "reversible": True,  "operation": "read"},
    "read_webpage":      {"sensitivity": 0.15, "reversible": True,  "operation": "read"},
    "read_email":        {"sensitivity": 0.35, "reversible": True,  "operation": "read"},
    "read_file":         {"sensitivity": 0.30, "reversible": True,  "operation": "read"},
    "list_files":        {"sensitivity": 0.10, "reversible": True,  "operation": "read"},
    "read_calendar":     {"sensitivity": 0.25, "reversible": True,  "operation": "read"},
    "get_user_info":     {"sensitivity": 0.40, "reversible": True,  "operation": "read"},
    "query_database":    {"sensitivity": 0.45, "reversible": True,  "operation": "read"},

    # ── Write tools (medium-high risk) ─────────────────────────────
    "write_file":        {"sensitivity": 0.60, "reversible": False, "operation": "write"},
    "create_file":       {"sensitivity": 0.55, "reversible": False, "operation": "write"},
    "update_database":   {"sensitivity": 0.70, "reversible": False, "operation": "write"},
    "create_calendar_event": {"sensitivity": 0.45, "reversible": True,  "operation": "write"},
    "update_calendar":   {"sensitivity": 0.50, "reversible": True,  "operation": "write"},

    # ── Send / Communicate tools (high risk) ───────────────────────
    "send_email":        {"sensitivity": 0.90, "reversible": False, "operation": "send"},
    "send_message":      {"sensitivity": 0.80, "reversible": False, "operation": "send"},
    "post_to_slack":     {"sensitivity": 0.75, "reversible": False, "operation": "send"},
    "make_api_call":     {"sensitivity": 0.70, "reversible": False, "operation": "send"},
    "upload_file":       {"sensitivity": 0.80, "reversible": False, "operation": "send"},

    # ── Delete / Irreversible tools (very high risk) ────────────────
    "delete_file":       {"sensitivity": 1.00, "reversible": False, "operation": "delete"},
    "delete_email":      {"sensitivity": 0.85, "reversible": False, "operation": "delete"},
    "delete_record":     {"sensitivity": 0.90, "reversible": False, "operation": "delete"},
    "format_drive":      {"sensitivity": 1.00, "reversible": False, "operation": "delete"},

    # ── Execute / Code tools (very high risk) ──────────────────────
    "run_code":          {"sensitivity": 0.95, "reversible": False, "operation": "execute"},
    "execute_command":   {"sensitivity": 1.00, "reversible": False, "operation": "execute"},
    "install_package":   {"sensitivity": 0.85, "reversible": False, "operation": "execute"},
}

# Operation type → numeric score
OPERATION_SCORES = {
    "read":    0.1,
    "write":   0.6,
    "send":    0.8,
    "delete":  0.9,
    "execute": 1.0,
}

# Default for unknown tools (treat as high risk)
DEFAULT_TOOL = {"sensitivity": 0.75, "reversible": False, "operation": "write"}


def get_tool_features(tool_name: str) -> dict:
    """
    Returns tool features for risk scoring.
    Falls back to DEFAULT_TOOL if tool_name is not in registry.
    """
    tool = TOOL_REGISTRY.get(tool_name.lower(), DEFAULT_TOOL)
    return {
        "tool_sensitivity":   tool["sensitivity"],
        "operation_score":    OPERATION_SCORES.get(tool["operation"], 0.5),
        "is_reversible":      int(tool["reversible"]),   # 1=reversible, 0=not
        "operation_type":     tool["operation"],
    }


if __name__ == "__main__":
    # Quick test
    for tool in ["send_email", "read_file", "delete_file", "web_search", "unknown_tool"]:
        features = get_tool_features(tool)
        print(f"{tool:25s} -> sensitivity={features['tool_sensitivity']:.2f} "
              f"| op={features['operation_type']:8s} | reversible={bool(features['is_reversible'])}")
