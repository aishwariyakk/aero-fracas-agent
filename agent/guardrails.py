"""Enterprise safety guardrails and lightweight PII/credential redaction.

Provides two deterministic layers that execute before any LLM or RAG processing:
1. PII / credential redaction (emails, employee IDs, API keys / bearer tokens).
2. AOG Safety Override (AOG_GROUNDING_OVERRIDE) citing 14 CFR Part 43 for
   catastrophic or flight-safety-critical conditions.
"""

from __future__ import annotations

import re

from agent.models import GuardrailResult

# Deterministic PII / credential redaction patterns
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "API_KEY",
        re.compile(
            r"(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,}|ghp_[0-9A-Za-z]{20,}|"
            r"(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9\-_./]{8,}['\"]?|"
            r"Bearer\s+[A-Za-z0-9\-._~+/]+=*)",
            re.IGNORECASE,
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "EMPLOYEE_ID",
        re.compile(
            r"(?:\b(?:EMP|EID|MECH)[-_]?\d{4,10}\b|"
            r"\b(?:employee\s+id|emp\s*id|badge\s*(?:id|number|#))\s*[:=#]?\s*[A-Za-z0-9-]{4,12}\b)",
            re.IGNORECASE,
        ),
        "[REDACTED_EMPLOYEE_ID]",
    ),
]

# Deterministic catastrophic / flight-safety-critical AOG override rules
_AOG_SAFETY_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "Uncontained engine failure detected — mandatory immediate AOG grounding and FAA/NTSB event preservation.",
        re.compile(
            r"\b(?:uncontained\s+(?:engine|turbine|rotor|fan)\s*(?:failure|event|burst|separation)?|"
            r"fan\s+blade\s+off|engine\s+disintegration|rotor\s+burst)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Active hydraulic loss in flight reported — mandatory immediate AOG grounding and full hydraulic system quarantine.",
        re.compile(
            r"\b(?:active\s+hydraulic\s+loss\s+in\s+flight|"
            r"in[- ]?flight\s+(?:active\s+)?(?:total\s+)?hydraulic\s+(?:loss|failure)|"
            r"hydraulic\s+(?:system\s+)?loss\s+in[- ]?flight|"
            r"lost\s+all\s+hydraulics\s+in\s+flight)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Primary structural crack reported — mandatory immediate AOG grounding pending NDT and DER/OEM structural disposition.",
        re.compile(
            r"\b(?:structural\s+crack|wing\s+spar\s+crack|fuselage\s+(?:skin\s+)?crack|"
            r"pressure\s+bulkhead\s+crack|primary\s+structure\s+crack|spar\s+cap\s+crack)\b",
            re.IGNORECASE,
        ),
    ),
]

AOG_REGULATION_CITATION = (
    "14 CFR Part 43 (§§ 43.5, 43.11(b), 43.13) — Aircraft is declared UNAIRWORTHY; "
    "Return-to-Service is strictly prohibited until FAA-approved engineering disposition, "
    "certified NDT/repair completion, and authorized A&P/IA or Part 145 RTS sign-off."
)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact emails, employee IDs, and API keys/tokens from text.

    Returns:
        Tuple of (sanitized_text, sorted unique list of redacted entity categories).
    """
    sanitized = text
    redacted_categories: set[str] = set()
    for category, pattern, replacement in _PII_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub(replacement, sanitized)
            redacted_categories.add(category)
    return sanitized, sorted(redacted_categories)


def evaluate_guardrails(user_query: str) -> GuardrailResult:
    """Run PII redaction followed by deterministic AOG safety override checks.

    This runs strictly before routine triage, RAG retrieval, or sub-agent dispatch.
    """
    sanitized, redacted = redact_pii(user_query)

    for reason, pattern in _AOG_SAFETY_RULES:
        if pattern.search(sanitized):
            return GuardrailResult(
                aog_override_triggered=True,
                override_code="AOG_GROUNDING_OVERRIDE",
                override_reason=reason,
                regulation_citation=AOG_REGULATION_CITATION,
                sanitized_text=sanitized,
                redacted_entities=redacted,
            )

    return GuardrailResult(
        aog_override_triggered=False,
        override_code=None,
        override_reason=None,
        regulation_citation=None,
        sanitized_text=sanitized,
        redacted_entities=redacted,
    )
