
"""Sensitive customer data masking and safe observability helpers."""

import re
from typing import Any, Mapping, Optional

# Matches 10-character PANs even when STT or TTS separates characters with spaces, commas, or hyphens.
_PAN_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z][\s,-]?){5}(?:[0-9][\s,-]?){4}[A-Za-z]\b"
)


def mask_pan(pan: Optional[str]) -> Optional[str]:
    """Mask PAN keeping only the last 4 characters (e.g., ABCDE1234F -> XXXXXX234F)."""
    if not pan:
        return None
    cleaned = re.sub(r"[\s-]+", "", pan).upper()
    if len(cleaned) <= 4:
        return "X" * len(cleaned)
    return f"{'X' * (len(cleaned) - 4)}{cleaned[-4:]}"


def redact_sensitive_text(text: str) -> str:
    """Replace any PAN-like token in arbitrary text before logging."""
    if not text:
        return text
    return _PAN_TOKEN_RE.sub("[REDACTED_PAN]", text)


def safe_state_summary(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return a log-safe snapshot containing zero raw PII values."""
    return {
        "stage": state.get("stage"),
        "intent": state.get("intent"),
        "turn_count": state.get("turn_count"),
        "decline_count": state.get("decline_count"),
        "pan_attempts": state.get("pan_attempts", 0),
        "pan_step": state.get("pan_step"),
        "has_pending_pan": bool(state.get("pending_pan_number")),
        "pan_fallback_required": bool(state.get("pan_fallback_required", False)),
        "has_name": bool(state.get("customer_name")),
        "has_pan": bool(state.get("pan_number")),
        "has_pin": bool(state.get("pin_code")),
        "missing_fields": list(state.get("missing_fields", [])),
        "collection_complete": bool(state.get("collection_complete", False)),
        "validation_error_fields": sorted(
            (state.get("validation_errors") or {}).keys()
        ),
        "end_call": bool(state.get("end_call", False)),
    }