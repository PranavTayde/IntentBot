"""Typed LangGraph state definition and field registry."""

from typing import Annotated, Any, Literal, Optional, TypedDict

FieldName = Literal["customer_name", "pan_number", "pin_code"]
REQUIRED_FIELDS: tuple[FieldName, ...] = (
    "customer_name",
    "pan_number",
    "pin_code",
)

FIELD_LABELS: dict[FieldName, str] = {
    "customer_name": "full name",
    "pan_number": "PAN card number",
    "pin_code": "6-digit PIN code",
}

MAX_HISTORY_MESSAGES = 24


def append_bounded_messages(
    existing: Optional[list[dict[str, str]]],
    updates: Optional[list[dict[str, str]]],
) -> list[dict[str, str]]:
    """LangGraph reducer: append new chat turns and keep the latest 24 turns."""
    merged = list(existing or [])
    if updates:
        merged.extend(updates)
    return merged[-MAX_HISTORY_MESSAGES:]


ConversationStage = Literal[
    "greeting",
    "qualifying",
    "collecting",
    "completed",
    "ended",
]

CustomerIntent = Literal[
    "GREETING",
    "INTERESTED",
    "PROVIDING_INFO",
    "RECALL_INFO",
    "PERSONAL_LOAN_QUERY",
    "NOT_INTERESTED",
    "CALLBACK_REQUESTED",
    "OTHER_QUERY",
    "UNCLEAR",
]

PanStep = Literal["full", "letters_chunk", "digits_chunk", "confirm", "fallback_wait"]


class ConversationState(TypedDict):
    """Persistent + per-turn state managed by LangGraph StateGraph."""

    # Bounded conversation memory merged via reducer
    messages: Annotated[list[dict[str, str]], append_bounded_messages]
    latest_user_message: str

    # Persistent workflow state across turns
    stage: ConversationStage
    intent: CustomerIntent
    decline_count: int
    turn_count: int
    explicit_stop: bool

    # Validated customer details (only populated after deterministic validation)
    customer_name: Optional[str]
    pan_number: Optional[str]
    pin_code: Optional[str]

    # Deterministically derived progress flags
    missing_fields: list[FieldName]
    collection_complete: bool

    # Progressive PAN voice-capture, confirmation, & omnichannel fallback tracking
    pan_attempts: int
    pan_step: PanStep
    pan_prefix_letters: Optional[str]
    pending_pan_number: Optional[str]
    pan_fallback_required: bool
    pan_warnings: list[str]
    last_asr_confidence: Optional[float]

    # Per-turn transient fields (reset at the start of each turn)
    extracted_candidates: dict[str, Optional[str]]
    newly_collected_fields: list[FieldName]
    updated_fields: list[FieldName]
    validation_errors: dict[str, str]
    search_query: Optional[str]
    rag_answer: Optional[str]
    low_asr_repeat: bool
    reset_field: Optional[FieldName]

    # Output consumed by FastAPI / Pipecat TTS
    reply: str
    end_call: bool
    stream_response: bool


def create_initial_state(
    latest_user_message: str = "",
    *,
    asr_confidence: Optional[float] = None,
    stream_response: bool = False,
) -> dict[str, Any]:
    """Return a clean starting state for a brand-new call session."""
    return {
        "messages": [],
        "latest_user_message": latest_user_message,
        "stage": "greeting",
        "intent": "GREETING",
        "decline_count": 0,
        "turn_count": 0,
        "explicit_stop": False,
        "customer_name": None,
        "pan_number": None,
        "pin_code": None,
        "missing_fields": list(REQUIRED_FIELDS),
        "collection_complete": False,
        "pan_attempts": 0,
        "pan_step": "full",
        "pan_prefix_letters": None,
        "pending_pan_number": None,
        "pan_fallback_required": False,
        "pan_warnings": [],
        "last_asr_confidence": asr_confidence,
        "extracted_candidates": {},
        "newly_collected_fields": [],
        "updated_fields": [],
        "validation_errors": {},
        "search_query": None,
        "rag_answer": None,
        "reply": "",
        "end_call": False,
        "stream_response": stream_response,
    }


def create_turn_input(
    latest_user_message: str,
    *,
    asr_confidence: Optional[float] = None,
    stream_response: bool = False,
) -> dict[str, Any]:
    """Return ONLY per-turn updates so existing checkpointed fields are preserved."""
    return {
        "latest_user_message": latest_user_message,
        "last_asr_confidence": asr_confidence,
        "explicit_stop": False,
        "extracted_candidates": {},
        "newly_collected_fields": [],
        "updated_fields": [],
        "validation_errors": {},
        "pan_warnings": [],
        "search_query": None,
        "rag_answer": None,
        "reply": "",
        "low_asr_repeat": False,
        "reset_field": None,
        "stream_response": stream_response,
    }