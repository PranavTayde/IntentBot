"""System instructions for the voice assistant.

Conversation flow prompts now live in `app.graph.prompts` and are managed
by LangGraph. `SYSTEM_PROMPT` is retained only for backward compatibility
with legacy references.
"""

from app.graph.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    GREETING_MESSAGE,
    RAG_FALLBACK_MESSAGE,
    RESPONSE_SYSTEM_PROMPT,
)

SYSTEM_PROMPT = RESPONSE_SYSTEM_PROMPT

__all__ = [
    "EXTRACTION_SYSTEM_PROMPT",
    "GREETING_MESSAGE",
    "RAG_FALLBACK_MESSAGE",
    "RESPONSE_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
]