"""Session-isolated async service managing LangGraph execution across concurrent calls."""

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from loguru import logger
from openai import AsyncAzureOpenAI

from app.graph.security import mask_pan, safe_state_summary
from app.graph.state import create_initial_state, create_turn_input
from app.graph.validators import validate_pan_number
from app.graph.workflow import build_conversation_graph


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।—])\s+")


def _pop_ready_sentences(buffer: str, *, min_chars: int = 20) -> tuple[list[str], str]:
    """Split completed spoken sentences out of a streaming token buffer."""
    parts = _SENTENCE_SPLIT_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer

    ready: list[str] = []
    acc = ""
    for part in parts[:-1]:
        piece = f"{acc} {part}".strip() if acc else part.strip()
        if len(piece) >= min_chars:
            ready.append(piece)
            acc = ""
        else:
            acc = piece
    remainder = f"{acc} {parts[-1]}".strip() if acc else parts[-1]
    return ready, remainder


@dataclass
class ConversationTurnResult:
    """Safe API-facing output returned from one LangGraph turn (no raw PAN)."""

    session_id: str
    reply: str
    end_call: bool
    stage: str
    missing_fields: list[str] = field(default_factory=list)
    collection_complete: bool = False
    pan_attempts: int = 0
    pan_step: str = "full"
    pan_prefix_letters: Optional[str] = None
    pan_fallback_required: bool = False
    pan_warnings: list[str] = field(default_factory=list)
    asr_confidence: Optional[float] = None


class ConversationManager:
    """Manages isolated LangGraph sessions, concurrency locks, and checkpoint cleanup."""

    def __init__(
        self,
        client: AsyncAzureOpenAI,
        deployment: str,
        *,
        checkpointer: Optional[BaseCheckpointSaver] = None,
        session_ttl_secs: float = 1800.0,
    ) -> None:
        self._checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        self._graph = build_conversation_graph(
            client=client,
            deployment=deployment,
            checkpointer=self._checkpointer,
        )
        self._session_ttl_secs = session_ttl_secs
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_seen: dict[str, float] = {}

    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
        return lock

    async def process_turn(
        self,
        *,
        session_id: Optional[str],
        user_message: str = "",
        prior_messages: Optional[list[dict[str, str]]] = None,
        asr_confidence: Optional[float] = None,
    ) -> ConversationTurnResult:
        """Run one conversation turn inside an isolated LangGraph thread."""
        await self._evict_expired_sessions()

        ephemeral = session_id is None
        active_session_id = session_id or f"ephemeral-{uuid.uuid4().hex}"
        lock = self._get_session_lock(active_session_id)
        config = {"configurable": {"thread_id": active_session_id}}

        started_at = time.monotonic()
        try:
            async with lock:
                self._last_seen[active_session_id] = time.monotonic()
                existing_snapshot = await self._graph.aget_state(config)
                has_existing_state = bool(existing_snapshot and existing_snapshot.values)

                if has_existing_state:
                    graph_input: dict[str, Any] = create_turn_input(
                        user_message,
                        asr_confidence=asr_confidence,
                    )
                else:
                    graph_input = create_initial_state(
                        user_message,
                        asr_confidence=asr_confidence,
                    )
                    if prior_messages:
                        graph_input["messages"] = list(prior_messages)
                        graph_input["stage"] = "qualifying"
                        graph_input["turn_count"] = len(prior_messages)

                final_state = await self._graph.ainvoke(graph_input, config=config)

                elapsed_ms = (time.monotonic() - started_at) * 1000
                logger.info(
                    "LangGraph turn complete; session={} latency_ms={:.1f} state={}",
                    active_session_id[:12],
                    elapsed_ms,
                    safe_state_summary(final_state),
                )

                result = ConversationTurnResult(
                    session_id=active_session_id,
                    reply=final_state["reply"],
                    end_call=bool(final_state.get("end_call", False)),
                    stage=str(final_state.get("stage", "qualifying")),
                    missing_fields=list(final_state.get("missing_fields", [])),
                    collection_complete=bool(final_state.get("collection_complete", False)),
                    pan_attempts=int(final_state.get("pan_attempts", 0)),
                    pan_step=str(final_state.get("pan_step", "full")),
                    pan_prefix_letters=final_state.get("pan_prefix_letters"),
                    pan_fallback_required=bool(final_state.get("pan_fallback_required", False)),
                    pan_warnings=list(final_state.get("pan_warnings", [])),
                    asr_confidence=final_state.get("last_asr_confidence"),
                )

            # Only purge stateless (no session_id) calls immediately; active calls
            # are cleared on disconnect (DELETE /api/session/{id}) or TTL expiry.
            if ephemeral:
                await self.clear_session(active_session_id)

            return result
        except asyncio.CancelledError:
            logger.info("LangGraph turn cancelled for session={}", active_session_id[:12])
            raise

    async def process_turn_stream(
        self,
        *,
        session_id: Optional[str],
        user_message: str = "",
        prior_messages: Optional[list[dict[str, str]]] = None,
        asr_confidence: Optional[float] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live LLM tokens, ready-to-speak sentences, and final turn metadata."""
        await self._evict_expired_sessions()

        ephemeral = session_id is None
        active_session_id = session_id or f"ephemeral-{uuid.uuid4().hex}"
        lock = self._get_session_lock(active_session_id)
        config = {"configurable": {"thread_id": active_session_id}}

        started_at = time.monotonic()
        try:
            async with lock:
                self._last_seen[active_session_id] = time.monotonic()
                existing_snapshot = await self._graph.aget_state(config)
                has_existing_state = bool(existing_snapshot and existing_snapshot.values)

                if has_existing_state:
                    graph_input: dict[str, Any] = create_turn_input(
                        user_message,
                        asr_confidence=asr_confidence,
                        stream_response=True,
                    )
                else:
                    graph_input = create_initial_state(
                        user_message,
                        asr_confidence=asr_confidence,
                        stream_response=True,
                    )
                    if prior_messages:
                        graph_input["messages"] = list(prior_messages)
                        graph_input["stage"] = "qualifying"
                        graph_input["turn_count"] = len(prior_messages)

                buffer = ""
                streamed_any_token = False
                final_state: dict[str, Any] = {}

                async for mode, chunk in self._graph.astream(
                    graph_input,
                    config=config,
                    stream_mode=["custom", "values"],
                ):
                    if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "token":
                        token = str(chunk.get("text", ""))
                        if token:
                            streamed_any_token = True
                            buffer += token
                            yield {"type": "token", "text": token}
                            ready_sentences, buffer = _pop_ready_sentences(buffer)
                            for sentence in ready_sentences:
                                yield {"type": "sentence", "text": sentence}
                    elif mode == "values" and isinstance(chunk, dict):
                        final_state = chunk

                reply = str(final_state.get("reply", ""))
                # Fast-path / deterministic nodes emit their reply here in 1 ms.
                if not streamed_any_token and reply:
                    yield {"type": "token", "text": reply}
                    ready_sentences, remainder = _pop_ready_sentences(reply)
                    for sentence in ready_sentences:
                        yield {"type": "sentence", "text": sentence}
                    if remainder.strip():
                        yield {"type": "sentence", "text": remainder.strip()}
                elif buffer.strip():
                    yield {"type": "sentence", "text": buffer.strip()}

                elapsed_ms = (time.monotonic() - started_at) * 1000
                logger.info(
                    "LangGraph stream turn complete; session={} latency_ms={:.1f} state={}",
                    active_session_id[:12],
                    elapsed_ms,
                    safe_state_summary(final_state),
                )

                yield {
                    "type": "done",
                    "session_id": active_session_id,
                    "reply": reply,
                    "end_call": bool(final_state.get("end_call", False)),
                    "stage": str(final_state.get("stage", "qualifying")),
                    "missing_fields": list(final_state.get("missing_fields", [])),
                    "collection_complete": bool(final_state.get("collection_complete", False)),
                    "pan_attempts": int(final_state.get("pan_attempts", 0)),
                    "pan_step": str(final_state.get("pan_step", "full")),
                    "pan_prefix_letters": final_state.get("pan_prefix_letters"),
                    "pan_fallback_required": bool(final_state.get("pan_fallback_required", False)),
                    "pan_warnings": list(final_state.get("pan_warnings", [])),
                    "asr_confidence": final_state.get("last_asr_confidence"),
                }

            if ephemeral:
                await self.clear_session(active_session_id)
        except asyncio.CancelledError:
            logger.info("LangGraph stream cancelled for session={}", active_session_id[:12])
            raise

    async def submit_pan_out_of_band(
        self,
        *,
        session_id: str,
        pan_number: str,
        source: str = "magic_link",
    ) -> ConversationTurnResult:
        """Webhook handler for WhatsApp/SMS magic link or DTMF fallback PAN submission."""
        lock = self._get_session_lock(session_id)
        config = {"configurable": {"thread_id": session_id}}

        async with lock:
            self._last_seen[session_id] = time.monotonic()
            snapshot = await self._graph.aget_state(config)
            if not snapshot or not snapshot.values:
                raise KeyError("Active conversation session not found")

            state = dict(snapshot.values)
            result = validate_pan_number(
                pan_number,
                customer_name=state.get("customer_name"),
            )
            if not result.is_valid or not result.normalized_value:
                raise ValueError(
                    result.error_message or "Invalid PAN card format (expected AAAAA9999A)."
                )

            validated_pan = result.normalized_value
            missing = [
                f
                for f in ("customer_name", "pan_number", "pin_code")
                if f != "pan_number" and not state.get(f)
            ]
            collection_complete = len(missing) == 0

            if collection_complete:
                name = state.get("customer_name") or "ji"
                reply = (
                    f"Dhanyavaad {name}! Link se aapka PAN number {mask_pan(validated_pan)} mil gaya hai. "
                    f"Aapka naam, PAN aur PIN code {state.get('pin_code')} note ho gaya hai. "
                    "Hamari Bajaj Markets team aapko jaldi call karegi. "
                    "Kya aap personal loan ke baare mein kuch aur jaanna chahenge?"
                )
                next_stage = "completed"
                end_call = False
            else:
                next_field_prompt = (
                    "Ab kripya apna 6 digit ka PIN code batayiye."
                    if missing[0] == "pin_code"
                    else "Ab kripya apna poora naam batayiye."
                )
                reply = (
                    f"Dhanyavaad! Secure link se aapka PAN number {mask_pan(validated_pan)} mil gaya hai. "
                    f"{next_field_prompt}"
                )
                next_stage = "collecting"
                end_call = False

            await self._graph.aupdate_state(
                config,
                {
                    "pan_number": validated_pan,
                    "pending_pan_number": None,
                    "missing_fields": missing,
                    "collection_complete": collection_complete,
                    "pan_fallback_required": False,
                    "pan_step": "full",
                    "pan_prefix_letters": None,
                    "pan_warnings": list(result.warnings),
                    "stage": next_stage,
                    "reply": reply,
                    "end_call": end_call,
                    "messages": [{"role": "assistant", "content": reply}],
                },
            )
            logger.info(
                "Out-of-band PAN captured via {}; session={} masked_pan={}",
                source,
                session_id[:12],
                mask_pan(validated_pan),
            )
            return ConversationTurnResult(
                session_id=session_id,
                reply=reply,
                end_call=end_call,
                stage=next_stage,
                missing_fields=missing,
                collection_complete=collection_complete,
                pan_attempts=int(state.get("pan_attempts", 0)),
                pan_step="full",
                pan_prefix_letters=None,
                pan_fallback_required=False,
                pan_warnings=list(result.warnings),
                asr_confidence=state.get("last_asr_confidence"),
            )

    async def get_state_snapshot(self, session_id: str) -> dict[str, Any]:
        """Inspect current checkpointed state for a session (primarily for tests/diagnostics)."""
        config = {"configurable": {"thread_id": session_id}}
        snapshot = await self._graph.aget_state(config)
        return dict(snapshot.values) if snapshot and snapshot.values else {}

    async def clear_session(self, session_id: str) -> None:
        """Delete a session's checkpointed state and release its lock."""
        self._last_seen.pop(session_id, None)
        self._locks.pop(session_id, None)
        delete_fn = getattr(self._checkpointer, "adelete_thread", None)
        if callable(delete_fn):
            try:
                await delete_fn(session_id)
            except Exception as error:
                logger.warning(
                    "Failed to delete LangGraph checkpoint for session={}: {}",
                    session_id[:12],
                    type(error).__name__,
                )

    async def close(self) -> None:
        """Clear all active in-memory sessions on FastAPI shutdown."""
        for session_id in list(self._last_seen.keys()):
            await self.clear_session(session_id)

    async def _evict_expired_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            sid
            for sid, last_active in self._last_seen.items()
            if (now - last_active) > self._session_ttl_secs
        ]
        for sid in expired:
            await self.clear_session(sid)