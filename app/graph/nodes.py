"""LangGraph node implementations reusing the existing Azure OpenAI and RAG clients."""

import asyncio
import json
from typing import Any, Optional

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncAzureOpenAI,
    InternalServerError,
    RateLimitError,
)

from app.graph.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    GREETING_MESSAGE,
    RAG_FALLBACK_MESSAGE,
    RESPONSE_SYSTEM_PROMPT,
)
from app.graph.security import mask_pan, redact_sensitive_text, safe_state_summary
from app.graph.state import (
    ConversationState,
    FIELD_LABELS,
    FieldName,
    REQUIRED_FIELDS,
)
from app.graph.validators import (
    classify_short_response,
    detect_field_reset_request,
    validate_field,
    validate_pan_letters_chunk,
    validate_pan_tail_chunk,
)
from rag.chain import answer_question

try:
    from langgraph.config import get_stream_writer
except ImportError:
    def get_stream_writer():  # type: ignore[misc]
        return lambda _payload: None


def _emit_stream_token(text: str) -> None:
    """Push a token chunk to LangGraph's custom stream channel (no-op during ainvoke)."""
    if not text:
        return
    try:
        writer = get_stream_writer()
        writer({"type": "token", "text": text})
    except Exception:
        return


LLM_TIMEOUT_SECS = 12.0
LLM_MAX_RETRIES = 2
LOW_ASR_CONFIDENCE_THRESHOLD = 0.40
VALID_INTENTS = frozenset({
    "INTERESTED",
    "PROVIDING_INFO",
    "RECALL_INFO",
    "PERSONAL_LOAN_QUERY",
    "NOT_INTERESTED",
    "CALLBACK_REQUESTED",
    "OTHER_QUERY",
    "UNCLEAR",
})

_TRANSIENT_OPENAI_ERRORS = (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    InternalServerError,
    asyncio.TimeoutError,
)


async def _call_chat_completion_with_retry(
    client: AsyncAzureOpenAI,
    *,
    deployment: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
) -> str:
    """Invoke AsyncAzureOpenAI with bounded timeout and 1 transient retry."""
    kwargs: dict[str, Any] = {
        "model": deployment,
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": "none",
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    last_error: Optional[Exception] = None
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),
                timeout=LLM_TIMEOUT_SECS,
            )
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise RuntimeError("Azure OpenAI returned an empty reply")
            return content
        except _TRANSIENT_OPENAI_ERRORS as error:
            last_error = error
            logger.warning(
                "Azure OpenAI transient failure (attempt {}/{}): {}",
                attempt,
                LLM_MAX_RETRIES,
                type(error).__name__,
            )
            if attempt < LLM_MAX_RETRIES:
                await asyncio.sleep(0.35 * attempt)

    assert last_error is not None
    raise last_error


async def _stream_chat_completion(
    client: AsyncAzureOpenAI,
    *,
    deployment: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> str:
    """Stream tokens from AsyncAzureOpenAI and emit each delta via LangGraph custom stream."""
    stream = await asyncio.wait_for(
        client.chat.completions.create(
            model=deployment,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            reasoning_effort="none",
            stream=True,
        ),
        timeout=LLM_TIMEOUT_SECS,
    )
    chunks: list[str] = []
    async for event in stream:
        choices = getattr(event, "choices", None)
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        token = getattr(delta, "content", None) if delta else None
        if token:
            chunks.append(token)
            _emit_stream_token(token)
    full_text = "".join(chunks).strip()
    if not full_text:
        raise RuntimeError("Azure OpenAI stream returned an empty reply")
    return full_text


def _parse_extraction_json(raw_content: str) -> dict[str, Any]:
    """Safely parse LLM JSON output, tolerating markdown code fences if returned."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        logger.warning("Extraction node returned non-JSON output; defaulting to UNCLEAR")
    return {}


def _deterministic_fallback_reply(state: ConversationState) -> str:
    """Safe Hinglish fallback if the response-generation LLM call fails."""
    validation_errors = state.get("validation_errors") or {}
    if validation_errors:
        first_error = next(iter(validation_errors.values()))
        return first_error

    if state.get("intent") == "NOT_INTERESTED":
        return (
            "Bilkul samajh sakti hoon. Agar aap chahein toh hamari team aapko "
            "eligibility aur options ke baare mein bina kisi pressure ke bata sakti hai, kya aap jaanna chahenge?"
        )

    if state.get("stage") == "qualifying":
        if state.get("rag_answer"):
            return f"{state['rag_answer']} Kya aap personal loan ke liye aage jaankari share karna chahenge?"
        return "Kya aap personal loan lene mein interested hain?"

    missing = state.get("missing_fields") or []
    next_prompts: dict[FieldName, str] = {
        "customer_name": "Aage badhne ke liye kripya apna poora naam batayiye.",
        "pan_number": "Kripya apna 10 character ka PAN card number batayiye.",
        "pin_code": "Kripya apna 6 digit ka PIN code batayiye.",
    }
    if missing:
        prefix = f"{state['rag_answer']} " if state.get("rag_answer") else ""
        return f"{prefix}{next_prompts[missing[0]]}".strip()
    return "Dhanyavaad, kya aap apni baat thoda clear dobara bata sakte hain?"


def _format_pan_for_speech(pan: str) -> str:
    """Space out PAN characters with commas so Azure TTS pronounces each character clearly."""
    letters = ", ".join(pan[:5])
    digits = ", ".join(pan[5:9])
    last_char = pan[9]
    return f"{letters}, {digits}, {last_char}"


def create_graph_nodes(client: AsyncAzureOpenAI, deployment: str) -> dict[str, Any]:
    """Factory binding the existing AsyncAzureOpenAI client into LangGraph nodes."""

    async def greeting_node(_state: ConversationState) -> dict[str, Any]:
        """Deliver the initial Bajaj Markets Hinglish greeting with zero LLM latency."""
        return {
            "stage": "qualifying",
            "intent": "GREETING",
            "reply": GREETING_MESSAGE,
            "end_call": False,
            "messages": [{"role": "assistant", "content": GREETING_MESSAGE}],
        }

    async def understand_and_extract_node(state: ConversationState) -> dict[str, Any]:
        """Classify intent and extract candidate customer fields in a single async LLM call."""
        user_text = (state.get("latest_user_message") or "").strip()
        turn_count = int(state.get("turn_count", 0)) + 1

        # Repeat the current question immediately if Azure ASR confidence is below 0.40.
        asr_confidence = state.get("last_asr_confidence")
        if asr_confidence is not None and asr_confidence < LOW_ASR_CONFIDENCE_THRESHOLD:
            logger.info(
                "Low ASR confidence ({:.2f} < {:.2f}); repeating current question",
                asr_confidence,
                LOW_ASR_CONFIDENCE_THRESHOLD,
            )
            return {
                "turn_count": turn_count,
                "intent": "UNCLEAR",
                "low_asr_repeat": True,
                "explicit_stop": False,
                "search_query": None,
                "extracted_candidates": {},
            }

        # Handle blank/garbled STT without wasting an LLM call.
        if not user_text or not any(ch.isalnum() for ch in user_text):
            return {
                "turn_count": turn_count,
                "intent": "UNCLEAR",
                "explicit_stop": False,
                "search_query": None,
                "extracted_candidates": {},
            }

        # Deterministically classify short yes/no utterances across Hindi, Hinglish, and English.
        short_signal = classify_short_response(user_text)
        current_stage = state.get("stage", "qualifying")
        if short_signal == "AFFIRMATIVE":
            resolved_intent = (
                "INTERESTED"
                if current_stage in ("greeting", "qualifying")
                else "PROVIDING_INFO"
            )
            return {
                "turn_count": turn_count,
                "intent": resolved_intent,
                "explicit_stop": False,
                "search_query": None,
                "extracted_candidates": {},
                "messages": [{"role": "user", "content": user_text}],
            }
        if short_signal == "NEGATIVE":
            return {
                "turn_count": turn_count,
                "intent": "NOT_INTERESTED",
                "explicit_stop": False,
                "search_query": None,
                "extracted_candidates": {},
                "messages": [{"role": "user", "content": user_text}],
            }

        recent_history = state.get("messages", [])[-6:]
        safe_history = [
            {
                "role": turn["role"],
                "content": redact_sensitive_text(turn["content"]),
            }
            for turn in recent_history
        ]
        state_context = {
            "current_stage": current_stage,
            "collected_fields": [
                field for field in REQUIRED_FIELDS if state.get(field)
            ],
            "missing_fields": list(state.get("missing_fields", REQUIRED_FIELDS)),
            "decline_count": state.get("decline_count", 0),
        }

        prompt_payload = (
            f"Current workflow state: {json.dumps(state_context)}\n"
            f"Recent turns: {json.dumps(safe_history, ensure_ascii=False)}\n"
            f"Latest customer utterance: {user_text}"
        )

        try:
            raw_json = await _call_chat_completion_with_retry(
                client,
                deployment=deployment,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_payload},
                ],
                temperature=0.0,
                max_tokens=220,
                json_mode=True,
            )
            parsed = _parse_extraction_json(raw_json)
        except Exception as error:
            logger.error(
                "Extraction node failed ({}); treating utterance as UNCLEAR",
                type(error).__name__,
            )
            parsed = {}

        raw_intent = str(parsed.get("intent", "UNCLEAR")).upper().strip()
        intent = raw_intent if raw_intent in VALID_INTENTS else "UNCLEAR"
        explicit_stop = bool(parsed.get("explicit_stop", False))
        search_query = parsed.get("search_query")
        if isinstance(search_query, str):
            search_query = search_query.strip() or None
        else:
            search_query = None

        raw_candidates = parsed.get("extracted_candidates") or {}
        candidates: dict[str, Optional[str]] = {}
        if isinstance(raw_candidates, dict):
            for field in REQUIRED_FIELDS:
                val = raw_candidates.get(field)
                if isinstance(val, str) and val.strip():
                    candidates[field] = val.strip()

        return {
            "turn_count": turn_count,
            "intent": intent,
            "explicit_stop": explicit_stop,
            "search_query": search_query,
            "extracted_candidates": candidates,
            "messages": [
                {"role": "user", "content": redact_sensitive_text(user_text)}
            ],
        }

    async def validate_and_update_node(state: ConversationState) -> dict[str, Any]:
        """Deterministically validate candidates and update persistent customer fields."""
        if state.get("low_asr_repeat"):
            return {}

        updates: dict[str, Any] = {}
        candidates = state.get("extracted_candidates") or {}

        current_values: dict[FieldName, Optional[str]] = {
            "customer_name": state.get("customer_name"),
            "pan_number": state.get("pan_number"),
            "pin_code": state.get("pin_code"),
        }

        newly_collected: list[FieldName] = []
        updated_fields: list[FieldName] = []
        validation_errors: dict[str, str] = {}

        pan_attempts = int(state.get("pan_attempts", 0))
        pan_step = state.get("pan_step", "full")
        pan_prefix_letters = state.get("pan_prefix_letters")
        pending_pan_number = state.get("pending_pan_number")
        pan_fallback_required = bool(state.get("pan_fallback_required", False))
        pan_warnings: list[str] = list(state.get("pan_warnings") or []) if pan_step == "confirm" else []
        user_text = (state.get("latest_user_message") or "").strip()
        short_signal = classify_short_response(user_text)
        intent = state.get("intent", "UNCLEAR")
        reset_field: Optional[FieldName] = None
        handled_pan_confirmation = False
        rejected_pending_pan = False

        requested_reset = detect_field_reset_request(user_text)
        if (
            requested_reset is not None
            and candidates.get(requested_reset) is None
            and (
                current_values[requested_reset] is not None
                or (
                    requested_reset == "pan_number"
                    and (pending_pan_number is not None or pan_prefix_letters is not None)
                )
            )
        ):
            reset_field = requested_reset
            current_values[requested_reset] = None
            updates[requested_reset] = None
            updates["intent"] = "PROVIDING_INFO"
            intent = "PROVIDING_INFO"
            if requested_reset == "pan_number":
                pending_pan_number = None
                pan_prefix_letters = None
                pan_attempts = 0
                pan_fallback_required = False
                pan_step = "full"
                pan_warnings = []

        # Process name and PIN first so PAN checks can use a collected surname.
        for field in ("customer_name", "pin_code"):
            candidate = candidates.get(field)
            if candidate is None:
                continue

            result = validate_field(field, candidate)
            if result.is_valid and result.normalized_value is not None:
                previous = current_values[field]
                if previous is None:
                    newly_collected.append(field)
                elif previous != result.normalized_value:
                    updated_fields.append(field)
                current_values[field] = result.normalized_value
                updates[field] = result.normalized_value
            else:
                validation_errors[field] = result.error_message or f"Invalid {FIELD_LABELS[field]}."

        # Process complete PANs, progressive voice chunks, and PAN confirmation turns.
        pan_candidate = candidates.get("pan_number")
        # Never let the extraction LLM replay an old PAN from history on a digit-only turn (e.g., PIN code).
        if pan_candidate is not None and not any(ch.isalpha() for ch in user_text):
            pan_candidate = None
        other_field_touched = (
            candidates.get("customer_name") is not None
            or candidates.get("pin_code") is not None
        )
        asking_for_pan_now = (
            current_values["pan_number"] is None
            and current_values["customer_name"] is not None
            and intent in ("PROVIDING_INFO", "UNCLEAR")
        )
        raw_pan_input = pan_candidate or (
            user_text
            if (
                asking_for_pan_now
                and not other_field_touched
                and short_signal is None
                and pan_step in ("letters_chunk", "digits_chunk")
            )
            else None
        )

        # Case A: Waiting for customer confirmation of a voice-captured PAN.
        if pan_step == "confirm" and pending_pan_number and raw_pan_input is None:
            if (
                short_signal == "AFFIRMATIVE"
                or (intent == "INTERESTED" and not state.get("explicit_stop"))
            ):
                previous = current_values["pan_number"]
                if previous is None:
                    newly_collected.append("pan_number")
                elif previous != pending_pan_number:
                    updated_fields.append("pan_number")
                current_values["pan_number"] = pending_pan_number
                updates["pan_number"] = pending_pan_number
                pending_pan_number = None
                pan_prefix_letters = None
                pan_fallback_required = False
                pan_step = "full"
                pan_warnings = []
                handled_pan_confirmation = True
                if intent != "PROVIDING_INFO":
                    updates["intent"] = "PROVIDING_INFO"
                    intent = "PROVIDING_INFO"
            elif (
                short_signal == "NEGATIVE"
                or (intent == "NOT_INTERESTED" and not state.get("explicit_stop"))
            ):
                # Rejecting an ASR-captured PAN is NOT a loan refusal.
                pending_pan_number = None
                pan_warnings = []
                pan_attempts += 1
                rejected_pending_pan = True
                handled_pan_confirmation = True
                updates["intent"] = "PROVIDING_INFO"
                intent = "PROVIDING_INFO"
                if pan_attempts >= 2:
                    pan_fallback_required = True
                    pan_step = "fallback_wait"
                    validation_errors["pan_number"] = (
                        "Voice mein PAN clearly capture nahi ho paa raha. "
                        "Kripya screen par diye gaye secure form mein apna PAN enter kar dijiye."
                    )
                else:
                    pan_step = "letters_chunk"
                    validation_errors["pan_number"] = (
                        "Koi baat nahi. Aasaani ke liye pehle sirf shuru ke 5 letters batayiye, "
                        "jaise A for Apple, B for Bombay, C for Chennai."
                    )

        # Case B: Customer spoke a full PAN or a chunk (including correcting during "confirm").
        if raw_pan_input is not None:
            full_result = validate_field(
                "pan_number",
                raw_pan_input,
                customer_name=current_values["customer_name"],
            )
            if full_result.is_valid and full_result.normalized_value is not None:
                # Hold in pending_pan_number and ask customer to confirm before finalizing.
                pending_pan_number = full_result.normalized_value
                pan_prefix_letters = None
                pan_fallback_required = False
                pan_step = "confirm"
                pan_warnings = list(full_result.warnings)
            elif pan_step == "digits_chunk" and pan_prefix_letters:
                tail_result = validate_pan_tail_chunk(raw_pan_input)
                if tail_result.is_valid and tail_result.normalized_value is not None:
                    combined_result = validate_field(
                        "pan_number",
                        f"{pan_prefix_letters}{tail_result.normalized_value}",
                        customer_name=current_values["customer_name"],
                    )
                    if combined_result.is_valid and combined_result.normalized_value is not None:
                        pending_pan_number = combined_result.normalized_value
                        pan_prefix_letters = None
                        pan_fallback_required = False
                        pan_step = "confirm"
                        pan_warnings = list(combined_result.warnings)
                    else:
                        pan_attempts += 1
                        validation_errors["pan_number"] = combined_result.error_message or "Invalid PAN."
                else:
                    # Let the caller correct Chunk 1 right here (e.g., after a surname mismatch warning).
                    retry_prefix = validate_pan_letters_chunk(
                        raw_pan_input,
                        customer_name=current_values["customer_name"],
                    )
                    if retry_prefix.is_valid and retry_prefix.normalized_value is not None:
                        pan_prefix_letters = retry_prefix.normalized_value
                        pan_warnings = list(retry_prefix.warnings)
                        pan_step = "digits_chunk"
                    else:
                        pan_attempts += 1
                        specific_error = (
                            retry_prefix.error_message
                            if retry_prefix.error_message and "surname" in retry_prefix.error_message
                            else tail_result.error_message
                        )
                        validation_errors["pan_number"] = specific_error or "Invalid PAN digits."

                if "pan_number" in validation_errors and pan_attempts >= 2:
                    pan_fallback_required = True
                    pan_step = "fallback_wait"
                    validation_errors["pan_number"] = (
                        "Voice mein PAN clearly capture nahi paa raha. "
                        "Kripya screen par diye gaye secure form mein apna PAN enter kar dijiye."
                    )
            else:
                prefix_result = validate_pan_letters_chunk(
                    raw_pan_input,
                    customer_name=current_values["customer_name"],
                )
                if prefix_result.is_valid and prefix_result.normalized_value is not None:
                    pending_pan_number = None
                    pan_warnings = list(prefix_result.warnings)
                    pan_prefix_letters = prefix_result.normalized_value
                    pan_step = "digits_chunk"
                else:
                    pending_pan_number = None
                    pan_warnings = []
                    pan_attempts += 1
                    if pan_attempts >= 2:
                        pan_fallback_required = True
                        pan_step = "fallback_wait"
                        validation_errors["pan_number"] = (
                            "Voice mein PAN clearly capture nahi paa raha. "
                            "Kripya screen par diye gaye secure form mein apna PAN enter kar dijiye."
                        )
                    else:
                        pan_step = "letters_chunk"
                        specific_error = (
                            prefix_result.error_message
                            if prefix_result.error_message and "surname" in prefix_result.error_message
                            else full_result.error_message
                        )
                        validation_errors["pan_number"] = (
                            specific_error
                            or "Aasaani ke liye pehle sirf shuru ke 5 letters batayiye, "
                            "jaise A for Apple, B for Bombay."
                        )

        missing_fields: list[FieldName] = [
            field for field in REQUIRED_FIELDS if not current_values[field]
        ]
        collection_complete = len(missing_fields) == 0

        # Track declines cleanly (never count a PAN rejection as a loan decline).
        decline_count = int(state.get("decline_count", 0))
        if intent == "NOT_INTERESTED" and not rejected_pending_pan:
            decline_count += 1

        # Stage progression: move from qualifying -> collecting once the caller
        # expresses interest OR proactively shares customer details.
        stage = state.get("stage", "qualifying")
        if stage in ("greeting", "qualifying") and (
            intent in ("INTERESTED", "PROVIDING_INFO")
            or bool(newly_collected)
            or bool(validation_errors)
            or bool(pan_prefix_letters)
            or bool(pending_pan_number)
            or handled_pan_confirmation
        ):
            stage = "collecting"

        updates.update({
            "stage": stage,
            "decline_count": decline_count,
            "missing_fields": missing_fields,
            "collection_complete": collection_complete,
            "newly_collected_fields": newly_collected,
            "updated_fields": updated_fields,
            "validation_errors": validation_errors,
            "pan_attempts": pan_attempts,
            "pan_step": pan_step,
            "pan_prefix_letters": pan_prefix_letters,
            "pending_pan_number": pending_pan_number,
            "pan_fallback_required": pan_fallback_required,
            "pan_warnings": pan_warnings,
            "reset_field": reset_field,
        })

        merged_preview = {**state, **updates}
        logger.info("LangGraph state updated: {}", safe_state_summary(merged_preview))
        return updates

    async def rag_lookup_node(state: ConversationState) -> dict[str, Any]:
        """Reuse the existing FAISS + Azure OpenAI RAG chain for loan questions."""
        question = state.get("latest_user_message", "")
        search_query = state.get("search_query") or question
        try:
            answer = await asyncio.wait_for(
                answer_question(client, deployment, question, search_query),
                timeout=LLM_TIMEOUT_SECS,
            )
        except Exception as error:
            logger.warning("RAG lookup failed ({}); using safe fallback", type(error).__name__)
            answer = None

        return {"rag_answer": answer or RAG_FALLBACK_MESSAGE}

    async def respond_node(state: ConversationState) -> dict[str, Any]:
        """Generate a concise Hinglish spoken response aligned with current state."""
        stage = state.get("stage", "qualifying")
        intent = state.get("intent", "UNCLEAR")
        missing = state.get("missing_fields") or []
        validation_errors = state.get("validation_errors") or {}
        newly_collected = state.get("newly_collected_fields") or []
        updated_fields = state.get("updated_fields") or []
        rag_answer = state.get("rag_answer")

        # 1. Instant repeat when ASR confidence < 0.40 (0 LLM calls, ~1 ms).
        if state.get("low_asr_repeat"):
            pan_step = state.get("pan_step", "full")
            if stage == "qualifying":
                reply = "Maaf kijiye, aawaz clear nahi aayi. Kya aap personal loan mein interested hain?"
            elif pan_step == "confirm" and state.get("pending_pan_number"):
                spoken = _format_pan_for_speech(state["pending_pan_number"])
                reply = f"Maaf kijiye, aawaz clear nahi aayi. Maine PAN {spoken} note kiya hai—kya ye sahi hai?"
            elif pan_step == "digits_chunk":
                reply = "Maaf kijiye, aawaz clear nahi aayi. PAN ke aakhiri 4 numbers aur last letter phir se batayiye."
            elif pan_step == "letters_chunk":
                reply = "Maaf kijiye, aawaz clear nahi aayi. PAN ke shuru ke 5 letters phir se batayiye, jaise C for Chennai."
            elif stage == "completed":
                reply = "Maaf kijiye, aawaz clear nahi aayi. Kya aap personal loan ke baare mein kuch aur poochhna chahte hain?"
            elif missing:
                repeat_prompts: dict[FieldName, str] = {
                    "customer_name": "Maaf kijiye, aawaz clear nahi aayi. Apna poora naam phir se batayiye.",
                    "pan_number": "Maaf kijiye, aawaz clear nahi aayi. Apna PAN number phir se batayiye.",
                    "pin_code": "Maaf kijiye, aawaz clear nahi aayi. Apna 6-digit PIN code phir se batayiye.",
                }
                reply = repeat_prompts[missing[0]]
            else:
                reply = "Maaf kijiye, aawaz clear nahi aayi. Kripya dobara boliye."
            return {
                "reply": reply,
                "end_call": False,
                "messages": [{"role": "assistant", "content": reply}],
            }

        # Deterministic acknowledgment when caller asks to re-enter a previously saved field.
        reset_target = state.get("reset_field")
        if reset_target:
            reset_replies: dict[FieldName, str] = {
                "pan_number": "Koi baat nahi, maine purana PAN hata diya hai. Kripya apna sahi 10-character PAN number batayiye.",
                "customer_name": "Koi baat nahi, maine purana naam hata diya hai. Kripya apna poora naam phir se batayiye.",
                "pin_code": "Koi baat nahi, maine purana PIN code hata diya hai. Kripya apna 6-digit PIN code phir se batayiye.",
            }
            reply = reset_replies[reset_target]
            return {
                "reply": reply,
                "end_call": False,
                "messages": [{"role": "assistant", "content": reply}],
            }

        # Deterministically answer when the caller asks to verify their saved details.
        if intent == "RECALL_INFO":
            name_val = state.get("customer_name")
            masked_pan_val = mask_pan(state.get("pan_number"))
            pin_val = state.get("pin_code")

            recorded_parts: list[str] = []
            if name_val:
                recorded_parts.append(f"naam {name_val}")
            if masked_pan_val:
                recorded_parts.append(f"PAN number {masked_pan_val}")
            if pin_val:
                recorded_parts.append(f"PIN code {pin_val}")

            if recorded_parts:
                summary_text = "Maine aapka " + ", aur ".join(recorded_parts) + " note kiya hai."
            else:
                summary_text = "Abhi tak aapki koi personal details note nahi hui hain."

            if missing:
                next_field = missing[0]
                reply = f"{summary_text} Ab kripya apna {FIELD_LABELS[next_field]} batayiye."
            else:
                reply = f"{summary_text} Kya aapko aur koi jaankari chahiye?"

            return {
                "reply": reply,
                "end_call": False,
                "messages": [{"role": "assistant", "content": reply}],
            }

        is_pure_pan_turn = (
            not rag_answer
            and not newly_collected
            and not updated_fields
            and intent in ("PROVIDING_INFO", "UNCLEAR")
        )

        # Confirm Chunk 1 immediately (with surname/entity warning if mismatched).
        if (
            is_pure_pan_turn
            and state.get("pan_step") == "digits_chunk"
            and state.get("pan_prefix_letters")
            and not validation_errors
            and not state.get("pan_number")
        ):
            spaced = ", ".join(state["pan_prefix_letters"])
            warnings = state.get("pan_warnings") or []
            if warnings:
                reply = (
                    f"Maine {spaced} suna hai—lekin {warnings[0]} "
                    "Agar galat hai toh 5 letters phir se bol dijiye, ya sahi hai toh aakhiri 4 numbers aur last letter batayiye."
                )
            else:
                reply = (
                    f"Got it—{spaced}. Ab aakhiri 4 numbers aur last letter batayiye."
                )
            return {
                "reply": reply,
                "end_call": False,
                "messages": [{"role": "assistant", "content": reply}],
            }

        # Deterministic voice readback to confirm the captured PAN before saving it.
        if (
            not rag_answer
            and state.get("pan_step") == "confirm"
            and state.get("pending_pan_number")
            and not validation_errors
        ):
            pending_pan = state["pending_pan_number"]
            spoken_pan = _format_pan_for_speech(pending_pan)
            warnings = state.get("pan_warnings") or []
            warning_note = f" Ek check: {warnings[0]}" if warnings else ""
            reply = (
                f"Maine aapka PAN number {spoken_pan} note kiya hai.{warning_note} "
                "Kya ye bilkul sahi hai? Haan ya nahi boliye."
            )
            # Store only the masked PAN in conversation history so the extraction LLM never replays it.
            history_safe_reply = (
                f"Maine aapka PAN number {mask_pan(pending_pan)} confirm karne ke liye pucha hai."
            )
            return {
                "reply": reply,
                "end_call": False,
                "messages": [{"role": "assistant", "content": history_safe_reply}],
            }

        # Cap voice retries at 2 attempts and switch to the fallback channel.
        if (
            is_pure_pan_turn
            and state.get("pan_fallback_required")
            and not state.get("pan_number")
        ):
            reply = (
                "Voice mein PAN clearly capture nahi ho paa raha. "
                "Kripya screen par diye gaye secure form mein apna PAN enter kar dijiye; "
                "production mein yeh secure WhatsApp ya SMS link par bheja jayega."
            )
            return {
                "reply": reply,
                "end_call": False,
                "messages": [{"role": "assistant", "content": reply}],
            }

        # Fast-path concise Hinglish replies for standard slot-filling & validation turns (0 extra LLM calls).
        if not rag_answer and stage == "collecting":
            if validation_errors:
                reply = next(iter(validation_errors.values()))
                return {
                    "reply": reply,
                    "end_call": False,
                    "messages": [{"role": "assistant", "content": reply}],
                }
            if intent in ("INTERESTED", "PROVIDING_INFO") and missing and (
                newly_collected
                or updated_fields
                or (intent == "INTERESTED" and not state.get("customer_name"))
            ):
                next_field = missing[0]
                name_val = state.get("customer_name")
                if not newly_collected and not updated_fields and next_field == "customer_name":
                    reply = "Great! Apna poora naam batayiye."
                elif next_field == "pan_number":
                    ack = f"Thanks {name_val}!" if "customer_name" in newly_collected and name_val else "Noted!"
                    reply = f"{ack} Ab apna PAN number batayiye—pehle 5 letters, phir 4 numbers aur last letter."
                elif next_field == "pin_code":
                    if "pan_number" in updated_fields:
                        reply = "PAN update ho gaya! Ab apna 6-digit PIN code batayiye."
                    elif "pan_number" in newly_collected:
                        reply = "Perfect, PAN note ho gaya! Ab apna 6-digit PIN code batayiye."
                    else:
                        reply = "Ab kripya apna 6-digit PIN code batayiye."
                else:
                    reply = f"Noted! Ab apna {FIELD_LABELS[next_field]} batayiye."
                return {
                    "reply": reply,
                    "end_call": False,
                    "messages": [{"role": "assistant", "content": reply}],
                }

        # Build an explicit, unambiguous turn objective for the LLM.
        objective_lines: list[str] = []

        if newly_collected:
            labels = ", ".join(FIELD_LABELS[f] for f in newly_collected)
            objective_lines.append(f"Briefly acknowledge receiving the customer's {labels}.")
        if updated_fields:
            labels = ", ".join(FIELD_LABELS[f] for f in updated_fields)
            objective_lines.append(f"Confirm that you have updated their {labels}.")

        if rag_answer:
            objective_lines.append(
                f"Answer the customer's loan question using ONLY this grounded answer: \"{rag_answer}\"."
            )

        if state.get("pan_fallback_required"):
            objective_lines.append(
                "Explain that voice capture was unsuccessful and this demo cannot send an SMS or WhatsApp link. "
                "Do not claim a link was sent or ask the caller to repeat the PAN over voice."
            )
        elif pan_warnings := (state.get("pan_warnings") or []):
            objective_lines.append(
                "The PAN has a consistency warning: " + "; ".join(pan_warnings) + ". "
                "Ask the caller to verify their PAN through an approved secure channel; never read the full PAN aloud."
            )

        if validation_errors:
            first_field = next(iter(validation_errors))
            objective_lines.append(
                f"Politely explain this validation issue for {first_field}: {validation_errors[first_field]} "
                "and ask them to share it again."
            )
        elif intent == "NOT_INTERESTED":
            objective_lines.append(
                "The customer declined once. Politely acknowledge their response and make one gentle, "
                "zero-pressure offer to have the team explain their eligibility and available options."
            )
        elif stage == "qualifying":
            if intent == "OTHER_QUERY":
                objective_lines.append(
                    "Clarify politely that exact interest rates, eligibility, or other specifics can be "
                    "explained by the Bajaj Markets team, and ask if they are interested in a personal loan."
                )
            elif intent == "UNCLEAR":
                objective_lines.append(
                    "Politely say you didn't catch that clearly and ask if they are interested in a personal loan."
                )
            else:
                objective_lines.append(
                    "Gently ask if they are interested in exploring a personal loan."
                )
        elif stage == "completed":
            if rag_answer:
                objective_lines.append(
                    "After answering the question, briefly ask if they have any other questions about personal loans."
                )
            elif intent == "OTHER_QUERY" and not updated_fields:
                objective_lines.append(
                    "Politely clarify that exact interest rates, eligibility, or approval specifics will be "
                    "explained by the Bajaj Markets team, and ask if they have any general personal loan questions."
                )
            elif intent == "UNCLEAR" and not updated_fields:
                objective_lines.append(
                    "Politely ask them to repeat their question, or ask if they want to know anything about personal loans."
                )
            elif updated_fields:
                objective_lines.append(
                    "Ask if they have any other questions about personal loans."
                )
            else:
                objective_lines.append(
                    "Let them know their details are already noted and ask what they would like to know about personal loans."
                )
        else:
            # Stage == "collecting"
            next_field = missing[0] if missing else None
            if intent == "OTHER_QUERY" and not newly_collected and not updated_fields:
                objective_lines.append(
                    "Politely mention that our team will explain exact rates/eligibility/other details once "
                    "we note their basic info, without inventing any facts."
                )
            elif intent == "UNCLEAR" and not newly_collected and not updated_fields:
                objective_lines.append("Politely ask them to repeat clearly.")
            if next_field:
                if next_field == "pan_number" and not state.get("pan_fallback_required"):
                    pan_step = state.get("pan_step", "full")
                    if pan_step == "letters_chunk":
                        pan_request = (
                            "Ask only for the first 5 PAN letters, using familiar Indian anchor words "
                            "such as A for Apple and B for Bombay."
                        )
                    elif pan_step == "digits_chunk":
                        pan_request = "Ask only for the 4 PAN digits followed by its final letter."
                    else:
                        pan_request = (
                            "Ask for their 10-character PAN card number, suggesting they can share the first 5 letters "
                            "using common words like A for Apple, B for Bombay, followed by 4 numbers and the last letter."
                        )
                    objective_lines.append(pan_request)
                elif next_field != "pan_number":
                    objective_lines.append(
                        f"Ask naturally for ONLY the next missing detail: {FIELD_LABELS[next_field]}."
                    )

        collected_summary = {
            "customer_name": state.get("customer_name"),
            "pan_number_collected": bool(state.get("pan_number")),
            "pin_code": state.get("pin_code"),
        }

        user_prompt = (
            f"Current stage: {stage}\n"
            f"Already collected (DO NOT ask again): {json.dumps(collected_summary, ensure_ascii=False)}\n"
            f"Still missing: {json.dumps(missing)}\n"
            f"Customer just said: {redact_sensitive_text(state.get('latest_user_message', ''))}\n"
            f"TURN OBJECTIVE:\n- " + "\n- ".join(objective_lines)
        )

        try:
            if state.get("stream_response"):
                reply = await _stream_chat_completion(
                    client,
                    deployment=deployment,
                    messages=[
                        {"role": "system", "content": RESPONSE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.3,
                    max_tokens=130,
                )
            else:
                reply = await _call_chat_completion_with_retry(
                    client,
                    deployment=deployment,
                    messages=[
                        {"role": "system", "content": RESPONSE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.3,
                    max_tokens=130,
                    json_mode=False,
                )
        except Exception as error:
            logger.error(
                "Response generation failed ({}); using deterministic fallback",
                type(error).__name__,
            )
            reply = _deterministic_fallback_reply(state)
            if state.get("stream_response"):
                _emit_stream_token(reply)

        return {
            "reply": reply,
            "end_call": False,
            "messages": [{"role": "assistant", "content": reply}],
        }

    async def completion_node(state: ConversationState) -> dict[str, Any]:
        """Confirm collected details (masked PAN) and keep call open for RAG loan Q&A."""
        name = state.get("customer_name") or "ji"
        masked_pan = mask_pan(state.get("pan_number"))
        pin_code = state.get("pin_code")

        reply = (
            f"Dhanyavaad {name}! Maine aapka naam, PAN number {masked_pan}, "
            f"aur PIN code {pin_code} note kar liya hai. "
            "Hamari Bajaj Markets team aapko jaldi call karegi. "
            "Kya aap personal loan ke baare mein kuch aur jaanna chahenge?"
        )
        return {
            "stage": "completed",
            "reply": reply,
            "end_call": False,
            "messages": [{"role": "assistant", "content": reply}],
        }

    async def closing_node(state: ConversationState) -> dict[str, Any]:
        """Politely end the call on callback request, second decline, or explicit refusal."""
        intent = state.get("intent")
        if intent == "CALLBACK_REQUESTED":
            reply = (
                "Bilkul, koi baat nahi. Hamari team aapko aapke convenient time par "
                "call kar legi. Bajaj Markets se baat karne ke liye dhanyavaad!"
            )
        else:
            reply = (
                "Bilkul, aapke samay ke liye dhanyavaad. Hum aapko dobara disturb "
                "nahi karenge. Aapka din shubh ho!"
            )
        return {
            "stage": "ended",
            "reply": reply,
            "end_call": True,
            "messages": [{"role": "assistant", "content": reply}],
        }

    return {
        "greeting": greeting_node,
        "understand_and_extract": understand_and_extract_node,
        "validate_and_update": validate_and_update_node,
        "rag_lookup": rag_lookup_node,
        "respond": respond_node,
        "completion": completion_node,
        "closing": closing_node,
    }