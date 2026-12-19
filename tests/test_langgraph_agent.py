"""Comprehensive unit and integration tests for the LangGraph voice agent."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from app.config import Settings
from app.graph.security import mask_pan, redact_sensitive_text
from app.graph.service import ConversationManager
from app.graph.validators import (
    validate_customer_name,
    validate_pan_number,
    validate_pin_code,
)
from app.main import create_app


class FakeAzureOpenAIClient:
    """Deterministic async mock matching AsyncAzureOpenAI.chat.completions.create."""

    def __init__(self, script: list[str], *, delay_secs: float = 0.0) -> None:
        self._script = list(script)
        self._delay_secs = delay_secs
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._delay_secs:
            await asyncio.sleep(self._delay_secs)
        if not self._script:
            raise AssertionError("FakeAzureOpenAIClient ran out of scripted responses")
        content = self._script.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    async def close(self) -> None:
        return None


def _extraction_json(
    intent: str,
    *,
    name: str | None = None,
    pan: str | None = None,
    pin: str | None = None,
    search_query: str | None = None,
    explicit_stop: bool = False,
) -> str:
    return json.dumps({
        "intent": intent,
        "search_query": search_query,
        "explicit_stop": explicit_stop,
        "extracted_candidates": {
            "customer_name": name,
            "pan_number": pan,
            "pin_code": pin,
        },
    })


# --- Deterministic validator & security tests ---

def test_deterministic_validators_and_pan_masking():
    assert validate_customer_name("  rahul sharma. ").normalized_value == "Rahul Sharma"
    assert not validate_customer_name("haan").is_valid

    assert validate_pan_number("abcde 1234 f").normalized_value == "ABCDE1234F"
    assert not validate_pan_number("12345ABCDE").is_valid
    assert not validate_pan_number("ABCDE123").is_valid

    assert validate_customer_name("राज़ कपूर।").normalized_value == "राज़ कपूर"
    assert validate_customer_name("श्री राज़ कपूर").normalized_value == "राज़ कपूर"
    assert not validate_customer_name("हाँ").is_valid
    assert validate_pin_code("४११००१").normalized_value == "411001"

    assert validate_pan_number("जी जे आइडी टी 9999 एम।").normalized_value == "GJIDT9999M"
    assert not validate_pan_number("जी जे आइडी टी 999 एम।").is_valid
    assert validate_pin_code("चार एक एक शून्य शून्य एक").normalized_value == "411001"

    assert validate_pin_code("411 001").normalized_value == "411001"
    assert not validate_pin_code("011001").is_valid
    assert not validate_pin_code("4110").is_valid

    assert mask_pan("ABCDE1234F") == "XXXXXX234F"
    assert "ABCDE1234F" not in redact_sensitive_text("My PAN is ABCDE1234F thanks")


# --- Scenario 1 & 2: Name only, then PAN + PIN together in one turn ---

def test_scenario_1_and_2_name_then_pan_and_pin_together():
    async def run():
        client = FakeAzureOpenAIClient([
            # Turn 1: Interest classification
            _extraction_json("INTERESTED"),
            # Turn 2: Name only
            _extraction_json("PROVIDING_INFO", name="Rahul"),
            # Turn 3: PAN + PIN together; confirmation completes collection without another extraction call.
            _extraction_json("PROVIDING_INFO", pan="abcde 1234 f", pin="411001"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        # Opening greeting (0 LLM calls)
        g = await manager.process_turn(session_id="call-1", user_message="")
        assert g.stage == "qualifying"
        assert not g.end_call

        # Express interest
        t1 = await manager.process_turn(session_id="call-1", user_message="Haan interested hoon")
        assert t1.stage == "collecting"
        assert t1.missing_fields == ["customer_name", "pan_number", "pin_code"]

        # Scenario 1: Only name
        t2 = await manager.process_turn(session_id="call-1", user_message="My name is Rahul")
        assert t2.missing_fields == ["pan_number", "pin_code"]
        assert not t2.collection_complete
        snap = await manager.get_state_snapshot("call-1")
        assert snap["customer_name"] == "Rahul"
        assert snap["pan_number"] is None

        # Scenario 2: PAN + PIN in one utterance
        t3 = await manager.process_turn(
            session_id="call-1",
            user_message="My PAN is ABCDE1234F and my PIN code is 411001",
        )
        t4 = await manager.process_turn(session_id="call-1", user_message="Haan sahi hai")
        assert t4.collection_complete is True
        assert t4.missing_fields == []
        assert t4.stage == "completed"
        assert t4.end_call is False
        assert "Rahul" in t4.reply
        assert "XXXXXX234F" in t4.reply
        assert "ABCDE1234F" not in t4.reply  # Raw PAN never echoed back

        # State stays accessible during the open call (for recall questions)
        # and is purged when clear_session() runs on disconnect.
        assert (await manager.get_state_snapshot("call-1"))["customer_name"] == "Rahul"
        await manager.clear_session("call-1")
        assert await manager.get_state_snapshot("call-1") == {}

    asyncio.run(run())


# --- Scenario 3: All three details in one response ---

def test_scenario_3_all_three_details_in_one_turn():
    async def run():
        client = FakeAzureOpenAIClient([
            _extraction_json(
                "PROVIDING_INFO",
                name="Priya Verma",
                pan="BXZPV9876K",
                pin="411045",
            ),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="call-3", user_message="")
        res = await manager.process_turn(
            session_id="call-3",
            user_message="Yes interested, Priya Verma, PAN BXZPV9876K, PIN 411045",
        )
        confirmed = await manager.process_turn(session_id="call-3", user_message="Haan sahi hai")
        assert confirmed.collection_complete is True
        assert confirmed.end_call is False
        assert "Priya Verma" in confirmed.reply
        assert "XXXXXX876K" in confirmed.reply
        assert "411045" in confirmed.reply

    asyncio.run(run())


# --- Scenario 4, 5, 6: Invalid PAN, Invalid PIN, and Incomplete info ---

def test_scenarios_4_5_6_invalid_pan_invalid_pin_and_incomplete_info():
    async def run():
        client = FakeAzureOpenAIClient([
            # Incomplete: valid name + invalid PAN
            _extraction_json("PROVIDING_INFO", name="Amit", pan="12345"),
            # Invalid PIN (starts with 0)
            _extraction_json("PROVIDING_INFO", pin="011001"),
            # Valid PAN only (PIN still missing)
            _extraction_json("PROVIDING_INFO", pan="PQRSX5678M"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="call-456", user_message="")

        # Scenario 4 & 6: Valid name saved, invalid PAN rejected
        r1 = await manager.process_turn(
            session_id="call-456",
            user_message="Mera naam Amit hai aur PAN 12345 hai",
        )
        assert r1.missing_fields == ["pan_number", "pin_code"]
        snap1 = await manager.get_state_snapshot("call-456")
        assert snap1["customer_name"] == "Amit"
        assert snap1["pan_number"] is None
        assert "pan_number" in snap1["validation_errors"]

        # Scenario 5: Invalid PIN rejected without losing Amit
        r2 = await manager.process_turn(session_id="call-456", user_message="PIN 011001")
        assert r2.missing_fields == ["pan_number", "pin_code"]
        snap2 = await manager.get_state_snapshot("call-456")
        assert snap2["customer_name"] == "Amit"
        assert snap2["pin_code"] is None
        assert "pin_code" in snap2["validation_errors"]

        # Valid PAN saved; name preserved; only PIN remains
        r3 = await manager.process_turn(session_id="call-456", user_message="PAN PQRSX5678M")
        await manager.process_turn(session_id="call-456", user_message="Haan sahi hai")
        assert (await manager.get_state_snapshot("call-456"))["missing_fields"] == ["pin_code"]
        snap3 = await manager.get_state_snapshot("call-456")
        assert snap3["customer_name"] == "Amit"
        assert snap3["pan_number"] == "PQRSX5678M"
        assert snap3["pin_code"] is None

    asyncio.run(run())


# --- Scenario 7: Customer changes previously provided information ---

def test_scenario_7_customer_updates_previously_provided_field():
    async def run():
        client = FakeAzureOpenAIClient([
            _extraction_json("PROVIDING_INFO", name="Rohan", pin="411001"),
            # Customer corrects their PIN before giving PAN
            _extraction_json("PROVIDING_INFO", pin="411045"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="call-7", user_message="")
        await manager.process_turn(session_id="call-7", user_message="Rohan, PIN 411001")
        snap_before = await manager.get_state_snapshot("call-7")
        assert snap_before["pin_code"] == "411001"

        await manager.process_turn(session_id="call-7", user_message="Sorry mera PIN 411045 hai")
        snap_after = await manager.get_state_snapshot("call-7")
        assert snap_after["customer_name"] == "Rohan"
        assert snap_after["pin_code"] == "411045"
        assert snap_after["updated_fields"] == ["pin_code"]
        assert snap_after["missing_fields"] == ["pan_number"]

    asyncio.run(run())


# --- Scenario 8: Unrelated response & Loan FAQ (RAG) preserve state ---

def test_scenario_8_unrelated_and_rag_query_preserve_state():
    async def run():
        client = FakeAzureOpenAIClient([
            _extraction_json("PROVIDING_INFO", name="Sneha"),
            # Unrelated question
            _extraction_json("OTHER_QUERY"),
            "Hum sirf personal loan mein madad kar sakte hain. Kripya apna PAN batayiye.",
            # General personal-loan FAQ -> routes through rag_lookup_node
            _extraction_json(
                "PERSONAL_LOAN_QUERY",
                search_query="What documents are required for a personal loan?",
            ),
            "Personal loan ke liye PAN aur address proof chahiye hota hai. Kripya apna PAN batayiye.",
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="call-8", user_message="")
        await manager.process_turn(session_id="call-8", user_message="Mera naam Sneha hai")

        r_offtopic = await manager.process_turn(
            session_id="call-8", user_message="Aaj Pune mein mausam kaisa hai?"
        )
        assert r_offtopic.missing_fields == ["pan_number", "pin_code"]

        with patch(
            "app.graph.nodes.answer_question",
            new=AsyncMock(return_value="Personal loan ke liye PAN aur address proof lagta hai."),
        ) as mock_rag:
            r_faq = await manager.process_turn(
                session_id="call-8", user_message="Loan ke liye kya documents lagte hain?"
            )
            mock_rag.assert_awaited_once()
            assert r_faq.missing_fields == ["pan_number", "pin_code"]

        snap = await manager.get_state_snapshot("call-8")
        assert snap["customer_name"] == "Sneha"

    asyncio.run(run())


# --- Scenario 9: Customer interruption (in-flight turn cancellation & recovery) ---

def test_scenario_9_interruption_cancels_cleanly_without_corrupting_state():
    async def run():
        client = FakeAzureOpenAIClient(
            [
                # Turn 1: Name ("My name is Vikram") -> 1 extraction + 0 respond (fast path)
                _extraction_json("PROVIDING_INFO", name="Vikram"),
                # Slow turn that gets interrupted before finishing
                _extraction_json("UNCLEAR"),
            ],
            delay_secs=0.05,
        )
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="call-9", user_message="")
        await manager.process_turn(session_id="call-9", user_message="My name is Vikram")

        # Simulate a turn being cancelled mid-flight when caller interrupts
        in_flight = asyncio.create_task(
            manager.process_turn(session_id="call-9", user_message="umm wait...")
        )
        await asyncio.sleep(0.01)
        in_flight.cancel()
        with pytest.raises(asyncio.CancelledError):
            await in_flight

        # Previously checkpointed state remains completely intact after interruption
        snap = await manager.get_state_snapshot("call-9")
        assert snap["customer_name"] == "Vikram"
        assert snap["missing_fields"] == ["pan_number", "pin_code"]

    asyncio.run(run())


# --- Scenario 10: Two concurrent sessions remain completely isolated ---

def test_scenario_10_two_concurrent_sessions_isolated():
    async def run():
        # Route responses based on customer text so concurrent execution order never flakes
        class RoutingMockClient:
            def __init__(self):
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            async def _create(self, **kwargs):
                prompt = kwargs["messages"][-1]["content"]
                is_json = kwargs.get("response_format", {}).get("type") == "json_object"
                await asyncio.sleep(0.02)
                if is_json:
                    if "Aarav" in prompt:
                        content = _extraction_json("PROVIDING_INFO", name="Aarav", pin="411001")
                    elif "Meera" in prompt:
                        content = _extraction_json("PROVIDING_INFO", name="Meera", pin="560001")
                    else:
                        content = _extraction_json("UNCLEAR")
                else:
                    content = "Dhanyavaad, ab apna PAN card number batayiye."
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                )

        manager = ConversationManager(client=RoutingMockClient(), deployment="test-deploy")

        await asyncio.gather(
            manager.process_turn(session_id="session-A", user_message=""),
            manager.process_turn(session_id="session-B", user_message=""),
        )
        await asyncio.gather(
            manager.process_turn(session_id="session-A", user_message="Aarav, PIN 411001"),
            manager.process_turn(session_id="session-B", user_message="Meera, PIN 560001"),
        )

        snap_a = await manager.get_state_snapshot("session-A")
        snap_b = await manager.get_state_snapshot("session-B")

        assert snap_a["customer_name"] == "Aarav"
        assert snap_a["pin_code"] == "411001"
        assert snap_b["customer_name"] == "Meera"
        assert snap_b["pin_code"] == "560001"

    asyncio.run(run())


# --- Decline twice + PAN never logged + FastAPI /api/chat integration ---

def test_two_declines_end_call_and_raw_pan_never_logged():
    log_records: list[str] = []
    sink_id = logger.add(lambda msg: log_records.append(str(msg)))

    async def run():
        client = FakeAzureOpenAIClient([
            # Turn 1 ("Nahi chahiye"): classified deterministically (0 extraction calls),
            # so only respond_node consumes a scripted reply:
            "Koi baat nahi, hamari team bina pressure ke eligibility bata sakti hai. Kya aap sunna chahenge?",
            # Turn 2 ("Nahi bilkul nahi"): extraction LLM -> closing_node (0 respond calls)
            _extraction_json("NOT_INTERESTED"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="decline-call", user_message="")
        r1 = await manager.process_turn(session_id="decline-call", user_message="Nahi chahiye")
        assert r1.end_call is False

        r2 = await manager.process_turn(session_id="decline-call", user_message="Nahi bilkul nahi")
        assert r2.end_call is True
        assert r2.stage == "ended"

        # Verify PAN redaction in logs
        pan_client = FakeAzureOpenAIClient([
            _extraction_json("PROVIDING_INFO", name="Karan", pan="ZXCVB4321Q", pin="400001"),
        ])
        pan_manager = ConversationManager(client=pan_client, deployment="test-deploy")
        await pan_manager.process_turn(session_id="pan-log-test", user_message="")
        await pan_manager.process_turn(
            session_id="pan-log-test",
            user_message="Karan ZXCVB4321Q 400001",
        )

    try:
        asyncio.run(run())
    finally:
        logger.remove(sink_id)

    combined_logs = "\n".join(log_records)
    assert "ZXCVB4321Q" not in combined_logs


def test_fastapi_chat_endpoint_session_and_delete():
    settings = Settings(
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key="test-key",
        azure_openai_deployment="test-deploy",
        azure_speech_key="speech-key",
        azure_speech_endpoint="https://speech.cognitiveservices.azure.com",
    )
    fake_client = FakeAzureOpenAIClient([_extraction_json("INTERESTED")])
    fake_manager = ConversationManager(
        client=fake_client, deployment="test-deploy"
    )
    with patch("app.main.ConversationManager", return_value=fake_manager):
        test_app = create_app(settings)
        with TestClient(test_app) as client:
            r0 = client.post("/api/chat", json={"messages": [], "session_id": "web-1"})
            assert r0.status_code == 200
            body0 = r0.json()
            assert body0["stage"] == "qualifying"
            assert body0["end_call"] is False

            r1 = client.post(
                "/api/chat",
                json={
                    "messages": [{"role": "user", "content": "Haan interested hoon"}],
                    "session_id": "web-1",
                },
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["stage"] == "collecting"
            assert body1["missing_fields"] == ["customer_name", "pan_number", "pin_code"]

            d = client.delete("/api/session/web-1")
            assert d.status_code == 204


def test_yes_variants_and_recall_info_preserve_state():
    async def run():
        client = FakeAzureOpenAIClient([
            # Recall-call name and recall turns use extraction only.
            _extraction_json("PROVIDING_INFO", name="राज़ कपूर"),
            # Turn 3 of recall-call: Recall name -> handled deterministically in respond_node (0 extra LLM calls!)
            _extraction_json("RECALL_INFO"),
            # Turn 4 of recall-call: Recall PAN before PAN is provided -> 0 extra LLM calls!
            _extraction_json("RECALL_INFO"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        for variant in ("यस?", "जी हाँ", "हाँ जी", "आहू।"):
            sid = f"yes-{variant}"
            await manager.process_turn(session_id=sid, user_message="")
            r = await manager.process_turn(session_id=sid, user_message=variant)
            assert r.stage == "collecting"
            assert r.missing_fields == ["customer_name", "pan_number", "pin_code"]

        await manager.process_turn(session_id="recall-call", user_message="")
        await manager.process_turn(session_id="recall-call", user_message="जी हाँ")
        await manager.process_turn(session_id="recall-call", user_message="राज़ कपूर।")

        r_name = await manager.process_turn(
            session_id="recall-call", user_message="मुझे मेरा नाम क्या है वो बताओ।"
        )
        assert "राज़ कपूर" in r_name.reply
        assert r_name.missing_fields == ["pan_number", "pin_code"]

        r_pan = await manager.process_turn(
            session_id="recall-call", user_message="मेरा पैन नंबर क्या है?"
        )
        assert "PAN" in r_pan.reply
        assert r_pan.missing_fields == ["pan_number", "pin_code"]

        await manager.clear_session("recall-call")
        assert await manager.get_state_snapshot("recall-call") == {}

    asyncio.run(run())


def test_pan_positional_mapping_anchor_words_chunking_and_fallback():
    # 1. Positional force-mapping (8->B in letter slot, O->0 in digit slot)
    r_fix = validate_pan_number("A8CDE1O34F")
    assert r_fix.is_valid
    assert r_fix.normalized_value == "ABCDE1034F"
    assert len(r_fix.corrections) == 2

    # 2. Indian anchor words + 4th-char 'P' & 5th-char surname check (Raj Kapoor -> 'K')
    r_anchor = validate_pan_number(
        "D for Delhi, J for Jaipur, I for India, P for Pune, K for Kolkata 4444 M",
        customer_name="राज़ कपूर",
    )
    assert r_anchor.is_valid
    assert r_anchor.normalized_value == "DJIPK4444M"
    assert r_anchor.warnings == ()

    # Mismatched surname initial is strictly rejected
    r_bad_surname = validate_pan_number("CJIPT4444M", customer_name="राज़ कपूर")
    assert not r_bad_surname.is_valid
    assert "surname" in (r_bad_surname.error_message or "")

    # 3. Chunked PAN (5 letters -> confirm -> 4 digits + last letter) & 2-retry fallback
    async def run():
        client = FakeAzureOpenAIClient([
            # Turn 1: Name
            _extraction_json("PROVIDING_INFO", name="Raj Tayde"),
            # Turn 2: Chunk 1 (first 5 letters via Indian anchor words) -> deterministic reply (0 respond LLM calls)
            _extraction_json("PROVIDING_INFO", pan="D for Delhi J for Jaipur I for India P for Pune T for Tiger"),
            # Turn 3: Chunk 2 (4 digits + last letter) -> combines to DJIPT4444M
            _extraction_json("PROVIDING_INFO", pan="4444 M"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")
        await manager.process_turn(session_id="chunk-call", user_message="")
        await manager.process_turn(session_id="chunk-call", user_message="Raj Tayde")

        c1 = await manager.process_turn(
            session_id="chunk-call",
            user_message="D for Delhi J for Jaipur I for India P for Pune T for Tiger",
        )
        assert c1.pan_step == "digits_chunk"
        assert c1.pan_prefix_letters == "DJIPT"
        assert "D, J, I, P, T" in c1.reply

        c2 = await manager.process_turn(session_id="chunk-call", user_message="4444 M")
        await manager.process_turn(session_id="chunk-call", user_message="Haan sahi hai")
        assert c2.pan_step == "confirm"
        assert (await manager.get_state_snapshot("chunk-call"))["pan_number"] == "DJIPT4444M"

        # 4. Two failed voice PAN attempts trigger omnichannel fallback, then magic link succeeds
        fb_client = FakeAzureOpenAIClient([
            _extraction_json("PROVIDING_INFO", name="Neha"),
            _extraction_json("PROVIDING_INFO", pan="JIPT 4444 M"),
            _extraction_json("PROVIDING_INFO", pan="XYZ 12"),
        ])
        fb_manager = ConversationManager(client=fb_client, deployment="test-deploy")
        await fb_manager.process_turn(session_id="fb-call", user_message="")
        await fb_manager.process_turn(session_id="fb-call", user_message="Neha")
        f1 = await fb_manager.process_turn(session_id="fb-call", user_message="JIPT 4444 M")
        assert f1.pan_attempts == 1
        assert f1.pan_fallback_required is False

        f2 = await fb_manager.process_turn(session_id="fb-call", user_message="XYZ 12")
        assert f2.pan_attempts == 2
        assert f2.pan_fallback_required is True
        assert "WhatsApp" in f2.reply

        # Out-of-band magic-link webhook submits PAN cleanly
        res = await fb_manager.submit_pan_out_of_band(
            session_id="fb-call", pan_number="DJIPT4444M", source="magic_link"
        )
        assert res.pan_fallback_required is False
        assert res.missing_fields == ["pin_code"]
        assert "XXXXXX444M" in res.reply

    asyncio.run(run())


def test_pin_turn_never_reverts_pan_and_post_completion_rag_works():
    async def run():
        client = FakeAzureOpenAIClient([
            # Turn 1: Name (1 extraction; response uses fast path)
            _extraction_json("PROVIDING_INFO", name="राज़ कपूर"),
            # Turn 2: PAN with surname mismatch ('T' vs 'K') -> deterministic confirm readback (0 respond calls)
            _extraction_json("PROVIDING_INFO", pan="DJIPT 4 4 4 4 M"),
            # Turn 3: Corrected PAN matching surname 'K' -> deterministic confirm readback (0 respond calls)
            _extraction_json("PROVIDING_INFO", pan="CJIPK4444M"),
            # Turn 3b: "Haan sahi hai" -> deterministic affirmative and fast response (0 extra LLM calls).
            # Turn 4: Invalid 5-digit PIN where LLM mistakenly replays old PAN from history (1 extraction; fast response).
            _extraction_json("PROVIDING_INFO", pan="DJIPT4444M", pin="23456"),
            # Turn 5: Valid 6-digit PIN -> deterministic completion_node (0 respond calls, keeps call open for RAG!)
            _extraction_json("PROVIDING_INFO", pin="411001"),
            # Turn 6: Post-completion personal-loan FAQ -> routes to FAISS RAG (1 extraction + 1 respond)
            _extraction_json(
                "PERSONAL_LOAN_QUERY",
                search_query="What documents are required for a personal loan?",
            ),
            "Personal loan ke liye PAN aur address proof lagta hai. Kya aap kuch aur jaanna chahenge?",
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="full-flow", user_message="")
        await manager.process_turn(session_id="full-flow", user_message="राज़ कपूर।")
        await manager.process_turn(session_id="full-flow", user_message="DJIPT 4 4 4 4 M.")
        await manager.process_turn(session_id="full-flow", user_message="CJIPK4444M")
        await manager.process_turn(session_id="full-flow", user_message="Haan sahi hai")

        # Turn 4: Digit-only invalid PIN must NOT revert CJIPK4444M back to DJIPT4444M
        r_pin_err = await manager.process_turn(session_id="full-flow", user_message="23456।")
        snap = await manager.get_state_snapshot("full-flow")
        assert snap["pan_number"] == "CJIPK4444M"
        assert r_pin_err.pan_warnings == []

        # Turn 5: Valid PIN completes collection while keeping the call open
        r_done = await manager.process_turn(session_id="full-flow", user_message="411001")
        assert r_done.stage == "completed"
        assert r_done.end_call is False
        assert "XXXXXX444M" in r_done.reply

        # Turn 6: Post-completion RAG question works seamlessly
        with patch(
            "app.graph.nodes.answer_question",
            new=AsyncMock(return_value="Personal loan ke liye PAN aur address proof lagta hai."),
        ) as mock_rag:
            r_rag = await manager.process_turn(
                session_id="full-flow",
                user_message="Personal loan ke liye kya documents lagte hain?",
            )
            mock_rag.assert_awaited_once()
            assert r_rag.stage == "completed"
            assert r_rag.end_call is False

        # Turn 7: Saying "Nahi, dhanyavaad" after completion closes the call cleanly
        r_bye = await manager.process_turn(session_id="full-flow", user_message="नहीं, धन्यवाद।")
        assert r_bye.stage == "ended"
        assert r_bye.end_call is True

    asyncio.run(run())

    
def test_pan_confirmation_accept_and_reject_flow():
    async def run():
        client = FakeAzureOpenAIClient([
            # Turn 1: Name
            _extraction_json("PROVIDING_INFO", name="राज़ कपूर"),
            # Turn 2: ASR mishears CJIPK4444M as DJIPK4444M -> held for confirmation; user can reject C->D.
            _extraction_json("PROVIDING_INFO", pan="DJIPK4444M"),
            # Turn 3: User says "नहीं गलत है।" -> rejected with deterministic response (0 LLM calls).
            # Turn 4: User speaks corrected PAN -> holds in pending_pan_number (0 respond LLM calls)
            _extraction_json("PROVIDING_INFO", pan="C for Chennai J for Jaipur I for India P for Pune K for Kolkata 4444 M"),
            # Turn 5: User says "हाँ सही है।" -> saved with a fast response (0 LLM calls).
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="confirm-call", user_message="")
        await manager.process_turn(session_id="confirm-call", user_message="राज़ कपूर।")

        # Turn 2: Captured PAN is held for confirmation, NOT yet finalized
        r_hold = await manager.process_turn(session_id="confirm-call", user_message="DJIPK 4 4 4 4 M")
        assert r_hold.pan_step == "confirm"
        assert "D, J, I, P, K, 4, 4, 4, 4, M" in r_hold.reply
        assert "pan_number" in r_hold.missing_fields
        snap_hold = await manager.get_state_snapshot("confirm-call")
        assert snap_hold["pan_number"] is None
        assert snap_hold["pending_pan_number"] == "DJIPK4444M"

        # Turn 3: Rejecting pending PAN moves to chunked retry and does NOT count as a loan decline
        r_rej = await manager.process_turn(session_id="confirm-call", user_message="नहीं गलत है।")
        assert r_rej.pan_step == "letters_chunk"
        assert r_rej.pan_attempts == 1
        snap_rej = await manager.get_state_snapshot("confirm-call")
        assert snap_rej["decline_count"] == 0
        assert snap_rej["pending_pan_number"] is None

        # Turn 4: Corrected PAN enters confirmation cleanly with no surname warning
        r_hold2 = await manager.process_turn(
            session_id="confirm-call",
            user_message="C for Chennai J for Jaipur I for India P for Pune K for Kolkata 4444 M",
        )
        assert r_hold2.pan_step == "confirm"
        assert "C, J, I, P, K, 4, 4, 4, 4, M" in r_hold2.reply
        assert r_hold2.pan_warnings == []

        # Turn 5: Confirming promotes pending_pan_number -> pan_number
        r_ok = await manager.process_turn(session_id="confirm-call", user_message="हाँ सही है।")
        assert r_ok.pan_step == "full"
        assert r_ok.missing_fields == ["pin_code"]
        snap_ok = await manager.get_state_snapshot("confirm-call")
        assert snap_ok["pan_number"] == "CJIPK4444M"
        assert snap_ok["pending_pan_number"] is None

    asyncio.run(run())


def test_low_asr_repeats_question_and_chunk1_verifies_surname():
    async def run():
        client = FakeAzureOpenAIClient([
            # Turn 1: Name (1 extraction; response uses fast path).
            _extraction_json("PROVIDING_INFO", name="राज़ कपूर"),
            # Turn 2 (ASR 0.32): skipped completely (0 LLM calls).
            # Turn 3: Chunk 1 misheard as DJIPT -> rejected for surname 'T' vs 'K'.
            _extraction_json("PROVIDING_INFO", pan="DJIPT"),
            # Turn 4: Caller corrects Chunk 1 right away -> CJIPK accepted with 0 warnings.
            _extraction_json("PROVIDING_INFO", pan="C for Chennai J for Jaipur I for India P for Pune K for Kolkata"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="asr-test", user_message="")
        await manager.process_turn(
            session_id="asr-test",
            user_message="राज़ कपूर।",
            asr_confidence=0.88,
        )

        # Low ASR (< 0.40) repeats the PAN question immediately without touching state or pan_attempts.
        r_low = await manager.process_turn(
            session_id="asr-test",
            user_message="लड्डू?",
            asr_confidence=0.32,
        )
        assert "clear nahi aayi" in r_low.reply
        assert "PAN" in r_low.reply
        assert r_low.pan_attempts == 0
        assert (await manager.get_state_snapshot("asr-test"))["customer_name"] == "राज़ कपूर"

        # Chunk 1 with wrong 5th letter is rejected immediately with surname guidance.
        r_chunk1 = await manager.process_turn(
            session_id="asr-test",
            user_message="DJIPT",
            asr_confidence=0.60,
        )
        assert r_chunk1.pan_step == "letters_chunk"
        assert r_chunk1.pan_attempts == 1
        assert "K" in r_chunk1.reply

        # Correcting Chunk 1 on the next turn replaces DJIPT -> CJIPK cleanly.
        r_fixed = await manager.process_turn(
            session_id="asr-test",
            user_message="C for Chennai J for Jaipur I for India P for Pune K for Kolkata",
            asr_confidence=0.85,
        )
        assert r_fixed.pan_step == "digits_chunk"
        assert r_fixed.pan_prefix_letters == "CJIPK"
        assert r_fixed.pan_warnings == []
        assert r_fixed.pan_attempts == 1

    asyncio.run(run())


def test_typed_pan_rejects_surname_mismatch_and_voice_reset_clears_pan():
    async def run():
        client = FakeAzureOpenAIClient([
            # Turn 1: Name ("राज़ कपूर")
            _extraction_json("PROVIDING_INFO", name="राज़ कपूर"),
            # Turn 2: Valid PAN with surname 'K' -> enters confirm
            _extraction_json("PROVIDING_INFO", pan="CJIPK4444M"),
            # Turn 3: "हाँ" -> saves CJIPK4444M (0 LLM calls)
            # Turn 4: "मुझे अपना पैंट फिरसे बताना है।" (STT slip for पैन)
            _extraction_json("RECALL_INFO"),
            # Turn 5: "ये पैन नंबर गलत है।" after re-saving -> also resets cleanly
            _extraction_json("RECALL_INFO"),
        ])
        manager = ConversationManager(client=client, deployment="test-deploy")

        await manager.process_turn(session_id="fix-call", user_message="")
        await manager.process_turn(session_id="fix-call", user_message="राज़ कपूर।")

        # Out-of-band typed form MUST reject CJIPT4444M for Raj Kapoor ('T' != 'K')
        with pytest.raises(ValueError, match="surname"):
            await manager.submit_pan_out_of_band(
                session_id="fix-call", pan_number="CJIPT4444M", source="magic_link"
            )

        # Voice capture + confirm CJIPK4444M
        r_hold = await manager.process_turn(session_id="fix-call", user_message="CJIPK 4444 M")
        assert r_hold.pan_step == "confirm"
        r_ok = await manager.process_turn(session_id="fix-call", user_message="हाँ")
        assert r_ok.missing_fields == ["pin_code"]
        assert (await manager.get_state_snapshot("fix-call"))["pan_number"] == "CJIPK4444M"

        # Caller says "मुझे अपना पैंट फिरसे बताना है।" -> clears PAN & asks for it again
        r_reset = await manager.process_turn(
            session_id="fix-call", user_message="मुझे अपना पैंट फिरसे बताना है।"
        )
        assert r_reset.missing_fields == ["pan_number", "pin_code"]
        assert "hata diya" in r_reset.reply
        assert (await manager.get_state_snapshot("fix-call"))["pan_number"] is None

        # Out-of-band typed form ACCEPTS CJIPK4444M ('K' == 'K')
        r_typed = await manager.submit_pan_out_of_band(
            session_id="fix-call", pan_number="CJIPK4444M", source="magic_link"
        )
        assert r_typed.missing_fields == ["pin_code"]
        assert "XXXXXX444M" in r_typed.reply

        # Caller says "ये पैन नंबर गलत है।" -> also clears the saved PAN.
        r_reset_again = await manager.process_turn(
            session_id="fix-call", user_message="ये पैन नंबर गलत है।"
        )
        assert r_reset_again.missing_fields == ["pan_number", "pin_code"]
        assert "hata diya" in r_reset_again.reply
        assert (await manager.get_state_snapshot("fix-call"))["pan_number"] is None

    asyncio.run(run())

def test_dragonhd_voice_settings_and_streaming_sentences():
    from app.speech import _build_azure_tts_settings, _is_dragon_hd_voice
    from pipecat.transcriptions.language import Language

    assert _is_dragon_hd_voice("en-IN-Diya:DragonHDLatestNeural") is True
    assert _is_dragon_hd_voice("hi-IN-SwaraNeural") is False

    hd_settings = Settings(azure_speech_voice="en-IN-Diya:DragonHDLatestNeural")
    tts_cfg = _build_azure_tts_settings(hd_settings)
    assert tts_cfg.voice == "en-IN-Diya:DragonHDLatestNeural"
    assert tts_cfg.language == Language.EN_IN

    async def run():
        async def _fake_stream():
            for tok in [
                "Personal loan bina collateral ke milta hai. ",
                "Kya aap personal loan lene mein interested hain?",
            ]:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))]
                )

        class StreamingMockClient:
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs):
                if kwargs.get("stream"):
                    return _fake_stream()
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=_extraction_json(
                                    "PERSONAL_LOAN_QUERY",
                                    search_query="What is a personal loan?",
                                )
                            )
                        )
                    ]
                )

        manager = ConversationManager(client=StreamingMockClient(), deployment="test-deploy")
        await manager.process_turn(session_id="stream-1", user_message="")

        with patch(
            "app.graph.nodes.answer_question",
            new=AsyncMock(return_value="Personal loan ek unsecured loan hota hai."),
        ):
            events = [
                ev
                async for ev in manager.process_turn_stream(
                    session_id="stream-1",
                    user_message="Personal loan kya hota hai?",
                )
            ]

        sentences = [e["text"] for e in events if e["type"] == "sentence"]
        done_events = [e for e in events if e["type"] == "done"]
        assert len(sentences) == 2
        assert len(done_events) == 1
        assert "Personal loan" in done_events[0]["reply"]

    asyncio.run(run())