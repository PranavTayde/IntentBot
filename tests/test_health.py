import asyncio
import wave
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.prompts import SYSTEM_PROMPT


@pytest.fixture(autouse=True)
def mock_speech_lifecycle(monkeypatch):
    import app.main as main_module

    calls = []

    async def initialize_tts(_settings):
        calls.append("tts_start")

    async def shutdown_tts():
        calls.append("tts_stop")

    monkeypatch.setattr(main_module, "initialize_tts", initialize_tts)
    monkeypatch.setattr(main_module, "shutdown_tts", shutdown_tts)
    return calls


def build_client() -> TestClient:
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )
    return TestClient(create_app(settings))


def test_app_lifespan_initializes_and_closes_speech_services(mock_speech_lifecycle) -> None:
    with build_client():
        assert mock_speech_lifecycle == ["tts_start"]

    assert mock_speech_lifecycle == ["tts_start", "tts_stop"]


def test_app_lifespan_skips_pipecat_tts_when_custom_endpoint_is_used(
    mock_speech_lifecycle,
) -> None:
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    with TestClient(create_app(settings)):
        assert mock_speech_lifecycle == []

    assert mock_speech_lifecycle == ["tts_stop"]


def test_liveness_and_readiness() -> None:
    with build_client() as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"status": "ready"}


def test_azure_chat_uses_configured_deployment(monkeypatch) -> None:
    import app.main as main_module

    calls: list[dict] = []

    class FakeAzureClient:
        def __init__(self, **_kwargs) -> None:
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Namaste!"))]
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main_module, "AsyncAzureOpenAI", FakeAzureClient)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/chat", json={"messages": []})

    assert response.status_code == 200
    assert response.json() == {
        "reply": "Namaste!",
        "out_of_context_count": 0,
        "end_call": False,
    }
    assert calls[0]["model"] == "gpt-6-luna-critic"
    assert calls[0]["messages"][0]["role"] == "system"


def test_unsupported_questions_are_answered_three_times_then_end_call(monkeypatch) -> None:
    import app.main as main_module

    class FakeAzureClient:
        def __init__(self, **_kwargs) -> None:
            self.chat = SimpleNamespace(completions=self)

        async def close(self) -> None:
            return None

    async def classify(_client, _deployment, _message):
        return "translated customer question"

    async def no_kb_answer(_client, _deployment, _question, _search_query):
        return None

    monkeypatch.setattr(main_module, "AsyncAzureOpenAI", FakeAzureClient)
    monkeypatch.setattr(main_module, "classify_customer_message", classify)
    monkeypatch.setattr(main_module, "answer_question", no_kb_answer)

    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )
    with TestClient(create_app(settings)) as client:
        count = 0
        for expected_count in range(1, 4):
            response = client.post(
                "/api/chat",
                json={
                    "messages": [{"role": "user", "content": "Unsupported question"}],
                    "out_of_context_count": count,
                },
            )
            assert response.status_code == 200
            assert response.json() == {
                "reply": "Sorry, I don't have that information available.",
                "out_of_context_count": expected_count,
                "end_call": False,
            }
            count = response.json()["out_of_context_count"]

        final_response = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "One more unsupported question"}],
                "out_of_context_count": count,
            },
        )

    assert final_response.status_code == 200
    assert final_response.json()["out_of_context_count"] == 4
    assert final_response.json()["end_call"] is True
    assert "Goodbye." in final_response.json()["reply"]


def test_supported_customer_question_is_answered_by_rag(monkeypatch) -> None:
    import app.main as main_module

    class FakeAzureClient:
        def __init__(self, **_kwargs) -> None:
            self.chat = SimpleNamespace(completions=self)

        async def close(self) -> None:
            return None

    async def classify_question(_client, _deployment, _message):
        return "What documents are required for a personal loan?"

    async def rag_answer(_client, _deployment, _question, _search_query):
        return "Common documents include PAN Card and Aadhaar Card."

    monkeypatch.setattr(main_module, "AsyncAzureOpenAI", FakeAzureClient)
    monkeypatch.setattr(main_module, "classify_customer_message", classify_question)
    monkeypatch.setattr(main_module, "answer_question", rag_answer)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/chat",
            json={
                "messages": [
                    {"role": "user", "content": "Personal loan ke liye kaunse documents chahiye?"}
                ],
                "out_of_context_count": 1,
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "reply": "Common documents include PAN Card and Aadhaar Card.",
        "out_of_context_count": 1,
        "end_call": False,
    }


def test_conversational_message_keeps_out_of_context_count(monkeypatch) -> None:
    import app.main as main_module

    class FakeAzureClient:
        def __init__(self, **_kwargs) -> None:
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **_kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="I understand."))]
            )

        async def close(self) -> None:
            return None

    async def classify_conversation(_client, _deployment, _message):
        return None

    monkeypatch.setattr(main_module, "AsyncAzureOpenAI", FakeAzureClient)
    monkeypatch.setattr(main_module, "classify_customer_message", classify_conversation)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "No, thank you."}],
                "out_of_context_count": 2,
            },
        )

    assert response.status_code == 200
    assert response.json()["reply"] == "I understand."
    assert response.json()["out_of_context_count"] == 2
    assert response.json()["end_call"] is False


def test_assistant_prompt_allows_only_one_respectful_follow_up_after_mild_no() -> None:
    prompt = " ".join(SYSTEM_PROMPT.split())

    assert "make exactly one gentle follow-up offer" in prompt
    assert "If the customer says no again, clearly declines, asks not to be contacted" in prompt
    assert "accept immediately, thank them, and do not pitch again" in prompt


def test_azure_chat_key_can_be_reused_from_openai_api_key_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "one-azure-key")
    monkeypatch.setenv("AZURE_SPEECH_KEY", "speech-test-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-6-luna-critic")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-09-01-preview")

    settings = Settings.from_environment()
    settings.validate()

    assert settings.azure_openai_api_key == "one-azure-key"
    assert settings.azure_openai_endpoint == "https://example.openai.azure.com/"
    assert settings.azure_openai_deployment == "gpt-6-luna-critic"
    assert settings.azure_openai_api_version == "2024-09-01-preview"


def test_required_azure_speech_region_is_validated() -> None:
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-key",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    try:
        settings.validate()
    except RuntimeError as error:
        assert "AZURE_SPEECH_REGION" in str(error)
    else:
        raise AssertionError("Missing Azure Speech region should fail validation")


def test_unsupported_azure_speech_region_is_rejected() -> None:
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-key",
        azure_speech_region="southindia",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    try:
        settings.validate()
    except RuntimeError as error:
        assert "does not support Speech processing" in str(error)
        assert "matching credentials" in str(error)
    else:
        raise AssertionError("Unsupported standalone Speech region should fail validation")


def test_azure_speech_custom_endpoint_can_replace_region() -> None:
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-key",
        azure_speech_endpoint=(
            "https://speech-resource.cognitiveservices.azure.com"
            "/tts/cognitiveservices/websocket/v1"
        ),
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    settings.validate()
    assert settings.azure_speech_endpoint == (
        "wss://speech-resource.cognitiveservices.azure.com"
    )


def test_custom_speech_endpoint_does_not_require_region() -> None:
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-key",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    settings.validate()


def test_azure_speech_endpoint_loads_from_environment(monkeypatch) -> None:
    monkeypatch.setenv(
        "AZURE_SPEECH_ENDPOINT",
        "https://speech-resource.cognitiveservices.azure.com/"
        "tts/cognitiveservices/websocket/v1",
    )
    monkeypatch.setenv("AZURE_SPEECH_KEY", "speech-test-key")
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)

    settings = Settings.from_environment()

    assert settings.azure_speech_endpoint == (
        "wss://speech-resource.cognitiveservices.azure.com"
    )
    settings.validate()


def test_azure_speech_endpoint_rejects_unexpected_url_paths() -> None:
    try:
        Settings(azure_speech_endpoint="https://speech.example.com/not-a-speech-path")
    except ValueError as error:
        assert "AZURE_SPEECH_ENDPOINT" in str(error)
    else:
        raise AssertionError("Unexpected Speech endpoint path should be rejected")


def test_azure_speech_uses_pipecat_tts_and_region(monkeypatch) -> None:
    import app.speech as speech_module

    pcm_chunk = b"\x00\x00" * 240
    calls = {}

    class FakeAzureTTS:
        class Settings:
            def __init__(self, **kwargs) -> None:
                self.__dict__.update(kwargs)

        def __init__(self, **kwargs) -> None:
            calls["tts"] = kwargs

    class FakePipeline:
        def __init__(self, processors) -> None:
            self.processors = processors

    class FakeTask:
        def __init__(self, pipeline, **_kwargs) -> None:
            self.pipeline = pipeline
            self.handlers = {}
            self.frames_queued = asyncio.Event()

        def event_handler(self, event_name):
            def register(handler):
                self.handlers[event_name] = handler
                return handler
            return register

        async def queue_frames(self, frames) -> None:
            calls["frames"] = frames
            self.frames_queued.set()

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            pass

        async def run(self, task) -> None:
            await task.handlers["on_pipeline_started"](task, None)
            await task.frames_queued.wait()
            collector = task.pipeline.processors[-1]
            collector.audio.extend(pcm_chunk)
            collector.finished.set()

    monkeypatch.setattr(speech_module, "AzureTTSService", FakeAzureTTS)
    monkeypatch.setattr(speech_module, "Pipeline", FakePipeline)
    monkeypatch.setattr(speech_module, "PipelineTask", FakeTask)
    monkeypatch.setattr(speech_module, "PipelineRunner", FakeRunner)
    import app.main as main_module

    monkeypatch.setattr(main_module, "initialize_tts", speech_module.initialize_tts)
    monkeypatch.setattr(main_module, "shutdown_tts", speech_module.shutdown_tts)
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-platform-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    with TestClient(create_app(settings)) as client:
        response = client.post("/api/speech", json={"text": "Namaste"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert calls["tts"]["api_key"] == "speech-platform-key"
    assert calls["tts"]["region"] == "eastus"
    assert calls["tts"]["settings"].voice == "hi-IN-SwaraNeural"
    with wave.open(BytesIO(response.content), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1


def test_azure_speech_tts_authentication_error_returns_gateway_error(monkeypatch) -> None:
    import app.main as main_module

    async def fail_synthesis(_text, _settings):
        raise RuntimeError("Authentication error (401)")

    monkeypatch.setattr(main_module, "synthesize_azure_speech", fail_synthesis)
    with TestClient(create_app(Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    ))) as client:
        response = client.post("/api/speech", json={"text": "Namaste"})

    assert response.status_code == 502
    assert "Azure Speech rejected the request" in response.json()["detail"]


def test_azure_speech_custom_endpoint_returns_mp3_content_type(monkeypatch) -> None:
    import app.main as main_module

    async def fake_synthesis(_text, _settings):
        return b"mp3-audio"

    monkeypatch.setattr(main_module, "synthesize_azure_speech", fake_synthesis)
    with TestClient(create_app(Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com/",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    ))) as client:
        response = client.post("/api/speech", json={"text": "नमस्ते"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mpeg")
    assert response.content == b"mp3-audio"


def test_azure_speech_endpoint_tts_uses_sdk_and_mp3(monkeypatch) -> None:
    import app.speech as speech_module

    calls = {}

    class FakeSpeechConfig:
        def __init__(self, **kwargs) -> None:
            calls["config"] = kwargs

        @property
        def speech_synthesis_voice_name(self):
            return calls.get("voice")

        @speech_synthesis_voice_name.setter
        def speech_synthesis_voice_name(self, value):
            calls["voice"] = value

        def set_speech_synthesis_output_format(self, value) -> None:
            calls["format"] = value

    class FakeSpeechSynthesizer:
        def __init__(self, **kwargs) -> None:
            calls["synthesizer"] = kwargs

        def speak_text_async(self, text):
            calls["text"] = text
            return SimpleNamespace(
                get=lambda: SimpleNamespace(
                    reason="completed",
                    audio_data=b"mp3-audio",
                )
            )

    monkeypatch.setattr(speech_module.speechsdk, "SpeechConfig", FakeSpeechConfig)
    monkeypatch.setattr(
        speech_module.speechsdk,
        "SpeechSynthesizer",
        FakeSpeechSynthesizer,
    )
    monkeypatch.setattr(
        speech_module.speechsdk,
        "ResultReason",
        SimpleNamespace(SynthesizingAudioCompleted="completed"),
    )
    monkeypatch.setattr(
        speech_module.speechsdk,
        "SpeechSynthesisOutputFormat",
        SimpleNamespace(Audio16Khz128KBitRateMonoMp3="mp3"),
    )
    settings = Settings(
        azure_speech_key="speech-test-key",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com/",
    )

    audio = asyncio.run(speech_module.synthesize_azure_speech("नमस्ते", settings))

    assert audio == b"mp3-audio"
    assert calls["config"] == {
        "subscription": "speech-test-key",
        "endpoint": "wss://speech-resource.cognitiveservices.azure.com",
    }
    assert calls["voice"] == "hi-IN-SwaraNeural"
    assert calls["format"] == "mp3"
    assert calls["text"] == "नमस्ते"
    assert calls["synthesizer"]["audio_config"] is None


def test_azure_speech_transcription_uses_server_stt(monkeypatch) -> None:
    import app.main as main_module

    calls = {}

    async def fake_transcribe(audio, settings):
        calls["audio"] = audio
        calls["settings"] = settings
        return "Namaste"

    monkeypatch.setattr(main_module, "transcribe_azure_speech", fake_transcribe)
    with TestClient(create_app(Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    ))) as client:
        response = client.post(
            "/api/transcribe",
            content=b"\x00\x00" * 1600,
            headers={"Content-Type": "application/octet-stream"},
        )

    assert response.status_code == 200
    assert response.json() == {"text": "Namaste"}
    assert calls["audio"] == b"\x00\x00" * 1600
    assert calls["settings"].azure_speech_region == "eastus"


def test_azure_speech_stt_authentication_error_returns_gateway_error(monkeypatch) -> None:
    import app.main as main_module

    async def fail_transcription(_audio, _settings):
        raise RuntimeError("Authentication error (401)")

    monkeypatch.setattr(main_module, "transcribe_azure_speech", fail_transcription)
    with TestClient(create_app(Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    ))) as client:
        response = client.post(
            "/api/transcribe",
            content=b"\x00\x00" * 1600,
            headers={"Content-Type": "application/octet-stream"},
        )

    assert response.status_code == 502
    assert "Azure Speech rejected the request" in response.json()["detail"]


def test_azure_speech_transcription_rejects_invalid_audio_payloads() -> None:
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )
    with TestClient(create_app(settings)) as client:
        wrong_type = client.post(
            "/api/transcribe",
            content=b"\x00\x00",
            headers={"Content-Type": "audio/webm"},
        )
        odd_length = client.post(
            "/api/transcribe",
            content=b"\x00",
            headers={"Content-Type": "application/octet-stream"},
        )
        empty = client.post(
            "/api/transcribe",
            content=b"",
            headers={"Content-Type": "application/octet-stream"},
        )

    assert wrong_type.status_code == 415
    assert odd_length.status_code == 400
    assert empty.status_code == 400


def test_trim_silence_preserves_trailing_audio_for_stt_finalization() -> None:
    import numpy as np
    import app.speech as speech_module

    audio = np.concatenate((
        np.zeros(1600, dtype=np.int16),
        np.full(1600, 1000, dtype=np.int16),
        np.zeros(32000, dtype=np.int16),
    )).tobytes()

    trimmed = speech_module.trim_silence(audio)
    samples = np.frombuffer(trimmed, dtype=np.int16)

    assert len(samples) == 1600 + 1600 + 16000
    assert np.all(samples[-16000:] == 0)


@pytest.mark.parametrize(
    ("speech_endpoint", "expected_config"),
    [
        (None, {"subscription": "speech-test-key", "region": "eastus"}),
        (
            "https://speech-resource.cognitiveservices.azure.com"
            "/tts/cognitiveservices/websocket/v1",
            {
                "subscription": "speech-test-key",
                "endpoint": "wss://speech-resource.cognitiveservices.azure.com",
            },
        ),
    ],
)
def test_azure_speech_transcription_uses_sdk_one_shot_recognition(
    monkeypatch,
    speech_endpoint,
    expected_config,
) -> None:
    import app.speech as speech_module

    calls = {}

    class FakeSpeechConfig:
        def __init__(self, **kwargs) -> None:
            calls["config"] = kwargs

        @property
        def speech_recognition_language(self):
            return calls["language"]

        @speech_recognition_language.setter
        def speech_recognition_language(self, value):
            calls["language"] = value

    class FakeAudioStreamFormat:
        def __init__(self, **kwargs) -> None:
            calls["stream_format"] = kwargs

    class FakePushAudioInputStream:
        def __init__(self, **kwargs) -> None:
            calls["stream"] = kwargs

        def write(self, audio) -> None:
            calls["audio"] = audio

        def close(self) -> None:
            calls["stream_closed"] = True

    class FakeAudioConfig:
        def __init__(self, **kwargs) -> None:
            calls["audio_config"] = kwargs

    class FakeRecognizer:
        def __init__(self, **kwargs) -> None:
            calls["recognizer"] = kwargs

        def recognize_once_async(self):
            return SimpleNamespace(
                get=lambda: SimpleNamespace(
                    reason="recognized",
                    text=" Namaste ",
                )
            )

    monkeypatch.setattr(speech_module.speechsdk, "SpeechConfig", FakeSpeechConfig)
    monkeypatch.setattr(speech_module.speechsdk, "SpeechRecognizer", FakeRecognizer)
    monkeypatch.setattr(
        speech_module.speechsdk.audio,
        "AudioStreamFormat",
        FakeAudioStreamFormat,
    )
    monkeypatch.setattr(
        speech_module.speechsdk.audio,
        "PushAudioInputStream",
        FakePushAudioInputStream,
    )
    monkeypatch.setattr(
        speech_module.speechsdk.audio,
        "AudioConfig",
        FakeAudioConfig,
    )
    monkeypatch.setattr(
        speech_module.speechsdk,
        "ResultReason",
        SimpleNamespace(RecognizedSpeech="recognized"),
    )
    monkeypatch.setattr(
        speech_module.speechsdk,
        "audio",
        speech_module.speechsdk.audio,
    )
    settings = Settings(
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_speech_endpoint=speech_endpoint,
    )

    transcript = asyncio.run(
        speech_module.transcribe_azure_speech(b"\x00\x00" * 1600, settings)
    )

    assert transcript == "Namaste"
    assert calls["config"] == expected_config
    assert calls["language"] == "hi-IN"
    assert calls["stream_format"] == {
        "samples_per_second": 16000,
        "bits_per_sample": 16,
        "channels": 1,
    }
    assert calls["audio"] == b"\x00\x00" * 1600
    assert calls["stream_closed"]
    assert calls["audio_config"]["stream"] is not None


def test_streaming_tts_uses_region_even_with_custom_endpoint(monkeypatch) -> None:
    import app.speech as speech_module

    calls = {}

    class FakeAzureTTS:
        class Settings:
            def __init__(self, **kwargs) -> None:
                self.__dict__.update(kwargs)

        def __init__(self, **kwargs) -> None:
            calls.update(kwargs)

    monkeypatch.setattr(speech_module, "AzureTTSService", FakeAzureTTS)
    settings = Settings(
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
    )
    streaming_tts = speech_module.StreamingAzureTTS.__new__(
        speech_module.StreamingAzureTTS
    )
    streaming_tts.settings = settings

    streaming_tts._create_tts()

    assert calls["api_key"] == "speech-test-key"
    assert calls["region"] == "eastus"
    assert "private_endpoint" not in calls


def test_streaming_tts_uses_custom_endpoint_speech_sdk(monkeypatch) -> None:
    import app.speech as speech_module

    calls = {}

    class FakeSpeechConfig:
        def __init__(self, **kwargs) -> None:
            calls["config"] = kwargs

        @property
        def speech_synthesis_voice_name(self):
            return None

        @speech_synthesis_voice_name.setter
        def speech_synthesis_voice_name(self, value):
            calls["voice"] = value

        def set_speech_synthesis_output_format(self, value) -> None:
            calls["format"] = value

    class FakeSynthesizer:
        def __init__(self, **kwargs) -> None:
            calls["synthesizer"] = kwargs

        def speak_text_async(self, text):
            calls["text"] = text
            return SimpleNamespace(
                get=lambda: SimpleNamespace(
                    reason="completed",
                    audio_data=b"\x00\x00" * 100,
                )
            )

    monkeypatch.setattr(speech_module.speechsdk, "SpeechConfig", FakeSpeechConfig)
    monkeypatch.setattr(speech_module.speechsdk, "SpeechSynthesizer", FakeSynthesizer)
    monkeypatch.setattr(
        speech_module.speechsdk,
        "ResultReason",
        SimpleNamespace(SynthesizingAudioCompleted="completed"),
    )
    monkeypatch.setattr(
        speech_module.speechsdk,
        "SpeechSynthesisOutputFormat",
        SimpleNamespace(Raw24Khz16BitMonoPcm="pcm-24khz"),
    )
    settings = Settings(
        azure_speech_key="speech-test-key",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
    )

    audio = speech_module._synthesize_endpoint_pcm("Hello", settings)

    assert audio == b"\x00\x00" * 100
    assert calls["config"] == {
        "subscription": "speech-test-key",
        "endpoint": "wss://speech-resource.cognitiveservices.azure.com",
    }
    assert calls["format"] == "pcm-24khz"
    assert calls["text"] == "Hello"


def test_streaming_tts_sends_custom_endpoint_audio_in_chunks(monkeypatch) -> None:
    import app.speech as speech_module

    audio = b"\x00\x00" * 5000

    class FakeSynthesizer:
        def speak_text_async(self, _text):
            return SimpleNamespace(
                get=lambda: SimpleNamespace(
                    reason=speech_module.speechsdk.ResultReason.SynthesizingAudioCompleted,
                    audio_data=audio,
                )
            )

    monkeypatch.setattr(
        speech_module,
        "_create_endpoint_pcm_synthesizer",
        lambda _settings: FakeSynthesizer(),
    )

    class FakeWebSocket:
        def __init__(self) -> None:
            self.binary_messages = []
            self.json_messages = []

        async def send_bytes(self, chunk) -> None:
            self.binary_messages.append(chunk)

        async def send_json(self, message) -> None:
            self.json_messages.append(message)

    settings = Settings(
        azure_speech_key="speech-test-key",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
    )
    streaming_tts = speech_module.StreamingAzureTTS(settings)
    websocket = FakeWebSocket()

    asyncio.run(streaming_tts.speak("Hello", websocket))

    header = (1).to_bytes(4, "big")
    assert b"".join(chunk[4:] for chunk in websocket.binary_messages) == audio
    assert all(chunk[:4] == header for chunk in websocket.binary_messages)
    assert all(len(chunk) <= 8192 for chunk in websocket.binary_messages)
    assert websocket.json_messages == [{"type": "done", "generation": 1}]


def test_trim_silence_preserves_available_trailing_silence() -> None:
    import app.speech as speech_module

    leading_silence = b"\x00\x00" * 32000
    speech = b"\xb8\x0b" * 1600
    trailing_silence = b"\x00\x00" * 12800
    audio = leading_silence + speech + trailing_silence

    trimmed = speech_module.trim_silence(audio)
    assert trimmed.startswith(b"\x00\x00" * 16000)
    assert trimmed.endswith(trailing_silence)
    assert speech in trimmed


def test_streaming_tts_uses_configured_region(monkeypatch) -> None:
    import app.speech as speech_module

    calls = {}

    class FakeAzureTTS:
        class Settings:
            def __init__(self, **kwargs) -> None:
                self.__dict__.update(kwargs)

        def __init__(self, **kwargs) -> None:
            calls.update(kwargs)

    monkeypatch.setattr(speech_module, "AzureTTSService", FakeAzureTTS)
    session = speech_module.StreamingAzureTTS.__new__(
        speech_module.StreamingAzureTTS
    )
    session.settings = Settings(
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
    )

    session._create_tts()

    assert calls["api_key"] == "speech-test-key"
    assert calls["region"] == "eastus"
    assert "private_endpoint" not in calls


def test_streaming_tts_requires_region_even_with_custom_endpoint() -> None:
    import app.speech as speech_module

    session = speech_module.StreamingAzureTTS.__new__(
        speech_module.StreamingAzureTTS
    )
    session.settings = Settings(
        azure_speech_key="speech-test-key",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
    )

    with pytest.raises(RuntimeError, match="Streaming Azure TTS requires AZURE_SPEECH_REGION"):
        session._create_tts()
