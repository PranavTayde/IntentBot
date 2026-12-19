import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from app.config import Settings
from app.main import create_app
from app.speech import PipecatVADSession, StreamingAzureTTS, VoiceActivityCollector


def test_pipecat_vad_collector_segments_audio_and_requests_interruption() -> None:
    async def run() -> None:
        events: asyncio.Queue = asyncio.Queue()
        collector = VoiceActivityCollector(events)
        collector.assistant_speaking = True
        pushed_frames = []

        async def capture_push(frame, direction=FrameDirection.DOWNSTREAM) -> None:
            pushed_frames.append((frame, direction))

        collector.push_frame = capture_push
        # Realistic 16-bit speech level (little-endian 0x0800 = 2048, RMS = 2048.0)
        pre_roll = b"\x00\x08" * 2000  # 0.125s (4,000 bytes)
        speech = b"\x00\x08" * 6400    # 0.40s (12,800 bytes)

        await collector.process_frame(
            InputAudioRawFrame(audio=pre_roll, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await collector.process_frame(
            VADUserStartedSpeakingFrame(),
            FrameDirection.DOWNSTREAM,
        )
        await collector.process_frame(
            InputAudioRawFrame(audio=speech, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await collector.process_frame(
            VADUserStoppedSpeakingFrame(),
            FrameDirection.DOWNSTREAM,
        )

        speech_started = await asyncio.wait_for(events.get(), timeout=1)
        interruption = await asyncio.wait_for(events.get(), timeout=1)
        assert speech_started["type"] == "speech_started"
        assert interruption["type"] == "interruption"
        assert isinstance(speech_started["detected_at"], float)
        assert interruption["detected_at"] >= speech_started["detected_at"]
        utterance = await asyncio.wait_for(events.get(), timeout=1)
        assert utterance == {"type": "utterance", "audio": pre_roll + speech}
        assert all(direction == FrameDirection.DOWNSTREAM for _, direction in pushed_frames)

    asyncio.run(run())


def test_pipecat_vad_collector_ignores_short_quiet_noise() -> None:
    async def run() -> None:
        events: asyncio.Queue = asyncio.Queue()
        collector = VoiceActivityCollector(events)
        collector.assistant_speaking = True

        async def capture_push(_frame, _direction=FrameDirection.DOWNSTREAM) -> None:
            return None

        collector.push_frame = capture_push
        pre_roll = b"\x10\x00" * 2000  # 0.125s, amplitude 16
        noise = b"\x20\x00" * 2000     # 0.125s, amplitude 32

        await collector.process_frame(
            InputAudioRawFrame(audio=pre_roll, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await collector.process_frame(
            VADUserStartedSpeakingFrame(),
            FrameDirection.DOWNSTREAM,
        )
        await collector.process_frame(
            InputAudioRawFrame(audio=noise, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await collector.process_frame(
            VADUserStoppedSpeakingFrame(),
            FrameDirection.DOWNSTREAM,
        )

        speech_started = await asyncio.wait_for(events.get(), timeout=1)
        assert speech_started["type"] == "speech_started"
        assert events.empty()

    asyncio.run(run())


def test_pipecat_vad_session_starts_processes_audio_and_closes() -> None:
    async def run() -> None:
        session = PipecatVADSession()
        await session.start()
        await session.push_audio(b"\x00\x00" * 4096)
        await session.close()
        assert session.closed is True

    asyncio.run(run())


def test_pipecat_idle_timeout_emits_once_and_rearms_after_customer_speech() -> None:
    async def run() -> None:
        session = PipecatVADSession(idle_timeout_secs=0.05)
        await session.start()
        try:
            session.set_assistant_speaking(True)
            await asyncio.sleep(0.08)
            assert session.events.empty()

            session.set_assistant_speaking(False)
            idle_event = await asyncio.wait_for(session.events.get(), timeout=0.2)
            assert idle_event["type"] == "idle"
            assert isinstance(idle_event["detected_at"], float)

            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(session.events.get(), timeout=0.08)

            await session.collector.process_frame(
                VADUserStartedSpeakingFrame(),
                FrameDirection.DOWNSTREAM,
            )
            assert (await session.events.get())["type"] == "speech_started"
            await session.collector.process_frame(
                VADUserStoppedSpeakingFrame(),
                FrameDirection.DOWNSTREAM,
            )

            next_idle_event = await asyncio.wait_for(session.events.get(), timeout=0.2)
            assert next_idle_event["type"] == "idle"
        finally:
            await session.close()

    asyncio.run(run())


def test_streaming_tts_interruption_uses_public_broadcast_and_discards_audio() -> None:
    class FakeRunnerTask:
        def done(self) -> bool:
            return False

    class FakeCollector:
        def __init__(self) -> None:
            self.discarded = 0

        def discard_pending_audio(self) -> int:
            self.discarded += 3
            return 3

    class FakeTTS:
        def __init__(self) -> None:
            self.interruptions = 0

        async def broadcast_interruption(self) -> None:
            self.interruptions += 1

    session = StreamingAzureTTS.__new__(StreamingAzureTTS)
    session.generation = 0
    session.cancelled = False
    session.closed = False
    session.synthesis_active = True
    session.active_response_id = 17
    session.collector = FakeCollector()
    session.tts = FakeTTS()
    session.task = object()
    session.runner_task = FakeRunnerTask()

    discarded = asyncio.run(session.interrupt())

    assert session.cancelled is True
    assert session.generation == 1
    assert session.tts.interruptions == 1
    assert session.collector.discarded == 3
    assert session.active_response_id is None
    assert session.synthesis_active is False
    assert discarded == 3


def test_endpoint_tts_interrupt_stops_azure_synthesis(monkeypatch) -> None:
    import app.speech as speech_module

    synthesis_started = threading.Event()
    synthesis_stopped = threading.Event()

    class FakeSynthesizer:
        def speak_text_async(self, _text):
            class Result:
                def get(self):
                    synthesis_started.set()
                    synthesis_stopped.wait(timeout=2)
                    return SimpleNamespace(
                        reason=speech_module.speechsdk.ResultReason.Canceled,
                        cancellation_details=SimpleNamespace(error_details="stopped"),
                    )

            return Result()

        def stop_speaking_async(self):
            synthesis_stopped.set()
            return SimpleNamespace(get=lambda: None)

    monkeypatch.setattr(
        speech_module,
        "_create_endpoint_pcm_synthesizer",
        lambda _settings: FakeSynthesizer(),
    )

    class FakeWebSocket:
        async def send_bytes(self, _chunk) -> None:
            raise AssertionError("interrupted synthesis must not send audio")

        async def send_json(self, _message) -> None:
            raise AssertionError("interrupted synthesis must not send done")

    async def run() -> None:
        settings = Settings(
            azure_speech_key="speech-test-key",
            azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
        )
        session = StreamingAzureTTS(settings)
        task = asyncio.create_task(session.speak("Please stop", FakeWebSocket()))
        assert await asyncio.to_thread(synthesis_started.wait, 1)
        await session.interrupt()
        await asyncio.wait_for(task, timeout=1)
        assert session.cancelled is True

    asyncio.run(run())


def test_voice_websocket_streams_pcm_transcription_and_interruption(monkeypatch) -> None:
    import app.main as main_module

    sessions = []
    recognized_audio = []

    class FakePipecatVADSession:
        def __init__(self) -> None:
            self.events: asyncio.Queue = asyncio.Queue()
            self.assistant_speaking = False
            self.closed = False
            sessions.append(self)

        async def start(self) -> None:
            return None

        def set_assistant_speaking(self, speaking: bool) -> None:
            self.assistant_speaking = speaking

        async def push_audio(self, pcm: bytes) -> None:
            detected_at = time.monotonic()
            await self.events.put({"type": "speech_started", "detected_at": detected_at})
            if self.assistant_speaking:
                await self.events.put({"type": "interruption", "detected_at": detected_at})
            await self.events.put({"type": "utterance", "audio": pcm})

        async def close(self) -> None:
            self.closed = True

    async def fake_transcribe(audio, _settings) -> str:
        recognized_audio.append(audio)
        return "Namaste"

    monkeypatch.setattr(main_module, "PipecatVADSession", FakePipecatVADSession)
    monkeypatch.setattr(main_module, "transcribe_azure_speech", fake_transcribe)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    with TestClient(create_app(settings)) as client:
        with client.websocket_connect("/ws/voice") as websocket:
            assert websocket.receive_json() == {"type": "ready", "vad": "pipecat-silero"}
            websocket.send_text('{"type":"assistant_speaking","speaking":true}')
            pcm = b"\x00\x00" * 3000
            websocket.send_bytes(pcm)

            received = [websocket.receive_json() for _ in range(3)]
            assert [event["type"] for event in received] == [
                "speech_started",
                "interruption",
                "transcript",
            ]
            assert received[0]["detected_at"] == received[1]["detected_at"]
            assert received[2] == {"type": "transcript", "text": "Namaste"}
            websocket.send_text('{"type":"end_session"}')

    assert recognized_audio == [pcm]
    assert sessions[0].closed is True


def test_tts_websocket_handles_cancel_during_synthesis(monkeypatch) -> None:
    import app.main as main_module

    sessions = []

    class FakeStreamingTTS:
        def __init__(self, _settings) -> None:
            self.interruptions = 0
            self.closed = False
            sessions.append(self)

        async def start(self) -> None:
            return None

        async def speak(
            self,
            text,
            websocket,
            _response_id,
            *,
            send_done: bool = True,
        ) -> None:
            await websocket.send_json({"type": "speak_started", "text": text})
            await asyncio.Future()

        async def interrupt(self) -> None:
            self.interruptions += 1
            raise RuntimeError("interrupt callback timed out")

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(main_module, "StreamingAzureTTS", FakeStreamingTTS)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    with TestClient(create_app(settings)) as client:
        with client.websocket_connect("/ws/tts") as websocket:
            assert websocket.receive_json() == {"type": "ready"}
            websocket.send_json({"type": "speak", "text": "First answer"})
            assert websocket.receive_json() == {
                "type": "speak_started",
                "text": "First answer",
            }
            websocket.send_json({"type": "cancel", "generation": 1})
            assert websocket.receive_json() == {
                "type": "stop",
                "generation": 1,
                "discarded_chunks": 0,
            }
            websocket.send_json({"type": "speak", "text": "Second answer", "generation": 2})
            assert websocket.receive_json() == {
                "type": "speak_started",
                "text": "Second answer",
            }
            assert sessions[0].interruptions == 1

    assert sessions[0].closed is True


def test_tts_websocket_reports_synthesis_failure(monkeypatch) -> None:
    import app.main as main_module

    class FailedStreamingTTS:
        def __init__(self, _settings) -> None:
            self.closed = False

        async def start(self) -> None:
            return None

        async def speak(
            self,
            _text,
            _websocket,
            _response_id,
            *,
            send_done: bool = True,
        ) -> None:
            raise RuntimeError("provider failure")

        async def interrupt(self) -> None:
            return None

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(main_module, "StreamingAzureTTS", FailedStreamingTTS)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_endpoint="https://speech-resource.cognitiveservices.azure.com",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-6-luna-critic",
    )

    with TestClient(create_app(settings)) as client:
        with client.websocket_connect("/ws/tts") as websocket:
            assert websocket.receive_json() == {"type": "ready"}
            websocket.send_json({"type": "speak", "text": "A reply"})
            assert websocket.receive_json() == {
                "type": "error",
                "generation": 1,
                "message": "Assistant speech could not be generated. Please try again.",
            }
