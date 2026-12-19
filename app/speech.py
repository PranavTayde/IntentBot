"""Azure Speech STT/TTS and Pipecat real-time voice pipelines."""

import asyncio
import io
import json
import time
import wave
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
from typing import Optional
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from loguru import logger

import azure.cognitiveservices.speech as speechsdk
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.azure.tts import AzureTTSService
from pipecat.transcriptions.language import Language

from app.config import Settings

try:
    from pyrnnoise import RNNoise as _PyRNNoise
    import soxr as _soxr
except ImportError:
    _PyRNNoise = None
    _soxr = None

DEFAULT_TTS_RATE = "+14%"


@dataclass(frozen=True)
class TranscriptionResult:
    """Speech recognition output including Azure NBest confidence score (0.0–1.0)."""

    text: str
    confidence: Optional[float] = None
    lexical: Optional[str] = None


PAN_PHRASE_HINTS: tuple[str, ...] = (
    # Single letters + Indian phonetic anchor words
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A for Apple", "B for Bombay", "C for Calcutta", "C for Chennai",
    "D for Delhi", "E for Elephant", "F for Fan", "G for Goa",
    "H for Hyderabad", "I for India", "J for Jaipur", "K for Kolkata",
    "L for Lucknow", "M for Mumbai", "N for Nagpur", "O for Orange",
    "P for Pune", "Q for Queen", "R for Rajasthan", "S for Surat",
    "T for Tiger", "U for Umbrella", "V for Vijay", "W for Watch",
    "X for X-ray", "Y for Yellow", "Z for Zebra",
    "PAN", "PAN number", "PIN code",
)


def _is_dragon_hd_voice(voice_name: str) -> bool:
    """DragonHD voices predict natural prosody automatically and reject <prosody> tags."""
    return "dragonhd" in (voice_name or "").casefold()


def _resolve_tts_language(voice_name: str) -> Language:
    """Match Pipecat's Language enum to the voice locale prefix (e.g., en-IN vs hi-IN)."""
    lowered = (voice_name or "").casefold()
    if lowered.startswith("en-in"):
        return Language.EN_IN
    if lowered.startswith("en-us"):
        return Language.EN_US
    return Language.HI_IN


def _build_azure_tts_settings(settings: Settings) -> AzureTTSService.Settings:
    """Configure Azure TTS cleanly for both DragonHD and standard Neural voices."""
    kwargs = {
        "voice": settings.azure_speech_voice,
        "language": _resolve_tts_language(settings.azure_speech_voice),
    }
    if not _is_dragon_hd_voice(settings.azure_speech_voice) and is_dataclass(AzureTTSService.Settings):
        supported = {f.name for f in dataclass_fields(AzureTTSService.Settings)}
        if "rate" in supported:
            kwargs["rate"] = DEFAULT_TTS_RATE
        elif "prosody_rate" in supported:
            kwargs["prosody_rate"] = DEFAULT_TTS_RATE
    return AzureTTSService.Settings(**kwargs)


def _build_fast_ssml(text: str, settings: Settings) -> str:
    escaped = xml_escape(text.strip())
    return (
        '<speak version="1.0" xml:lang="hi-IN">'
        f'<voice name="{settings.azure_speech_voice}">'
        f'<prosody rate="{DEFAULT_TTS_RATE}">{escaped}</prosody>'
        "</voice></speak>"
    )


class AudioCollector(FrameProcessor):
    """Collect generated PCM frames from the Pipecat TTS pipeline."""

    def __init__(self) -> None:
        super().__init__(name="AzureSpeechAudioCollector")
        self.audio = bytearray()
        self.errors: list[str] = []
        self.finished = asyncio.Event()

    def reset(self) -> None:
        self.audio.clear()
        self.errors.clear()
        self.finished.clear()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSAudioRawFrame):
                self.audio.extend(frame.audio)
            elif isinstance(frame, TTSStoppedFrame):
                self.finished.set()
            elif isinstance(frame, ErrorFrame):
                self.errors.append(frame.error)
                self.finished.set()
        await self.push_frame(frame, direction)


class PersistentAzureTTS:
    def __init__(self, settings: Settings):
        self.settings = settings

        self.tts = None
        self.collector = None
        self.pipeline = None
        self.task = None
        self.runner = None
        self.runner_task = None

        self.started = asyncio.Event()
        self.lock = asyncio.Lock()

        self.closed = False
        self.failed = False

    async def start(self):
        """Initialize and start the pipeline once."""
        self.tts = AzureTTSService(
            api_key=self.settings.azure_speech_key,
            region=self.settings.azure_speech_region,
            settings=_build_azure_tts_settings(self.settings),
        )

        self.collector = AudioCollector()

        self.pipeline = Pipeline([
            self.tts,
            self.collector,
        ])

        self.task = PipelineTask(
            self.pipeline,
            params=PipelineParams(
                audio_out_sample_rate=24000,
                enable_metrics=False,
                enable_usage_metrics=False,
            ),
            enable_rtvi=False,
            enable_turn_tracking=False,
            idle_timeout_secs=None,
        )

        self.runner = PipelineRunner(
            handle_sigint=False,
            handle_sigterm=False,
        )

        @self.task.event_handler("on_pipeline_started")
        async def on_pipeline_started(_task, _frame):
            self.started.set()

        self.runner_task = asyncio.create_task(
            self.runner.run(self.task)
        )

        try:
            await asyncio.wait_for(
                self.started.wait(),
                timeout=10,
            )
            print("[TTS] Persistent pipeline started")

        except Exception:
            await self.close()
            raise

    async def synthesize(self, text: str) -> bytes:
        """Generate speech using the existing pipeline."""
        if self.closed or self.failed:
            raise RuntimeError("Persistent TTS pipeline is unavailable")

        async with self.lock:
            self.collector.reset()

            try:
                await self.task.queue_frames([
                    TTSSpeakFrame(text)
                ])

                await asyncio.wait_for(
                    self.collector.finished.wait(),
                    timeout=40,
                )

                if self.collector.errors:
                    raise RuntimeError(self.collector.errors[0])

                if not self.collector.audio:
                    raise RuntimeError("Azure TTS returned no audio frames")

                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, "wb") as audio_file:
                    audio_file.setnchannels(1)
                    audio_file.setsampwidth(2)
                    audio_file.setframerate(24000)
                    audio_file.writeframes(bytes(self.collector.audio))

                return wav_buffer.getvalue()

            except Exception:
                # Don't reuse a pipeline after an incomplete request.
                self.failed = True
                raise

    async def close(self):
        """Stop the persistent pipeline during application shutdown."""
        if self.closed:
            return

        self.closed = True

        if self.task and self.runner_task:
            if not self.runner_task.done():
                await self.task.cancel(
                    reason="Application shutting down"
                )

                try:
                    await asyncio.wait_for(
                        self.runner_task,
                        timeout=5,
                    )
                except Exception:
                    self.runner_task.cancel()
                    await asyncio.gather(
                        self.runner_task,
                        return_exceptions=True,
                    )

        print("[TTS] Persistent pipeline stopped")


async def transcribe_azure_speech_detailed(
    audio: bytes,
    settings: Settings,
    *,
    mode: str = "general",
) -> TranscriptionResult:
    """Transcribe PCM audio and return text + Azure ASR confidence score."""
    audio = trim_silence(audio)
    if not audio or len(audio) % 2:
        raise ValueError("Audio must contain non-empty, 16-bit PCM samples")

    return await asyncio.to_thread(
        _recognize_azure_speech_detailed,
        audio,
        settings,
        mode,
    )


async def transcribe_azure_speech(
    audio: bytes,
    settings: Settings,
) -> str:
    """Backward-compatible wrapper returning only the recognized text."""
    result = await transcribe_azure_speech_detailed(
        audio,
        settings,
        mode="general",
    )
    return result.text


def _extract_asr_confidence(result) -> tuple[Optional[float], Optional[str]]:
    """Parse NBest[0] Confidence and Lexical text from Azure Detailed JSON."""
    raw_json = getattr(result, "json", None)
    if not raw_json:
        props = getattr(result, "properties", None)
        if props is not None and hasattr(speechsdk, "PropertyId"):
            raw_json = props.get_property(
                speechsdk.PropertyId.SpeechServiceResponse_JsonResult
            )
    if not raw_json or not isinstance(raw_json, str):
        return None, None
    try:
        payload = json.loads(raw_json)
        nbest = payload.get("NBest")
        if isinstance(nbest, list) and nbest:
            top = nbest[0]
            conf = top.get("Confidence")
            confidence = round(float(conf), 4) if isinstance(conf, (int, float)) else None
            lexical = top.get("Lexical") if isinstance(top.get("Lexical"), str) else None
            return confidence, lexical
    except (ValueError, TypeError, KeyError):
        return None, None
    return None, None


def _recognize_azure_speech_detailed(
    audio: bytes,
    settings: Settings,
    mode: str = "general",
) -> TranscriptionResult:
    if settings.azure_speech_endpoint:
        speech_config = speechsdk.SpeechConfig(
            subscription=settings.azure_speech_key,
            endpoint=settings.azure_speech_endpoint,
        )
    else:
        speech_config = speechsdk.SpeechConfig(
            subscription=settings.azure_speech_key,
            region=settings.azure_speech_region,
        )

    # Use en-IN during PAN capture so spelled-out English letters & anchor words
    # transcribe directly in Latin script; keep hi-IN for general Hinglish turns.
    speech_config.speech_recognition_language = (
        "en-IN" if mode == "pan" else Language.HI_IN.value
    )
    if hasattr(speechsdk, "OutputFormat"):
        speech_config.output_format = speechsdk.OutputFormat.Detailed

    stream_format = speechsdk.audio.AudioStreamFormat(
        samples_per_second=16000,
        bits_per_sample=16,
        channels=1,
    )
    audio_stream = speechsdk.audio.PushAudioInputStream(
        stream_format=stream_format
    )
    audio_config = speechsdk.audio.AudioConfig(stream=audio_stream)
    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )

    # Apply Azure PhraseListGrammar adaptation during PAN collection.
    if mode == "pan" and hasattr(speechsdk, "PhraseListGrammar"):
        try:
            phrase_list = speechsdk.PhraseListGrammar.from_recognizer(recognizer)
            for phrase in PAN_PHRASE_HINTS:
                phrase_list.addPhrase(phrase)
        except Exception as error:
            logger.debug("PhraseListGrammar setup skipped: {}", type(error).__name__)

    recognition = recognizer.recognize_once_async()
    try:
        audio_stream.write(audio)
    finally:
        audio_stream.close()
    result = recognition.get()

    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        confidence, lexical = _extract_asr_confidence(result)
        return TranscriptionResult(
            text=result.text.strip(),
            confidence=confidence,
            lexical=lexical,
        )
    if result.reason == speechsdk.ResultReason.NoMatch:
        logger.warning("Azure Speech did not recognize speech in the submitted audio")
        return TranscriptionResult(text="", confidence=0.0)
    if result.reason == speechsdk.ResultReason.Canceled:
        details = result.cancellation_details
        message = details.error_details or str(details.reason)
        raise RuntimeError(f"Azure Speech STT recognition canceled: {message}")
    raise RuntimeError(f"Unexpected Azure Speech STT result: {result.reason}")


def _recognize_azure_speech(audio: bytes, settings: Settings) -> str:
    """Backward-compatible helper returning only recognized text."""
    return _recognize_azure_speech_detailed(audio, settings, mode="general").text


async def synthesize_azure_speech(text: str, settings: Settings) -> bytes:
    """Synthesize speech using the configured Azure Speech resource."""
    if settings.azure_speech_endpoint:
        return await asyncio.to_thread(_synthesize_with_endpoint, text, settings)

    return await _synthesize_with_pipecat(text, settings)


def _synthesize_with_endpoint(text: str, settings: Settings) -> bytes:
    speech_config = speechsdk.SpeechConfig(
        subscription=settings.azure_speech_key,
        endpoint=settings.azure_speech_endpoint,
    )
    speech_config.speech_synthesis_voice_name = settings.azure_speech_voice
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Audio16Khz128KBitRateMonoMp3
    )
    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=None,
    )
    result = synthesizer.speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data

    details = result.cancellation_details.error_details
    raise RuntimeError(f"Azure Speech TTS synthesis failed: {details or 'request canceled'}")


def _synthesize_endpoint_pcm(text: str, settings: Settings) -> bytes:
    synthesizer = _create_endpoint_pcm_synthesizer(settings)
    result = synthesizer.speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data

    details = result.cancellation_details.error_details
    raise RuntimeError(f"Azure Speech TTS synthesis failed: {details or 'request canceled'}")


def _create_endpoint_pcm_synthesizer(settings: Settings):
    speech_config = speechsdk.SpeechConfig(
        subscription=settings.azure_speech_key,
        endpoint=settings.azure_speech_endpoint,
    )
    speech_config.speech_synthesis_voice_name = settings.azure_speech_voice
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
    )
    return speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=None,
    )


async def _synthesize_with_pipecat(text: str, settings: Settings) -> bytes:
    """Run one isolated Pipecat + Azure TTS pipeline and return WAV bytes."""
    tts = AzureTTSService(
        api_key=settings.azure_speech_key,
        region=settings.azure_speech_region,
        settings=_build_azure_tts_settings(settings),
    )
    collector = AudioCollector()
    pipeline = Pipeline([tts, collector])
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_out_sample_rate=24000,
            enable_metrics=False,
            enable_usage_metrics=False,
        ),
        enable_rtvi=False,
        enable_turn_tracking=False,
        idle_timeout_secs=None,
    )
    runner = PipelineRunner(handle_sigint=False, handle_sigterm=False)
    started = asyncio.Event()

    @task.event_handler("on_pipeline_started")
    async def on_pipeline_started(_task, _frame) -> None:
        started.set()

    runner_task = asyncio.create_task(runner.run(task))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        await task.queue_frames([TTSSpeakFrame(text), EndFrame()])
        await asyncio.wait_for(runner_task, timeout=40)
    except Exception:
        if not runner_task.done():
            await task.cancel(reason="Azure Speech TTS request failed")
            try:
                await asyncio.wait_for(runner_task, timeout=5)
            except Exception:
                runner_task.cancel()
        raise

    if collector.errors:
        raise RuntimeError(collector.errors[0])
    if not collector.audio:
        raise RuntimeError("Azure Speech TTS returned no audio frames")

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(24000)
        audio_file.writeframes(bytes(collector.audio))
    return wav_buffer.getvalue()


def trim_silence(
    audio: bytes,
    threshold: int = 400,
    padding_ms: int = 1000,
) -> bytes:
    """Trim leading and trailing silence from mono 16-bit PCM audio."""
    samples = np.frombuffer(audio, dtype=np.int16)

    if len(samples) == 0:
        return audio

    active = np.where(np.abs(samples.astype(np.int32)) > threshold)[0]
    if len(active) == 0:
        return audio

    sample_rate = 16000
    padding_samples = int(sample_rate * padding_ms / 1000)

    start = max(0, active[0] - padding_samples)
    end = min(len(samples), active[-1] + padding_samples + 1)

    trimmed = samples[start:end]
    return trimmed.tobytes()


tts_manager: PersistentAzureTTS | None = None


async def initialize_tts(settings: Settings) -> None:
    global tts_manager

    tts_manager = PersistentAzureTTS(settings)
    await tts_manager.start()


async def shutdown_tts() -> None:
    global tts_manager

    if tts_manager:
        await tts_manager.close()
        tts_manager = None


class WebSocketAudioCollector(FrameProcessor):
    """Collects TTS frames and forwards PCM chunks through an asyncio queue."""

    def __init__(self):
        super().__init__(name="WebSocketAudioCollector")
        self.audio_queue = asyncio.Queue()
        self.response_id: int | None = None

    def start_response(self, response_id: int) -> None:
        self.response_id = response_id
        self.audio_queue = asyncio.Queue()

    def discard_pending_audio(self) -> int:
        discarded = 0
        while True:
            try:
                item = self.audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], bytes):
                discarded += 1
        self.audio_queue.put_nowait(None)
        return discarded

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSAudioRawFrame):
                if self.response_id is not None:
                    self.audio_queue.put_nowait((self.response_id, frame.audio))

            elif isinstance(frame, TTSStoppedFrame):
                self.audio_queue.put_nowait(None)

            elif isinstance(frame, InterruptionFrame):
                self.discard_pending_audio()

            elif isinstance(frame, ErrorFrame):
                self.audio_queue.put_nowait(RuntimeError(str(frame.error)))
                self.audio_queue.put_nowait(None)

        await self.push_frame(frame, direction)


class StreamingAzureTTS:
    def __init__(self, settings):
        self.settings = settings
        self.endpoint_synthesis = bool(settings.azure_speech_endpoint)
        self.endpoint_synthesizer = None
        self.synthesis_active = False
        self.collector = None
        self.tts = None
        self.pipeline = None
        self.task = None
        self.runner = None
        self.runner_task = None
        self.started = asyncio.Event()
        self.lock = asyncio.Lock()
        self.generation = 0
        self.cancelled = False
        self.closed = False
        self.active_response_id: int | None = None
        if not self.endpoint_synthesis:
            self.collector = WebSocketAudioCollector()
            self.tts = self._create_tts()
            self.pipeline = Pipeline([self.tts, self.collector])
            self.task = PipelineTask(
                self.pipeline,
                params=PipelineParams(
                    allow_interruptions=True,
                    audio_out_sample_rate=24000,
                    enable_metrics=False,
                    enable_usage_metrics=False,
                ),
                enable_rtvi=False,
                enable_turn_tracking=False,
                idle_timeout_secs=None,
            )
            self.runner = PipelineRunner(
                handle_sigint=False,
                handle_sigterm=False,
            )

    def _create_tts(self):
        if not self.settings.azure_speech_region:
            raise RuntimeError(
                "AZURE_SPEECH_REGION is required for streaming Azure TTS"
            )

        return AzureTTSService(
            api_key=self.settings.azure_speech_key,
            region=self.settings.azure_speech_region,
            settings=_build_azure_tts_settings(self.settings),
            sample_rate=24000,
        )

    async def start(self):
        if self.endpoint_synthesis:
            return

        @self.task.event_handler("on_pipeline_started")
        async def on_pipeline_started(_task, _frame):
            self.started.set()

        self.runner_task = asyncio.create_task(
            self.runner.run(self.task)
        )

        await asyncio.wait_for(
            self.started.wait(),
            timeout=15,
        )

    async def interrupt(self) -> int:
        """Invalidate the active response and interrupt synthesis."""
        self.generation += 1
        self.cancelled = True
        discarded_chunks = 0
        if self.collector:
            discarded_chunks = self.collector.discard_pending_audio()

        endpoint_synthesizer = getattr(self, "endpoint_synthesizer", None)
        if endpoint_synthesizer is not None:
            try:
                stop_result = endpoint_synthesizer.stop_speaking_async()
                await asyncio.to_thread(stop_result.get)
            except Exception as error:
                logger.debug("Endpoint TTS stop returned {}", type(error).__name__)
        if self.tts and self.task and self.runner_task and not self.runner_task.done():
            try:
                await asyncio.wait_for(self.tts.broadcast_interruption(), timeout=3)
            except asyncio.TimeoutError:
                logger.warning("Pipecat TTS interruption exceeded the 3 second limit")
            except Exception as error:
                logger.warning("Pipecat TTS interruption failed: {}", type(error).__name__)
            finally:
                self.synthesis_active = False
        self.active_response_id = None
        logger.info("TTS interruption complete; discarded {} queued audio chunks", discarded_chunks)
        return discarded_chunks

    def _generation_is_active(self, generation: int) -> bool:
        return not self.closed and not self.cancelled and generation == self.generation

    async def speak(
        self,
        text,
        websocket,
        response_id: int | None = None,
        *,
        send_done: bool = True,
    ):
        if not text or not text.strip():
            return

        async with self.lock:
            self.generation += 1
            generation = self.generation
            self.cancelled = False
            if response_id is None:
                response_id = generation
            if response_id < 0 or response_id > 0xFFFFFFFF:
                raise ValueError("TTS response ID must fit in an unsigned 32-bit integer")
            self.active_response_id = response_id

            if self.endpoint_synthesis:
                synthesizer = None
                try:
                    synthesizer = _create_endpoint_pcm_synthesizer(self.settings)
                    self.endpoint_synthesizer = synthesizer
                    loop = asyncio.get_running_loop()
                    stream_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
                    streamed_live = False

                    is_real_synthesizer = (
                        isinstance(getattr(speechsdk, "SpeechSynthesizer", None), type)
                        and isinstance(synthesizer, speechsdk.SpeechSynthesizer)
                    )

                    # Stream audio chunks as Azure synthesizes them (real-time TTFB).
                    if is_real_synthesizer and hasattr(synthesizer, "synthesizing"):
                        def _on_synthesizing(evt) -> None:
                            nonlocal streamed_live
                            chunk_bytes = getattr(getattr(evt, "result", None), "audio_data", b"")
                            if chunk_bytes:
                                streamed_live = True
                                loop.call_soon_threadsafe(stream_queue.put_nowait, bytes(chunk_bytes))

                        synthesizer.synthesizing.connect(_on_synthesizing)

                    # DragonHD voices reject <prosody>; send plain text for HD, SSML rate for standard Neural.
                    clean_text = text.strip()
                    if (
                        is_real_synthesizer
                        and not _is_dragon_hd_voice(self.settings.azure_speech_voice)
                        and hasattr(synthesizer, "speak_ssml_async")
                    ):
                        future = synthesizer.speak_ssml_async(_build_fast_ssml(clean_text, self.settings))
                    else:
                        future = synthesizer.speak_text_async(clean_text)

                    def _wait_synthesis():
                        try:
                            return future.get()
                        finally:
                            loop.call_soon_threadsafe(stream_queue.put_nowait, None)

                    synth_task = asyncio.create_task(asyncio.to_thread(_wait_synthesis))

                    while True:
                        chunk = await stream_queue.get()
                        if chunk is None:
                            break
                        if not self._generation_is_active(generation):
                            return
                        for offset in range(0, len(chunk), 8188):
                            if not self._generation_is_active(generation):
                                return
                            await websocket.send_bytes(
                                response_id.to_bytes(4, "big") + chunk[offset:offset + 8188]
                            )

                    result = await synth_task
                    if not self._generation_is_active(generation):
                        return
                    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
                        details = result.cancellation_details.error_details
                        raise RuntimeError(
                            f"Azure Speech TTS synthesis failed: {details or 'request canceled'}"
                        )

                    # Fallback for mocked synthesizers that don't emit live `synthesizing` events.
                    if not streamed_live:
                        audio = result.audio_data
                        for offset in range(0, len(audio), 8188):
                            if not self._generation_is_active(generation):
                                return
                            await websocket.send_bytes(
                                response_id.to_bytes(4, "big") + audio[offset:offset + 8188]
                            )

                    if send_done and self._generation_is_active(generation):
                        await websocket.send_json({"type": "done", "generation": response_id})
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    if self._generation_is_active(generation):
                        await websocket.send_json({
                            "type": "error",
                            "generation": response_id,
                            "message": str(exc),
                        })
                    raise
                finally:
                    if self.endpoint_synthesizer is synthesizer:
                        self.endpoint_synthesizer = None
                    if self.active_response_id == response_id:
                        self.active_response_id = None
                return

            # Pipecat region-based streaming TTS path
            self.collector.start_response(response_id)
            audio_queue = self.collector.audio_queue
            self.synthesis_active = True

            await self.task.queue_frame(
                TTSSpeakFrame(text.strip())
            )

            try:
                while True:
                    if not self._generation_is_active(generation):
                        return

                    item = await asyncio.wait_for(audio_queue.get(), timeout=30)

                    if item is None:
                        self.synthesis_active = False
                        break

                    if isinstance(item, Exception):
                        raise item

                    item_response_id, audio = item
                    if item_response_id != response_id:
                        logger.debug("Discarding stale TTS chunk for response {}", item_response_id)
                        continue
                    if not self._generation_is_active(generation):
                        return

                    await websocket.send_bytes(response_id.to_bytes(4, "big") + audio)

                if send_done and self._generation_is_active(generation):
                    await websocket.send_json({"type": "done", "generation": response_id})

            except asyncio.CancelledError:
                return

            except Exception as exc:
                self.synthesis_active = False
                if self._generation_is_active(generation):
                    try:
                        await websocket.send_json({
                            "type": "error",
                            "generation": response_id,
                            "message": str(exc),
                        })
                    except Exception:
                        logger.debug("Unable to send TTS error to client")
                raise
            finally:
                if self.active_response_id == response_id:
                    self.active_response_id = None

    async def close(self):
        self.closed = True
        self.cancelled = True
        self.generation += 1

        endpoint_synthesizer = getattr(self, "endpoint_synthesizer", None)
        if endpoint_synthesizer is not None:
            try:
                stop_result = endpoint_synthesizer.stop_speaking_async()
                await asyncio.to_thread(stop_result.get)
            except Exception as error:
                logger.debug("Endpoint TTS close returned {}", type(error).__name__)

        if self.task and self.runner_task and not self.runner_task.done():
            await self.task.cancel(
                reason="WebSocket disconnected"
            )

            try:
                await asyncio.wait_for(
                    self.runner_task,
                    timeout=5,
                )
            except asyncio.TimeoutError:
                self.runner_task.cancel()
                await asyncio.gather(
                    self.runner_task,
                    return_exceptions=True,
                )


class RNNoiseProcessor(FrameProcessor):
    """Real-time RNNoise neural denoiser (48 kHz internal) placed ahead of Silero VAD."""

    FRAME_SAMPLES_48K = 480  # 10 ms at 48 kHz (required by RNNoise)

    def __init__(
        self,
        sample_rate: int = 16000,
        vad_threshold: float = 0.65,
        grace_frames: int = 20,
    ) -> None:
        super().__init__(name="RNNoiseProcessor")
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self.grace_frames = grace_frames
        self._grace_remaining = 0
        self._buf_48k = np.empty(0, dtype=np.int16)
        self.enabled = False

        if _PyRNNoise is not None and _soxr is not None:
            try:
                self._rnnoise = _PyRNNoise(sample_rate=48000)
                self._up = _soxr.ResampleStream(sample_rate, 48000, 1, dtype="int16")
                self._down = _soxr.ResampleStream(48000, sample_rate, 1, dtype="int16")
                self.enabled = True
                logger.info("RNNoiseProcessor enabled ({} Hz <-> 48000 Hz)", sample_rate)
            except Exception as exc:
                logger.warning("RNNoiseProcessor unavailable ({}); passing audio through", exc)

    def _denoise_pcm(self, pcm: bytes) -> bytes:
        samples_in = np.frombuffer(pcm, dtype=np.int16)
        if samples_in.size == 0:
            return pcm

        samples_48k = self._up.resample_chunk(samples_in)
        if samples_48k.size == 0:
            return b""

        self._buf_48k = np.concatenate((self._buf_48k, samples_48k))
        n_full = (self._buf_48k.size // self.FRAME_SAMPLES_48K) * self.FRAME_SAMPLES_48K
        if n_full == 0:
            return b""

        to_process = self._buf_48k[:n_full]
        self._buf_48k = self._buf_48k[n_full:]

        cleaned_frames: list[np.ndarray] = []
        for speech_prob, denoised in self._rnnoise.denoise_chunk(to_process.reshape(1, -1)):
            frame = denoised.squeeze()
            if not np.issubdtype(frame.dtype, np.integer):
                frame = np.clip(frame * 32768.0, -32768, 32767).astype(np.int16)
            else:
                frame = frame.astype(np.int16, copy=False)

            prob = (
                float(speech_prob[0])
                if isinstance(speech_prob, (list, tuple, np.ndarray))
                else float(speech_prob)
            )
            if prob >= self.vad_threshold:
                self._grace_remaining = self.grace_frames
                cleaned_frames.append(frame)
            elif self._grace_remaining > 0:
                self._grace_remaining -= 1
                cleaned_frames.append(frame)
            else:
                # Silence background noise so Silero VAD is less likely to trigger on it.
                cleaned_frames.append(np.zeros_like(frame))

        if not cleaned_frames:
            return b""

        clean_48k = np.concatenate(cleaned_frames)
        clean_out = self._down.resample_chunk(clean_48k)
        return clean_out.astype(np.int16, copy=False).tobytes()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (
            direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, InputAudioRawFrame)
            and self.enabled
        ):
            try:
                clean_pcm = self._denoise_pcm(frame.audio)
            except Exception as exc:
                logger.warning("RNNoise processing failed ({}); passing audio through", exc)
                self.enabled = False
                await self.push_frame(frame, direction)
                return
            if clean_pcm:
                frame = InputAudioRawFrame(
                    audio=clean_pcm,
                    sample_rate=frame.sample_rate,
                    num_channels=frame.num_channels,
                )
            else:
                return
        await self.push_frame(frame, direction)


class VoiceActivityCollector(FrameProcessor):
    """Collect utterances and emit noise-hardened Pipecat VAD/interruption events."""

    PRE_ROLL_BYTES = int(16000 * 2 * 0.50)
    MAX_UTTERANCE_BYTES = 16000 * 2 * 20
    MIN_UTTERANCE_BYTES = int(16000 * 2 * 0.40)
    BARGE_IN_CONFIRM_BYTES = int(16000 * 2 * 0.30)
    BARGE_IN_MIN_RMS = 650.0
    UTTERANCE_MIN_RMS = 350.0

    def __init__(
        self,
        events: asyncio.Queue,
        activity_event: asyncio.Event | None = None,
    ) -> None:
        super().__init__(name="VoiceActivityCollector")
        self.events = events
        self.activity_event = activity_event
        self.idle_prompt_sent = False
        self.assistant_speaking = False
        self.in_speech = False
        self.interruption_sent = False
        self.barge_in_buf = bytearray()
        self.pre_roll = bytearray()
        self.utterance = bytearray()

    @staticmethod
    def _rms(pcm: bytes) -> float:
        if len(pcm) < 2:
            return 0.0
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(samples * samples)))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InputAudioRawFrame):
                if self.in_speech:
                    remaining = self.MAX_UTTERANCE_BYTES - len(self.utterance)
                    if remaining > 0:
                        self.utterance.extend(frame.audio[:remaining])
                    # Confirm sustained, energetic speech before triggering barge-in interruption.
                    if self.assistant_speaking and not self.interruption_sent:
                        self.barge_in_buf.extend(frame.audio)
                        if len(self.barge_in_buf) >= self.BARGE_IN_CONFIRM_BYTES:
                            if self._rms(bytes(self.barge_in_buf)) >= self.BARGE_IN_MIN_RMS:
                                self.interruption_sent = True
                                await self.events.put({
                                    "type": "interruption",
                                    "detected_at": time.monotonic(),
                                })
                            self.barge_in_buf.clear()
                else:
                    self.pre_roll.extend(frame.audio)
                    if len(self.pre_roll) > self.PRE_ROLL_BYTES:
                        del self.pre_roll[:-self.PRE_ROLL_BYTES]
            elif isinstance(frame, VADUserStartedSpeakingFrame):
                if not self.in_speech:
                    self.in_speech = True
                    self.interruption_sent = False
                    self.barge_in_buf.clear()
                    self.idle_prompt_sent = False
                    if self.activity_event:
                        self.activity_event.set()
                    self.utterance = bytearray(self.pre_roll)
                    self.pre_roll.clear()
                    await self.events.put({
                        "type": "speech_started",
                        "detected_at": time.monotonic(),
                    })
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                if self.in_speech:
                    self.in_speech = False
                    self.interruption_sent = False
                    self.barge_in_buf.clear()
                    if self.activity_event:
                        self.activity_event.set()
                    utterance = bytes(self.utterance)
                    self.utterance.clear()
                    if (
                        len(utterance) >= self.MIN_UTTERANCE_BYTES
                        and self._rms(utterance) >= self.UTTERANCE_MIN_RMS
                    ):
                        await self.events.put({"type": "utterance", "audio": utterance})

        await self.push_frame(frame, direction)


class PipecatVADSession:
    """Long-lived Pipecat VAD pipeline for one browser microphone session."""

    def __init__(self, idle_timeout_secs: float = 8.0) -> None:
        if idle_timeout_secs <= 0:
            raise ValueError("Idle timeout must be greater than zero")
        self.idle_timeout_secs = idle_timeout_secs
        self.events: asyncio.Queue = asyncio.Queue()
        self.activity_event = asyncio.Event()
        self.collector = VoiceActivityCollector(self.events, self.activity_event)
        self.denoiser = RNNoiseProcessor(
            sample_rate=16000,
            vad_threshold=0.65,
            grace_frames=20,
        )
        self.vad_start_secs = 0.25
        self._vad_analyzer = SileroVADAnalyzer(
            sample_rate=16000,
            params=VADParams(
                confidence=0.78,
                start_secs=self.vad_start_secs,
                stop_secs=0.35,
                min_volume=0.65,
            ),
        )
        self.vad = VADProcessor(vad_analyzer=self._vad_analyzer)
        self.pipeline = Pipeline([self.denoiser, self.vad, self.collector])
        self.task = PipelineTask(
            self.pipeline,
            params=PipelineParams(
                allow_interruptions=True,
                audio_in_sample_rate=16000,
                audio_out_sample_rate=24000,
                enable_metrics=False,
                enable_usage_metrics=False,
            ),
            enable_rtvi=False,
            enable_turn_tracking=False,
            idle_timeout_secs=None,
        )
        self.runner = PipelineRunner(handle_sigint=False, handle_sigterm=False)
        self.runner_task: asyncio.Task | None = None
        self.idle_task: asyncio.Task | None = None
        self.started = asyncio.Event()
        self.closed = False

    async def start(self) -> None:
        @self.task.event_handler("on_pipeline_started")
        async def on_pipeline_started(_task, _frame) -> None:
            self.started.set()

        self.runner_task = asyncio.create_task(self.runner.run(self.task))
        try:
            await asyncio.wait_for(self.started.wait(), timeout=15)
            self.idle_task = asyncio.create_task(self._monitor_idle())
        except BaseException:
            await self.close()
            raise

    def set_assistant_speaking(self, speaking: bool) -> None:
        self.collector.assistant_speaking = speaking
        self.activity_event.set()

    def set_stt_mode(self, mode: str) -> None:
        """Use 0.35s turn-end in normal chat for speed, 1.1s in PAN mode so pauses between letters aren't cut off."""
        target_stop_secs = 1.1 if mode == "pan" else 0.35
        if hasattr(self._vad_analyzer, "set_params"):
            self._vad_analyzer.set_params(
                VADParams(
                    confidence=0.78,
                    start_secs=self.vad_start_secs,
                    stop_secs=target_stop_secs,
                    min_volume=0.65,
                )
            )

    async def _monitor_idle(self) -> None:
        while not self.closed:
            if (
                self.collector.assistant_speaking
                or self.collector.in_speech
                or self.collector.idle_prompt_sent
            ):
                self.activity_event.clear()
                await self.activity_event.wait()
                continue

            self.activity_event.clear()
            try:
                await asyncio.wait_for(
                    self.activity_event.wait(),
                    timeout=self.idle_timeout_secs,
                )
                continue
            except asyncio.TimeoutError:
                if (
                    self.closed
                    or self.collector.assistant_speaking
                    or self.collector.in_speech
                    or self.collector.idle_prompt_sent
                ):
                    continue
                self.collector.idle_prompt_sent = True
                await self.events.put({
                    "type": "idle",
                    "detected_at": time.monotonic(),
                })

    async def push_audio(self, pcm: bytes) -> None:
        if self.closed:
            raise RuntimeError("Pipecat VAD session is closed")
        if not pcm or len(pcm) % 2:
            raise ValueError("Audio must contain complete 16-bit PCM samples")
        await self.task.queue_frame(
            InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
        )

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.idle_task:
            self.idle_task.cancel()
            await asyncio.gather(self.idle_task, return_exceptions=True)
        if self.runner_task and not self.runner_task.done():
            try:
                await self.task.cancel(reason="Voice WebSocket closed")
                await asyncio.wait_for(self.runner_task, timeout=5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self.runner_task.cancel()
                await asyncio.gather(self.runner_task, return_exceptions=True)