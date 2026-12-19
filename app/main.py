"""FastAPI application and Azure OpenAI + LangGraph voice endpoints."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from openai import AsyncAzureOpenAI
from pydantic import BaseModel, Field

import app.speech as speech_module
from app.config import Settings, get_settings
from app.graph import ConversationManager
from app.speech import (
    PipecatVADSession,
    StreamingAzureTTS,
    initialize_tts,
    shutdown_tts,
    synthesize_azure_speech,
    transcribe_azure_speech,
    transcribe_azure_speech_detailed,
)

MAX_AUDIO_BYTES = 1_000_000


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(default_factory=list, max_length=24)
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    asr_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    reply: str
    end_call: bool = False
    session_id: Optional[str] = None
    stage: Optional[str] = None
    missing_fields: List[str] = Field(default_factory=list)
    collection_complete: bool = False
    pan_attempts: int = 0
    pan_step: Optional[str] = None
    pan_prefix_letters: Optional[str] = None
    pan_fallback_required: bool = False
    pan_warnings: List[str] = Field(default_factory=list)
    asr_confidence: Optional[float] = None


class PanSubmitRequest(BaseModel):
    pan_number: str = Field(min_length=1, max_length=32)
    source: Literal["magic_link", "dtmf"] = "magic_link"


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)


class TranscriptionResponse(BaseModel):
    text: str
    confidence: Optional[float] = None


def create_app(settings: Settings = None) -> FastAPI:
    """Create the API app; settings can be injected for tests/deployments."""
    active_settings = settings or get_settings()
    azure_client: Optional[AsyncAzureOpenAI] = None
    if active_settings.azure_openai_endpoint and active_settings.azure_openai_api_key:
        azure_client = AsyncAzureOpenAI(
            api_key=active_settings.azure_openai_api_key,
            azure_endpoint=active_settings.azure_openai_endpoint,
            api_version=active_settings.azure_openai_api_version,
        )

    conversation_manager: Optional[ConversationManager] = None
    if azure_client and active_settings.azure_openai_deployment:
        conversation_manager = ConversationManager(
            client=azure_client,
            deployment=active_settings.azure_openai_deployment,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_settings.validate()
        logger.info("Azure OpenAI voice assistant API starting")
        try:
            if not active_settings.azure_speech_endpoint:
                await initialize_tts(active_settings)
            yield
        finally:
            await shutdown_tts()
            if conversation_manager:
                await conversation_manager.close()
            if azure_client:
                await azure_client.close()
            logger.info("Azure OpenAI voice assistant API stopped")

    app = FastAPI(
        title="Bajaj Markets Voice Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.websocket("/ws/tts")
    async def tts_websocket(websocket: WebSocket):
        await websocket.accept()
        tts_session: StreamingAzureTTS | None = None
        speak_task: asyncio.Task | None = None
        active_response_id: int | None = None
        next_response_id = 0
        chunk_queue: asyncio.Queue[str | None] | None = None

        async def speak_safely(text: str, response_id: int, send_done: bool = True) -> None:
            assert tts_session is not None
            try:
                await tts_session.speak(text, websocket, response_id, send_done=send_done)
            except asyncio.CancelledError:
                return
            except WebSocketDisconnect:
                return
            except Exception as error:
                logger.error("TTS WebSocket synthesis failed: {}", type(error).__name__)
                try:
                    await websocket.send_json({
                        "type": "error",
                        "generation": response_id,
                        "message": "Assistant speech could not be generated. Please try again.",
                    })
                except Exception:
                    return

        async def stop_speech(
            requested_response_id: int | None = None,
            vad_detected_at: float | None = None,
            *,
            notify_client: bool = True,
        ) -> int:
            nonlocal speak_task, active_response_id, chunk_queue
            response_id = active_response_id
            if (speak_task is None or speak_task.done()) and response_id is None:
                return 0
            if (
                requested_response_id is not None
                and response_id is not None
                and requested_response_id != response_id
            ):
                return 0

            interrupt_started = time.monotonic()
            discarded_chunks = 0
            try:
                if tts_session:
                    result = await asyncio.wait_for(
                        tts_session.interrupt(),
                        timeout=4,
                    )
                    if isinstance(result, int) and not isinstance(result, bool):
                        discarded_chunks = result
            except asyncio.TimeoutError:
                logger.warning("TTS interruption exceeded the 4 second WebSocket limit")
            except Exception as error:
                logger.warning("TTS interruption failed: {}", type(error).__name__)
            finally:
                if speak_task and not speak_task.done():
                    speak_task.cancel()
                    await asyncio.gather(speak_task, return_exceptions=True)
                speak_task = None
                active_response_id = None
                chunk_queue = None

            cancellation_ms = (time.monotonic() - interrupt_started) * 1000
            logger.info(
                "TTS stopped; response_id={} cancellation_ms={:.1f} discarded_chunks={}",
                response_id,
                cancellation_ms,
                discarded_chunks,
            )
            if vad_detected_at is not None and isinstance(vad_detected_at, (int, float)):
                logger.info(
                    "Interruption detected-to-TTS-stop latency_ms={:.1f}",
                    max(0.0, (time.monotonic() - vad_detected_at) * 1000),
                )
            if notify_client and response_id is not None:
                try:
                    await websocket.send_json({
                        "type": "stop",
                        "generation": response_id,
                        "discarded_chunks": discarded_chunks,
                    })
                except WebSocketDisconnect:
                    pass
            return discarded_chunks

        async def speak_stream_worker(queue: asyncio.Queue[str | None], response_id: int) -> None:
            assert tts_session is not None
            try:
                while True:
                    chunk_text = await queue.get()
                    if chunk_text is None:
                        if active_response_id == response_id:
                            await websocket.send_json({"type": "done", "generation": response_id})
                        return
                    if chunk_text.strip():
                        await tts_session.speak(
                            chunk_text,
                            websocket,
                            response_id,
                            send_done=False,
                        )
            except asyncio.CancelledError:
                return
            except WebSocketDisconnect:
                return
            except Exception as error:
                logger.error("TTS streamed chunk synthesis failed: {}", type(error).__name__)
                try:
                    await websocket.send_json({
                        "type": "error",
                        "generation": response_id,
                        "message": "Assistant speech could not be generated. Please try again.",
                    })
                except Exception:
                    return

        try:
            tts_session = StreamingAzureTTS(active_settings)
            await tts_session.start()

            await websocket.send_json({"type": "ready"})
            while True:
                data = await websocket.receive_json()
                command = data.get("type")
                if command in ("cancel", "stop"):
                    requested_response_id = data.get("generation")
                    if requested_response_id is not None and (
                        isinstance(requested_response_id, bool)
                        or not isinstance(requested_response_id, int)
                        or not 0 <= requested_response_id <= 0xFFFFFFFF
                    ):
                        await websocket.send_json({
                            "type": "error",
                            "message": "Invalid TTS response generation.",
                        })
                        continue
                    detected_at = data.get("vad_detected_at")
                    await stop_speech(requested_response_id, detected_at)
                    continue

                if command == "speak":
                    if speak_task and not speak_task.done():
                        await stop_speech()
                    response_id = data.get("generation")
                    if response_id is None:
                        next_response_id += 1
                        response_id = next_response_id
                    elif (
                        isinstance(response_id, bool)
                        or not isinstance(response_id, int)
                        or not 0 <= response_id <= 0xFFFFFFFF
                    ):
                        await websocket.send_json({
                            "type": "error",
                            "message": "Invalid TTS response generation.",
                        })
                        continue
                    active_response_id = response_id
                    send_done = data.get("send_done", True)
                    if isinstance(data.get("text"), list):
                        chunk_queue = asyncio.Queue()
                        speak_task = asyncio.create_task(speak_stream_worker(chunk_queue, response_id))
                        for chunk in data["text"]:
                            await chunk_queue.put(chunk)
                        await chunk_queue.put(None)
                    else:
                        speak_task = asyncio.create_task(
                            speak_safely(str(data.get("text", "")), response_id, bool(send_done))
                        )

                if command == "speak_chunk":
                    response_id = data.get("generation")
                    if (
                        isinstance(response_id, bool)
                        or not isinstance(response_id, int)
                        or not 0 <= response_id <= 0xFFFFFFFF
                    ):
                        await websocket.send_json({
                            "type": "error",
                            "message": "Invalid TTS response generation.",
                        })
                        continue
                    if active_response_id != response_id or chunk_queue is None or (speak_task and speak_task.done()):
                        if speak_task and not speak_task.done():
                            await stop_speech()
                        active_response_id = response_id
                        chunk_queue = asyncio.Queue()
                        speak_task = asyncio.create_task(
                            speak_stream_worker(chunk_queue, response_id)
                        )
                    await chunk_queue.put(str(data.get("text", "")))
                    continue

                if command == "end_stream":
                    response_id = data.get("generation")
                    if chunk_queue is not None and active_response_id == response_id:
                        await chunk_queue.put(None)
                    continue

        except WebSocketDisconnect:
            logger.debug("TTS WebSocket client disconnected")
            await stop_speech(notify_client=False)

        except Exception as exc:
            logger.exception("TTS WebSocket error: {}", exc)
            try:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": (
                            "Azure Speech could not initialize TTS. Check the "
                            "Speech region and credentials."
                        ),
                    }
                )
            except Exception:
                logger.debug("Could not send TTS error to disconnected client")

        finally:
            async def cleanup_tts_session() -> None:
                await stop_speech(notify_client=False)
                if tts_session:
                    await tts_session.close()

            cleanup_task = asyncio.create_task(cleanup_tts_session())
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        continue
                raise

    @app.get("/healthz", tags=["operations"])
    async def liveness() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["operations"])
    async def readiness() -> dict:
        try:
            active_settings.validate()
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail="Required services are not configured") from error
        return {"status": "ready"}

    @app.post("/api/chat", response_model=ChatResponse, tags=["voice"])
    async def chat(request: ChatRequest) -> ChatResponse:
        if azure_client is None or conversation_manager is None:
            raise HTTPException(status_code=503, detail="Azure OpenAI is not configured")
        if request.messages and request.messages[-1].role != "user":
            raise HTTPException(
                status_code=400,
                detail="The last conversation message must be from the user",
            )
        try:
            latest_user_message = request.messages[-1].content if request.messages else ""
            prior_messages = (
                [m.model_dump() for m in request.messages[:-1]]
                if len(request.messages) > 1
                else None
            )
            turn = await conversation_manager.process_turn(
                session_id=request.session_id,
                user_message=latest_user_message,
                prior_messages=prior_messages,
                asr_confidence=request.asr_confidence,
            )
            return ChatResponse(
                reply=turn.reply,
                end_call=turn.end_call,
                session_id=turn.session_id,
                stage=turn.stage,
                missing_fields=turn.missing_fields,
                collection_complete=turn.collection_complete,
                pan_attempts=turn.pan_attempts,
                pan_step=turn.pan_step,
                pan_prefix_letters=turn.pan_prefix_letters,
                pan_fallback_required=turn.pan_fallback_required,
                pan_warnings=turn.pan_warnings,
                asr_confidence=turn.asr_confidence,
            )
        except HTTPException:
            raise
        except Exception as error:
            status_code = getattr(error, "status_code", None)
            logger.exception(
                "LangGraph chat turn failed ({}; HTTP {})",
                type(error).__name__,
                status_code or "unknown",
            )
            if status_code in (401, 403):
                detail = (
                    f"Azure OpenAI rejected the credential (HTTP {status_code}); "
                    "verify the Azure key and resource endpoint."
                )
            elif status_code == 404:
                detail = "Azure OpenAI deployment was not found; check AZURE_OPENAI_DEPLOYMENT."
            else:
                detail = (
                    "Azure OpenAI chat request failed; "
                    "check the backend log for the provider error."
                )
            raise HTTPException(status_code=502, detail=detail) from None

    @app.post("/api/chat/stream", tags=["voice"])
    async def chat_stream(request: ChatRequest) -> StreamingResponse:
        """Stream LangGraph tokens and ready-to-speak sentences as Server-Sent Events."""
        if azure_client is None or conversation_manager is None:
            raise HTTPException(status_code=503, detail="Azure OpenAI is not configured")
        if request.messages and request.messages[-1].role != "user":
            raise HTTPException(
                status_code=400,
                detail="The last conversation message must be from the user",
            )

        latest_user_message = request.messages[-1].content if request.messages else ""
        prior_messages = (
            [m.model_dump() for m in request.messages[:-1]]
            if len(request.messages) > 1
            else None
        )

        async def event_generator():
            try:
                async for event in conversation_manager.process_turn_stream(
                    session_id=request.session_id,
                    user_message=latest_user_message,
                    prior_messages=prior_messages,
                    asr_confidence=request.asr_confidence,
                ):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except asyncio.CancelledError:
                return
            except Exception as error:
                logger.exception("Streaming chat turn failed: {}", type(error).__name__)
                yield f"data: {json.dumps({'type': 'error', 'message': 'Azure OpenAI chat request failed.'})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.delete("/api/session/{session_id}", status_code=204, tags=["voice"])
    async def delete_session(session_id: str) -> Response:
        """Clear in-memory LangGraph state when a browser call disconnects."""
        if conversation_manager is not None:
            await conversation_manager.clear_session(session_id)
        return Response(status_code=204)

    @app.post("/api/session/{session_id}/pan-submit", response_model=ChatResponse, tags=["voice"])
    async def submit_pan_fallback(session_id: str, request: PanSubmitRequest) -> ChatResponse:
        """Omnichannel webhook (WhatsApp/SMS magic link or keypad) to submit PAN mid-call."""
        if conversation_manager is None:
            raise HTTPException(status_code=503, detail="Conversation service is not configured")
        try:
            turn = await conversation_manager.submit_pan_out_of_band(
                session_id=session_id,
                pan_number=request.pan_number,
                source=request.source,
            )
            return ChatResponse(
                reply=turn.reply,
                end_call=turn.end_call,
                session_id=turn.session_id,
                stage=turn.stage,
                missing_fields=turn.missing_fields,
                collection_complete=turn.collection_complete,
                pan_attempts=turn.pan_attempts,
                pan_step=turn.pan_step,
                pan_prefix_letters=turn.pan_prefix_letters,
                pan_fallback_required=turn.pan_fallback_required,
                pan_warnings=turn.pan_warnings,
                asr_confidence=turn.asr_confidence,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from None
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

    @app.post("/api/speech", tags=["voice"])
    async def speech(request: SpeechRequest) -> Response:
        """Synthesize assistant speech through the configured Azure Speech service."""
        try:
            audio = await synthesize_azure_speech(request.text, active_settings)
            media_type = "audio/mpeg" if active_settings.azure_speech_endpoint else "audio/wav"
            return Response(content=audio, media_type=media_type)
        except Exception as error:
            if "401" in str(error) or "403" in str(error):
                logger.error("Azure Speech TTS authentication failed (HTTP 401/403)")
                detail = "Azure Speech rejected the request. Check AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."
            else:
                logger.error("Azure Speech TTS request failed ({})", type(error).__name__)
                detail = "Azure Speech could not generate audio. Check the backend log and verify the speech resource region and voice."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.post("/api/transcribe", response_model=TranscriptionResponse, tags=["voice"])
    async def transcribe(request: Request) -> TranscriptionResponse:
        """Transcribe mono 16 kHz signed 16-bit PCM through Azure Speech."""
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/octet-stream":
            raise HTTPException(status_code=415, detail="Audio must use application/octet-stream content type")

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_AUDIO_BYTES:
                    raise HTTPException(status_code=413, detail="Audio exceeds the 1 MB limit")
            except ValueError as error:
                raise HTTPException(status_code=400, detail="Invalid Content-Length header") from error

        audio = bytearray()
        async for chunk in request.stream():
            audio.extend(chunk)
            if len(audio) > MAX_AUDIO_BYTES:
                raise HTTPException(status_code=413, detail="Audio exceeds the 1 MB limit")
        if not audio:
            raise HTTPException(status_code=400, detail="Audio body is empty")
        if len(audio) % 2:
            raise HTTPException(status_code=400, detail="Audio must contain complete 16-bit PCM samples")

        try:
            if transcribe_azure_speech is speech_module.transcribe_azure_speech:
                detailed = await transcribe_azure_speech_detailed(bytes(audio), active_settings)
                return TranscriptionResponse(text=detailed.text, confidence=detailed.confidence)
            text = await transcribe_azure_speech(bytes(audio), active_settings)
            return TranscriptionResponse(text=text)
        except Exception as error:
            if "401" in str(error) or "403" in str(error):
                logger.error("Azure Speech STT authentication failed (HTTP 401/403)")
                detail = "Azure Speech rejected the request. Check AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."
            else:
                logger.error("Azure Speech STT request failed ({})", type(error).__name__)
                detail = "Azure Speech could not transcribe audio. Check the backend log and verify the speech resource region."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.websocket("/ws/voice")
    async def voice_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        session: PipecatVADSession | None = None
        event_task: asyncio.Task | None = None
        transcription_tasks: set[asyncio.Task] = set()
        send_lock = asyncio.Lock()
        stt_mode = "general"

        async def send_event(payload: dict) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        async def transcribe_utterance(audio: bytes) -> None:
            try:
                confidence: float | None = None
                if transcribe_azure_speech is speech_module.transcribe_azure_speech:
                    detailed = await transcribe_azure_speech_detailed(
                        audio, active_settings, mode=stt_mode
                    )
                    text = detailed.text
                    confidence = detailed.confidence
                else:
                    text = await transcribe_azure_speech(audio, active_settings)
                if text:
                    payload: dict = {"type": "transcript", "text": text}
                    if confidence is not None:
                        payload["confidence"] = confidence
                    await send_event(payload)
            except WebSocketDisconnect:
                raise
            except Exception as error:
                logger.warning("Pipecat VAD utterance transcription failed: {}", type(error).__name__)
                try:
                    await send_event({"type": "error", "message": "Speech could not be transcribed."})
                except WebSocketDisconnect:
                    return

        async def forward_vad_events() -> None:
            assert session is not None
            while True:
                event = await session.events.get()
                if event["type"] == "utterance":
                    task = asyncio.create_task(transcribe_utterance(event["audio"]))
                    transcription_tasks.add(task)
                    task.add_done_callback(transcription_tasks.discard)
                else:
                    if event["type"] == "speech_started":
                        confirmation_ms = getattr(session, "vad_start_secs", None)
                        if confirmation_ms is not None:
                            logger.info(
                                "[VAD] Speech-start frame emitted; configured_confirmation_ms={:.0f}",
                                confirmation_ms * 1000,
                            )
                    if event["type"] == "interruption":
                        logger.info("[VAD] Customer speech detected during assistant playback")
                    elif event["type"] == "idle":
                        logger.info("[VAD] Customer idle timeout reached")
                    await send_event({
                        key: value
                        for key, value in event.items()
                        if key != "audio"
                    })

        try:
            session = PipecatVADSession()
            await session.start()
            await send_event({"type": "ready", "vad": "pipecat-silero"})
            event_task = asyncio.create_task(forward_vad_events())

            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                if message.get("bytes") is not None:
                    pcm = message["bytes"]
                    logger.debug("[VOICE] Microphone PCM frame received; bytes={}", len(pcm))
                    if len(pcm) > 64_000:
                        await send_event({"type": "error", "message": "Audio frame exceeds the 64 KB limit."})
                        await websocket.close(code=1009)
                        break
                    if len(pcm) % 2:
                        await send_event({"type": "error", "message": "Audio must contain complete 16-bit PCM samples."})
                        await websocket.close(code=1003)
                        break
                    await session.push_audio(pcm)
                elif message.get("text"):
                    try:
                        command = json.loads(message["text"])
                    except json.JSONDecodeError:
                        await send_event({"type": "error", "message": "Invalid voice-session command."})
                        continue

                    if command.get("type") == "assistant_speaking":
                        session.set_assistant_speaking(bool(command.get("speaking")))
                    elif command.get("type") == "stt_mode":
                        requested_mode = command.get("mode")
                        if requested_mode in ("general", "pan"):
                            stt_mode = requested_mode
                            if session and hasattr(session, "set_stt_mode"):
                                session.set_stt_mode(stt_mode)
                            logger.info("[VOICE] Switched STT mode to '{}'", stt_mode)
                    elif command.get("type") == "end_session":
                        break
        except WebSocketDisconnect:
            logger.debug("Pipecat voice client disconnected")
        except Exception as error:
            logger.exception("Pipecat voice session failed: {}", error)
            try:
                await send_event({"type": "error", "message": "Pipecat voice session failed to start or process audio."})
            except WebSocketDisconnect:
                pass
        finally:
            async def cleanup_voice_session() -> None:
                if event_task:
                    event_task.cancel()
                    await asyncio.gather(event_task, return_exceptions=True)
                for task in tuple(transcription_tasks):
                    task.cancel()
                if transcription_tasks:
                    await asyncio.gather(*transcription_tasks, return_exceptions=True)
                if session:
                    await session.close()

            cleanup_task = asyncio.create_task(cleanup_voice_session())
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        continue
                raise

    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    app.state.settings = active_settings
    app.state.conversation_manager = conversation_manager
    return app


app = create_app()