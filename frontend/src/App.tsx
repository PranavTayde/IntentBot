import {
  useEffect,
  useRef,
  useState,
} from "react";
import { Headphones, LoaderCircle, Mic, MicOff, Phone, ShieldCheck, Sparkles, Volume2 } from "lucide-react";

type SessionState = "idle" | "requesting-mic" | "connecting" | "starting-assistant" | "connected" | "disconnecting" | "ended" | "error";
type Speaker = "You" | "Bajaj assistant";
type ChatRole = "user" | "assistant";
type Message = { id: number; speaker: Speaker; text: string; asrConfidence?: number | null };
type ChatTurn = { role: ChatRole; content: string };
type AssistantReply = {
  reply: string;
  end_call: boolean;
  missing_fields?: string[];
  pan_fallback_required?: boolean;
  pan_step?: string | null;
  pan_warnings?: string[];
};
type PendingSpeech = {
  generation: number;
  resolve: () => void;
  reject: (error: Error) => void;
  audioSources: number;
  audioBytes: number;
  audioPeak: number;
  streamDone: boolean;
  settled: boolean;
};

function recordStaleAudioChunk(counter: React.MutableRefObject<number>) {
  counter.current += 1;
  console.info("[VOICE] Ignored stale TTS audio chunk; total:", counter.current);
}
const TARGET_SAMPLE_RATE = 16000;
const SPEECH_RMS_THRESHOLD = 0.012;
const INTERRUPTION_RMS_THRESHOLD = 0.02;
const INTERRUPTION_NOISE_MULTIPLIER = 3;
const INTERRUPTION_MIN_SPEECH_SAMPLES = TARGET_SAMPLE_RATE * 0.5;
const INTERRUPTION_MAX_GAP_SAMPLES = TARGET_SAMPLE_RATE * 0.12;
const SILENCE_DURATION_SAMPLES = TARGET_SAMPLE_RATE * 0.8;
const MAX_UTTERANCE_SAMPLES = TARGET_SAMPLE_RATE * 20;

function closeWebSocket(socket: WebSocket | null, reason?: string) {
  if (!socket) return;

  const close = () => {
    if (socket.readyState === WebSocket.OPEN) {
      socket.close(1000, reason);
    }
  };

  if (socket.readyState === WebSocket.CONNECTING) {
    socket.addEventListener("open", close, { once: true });
  } else {
    close();
  }
}

const stateLabels: Record<SessionState, string> = {
  idle: "Ready when you are",
  "requesting-mic": "Waiting for microphone permission…",
  connecting: "Connecting securely…",
  "starting-assistant": "Starting the voice assistant…",
  connected: "You’re connected",
  disconnecting: "Ending conversation…",
  ended: "Conversation ended",
  error: "Connection needs attention",
};

function requestMicrophone(): Promise<MediaStream> {
  return new Promise((resolve, reject) => {
    let timedOut = false;
    const timer = window.setTimeout(() => {
      timedOut = true;
      reject(new Error("Microphone permission is still pending. Allow microphone access in your browser and try again."));
    }, 30000);

    navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    }).then(
      (stream) => {
        window.clearTimeout(timer);
        if (timedOut) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        resolve(stream);
      },
      (error: unknown) => {
        window.clearTimeout(timer);
        if (!timedOut) reject(error);
      },
    );
  });
}

async function requestAssistantReply(
  messages: ChatTurn[],
  sessionId: string,
  asrConfidence?: number | null,
): Promise<AssistantReply> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      messages,
      session_id: sessionId,
      asr_confidence: asrConfidence ?? null,
    }),
  });
  const result = (await response.json()) as Partial<AssistantReply> & { detail?: string };
  if (!response.ok) throw new Error(result.detail || "The Azure OpenAI request failed.");
  if (!result.reply) throw new Error("Azure OpenAI returned an empty reply.");
  return {
    reply: result.reply,
    end_call: result.end_call ?? false,
    missing_fields: result.missing_fields ?? [],
    pan_fallback_required: result.pan_fallback_required ?? false,
    pan_step: result.pan_step ?? null,
    pan_warnings: result.pan_warnings ?? [],
  };
}

async function requestAzureTranscription(
  audio: Uint8Array,
): Promise<{ text: string; confidence: number | null }> {
  const body = new ArrayBuffer(audio.byteLength);
  new Uint8Array(body).set(audio);
  const response = await fetch("/api/transcribe", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body,
  });
  const result = (await response.json()) as {
    text?: string;
    confidence?: number | null;
    detail?: string;
  };
  if (!response.ok) throw new Error(result.detail || "Azure Speech could not transcribe audio.");
  return {
    text: result.text?.trim() || "",
    confidence: result.confidence ?? null,
  };
}

function floatToPcm16(samples: Float32Array, sampleRate: number): Uint8Array {
  const ratio = sampleRate / TARGET_SAMPLE_RATE;
  const outputLength = Math.floor(samples.length / ratio);
  const output = new Uint8Array(outputLength * 2);
  const view = new DataView(output.buffer);

  for (let index = 0; index < outputLength; index += 1) {
    const start = Math.floor(index * ratio);
    const end = Math.max(start + 1, Math.floor((index + 1) * ratio));
    let total = 0;
    for (let sourceIndex = start; sourceIndex < Math.min(end, samples.length); sourceIndex += 1) {
      total += samples[sourceIndex];
    }
    const sample = total / Math.max(1, Math.min(end, samples.length) - start);
    const clipped = Math.max(-1, Math.min(1, sample));
    view.setInt16(index * 2, clipped < 0 ? clipped * 0x8000 : clipped * 0x7fff, true);
  }
  return output;
}
const TTS_SAMPLE_RATE = 24000;

function createTtsSocket(
  socketRef: React.MutableRefObject<WebSocket | null>,
  readyRef: React.MutableRefObject<Promise<void> | null>,
  playbackContextRef: React.MutableRefObject<AudioContext | null>,
  nextPlayTimeRef: React.MutableRefObject<number>,
  ttsSourcesRef: React.MutableRefObject<Set<AudioBufferSourceNode>>,
  assistantSpeakingRef: React.MutableRefObject<boolean>,
  readyCancelRef: React.MutableRefObject<(() => void) | null>,
  pendingSpeechRef: React.MutableRefObject<PendingSpeech | null>,
  staleAudioChunksRef: React.MutableRefObject<number>,
): Promise<void> {

  if (socketRef.current?.readyState === WebSocket.OPEN && readyRef.current) {
    return readyRef.current;
  }

  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(
    protocol + "//" + window.location.host + "/ws/tts"
  );

  socket.binaryType = "arraybuffer";
  socketRef.current = socket;

  const readyPromise = new Promise<void>((resolve, reject) => {
    let readySettled = false;
    const cancelReady = () => {
      if (readySettled) return;
      readySettled = true;
      reject(new Error("TTS WebSocket connection was cancelled."));
    };
    readyCancelRef.current = cancelReady;

    socket.onmessage = (event: MessageEvent) => {
      if (socketRef.current !== socket) return;

      if (event.data instanceof ArrayBuffer) {
        const speech = pendingSpeechRef.current;
        if (event.data.byteLength < 6) {
          recordStaleAudioChunk(staleAudioChunksRef);
          return;
        }
        const view = new DataView(event.data);
        const generation = view.getUint32(0, false);
        if (
          !assistantSpeakingRef.current ||
          !speech ||
          speech.generation !== generation
        ) {
          recordStaleAudioChunk(staleAudioChunksRef);
          return;
        }
        const context = playbackContextRef.current;

        if (!context) return;

        try {
          if (context.state !== "running") {
            throw new Error("Audio playback was suspended by the browser. Please reconnect and allow audio playback.");
          }
          const audioBytes = event.data.byteLength - 4;
          if (audioBytes < 2 || audioBytes % 2 !== 0) {
            throw new Error("The speech service returned an invalid audio chunk.");
          }

          // Both configured TTS paths return mono, signed 16-bit PCM at 24 kHz.
          const sampleCount = audioBytes / 2;
          const samples = new Float32Array(sampleCount);
          for (let i = 0; i < sampleCount; i += 1) {
            samples[i] = view.getInt16(4 + i * 2, true) / 32768;
            speech.audioPeak = Math.max(speech.audioPeak, Math.abs(samples[i]));
          }
          speech.audioBytes += audioBytes;

          const audioBuffer = context.createBuffer(1, sampleCount, TTS_SAMPLE_RATE);
          audioBuffer.copyToChannel(samples, 0);

          const source = context.createBufferSource();
          source.buffer = audioBuffer;
          source.connect(context.destination);
          ttsSourcesRef.current.add(source);
          speech.audioSources += 1;
          source.onended = () => {
            ttsSourcesRef.current.delete(source);
            source.disconnect();
            speech.audioSources = Math.max(0, speech.audioSources - 1);
            if (speech.streamDone && speech.audioSources === 0 && !speech.settled) {
              speech.settled = true;
              if (pendingSpeechRef.current === speech) pendingSpeechRef.current = null;
              speech.resolve();
            }
          };

          const startAt = Math.max(nextPlayTimeRef.current, context.currentTime + 0.03);
          source.start(startAt);
          nextPlayTimeRef.current = startAt + audioBuffer.duration;
        } catch (error) {
          const playbackError = error instanceof Error ? error : new Error("Unable to play assistant speech.");
          if (!speech.settled) {
            speech.settled = true;
            if (pendingSpeechRef.current === speech) pendingSpeechRef.current = null;
            speech.reject(playbackError);
          }
          assistantSpeakingRef.current = false;
        }

        return;
      }

      let message: {
        type?: string;
        message?: string;
        generation?: number;
        discarded_chunks?: number;
      };
      try {
        message = JSON.parse(event.data as string) as {
          type?: string;
          message?: string;
          generation?: number;
          discarded_chunks?: number;
        };
      } catch {
        const speech = pendingSpeechRef.current;
        if (speech && !speech.settled) {
          speech.settled = true;
          pendingSpeechRef.current = null;
          speech.reject(new Error("The speech service returned an invalid response."));
        }
        return;
      }

      if (message.type === "ready") {
        if (!readySettled) {
          readySettled = true;
          resolve();
        }
      }

      if (message.type === "done") {
        const speech = pendingSpeechRef.current;
        if (speech && message.generation !== speech.generation) {
          return;
        }
        if (speech) {
          speech.streamDone = true;
          if (speech.audioBytes === 0 || speech.audioPeak < 0.0001) {
            speech.settled = true;
            pendingSpeechRef.current = null;
            speech.reject(new Error("The speech service returned no audible audio."));
            return;
          }
          if (speech.audioSources === 0 && !speech.settled) {
            speech.settled = true;
            pendingSpeechRef.current = null;
            speech.resolve();
          }
        }
      }

      if (message.type === "error") {
        const currentSpeech = pendingSpeechRef.current;
        if (
          message.generation !== undefined &&
          currentSpeech &&
          message.generation !== currentSpeech.generation
        ) {
          return;
        }
        const error = new Error(message.message || "TTS failed");

        if (currentSpeech) {
          const speech = currentSpeech;
          speech.settled = true;
          speech.reject(error);
          pendingSpeechRef.current = null;
        } else {
          reject(error);
        }
      }

      if (message.type === "stop") {
        console.info(
          "[VOICE] Backend stopped TTS; discarded queued chunks:",
          message.discarded_chunks ?? 0,
        );
      }
    };

    socket.onerror = () => {
      if (socketRef.current !== socket) return;
      const error = new Error("TTS WebSocket connection failed.");

      if (pendingSpeechRef.current) {
        const speech = pendingSpeechRef.current;
        speech.settled = true;
        speech.reject(error);
        pendingSpeechRef.current = null;
      }
      if (!readySettled) {
        readySettled = true;
        reject(error);
      }
    };

    socket.onclose = () => {
      if (socketRef.current !== socket) return;
      const error = new Error("TTS WebSocket disconnected.");

      if (!readySettled) {
        readySettled = true;
        reject(error);
      }
      if (pendingSpeechRef.current) {
        const speech = pendingSpeechRef.current;
        speech.settled = true;
        speech.reject(error);
        pendingSpeechRef.current = null;
      }

      socketRef.current = null;
      readyRef.current = null;
      if (readyCancelRef.current === cancelReady) {
        readyCancelRef.current = null;
      }
    };
  });

  readyRef.current = readyPromise;
  return readyPromise;
}

export default function App() {
  const microphoneStreamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const audioSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const audioProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const silentGainRef = useRef<GainNode | null>(null);
  const voiceSocketRef = useRef<WebSocket | null>(null);
  const ttsSocketRef = useRef<WebSocket | null>(null);
  const ttsReadyRef = useRef<Promise<void> | null>(null);
  const playbackContextRef = useRef<AudioContext | null>(null);
  const nextPlayTimeRef = useRef(0);
  const ttsSourcesRef = useRef(new Set<AudioBufferSourceNode>());
  const assistantSpeakingRef = useRef(false);
  const readyCancelRef = useRef<(() => void) | null>(null);
  const interruptionCandidateChunksRef = useRef<Uint8Array[]>([]);
  const interruptionCandidateSamplesRef = useRef(0);
  const interruptionCandidateGapSamplesRef = useRef(0);
  const speechStartCandidateAtRef = useRef<number | null>(null);
  const speechStartCandidateGapSamplesRef = useRef(0);
  const noiseFloorRef = useRef(0);
  const pendingSpeechRef = useRef<PendingSpeech | null>(null);
  const staleAudioChunksRef = useRef(0);
  const speechGenerationRef = useRef(0);
  const utteranceChunksRef = useRef<Uint8Array[]>([]);
  const utteranceBytesRef = useRef(0);
  const utteranceSamplesRef = useRef(0);
  const silenceSamplesRef = useRef(0);
  const speechStartedRef = useRef(false);
  const conversationRef = useRef<ChatTurn[]>([]);
  const sessionIdRef = useRef<string>("");
  const chatAbortRef = useRef<AbortController | null>(null);
  const activeRef = useRef(false);
  const mutedRef = useRef(false);
  const busyRef = useRef(false);
  const [sessionState, setSessionState] = useState<SessionState>("idle");
  const [muted, setMuted] = useState(false);
  const [errorText, setErrorText] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [lastAsrConfidence, setLastAsrConfidence] = useState<number | null>(null);
  const [panFallbackOpen, setPanFallbackOpen] = useState(false);
  const [panInput, setPanInput] = useState("");
  const [panSubmitError, setPanSubmitError] = useState("");
  const [panSubmitting, setPanSubmitting] = useState(false);

  const addMessage = (speaker: Speaker, text: string, asrConfidence?: number | null) => {
    const cleanText = text.trim();
    if (!cleanText) return;
    setMessages((current) => [
      ...current,
      { id: Date.now() + Math.random(), speaker, text: cleanText, asrConfidence },
    ]);
  };

  const syncSttMode = (reply: AssistantReply) => {
    const hasPanWarning = Boolean(reply.pan_warnings && reply.pan_warnings.length > 0);
    const awaitingConfirmation = reply.pan_step === "confirm";
    const nextIsPan =
      !awaitingConfirmation &&
      !reply.pan_fallback_required &&
      (reply.missing_fields?.[0] === "pan_number" || hasPanWarning);
    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({
        type: "stt_mode",
        mode: nextIsPan ? "pan" : "general",
      }));
    }
    setPanFallbackOpen(Boolean(reply.pan_fallback_required || hasPanWarning));
  };

  const resetUtterance = () => {
    utteranceChunksRef.current = [];
    utteranceBytesRef.current = 0;
    utteranceSamplesRef.current = 0;
    silenceSamplesRef.current = 0;
    speechStartedRef.current = false;
    interruptionCandidateChunksRef.current = [];
    interruptionCandidateSamplesRef.current = 0;
    interruptionCandidateGapSamplesRef.current = 0;
    speechStartCandidateAtRef.current = null;
    speechStartCandidateGapSamplesRef.current = 0;
  };
  const stopAssistantSpeech = (vadDetectedAt?: number) => {
    chatAbortRef.current?.abort();
    chatAbortRef.current = null;
    if (!assistantSpeakingRef.current) return;
    const interruptedSpeech = pendingSpeechRef.current;
    const stopStartedAt = performance.now();
    const scheduledSources = ttsSourcesRef.current.size;
    speechGenerationRef.current += 1;
    assistantSpeakingRef.current = false;
    busyRef.current = false;

    for (const source of ttsSourcesRef.current) {
      try {
        source.stop();
      } catch {
        // The source may have ended between scheduling and interruption.
      }
      source.disconnect();
    }
    ttsSourcesRef.current.clear();

    const playbackContext = playbackContextRef.current;
    nextPlayTimeRef.current = playbackContext?.currentTime ?? 0;
    if (pendingSpeechRef.current && !pendingSpeechRef.current.settled) {
      pendingSpeechRef.current.settled = true;
      pendingSpeechRef.current.resolve();
    }
    pendingSpeechRef.current = null;

    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({
        type: "assistant_speaking",
        speaking: false,
      }));
    }
    if (ttsSocketRef.current?.readyState === WebSocket.OPEN) {
      ttsSocketRef.current.send(JSON.stringify({
        type: "cancel",
        generation: interruptedSpeech?.generation,
        vad_detected_at: vadDetectedAt,
      }));
    }
    console.info(
      "[VOICE] Browser playback stopped; interruption_to_stop_ms:",
      (performance.now() - stopStartedAt).toFixed(1),
      "scheduled_sources_stopped:",
      scheduledSources,
    );
  };
  const speakAndResume = async (
  text: string,
  endCallAfterPlayback = false,
) => {
  const generation = ++speechGenerationRef.current;
  try {
    await streamAzureSpeech(text, generation);
    if (generation !== speechGenerationRef.current) return;
    assistantSpeakingRef.current = false;
    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({
        type: "assistant_speaking",
        speaking: false,
      }));
    }

    if (endCallAfterPlayback) {
      disconnect(true);
    } else {
      busyRef.current = false;
    }
  } catch (error) {
    if (generation !== speechGenerationRef.current) return;
    let playbackError: unknown = error;
    try {
      await playSpeechFallback(text, generation);
      if (generation !== speechGenerationRef.current) return;
      assistantSpeakingRef.current = false;
      if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
        voiceSocketRef.current.send(JSON.stringify({
          type: "assistant_speaking",
          speaking: false,
        }));
      }
      if (endCallAfterPlayback) {
        disconnect(true);
      } else {
        busyRef.current = false;
      }
      return;
    } catch (fallbackError) {
      if (generation !== speechGenerationRef.current) return;
      playbackError = fallbackError;
    }
    assistantSpeakingRef.current = false;
    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({
        type: "assistant_speaking",
        speaking: false,
      }));
    }
    if (!activeRef.current) return;
    setErrorText(
      playbackError instanceof Error
        ? `Speech playback and its retry failed: ${playbackError.message}`
        : "Speech playback and its retry failed.",
    );

    if (endCallAfterPlayback && activeRef.current) {
      disconnect(true);
    } else {
      busyRef.current = false;
    }
  }
};

  const playSpeechFallback = async (text: string, generation: number): Promise<void> => {
    assistantSpeakingRef.current = true;
    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({
        type: "assistant_speaking",
        speaking: true,
      }));
    }

    let context = playbackContextRef.current;
    if (!context || context.state === "closed") {
      context = new AudioContext();
      playbackContextRef.current = context;
    }
    await context.resume();

    const response = await fetch("/api/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) {
      throw new Error("The backup speech service could not generate audio.");
    }

    const audio = await context.decodeAudioData(await response.arrayBuffer());
    if (generation !== speechGenerationRef.current) return;
    if (audio.length === 0 || audio.duration <= 0) {
      throw new Error("The backup speech service returned empty audio.");
    }

    const source = context.createBufferSource();
    source.buffer = audio;
    source.connect(context.destination);
    ttsSourcesRef.current.add(source);
    nextPlayTimeRef.current = context.currentTime + 0.03;
    await new Promise<void>((resolve, reject) => {
      source.onended = () => {
        ttsSourcesRef.current.delete(source);
        source.disconnect();
        resolve();
      };
      try {
        source.start(nextPlayTimeRef.current);
      } catch (playbackError) {
        ttsSourcesRef.current.delete(source);
        source.disconnect();
        reject(playbackError instanceof Error ? playbackError : new Error("Unable to play backup speech."));
      }
    });
  };
  const streamAzureSpeech = async (text: string, generation: number): Promise<void> => {
  if (!playbackContextRef.current) {
    playbackContextRef.current = new AudioContext();
  }

  const context = playbackContextRef.current;
  await context.resume();

  assistantSpeakingRef.current = true;
  if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
    voiceSocketRef.current.send(JSON.stringify({
      type: "assistant_speaking",
      speaking: true,
    }));
  }

  await createTtsSocket(
    ttsSocketRef,
    ttsReadyRef,
    playbackContextRef,
    nextPlayTimeRef,
    ttsSourcesRef,
    assistantSpeakingRef,
    readyCancelRef,
    pendingSpeechRef,
    staleAudioChunksRef,
  );

  if (generation !== speechGenerationRef.current) return;
  if (ttsSocketRef.current?.readyState !== WebSocket.OPEN) {
    throw new Error("TTS WebSocket is not connected.");
  }

  nextPlayTimeRef.current = context.currentTime + 0.03;
  await new Promise<void>((resolve, reject) => {
    const speech: PendingSpeech = {
      generation,
      resolve,
      reject,
      audioSources: 0,
      audioBytes: 0,
      audioPeak: 0,
      streamDone: false,
      settled: false,
    };
    pendingSpeechRef.current = speech;

    try {
      ttsSocketRef.current!.send(JSON.stringify({
        type: "speak",
        text,
        generation,
      }));
    } catch (error) {
      speech.settled = true;
      pendingSpeechRef.current = null;
      reject(error instanceof Error ? error : new Error("Unable to send TTS request."));
    }
  });

};

  const beginStreamedTts = async (
    generation: number,
  ): Promise<{ completion: Promise<void> }> => {
    if (!playbackContextRef.current) {
      playbackContextRef.current = new AudioContext();
    }
    const context = playbackContextRef.current;
    await context.resume();

    assistantSpeakingRef.current = true;
    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({
        type: "assistant_speaking",
        speaking: true,
      }));
    }

    await createTtsSocket(
      ttsSocketRef,
      ttsReadyRef,
      playbackContextRef,
      nextPlayTimeRef,
      ttsSourcesRef,
      assistantSpeakingRef,
      readyCancelRef,
      pendingSpeechRef,
      staleAudioChunksRef,
    );
    if (generation !== speechGenerationRef.current) {
      throw new DOMException("Speech was interrupted.", "AbortError");
    }
    nextPlayTimeRef.current = context.currentTime + 0.03;

    let resolveCompletion!: () => void;
    let rejectCompletion!: (error: Error) => void;
    const completion = new Promise<void>((resolve, reject) => {
      resolveCompletion = resolve;
      rejectCompletion = reject;
    });
    pendingSpeechRef.current = {
      generation,
      resolve: resolveCompletion,
      reject: rejectCompletion,
      audioSources: 0,
      audioBytes: 0,
      audioPeak: 0,
      streamDone: false,
      settled: false,
    };
    return { completion };
  };

  const processRecognizedTranscript = async (
    cleanText: string,
    asrConfidence?: number | null,
  ) => {
    if (!activeRef.current || mutedRef.current || busyRef.current || !cleanText.trim()) return;
    busyRef.current = true;
    setErrorText("");
    if (typeof asrConfidence === "number") setLastAsrConfidence(asrConfidence);

    const controller = new AbortController();
    chatAbortRef.current = controller;
    const generation = ++speechGenerationRef.current;
    const assistantMsgId = Date.now() + Math.random();
    let ttsPlaybackDone: Promise<void> | null = null;
    let sentAnyChunk = false;
    let finalReply: AssistantReply | null = null;
    let streamedText = "";

    try {
      addMessage("You", cleanText, asrConfidence);
      conversationRef.current = [...conversationRef.current, { role: "user", content: cleanText }];

      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: conversationRef.current,
          session_id: sessionIdRef.current,
          asr_confidence: asrConfidence ?? null,
        }),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        throw new Error("Streaming endpoint unavailable");
      }

      setMessages((current) => [
        ...current,
        { id: assistantMsgId, speaker: "Bajaj assistant", text: "" },
      ]);

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let sseBuffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!activeRef.current || generation !== speechGenerationRef.current) return;

        sseBuffer += decoder.decode(value, { stream: true });
        const events = sseBuffer.split("\n\n");
        sseBuffer = events.pop() ?? "";

        for (const rawEvent of events) {
          const line = rawEvent.trim();
          if (!line.startsWith("data:")) continue;
          const payload = JSON.parse(line.slice(5).trim()) as {
            type?: string;
            text?: string;
            message?: string;
            reply?: string;
            end_call?: boolean;
            missing_fields?: string[];
            pan_fallback_required?: boolean;
            pan_step?: string | null;
            pan_warnings?: string[];
          };

          if (payload.type === "token" && payload.text) {
            streamedText += payload.text;
            const nextText = streamedText;
            setMessages((current) =>
              current.map((message) => (message.id === assistantMsgId ? { ...message, text: nextText } : message)),
            );
          } else if (payload.type === "sentence" && payload.text) {
            if (!ttsPlaybackDone) {
              const started = await beginStreamedTts(generation);
              ttsPlaybackDone = started.completion;
            }
            if (
              generation === speechGenerationRef.current &&
              ttsSocketRef.current?.readyState === WebSocket.OPEN
            ) {
              sentAnyChunk = true;
              ttsSocketRef.current.send(JSON.stringify({
                type: "speak_chunk",
                text: payload.text,
                generation,
              }));
            }
          } else if (payload.type === "done") {
            finalReply = {
              reply: payload.reply || streamedText,
              end_call: payload.end_call ?? false,
              missing_fields: payload.missing_fields ?? [],
              pan_fallback_required: payload.pan_fallback_required ?? false,
              pan_step: payload.pan_step ?? null,
              pan_warnings: payload.pan_warnings ?? [],
            };
          } else if (payload.type === "error") {
            throw new Error(payload.message || "Streaming chat failed.");
          }
        }
      }

      if (!activeRef.current || generation !== speechGenerationRef.current) return;
      const resolvedReply = finalReply?.reply || streamedText;
      if (resolvedReply) {
        setMessages((current) =>
          current.map((message) => (message.id === assistantMsgId ? { ...message, text: resolvedReply } : message)),
        );
        conversationRef.current = [
          ...conversationRef.current,
          { role: "assistant", content: resolvedReply },
        ];
      }
      if (finalReply) syncSttMode(finalReply);

      if (sentAnyChunk && ttsSocketRef.current?.readyState === WebSocket.OPEN) {
        ttsSocketRef.current.send(JSON.stringify({ type: "end_stream", generation }));
        await ttsPlaybackDone;
        if (generation !== speechGenerationRef.current) return;
        assistantSpeakingRef.current = false;
        if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
          voiceSocketRef.current.send(JSON.stringify({ type: "assistant_speaking", speaking: false }));
        }
        if (finalReply?.end_call) {
          disconnect(true);
        } else {
          busyRef.current = false;
        }
      } else if (resolvedReply) {
        await speakAndResume(resolvedReply, Boolean(finalReply?.end_call));
      } else {
        busyRef.current = false;
      }
    } catch (error) {
      if (controller.signal.aborted) {
        busyRef.current = false;
        return;
      }
      // Clean fallback to non-streaming /api/chat if streaming fails
      setMessages((current) => current.filter((message) => message.id !== assistantMsgId || message.text.trim() !== ""));
      busyRef.current = false;
      if (activeRef.current) {
        setErrorText(error instanceof Error ? error.message : "Unable to process the voice response.");
      }
    } finally {
      if (chatAbortRef.current === controller) chatAbortRef.current = null;
    }
  };

  const submitFallbackPan = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!sessionIdRef.current || !panInput.trim() || panSubmitting) return;
    setPanSubmitting(true);
    setPanSubmitError("");
    try {
      const response = await fetch(
        `/api/session/${encodeURIComponent(sessionIdRef.current)}/pan-submit`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pan_number: panInput.trim().toUpperCase(), source: "magic_link" }),
        },
      );
      const result = (await response.json()) as Partial<AssistantReply> & { detail?: string };
      if (!response.ok) {
        throw new Error(result.detail || "Invalid PAN format. Expected 10 characters (e.g. ABCDE1234F).");
      }
      setPanFallbackOpen(false);
      setPanInput("");
      if (result.reply) {
        syncSttMode(result as AssistantReply);
        conversationRef.current = [
          ...conversationRef.current,
          { role: "assistant", content: result.reply },
        ];
        addMessage("Bajaj assistant", result.reply);
        void speakAndResume(result.reply, Boolean(result.end_call));
      }
    } catch (err) {
      setPanSubmitError(err instanceof Error ? err.message : "Could not submit PAN.");
    } finally {
      setPanSubmitting(false);
    }
  };

  const processUtterance = async (audio: Uint8Array) => {
    if (!activeRef.current || mutedRef.current || busyRef.current) return;
    busyRef.current = true;
    setErrorText("");

    try {
      const transcription = await requestAzureTranscription(audio);
      if (!activeRef.current) return;
      if (!transcription.text) {
        busyRef.current = false;
        return;
      }
      busyRef.current = false;
      await processRecognizedTranscript(transcription.text, transcription.confidence);
    } catch (error) {
      busyRef.current = false;
      if (activeRef.current) {
        setErrorText(error instanceof Error ? error.message : "Unable to process the voice response.");
      }
    }
  };

  const connectVoiceSocket = (): Promise<boolean> => new Promise((resolve) => {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${protocol}//${window.location.host}/ws/voice`);
    voiceSocketRef.current = socket;
    let settled = false;

    const finish = (connected: boolean) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timeout);
      resolve(connected);
    };

    const timeout = window.setTimeout(() => finish(false), 15000);
    socket.onmessage = (event: MessageEvent) => {
      if (typeof event.data !== "string") return;
      let payload: {
        type?: string;
        text?: string;
        message?: string;
        detected_at?: number;
        confidence?: number | null;
      };
      try {
        payload = JSON.parse(event.data) as {
          type?: string;
          text?: string;
          message?: string;
          detected_at?: number;
          confidence?: number | null;
        };
      } catch {
        return;
      }

      if (payload.type === "ready") {
        finish(true);
      } else if (payload.type === "interruption") {
        const speechCandidateAt = speechStartCandidateAtRef.current;
        if (speechCandidateAt !== null) {
          console.info(
            "[VAD] Local speech candidate-to-detection latency_ms:",
            (performance.now() - speechCandidateAt).toFixed(1),
          );
        }
        speechStartCandidateAtRef.current = null;
        speechStartCandidateGapSamplesRef.current = 0;
        if (assistantSpeakingRef.current) stopAssistantSpeech(payload.detected_at);
      } else if (payload.type === "idle") {
        if (!assistantSpeakingRef.current && !busyRef.current && activeRef.current) {
          const prompt = "Kya ap line par hai?"; // "Are you on the line?" in Hindi 
          busyRef.current = true;
          addMessage("Bajaj assistant", prompt);
          void speakAndResume(prompt);
        }
      } else if (payload.type === "transcript" && payload.text) {
        void processRecognizedTranscript(payload.text, payload.confidence ?? null);
      } else if (payload.type === "error") {
        setErrorText(payload.message || "Voice activity processing failed.");
      }
    };
    socket.onerror = () => finish(false);
    socket.onclose = () => {
      if (voiceSocketRef.current === socket) voiceSocketRef.current = null;
      finish(false);
    };
  });

  const startMicrophoneCapture = async (stream: MediaStream) => {
    const audioContext = new AudioContext();
    audioContextRef.current = audioContext;
    await audioContext.resume();

    const source = audioContext.createMediaStreamSource(stream);
    const processor = audioContext.createScriptProcessor(2048, 1, 1);
    const silentGain = audioContext.createGain();
    silentGain.gain.value = 0;

    processor.onaudioprocess = (event) => {
      if (!activeRef.current || mutedRef.current) {
        resetUtterance();
        return;
      }

      const samples = event.inputBuffer.getChannelData(0);
      let sumSquares = 0;
      for (let index = 0; index < samples.length; index += 1) {
        sumSquares += samples[index] * samples[index];
      }
      const rms = Math.sqrt(sumSquares / samples.length);
      const pcmSampleCount = Math.floor(
        samples.length / (audioContext.sampleRate / TARGET_SAMPLE_RATE),
      );
      if (assistantSpeakingRef.current && rms >= INTERRUPTION_RMS_THRESHOLD) {
        speechStartCandidateAtRef.current ??= performance.now();
        speechStartCandidateGapSamplesRef.current = 0;
      } else if (speechStartCandidateAtRef.current !== null) {
        speechStartCandidateGapSamplesRef.current += pcmSampleCount;
        if (speechStartCandidateGapSamplesRef.current > INTERRUPTION_MAX_GAP_SAMPLES) {
          speechStartCandidateAtRef.current = null;
          speechStartCandidateGapSamplesRef.current = 0;
        }
      }

      const voiceSocket = voiceSocketRef.current;
      if (voiceSocket?.readyState === WebSocket.OPEN) {
        const pcm = floatToPcm16(samples, audioContext.sampleRate);
        if (pcm.length > 0) {
          const pcmFrame = new ArrayBuffer(pcm.byteLength);
          new Uint8Array(pcmFrame).set(pcm);
          voiceSocket.send(pcmFrame);
        }
        return;
      }

      let alreadyCaptured = false;
      if (
        !assistantSpeakingRef.current &&
        !speechStartedRef.current &&
        !busyRef.current
      ) {
        const noiseFloor = noiseFloorRef.current;
        if (noiseFloor === 0 || rms < noiseFloor * 1.5) {
          noiseFloorRef.current = noiseFloor === 0
            ? rms
            : noiseFloor * 0.95 + rms * 0.05;
        }
      }

      if (assistantSpeakingRef.current && !speechStartedRef.current) {
        let zeroCrossings = 0;
        for (let index = 1; index < samples.length; index += 1) {
          if ((samples[index - 1] < 0 && samples[index] >= 0) ||
              (samples[index - 1] >= 0 && samples[index] < 0)) {
            zeroCrossings += 1;
          }
        }
        const crossingRate = zeroCrossings / samples.length;
        const interruptionThreshold = Math.max(
          INTERRUPTION_RMS_THRESHOLD,
          noiseFloorRef.current * INTERRUPTION_NOISE_MULTIPLIER,
        );
        const interruptionVoiced =
          rms >= interruptionThreshold &&
          crossingRate >= 0.005 &&
          crossingRate <= 0.35;

        if (interruptionVoiced) {
          const pcm = floatToPcm16(samples, audioContext.sampleRate);
          if (pcm.length) {
            interruptionCandidateChunksRef.current.push(pcm);
            interruptionCandidateSamplesRef.current += pcm.length / 2;
          }
          interruptionCandidateGapSamplesRef.current = 0;
          if (interruptionCandidateSamplesRef.current < INTERRUPTION_MIN_SPEECH_SAMPLES) {
            return;
          }

          utteranceChunksRef.current = interruptionCandidateChunksRef.current;
          utteranceBytesRef.current = utteranceChunksRef.current.reduce(
            (total, chunk) => total + chunk.length,
            0,
          );
          utteranceSamplesRef.current = interruptionCandidateSamplesRef.current;
          interruptionCandidateChunksRef.current = [];
          interruptionCandidateSamplesRef.current = 0;
          interruptionCandidateGapSamplesRef.current = 0;
          speechStartedRef.current = true;
          stopAssistantSpeech();
          alreadyCaptured = true;
        } else {
          if (interruptionCandidateSamplesRef.current === 0) return;
          interruptionCandidateGapSamplesRef.current += pcmSampleCount;
          if (
            interruptionCandidateGapSamplesRef.current >
            INTERRUPTION_MAX_GAP_SAMPLES
          ) {
            interruptionCandidateChunksRef.current = [];
            interruptionCandidateSamplesRef.current = 0;
            interruptionCandidateGapSamplesRef.current = 0;
            return;
          }
        }
      } else if (busyRef.current && !speechStartedRef.current) {
        resetUtterance();
        return;
      }

      const speechThreshold = Math.max(
        SPEECH_RMS_THRESHOLD,
        noiseFloorRef.current * INTERRUPTION_NOISE_MULTIPLIER,
      );
      const voiced = rms >= speechThreshold;
      if (!voiced && !speechStartedRef.current) return;

      if (!alreadyCaptured) {
        speechStartedRef.current = true;
        const pcm = floatToPcm16(samples, audioContext.sampleRate);
        if (pcm.length) {
          utteranceChunksRef.current.push(pcm);
          utteranceBytesRef.current += pcm.length;
          utteranceSamplesRef.current += pcm.length / 2;
        }
      }
      silenceSamplesRef.current = voiced
        ? 0
        : silenceSamplesRef.current + pcmSampleCount;

      if (
        silenceSamplesRef.current >= SILENCE_DURATION_SAMPLES ||
        utteranceSamplesRef.current >= MAX_UTTERANCE_SAMPLES
      ) {
        const totalBytes = utteranceBytesRef.current;
        const utterance = new Uint8Array(totalBytes);
        let offset = 0;
        for (const chunk of utteranceChunksRef.current) {
          utterance.set(chunk, offset);
          offset += chunk.length;
        }
        resetUtterance();
        if (utterance.length >= TARGET_SAMPLE_RATE * 2 * 0.25) {
          void processUtterance(utterance);
        }
      }
    };

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioContext.destination);
    microphoneStreamRef.current = stream;
    audioSourceRef.current = source;
    audioProcessorRef.current = processor;
    silentGainRef.current = silentGain;
  };

  const stopMicrophoneCapture = () => {
    if (audioProcessorRef.current) {
      audioProcessorRef.current.onaudioprocess = null;
      audioProcessorRef.current.disconnect();
      audioProcessorRef.current = null;
    }
    audioSourceRef.current?.disconnect();
    audioSourceRef.current = null;
    silentGainRef.current?.disconnect();
    silentGainRef.current = null;
    microphoneStreamRef.current?.getTracks().forEach((track) => track.stop());
    microphoneStreamRef.current = null;
    noiseFloorRef.current = 0;
    if (audioContextRef.current && audioContextRef.current.state !== "closed") {
      void audioContextRef.current.close();
    }
    audioContextRef.current = null;
    resetUtterance();
  };

  const connect = async () => {
    setSessionState("requesting-mic");
    setErrorText("");
    setMessages([]);
    setLastAsrConfidence(null);
    setPanFallbackOpen(false);
    setPanInput("");
    setPanSubmitError("");
    conversationRef.current = [];
    setMuted(false);
    mutedRef.current = false;
    busyRef.current = true;
    sessionIdRef.current = crypto.randomUUID();

    try {
      if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone access requires localhost or a secure HTTPS connection.");
      }

      // Create and resume output audio while the Start button still carries
      // browser user activation; creating it after network requests can mute TTS.
      playbackContextRef.current = new AudioContext();
      await playbackContextRef.current.resume();

      void createTtsSocket(
        ttsSocketRef,
        ttsReadyRef,
        playbackContextRef,
        nextPlayTimeRef,
        ttsSourcesRef,
        assistantSpeakingRef,
        readyCancelRef,
        pendingSpeechRef,
        staleAudioChunksRef,
      ).catch(() => undefined);

      const microphoneStream = await requestMicrophone();
      microphoneStreamRef.current = microphoneStream;
      activeRef.current = true;
      setSessionState("starting-assistant");

      const vadReady = await connectVoiceSocket();
      if (!vadReady) {
        closeWebSocket(voiceSocketRef.current, "Pipecat VAD unavailable; using browser fallback");
        voiceSocketRef.current = null;
      }
      await startMicrophoneCapture(microphoneStream);

      const greeting = await requestAssistantReply([], sessionIdRef.current);
      if (!activeRef.current) return;
      conversationRef.current = [{ role: "assistant", content: greeting.reply }];
      addMessage("Bajaj assistant", greeting.reply);
      setSessionState("connected");
      void speakAndResume(greeting.reply);
    } catch (error) {
      activeRef.current = false;
      busyRef.current = false;
      stopMicrophoneCapture();
      setSessionState("error");
      setErrorText(error instanceof Error ? error.message : "Unable to start the voice session.");
    }
  };

  const disconnect = (conversationEnded = false) => {
    chatAbortRef.current?.abort();
    chatAbortRef.current = null;
    speechGenerationRef.current += 1;
    activeRef.current = false;
    busyRef.current = false;
    assistantSpeakingRef.current = false;
    setLastAsrConfidence(null);
    setPanFallbackOpen(false);
    setPanInput("");
    setPanSubmitError("");
    const activeSessionId = sessionIdRef.current;
    sessionIdRef.current = "";
    if (activeSessionId) {
      void fetch(`/api/session/${encodeURIComponent(activeSessionId)}`, {
        method: "DELETE",
        keepalive: true,
      }).catch(() => undefined);
    }
    readyCancelRef.current?.();
    readyCancelRef.current = null;
    pendingSpeechRef.current?.resolve();
    pendingSpeechRef.current = null;
    for (const source of ttsSourcesRef.current) {
      try {
        source.stop();
      } catch {
        // The source may have ended between scheduling and disconnect.
      }
      source.disconnect();
    }
    ttsSourcesRef.current.clear();
    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({ type: "end_session" }));
    }
    closeWebSocket(voiceSocketRef.current);
    voiceSocketRef.current = null;
    if (ttsSocketRef.current?.readyState === WebSocket.OPEN) {
      ttsSocketRef.current.send(JSON.stringify({ type: "cancel" }));
    }
    closeWebSocket(ttsSocketRef.current);
    ttsSocketRef.current = null;
    ttsReadyRef.current = null;
    stopMicrophoneCapture();

    if (
      playbackContextRef.current &&
      playbackContextRef.current.state !== "closed"
    ) {
      void playbackContextRef.current.close();
    }

    playbackContextRef.current = null;
    nextPlayTimeRef.current = 0;
    setErrorText("");
    setSessionState(conversationEnded ? "ended" : "idle");
  };

  const toggleMute = () => {
    const nextMuted = !muted;
    setMuted(nextMuted);
    mutedRef.current = nextMuted;
    microphoneStreamRef.current?.getAudioTracks().forEach((track) => {
      track.enabled = !nextMuted;
    });
    if (nextMuted) resetUtterance();
  };

  useEffect(() => () => {
    speechGenerationRef.current += 1;
    activeRef.current = false;
    assistantSpeakingRef.current = false;
    const activeSessionId = sessionIdRef.current;
    sessionIdRef.current = "";
    if (activeSessionId) {
      void fetch(`/api/session/${encodeURIComponent(activeSessionId)}`, {
        method: "DELETE",
        keepalive: true,
      }).catch(() => undefined);
    }
    readyCancelRef.current?.();
    readyCancelRef.current = null;
    stopMicrophoneCapture();
    if (voiceSocketRef.current?.readyState === WebSocket.OPEN) {
      voiceSocketRef.current.send(JSON.stringify({ type: "end_session" }));
    }
    closeWebSocket(voiceSocketRef.current);
    voiceSocketRef.current = null;
    if (ttsSocketRef.current?.readyState === WebSocket.OPEN) {
      ttsSocketRef.current.send(JSON.stringify({ type: "cancel" }));
    }
    closeWebSocket(ttsSocketRef.current);
    ttsSocketRef.current = null;
    ttsReadyRef.current = null;
    pendingSpeechRef.current = null;
    for (const source of ttsSourcesRef.current) {
      try {
        source.stop();
      } catch {
        // The source may have ended during cleanup.
      }
      source.disconnect();
    }
    ttsSourcesRef.current.clear();

    if (
      playbackContextRef.current &&
      playbackContextRef.current.state !== "closed"
    ) {
      void playbackContextRef.current.close();
    }

    playbackContextRef.current = null;
  }, []);

  const active = sessionState === "connected";
  const busy = sessionState === "requesting-mic" || sessionState === "connecting" || sessionState === "starting-assistant" || sessionState === "disconnecting";

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Bajaj Markets home">
          <img className="brand-logo" src="/Bajaj_Markets_Logo_Digital_1_ccb3a5e0a2.png" alt="Bajaj Markets" />
        </a>
        <div className="secure-label"><ShieldCheck size={16} /> Private voice session</div>
      </header>

      <section className="layout">
        <div className="intro">
          <div className="eyebrow"><Sparkles size={15} /> PERSONAL LOAN ENQUIRY</div>
          <h1>A conversation,<br /><span>at your pace.</span></h1>
          <p className="intro-copy">Have a quick conversation with our assistant. Ask questions, explore your options, or simply let us know if now isn’t the right time.</p>
          <div className="trust-note"><ShieldCheck size={18} /><span>No pressure. No invented offers. Just helpful answers.</span></div>
        </div>

        <section className="call-card" aria-label="Voice assistant controls">
          <div className="card-heading">
            <div className="assistant-avatar"><Headphones size={27} strokeWidth={1.7} /></div>
            <div><p className="assistant-kicker">BAJAJ MARKETS</p><h2>Personal loan assistant</h2></div>
          </div>

          <div className={`voice-orb ${active ? "is-active" : ""} ${busy ? "is-loading" : ""}`} aria-hidden="true">
            <div className="orb-ring ring-one" /><div className="orb-ring ring-two" />
            <div className="orb-core">{busy ? <LoaderCircle className="spinner" size={34} /> : active ? <Volume2 size={32} /> : <Mic size={32} />}</div>
          </div>
          <div className="connection-state" aria-live="polite">
            <span className={`status-dot ${active ? "online" : sessionState === "error" ? "failed" : ""}`} />
            <span>{stateLabels[sessionState]}</span>
          </div>
          <p className="call-hint">{active ? "Speak naturally in Hindi, English, or Hinglish." : sessionState === "requesting-mic" ? "Allow microphone access in the browser permission prompt." : sessionState === "starting-assistant" ? "Connecting to Azure OpenAI and preparing the greeting." : sessionState === "ended" ? "This conversation has ended. You can start a new one whenever you’re ready." : "Tap below to begin. Your browser will ask for microphone access."}</p>

          {errorText && <p className="error-message" role="alert">{errorText}</p>}

          {panFallbackOpen && active && (
            <form className="pan-fallback-card" onSubmit={(e) => void submitFallbackPan(e)}>
              <p className="pan-fallback-title">Secure PAN Link (WhatsApp / SMS Fallback)</p>
              <div className="pan-fallback-row">
                <input
                  type="text"
                  maxLength={10}
                  value={panInput}
                  onChange={(e) => setPanInput(e.target.value.toUpperCase())}
                  placeholder="e.g. DJIPT4444M"
                  aria-label="Enter 10-character PAN number"
                  required
                />
                <button type="submit" disabled={panSubmitting}>
                  {panSubmitting ? "Verifying…" : "Submit PAN"}
                </button>
              </div>
              {panSubmitError && <span className="pan-fallback-error">{panSubmitError}</span>}
            </form>
          )}

          <div className="call-actions">
            {active ? (
              <>
                <button className={`control-button ${muted ? "muted" : ""}`} onClick={toggleMute} aria-label={muted ? "Unmute microphone" : "Mute microphone"}>
                  {muted ? <MicOff size={20} /> : <Mic size={20} />}
                </button>
                <button className="hangup-button" onClick={() => disconnect()}><Phone size={19} /> End conversation</button>
              </>
            ) : (
              <button className="start-button" disabled={busy} onClick={() => void connect()}>
                {busy ? <LoaderCircle className="spinner" size={19} /> : <Phone size={19} />}
                {busy ? "Connecting" : "Start conversation"}
              </button>
            )}
          </div>
          <p className="privacy-copy">Microphone audio is processed by Azure Speech; transcripts are sent to Azure OpenAI. Service keys stay on the server.</p>
        </section>

        <section className="transcript-card" aria-label="Conversation transcript">
          <div className="transcript-heading"><div><span className="section-label">LIVE NOTES</span><h2>Conversation</h2></div><div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
            {lastAsrConfidence !== null && (
              <span className="asr-pill" title="Latest Azure Speech ASR confidence">
                ASR {Math.round(lastAsrConfidence * 100)}%
              </span>
            )}
            <span className="live-pill"><span /> LIVE</span>
          </div></div>
          <div className="transcript-content" aria-live="polite" aria-relevant="additions">
            {messages.length === 0 ? (
              <div className="empty-transcript"><span className="empty-icon"><Volume2 size={19} /></span><p>Your conversation will appear here</p><span>Start speaking whenever you’re ready.</span></div>
            ) : messages.map((message) => (
              <article className={`message ${message.speaker === "You" ? "from-user" : "from-assistant"}`} key={message.id}>
                <div className="message-meta">
                  <span>{message.speaker}</span>
                  {message.speaker === "You" && typeof message.asrConfidence === "number" && (
                    <span
                      className={`asr-badge ${
                        message.asrConfidence >= 0.8
                          ? "asr-high"
                          : message.asrConfidence >= 0.6
                          ? "asr-medium"
                          : "asr-low"
                      }`}
                    >
                      ASR {Math.round(message.asrConfidence * 100)}%
                    </span>
                  )}
                </div>
                <p>{message.text}</p>
              </article>
            ))}
          </div>
          <div className="transcript-footer">Transcript is shown for convenience and may not be exact.</div>
        </section>
      </section>
      <footer className="footer"><span>© Bajaj Markets</span><span>For information only · Subject to eligibility and applicable terms</span></footer>
    </main>
  );
}
