"""
NEXORA Full-Duplex Voice Controller
===================================
Unifies AudioStream, Silero VAD + BargeInController, Faster-Whisper STTEngine,
TTSStreamer, and InterruptBus into a coordinated full-duplex voice pipeline.
"""

import asyncio
import inspect
import logging
import queue
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from backend.core.interrupt_bus import InterruptBus, InterruptSource
from backend.voice.audio_stream import AudioStream, SOUNDDEVICE_AVAILABLE
from backend.voice.stt_engine import STTEngine, TranscriptionResult
from backend.voice.tts_engine import TTSStreamer
from backend.voice.vad_bargein import VADPipeline, VADResult

logger = logging.getLogger(__name__)


class VoiceController:
    """
    Coordinates full-duplex voice input/output with <50ms barge-in flush,
    filler stripping, and backchannel suppression.
    """

    def __init__(
        self,
        interrupt_bus: Optional[InterruptBus] = None,
        vad_pipeline: Optional[VADPipeline] = None,
        stt_engine: Optional[STTEngine] = None,
        tts_streamer: Optional[TTSStreamer] = None,
        audio_stream: Optional[AudioStream] = None,
        on_command: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        sample_rate: int = 16000,
        silence_finalize_ms: int = 450,
    ):
        self.interrupt_bus = interrupt_bus
        self.vad = vad_pipeline or VADPipeline(sample_rate=sample_rate)
        self.stt = stt_engine or STTEngine()
        self.tts = tts_streamer or TTSStreamer()
        self.audio_stream = audio_stream
        self.on_command = on_command
        self.on_event = on_event
        self.sample_rate = sample_rate
        self.silence_finalize_ms = silence_finalize_ms

        self._running = False
        self._listen_task: Optional[asyncio.Task] = None
        self._speech_buffer: List[np.ndarray] = []
        self._silence_ms = 0
        self._in_speech = False
        self._barge_in_count = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_speaking(self) -> bool:
        return self.tts.is_playing()

    async def _emit(self, event_type: str, **payload: Any) -> None:
        if not self.on_event:
            return
        event = {"type": event_type, "timestamp": time.time(), **payload}
        try:
            res = self.on_event(event)
            if inspect.isawaitable(res):
                await res
        except Exception as e:
            logger.debug(f"Voice event callback error: {e}")

    async def start(self) -> bool:
        """Start full-duplex audio I/O and the background VAD listening loop."""
        if self._running:
            return True
        if not SOUNDDEVICE_AVAILABLE:
            logger.warning("sounddevice not installed; voice hardware streaming unavailable")
            return False

        if self.audio_stream is None:
            self.audio_stream = AudioStream(sample_rate=self.sample_rate, block_ms=30)

        input_q: queue.Queue = queue.Queue()
        await self.audio_stream.start(input_q, self.tts.get_queue())
        self._running = True
        self._listen_task = asyncio.create_task(self._listen_loop())
        await self._emit("voice_status", status="listening")
        logger.info("VoiceController started")
        return True

    async def stop(self) -> None:
        """Stop listening loop, TTS playback, and audio streams."""
        self._running = False
        self.tts.stop()
        self.tts.clear_queue()
        self.vad.set_tts_playing(False)

        if self._listen_task is not None:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
            self._listen_task = None

        if self.audio_stream is not None:
            await self.audio_stream.stop()

        await self._emit("voice_status", status="stopped")
        logger.info("VoiceController stopped")

    async def _listen_loop(self) -> None:
        """Continuously read 30ms audio frames from microphone and process them."""
        while self._running and self.audio_stream is not None:
            chunk = await self.audio_stream.read_chunk(timeout=0.1)
            if chunk is None:
                continue
            flat = chunk.reshape(-1)
            await self.process_audio_chunk(flat)

    async def process_audio_chunk(
        self,
        audio_chunk: np.ndarray,
        transcribed_hint: Optional[str] = None,
    ) -> VADResult:
        """
        Process a single 30ms audio frame through VAD, barge-in, and buffering.
        """
        tts_active = self.tts.is_playing()
        self.vad.set_tts_playing(tts_active)

        vad_result = self.vad.process_chunk(audio_chunk, transcribed_text=transcribed_hint)

        # Handle barge-in flush immediately (<50ms target)
        if tts_active and vad_result.should_barge_in:
            barge_start = time.perf_counter()
            self.flush_tts("Voice barge-in detected")
            latency_ms = (time.perf_counter() - barge_start) * 1000
            self._barge_in_count += 1
            await self._emit(
                "voice_bargein",
                latency_ms=latency_ms,
                barge_in_count=self._barge_in_count,
                probability=vad_result.probability,
            )

        # Buffer speech frames and finalize utterance after silence window
        if vad_result.is_speech:
            self._in_speech = True
            self._silence_ms = 0
            self._speech_buffer.append(audio_chunk)
        elif self._in_speech:
            self._silence_ms += 30
            self._speech_buffer.append(audio_chunk)
            if self._silence_ms >= self.silence_finalize_ms:
                await self._finalize_buffered_utterance()

        return vad_result

    def flush_tts(self, reason: str = "Barge-in interrupt") -> float:
        """Immediately stop TTS and flush queued audio frames."""
        t0 = time.perf_counter()
        self.tts.stop()
        self.tts.clear_queue()
        self.vad.set_tts_playing(False)
        if self.interrupt_bus is not None:
            self.interrupt_bus.trigger(InterruptSource.VOICE_BARGEIN, reason)
        return (time.perf_counter() - t0) * 1000

    async def _finalize_buffered_utterance(self) -> Optional[str]:
        """Transcribe accumulated speech frames and dispatch clean command."""
        if not self._speech_buffer:
            self._in_speech = False
            self._silence_ms = 0
            return None

        audio = np.concatenate(self._speech_buffer)
        duration_ms = (len(audio) / max(1, self.sample_rate)) * 1000.0
        self._speech_buffer.clear()
        self._in_speech = False
        self._silence_ms = 0
        self.vad.reset()

        return await self.process_audio_utterance(audio, duration_ms=duration_ms)

    async def process_audio_utterance(
        self,
        audio: np.ndarray,
        duration_ms: Optional[float] = None,
    ) -> Optional[str]:
        """Transcribe an audio utterance, suppress backchannels/fillers, and dispatch command."""
        if duration_ms is None:
            duration_ms = (len(audio) / max(1, self.sample_rate)) * 1000.0

        result: TranscriptionResult = await asyncio.to_thread(
            self.stt.transcribe, audio, self.sample_rate
        )
        return await self.process_transcript(
            result.raw_text or result.text,
            duration_ms=duration_ms,
            confidence=result.confidence,
        )

    async def process_transcript(
        self,
        raw_text: str,
        duration_ms: float = 1000.0,
        confidence: float = 1.0,
    ) -> Optional[str]:
        """
        Clean a transcript (strip fillers, suppress TTS backchannels) and forward to on_command.
        """
        cleaned, filler_count = self.stt._strip_fillers(raw_text or "")
        if not cleaned:
            return None

        if self.stt.is_backchannel_during_tts(cleaned, self.tts.is_playing(), duration_ms):
            logger.debug(f"Suppressed backchannel during TTS: '{cleaned}'")
            await self._emit("voice_backchannel_suppressed", text=cleaned, duration_ms=duration_ms)
            return None

        await self._emit(
            "voice_transcript",
            raw_text=raw_text,
            text=cleaned,
            filler_count=filler_count,
            confidence=confidence,
        )

        if self.on_command is not None:
            res = self.on_command(
                cleaned,
                {
                    "source": "voice",
                    "raw_text": raw_text,
                    "filler_count": filler_count,
                    "confidence": confidence,
                },
            )
            if inspect.isawaitable(res):
                await res

        return cleaned

    def speak(self, text: str, blocking: bool = False) -> None:
        """Speak text through TTSStreamer while tracking playback state for VAD."""
        if not text:
            return
        self.vad.set_tts_playing(True)
        self.tts.speak(text, blocking=blocking)
        if blocking:
            self.vad.set_tts_playing(False)

    def get_status(self) -> Dict[str, Any]:
        """Return voice subsystem health and metrics."""
        return {
            "running": self._running,
            "tts_playing": self.tts.is_playing(),
            "sounddevice_available": SOUNDDEVICE_AVAILABLE,
            "barge_in_count": self._barge_in_count,
            "voice_info": self.tts.engine.get_voice_info(),
        }
