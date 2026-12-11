"""
NEXORA TTS Engine
=================
Text-to-speech engine with streaming synthesis.

Uses Kokoro-82M via kokoro-onnx (Python 3.9-3.13+ CPU/ONNX) with fallback to
PyTorch kokoro.KPipeline and offline pyttsx3 (Windows SAPI5).
Features:
- Sentence-chunked streaming for low time-to-first-audio (<300ms)
- Audio queue management for real-time playback
- Voice selection and speed control
- Pause/resume/stop functionality
"""

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# TTS engine imports
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

# Kokoro ONNX imports (preferred lightweight CPU backend, Python 3.9-3.13+)
try:
    from kokoro_onnx import Kokoro as KokoroONNX
    KOKORO_ONNX_AVAILABLE = True
except ImportError:
    KokoroONNX = None
    KOKORO_ONNX_AVAILABLE = False

# Legacy PyTorch Kokoro TTS imports (optional, Python 3.9-3.12)
try:
    import kokoro
    KOKORO_PYTORCH_AVAILABLE = True
except ImportError:
    KOKORO_PYTORCH_AVAILABLE = False

try:
    from kokoro import KPipeline
    KPIPELINE_AVAILABLE = True
except ImportError:
    KPIPELINE_AVAILABLE = False

KOKORO_AVAILABLE = KOKORO_ONNX_AVAILABLE or KOKORO_PYTORCH_AVAILABLE

# TTS configuration
DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 1.0
DEFAULT_SAMPLE_RATE = 24000  # Kokoro outputs 24kHz, pyttsx3 varies
DEFAULT_MODEL_PATH = "weights/kokoro/kokoro-v1.0.int8.onnx"
DEFAULT_VOICES_PATH = "weights/kokoro/voices-v1.0.bin"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TTSChunk:
    """A chunk of synthesized audio."""
    audio: np.ndarray
    text: str
    duration_ms: float
    sample_rate: int
    is_final: bool = False


class TTSEngine:
    """
    TTS engine with streaming synthesis.

    Uses kokoro-onnx (Kokoro-82M INT8/FP32 ONNX) first, falling back to
    PyTorch KPipeline and pyttsx3 when ONNX weights or dependencies are absent.
    """

    def __init__(
        self,
        voice: Optional[str] = None,
        speed: float = DEFAULT_SPEED,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        lang_code: str = "a",
        model_path: Optional[str] = None,
        voices_path: Optional[str] = None,
    ):
        """
        Initialize the TTS engine.

        Args:
            voice: Voice name (Kokoro voice or pyttsx3 voice ID)
            speed: Speech speed multiplier (1.0 = normal)
            sample_rate: Output sample rate
            lang_code: Language code ('a' = American English, 'b' = British English, or espeak code)
            model_path: Path to Kokoro ONNX model (.onnx)
            voices_path: Path to Kokoro voices bundle (.bin)
        """
        cfg_voice = DEFAULT_VOICE
        cfg_model = DEFAULT_MODEL_PATH
        cfg_voices = DEFAULT_VOICES_PATH
        try:
            from backend.config import settings
            cfg_voice = settings.kokoro_voice or DEFAULT_VOICE
            cfg_model = settings.kokoro_model_path or DEFAULT_MODEL_PATH
            cfg_voices = settings.kokoro_voices_path or DEFAULT_VOICES_PATH
        except Exception:
            pass

        self.voice = voice or cfg_voice
        self.speed = speed
        self.sample_rate = sample_rate
        self.lang_code = lang_code
        self.model_path = model_path or cfg_model
        self.voices_path = voices_path or cfg_voices

        self._engine = None
        self._pipeline = None
        self._onnx_kokoro = None
        self._initialized = False
        
        # Playback state
        self._playing = False
        self._stopped = False
        self._paused = False
        self._current_text = ""
        
        # Audio output queue
        self._output_queue: Optional[queue.Queue] = None
        self.stream_sample_rate: Optional[int] = 16000
        self.direct_playback: bool = False
        
        # Threading
        self._synthesis_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._on_playback_complete: Optional[Any] = None

    def set_on_complete(self, callback: Optional[Any]) -> None:
        """Register an optional callback invoked when background playback finishes or stops."""
        self._on_playback_complete = callback

    @staticmethod
    def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
        """Resample 1D float32 audio array from src_sr to dst_sr."""
        if src_sr == dst_sr or len(audio) == 0:
            return audio.astype(np.float32)
        ratio = dst_sr / float(src_sr)
        out_len = max(1, int(round(len(audio) * ratio)))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)

    def synthesize_wav_bytes(self, text: str) -> bytes:
        """Synthesize full text into an in-memory WAV file (bytes)."""
        import io
        import wave
        chunks: List[np.ndarray] = []
        out_sr = self.sample_rate
        for chunk in self.synthesize(text):
            if len(chunk.audio) > 0:
                chunks.append(chunk.audio.astype(np.float32))
                out_sr = chunk.sample_rate
        if not chunks:
            return b""
        pcm = np.concatenate(chunks)
        pcm_int16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(out_sr))
            wf.writeframes(pcm_int16.tobytes())
        return buf.getvalue()

    @staticmethod
    def _resolve_asset_path(raw_path: str) -> Path:
        """Resolve a model or voices path relative to CWD or project root."""
        p = Path(raw_path)
        if p.exists():
            return p
        candidate = _PROJECT_ROOT / raw_path
        if candidate.exists():
            return candidate
        return p

    def _kokoro_onnx_weights_ready(self) -> bool:
        """Return True if kokoro-onnx is installed and both model and voice files exist."""
        if not KOKORO_ONNX_AVAILABLE or KokoroONNX is None:
            return False
        return (
            self._resolve_asset_path(self.model_path).exists()
            and self._resolve_asset_path(self.voices_path).exists()
        )

    def _resolve_onnx_lang(self, voice_name: str) -> str:
        """Map Kokoro lang_code / voice prefix to a kokoro-onnx espeak language code."""
        lc = (self.lang_code or "a").strip().lower()
        if lc in {"en-us", "en-gb", "es", "fr-fr", "hi", "it", "ja", "pt-br"}:
            return lc
        if lc == "b" or voice_name.startswith(("bf_", "bm_")):
            return "en-gb"
        if voice_name.startswith(("ef_", "em_")):
            return "es"
        if voice_name.startswith(("ff_", "fm_")):
            return "fr-fr"
        if voice_name.startswith(("hf_", "hm_")):
            return "hi"
        if voice_name.startswith(("if_", "im_")):
            return "it"
        if voice_name.startswith(("jf_", "jm_")):
            return "ja"
        if voice_name.startswith(("pf_", "pm_")):
            return "pt-br"
        return "en-us"

    def list_voices(self) -> List[Dict[str, str]]:
        """List available voices from Kokoro ONNX, Kokoro PyTorch, or pyttsx3."""
        self._lazy_init()
        voices: List[Dict[str, str]] = []
        if self._onnx_kokoro is not None:
            try:
                for v in self._onnx_kokoro.get_voices():
                    voices.append({"id": v, "name": v, "engine": "kokoro-onnx"})
            except Exception:
                pass
        elif self._pipeline is not None:
            for v in ("af_heart", "af_bella", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george"):
                voices.append({"id": v, "name": v, "engine": "kokoro"})
        if self._engine is not None:
            try:
                for v in self._engine.getProperty("voices") or []:
                    voices.append({"id": str(v.id), "name": str(getattr(v, "name", v.id)), "engine": "pyttsx3"})
            except Exception:
                pass
        return voices

    def set_voice(self, voice: Optional[str] = None, speed: Optional[float] = None) -> None:
        """Update active TTS voice and speed."""
        if voice:
            self.voice = voice
            if self._engine is not None:
                try:
                    self._engine.setProperty("voice", voice)
                except Exception:
                    pass
        if speed is not None:
            self.speed = max(0.5, min(2.0, float(speed)))
            if self._engine is not None:
                try:
                    self._engine.setProperty("rate", int(150 * self.speed))
                except Exception:
                    pass
    
    def _lazy_init(self):
        """Lazy load the TTS engine."""
        if self._initialized:
            return

        # 1. Try kokoro-onnx first (fast CPU/ONNX Kokoro-82M, Python 3.9-3.13+)
        if KOKORO_ONNX_AVAILABLE and KokoroONNX is not None:
            m_path = self._resolve_asset_path(self.model_path)
            v_path = self._resolve_asset_path(self.voices_path)
            if m_path.exists() and v_path.exists():
                try:
                    self._onnx_kokoro = KokoroONNX(str(m_path), str(v_path))
                    available_voices = set(self._onnx_kokoro.get_voices())
                    if available_voices and self.voice not in available_voices:
                        fallback = DEFAULT_VOICE if DEFAULT_VOICE in available_voices else sorted(available_voices)[0]
                        logger.warning(f"Voice '{self.voice}' not found in Kokoro ONNX; using '{fallback}'")
                        self.voice = fallback
                    self._initialized = True
                    logger.info(
                        f"Kokoro ONNX TTS loaded ({m_path.name}, voice: {self.voice}, voices: {len(available_voices)})"
                    )
                    return
                except Exception as e:
                    logger.warning(f"Kokoro ONNX init failed ({e}); trying fallback TTS")
                    self._onnx_kokoro = None
            else:
                logger.warning(
                    f"Kokoro ONNX model/voices missing ({m_path}, {v_path}); trying fallback TTS"
                )

        # 2. Try legacy PyTorch Kokoro
        if KPIPELINE_AVAILABLE:
            try:
                self._pipeline = KPipeline(lang_code=self.lang_code)
                self._initialized = True
                logger.info(f"Kokoro TTS pipeline loaded (voice: {self.voice}, lang: {self.lang_code})")
                return
            except Exception as e:
                logger.warning(f"Kokoro init failed: {e}")
        
        # 3. Fall back to pyttsx3
        if PYTTSX3_AVAILABLE:
            try:
                self._engine = pyttsx3.init()
                # Set voice if available
                voices = self._engine.getProperty('voices')
                if voices:
                    # Use first voice as default
                    self._engine.setProperty('voice', voices[0].id)
                self._engine.setProperty('rate', int(150 * self.speed))
                self._initialized = True
                logger.info(f"pyttsx3 TTS engine loaded (speed: {self.speed})")
                return
            except Exception as e:
                logger.warning(f"pyttsx3 init failed: {e}")
        
        self._initialized = True
        logger.warning("No TTS engine available")
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences for streaming synthesis.
        
        Args:
            text: Input text
        
        Returns:
            List of sentence strings
        """
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if s.strip()]
    
    def synthesize(self, text: str) -> Generator[TTSChunk, None, None]:
        """
        Synthesize text into audio chunks (generator).
        
        Yields TTSChunk objects as audio is synthesized.
        
        Args:
            text: Text to synthesize
        
        Yields:
            TTSChunk with audio data
        """
        self._lazy_init()

        if self._onnx_kokoro is not None:
            # Kokoro ONNX sentence-chunked synthesis
            sentences = self._split_into_sentences(text) or ([text.strip()] if text.strip() else [])
            try:
                available_voices = set(self._onnx_kokoro.get_voices())
            except Exception:
                available_voices = set()
            voice_id = (
                self.voice
                if (not available_voices or self.voice in available_voices)
                else (DEFAULT_VOICE if DEFAULT_VOICE in available_voices else sorted(available_voices)[0])
            )
            lang = self._resolve_onnx_lang(voice_id)
            speed = max(0.5, min(2.0, float(self.speed)))

            for i, sentence in enumerate(sentences):
                if self._stopped:
                    break
                if not any(ch.isalnum() for ch in sentence):
                    continue

                try:
                    start_time = time.time()
                    with self._lock:
                        audio, sr = self._onnx_kokoro.create(
                            sentence,
                            voice=voice_id,
                            speed=speed,
                            lang=lang,
                        )
                    audio_data = np.asarray(audio, dtype=np.float32).reshape(-1)
                    duration_ms = (time.time() - start_time) * 1000
                    yield TTSChunk(
                        audio=audio_data,
                        text=sentence,
                        duration_ms=duration_ms,
                        sample_rate=int(sr),
                        is_final=(i == len(sentences) - 1),
                    )
                except Exception as e:
                    logger.warning(f"Kokoro ONNX synthesis error for sentence '{sentence[:50]}': {e}")
                    continue

        elif self._pipeline is not None:
            # Kokoro synthesis
            sentences = self._split_into_sentences(text)
            
            for i, sentence in enumerate(sentences):
                if self._stopped:
                    break
                
                try:
                    start_time = time.time()
                    generator = self._pipeline(sentence, voice=self.voice, speed=self.speed)
                    
                    for gs, ps, audio in generator:
                        if self._stopped:
                            break
                        
                        if isinstance(audio, np.ndarray):
                            audio_data = audio
                        else:
                            audio_data = np.array(audio, dtype=np.float32)
                        
                        duration_ms = (time.time() - start_time) * 1000
                        is_final = (i == len(sentences) - 1)
                        
                        yield TTSChunk(
                            audio=audio_data,
                            text=sentence,
                            duration_ms=duration_ms,
                            sample_rate=self.sample_rate,
                            is_final=is_final,
                        )
                except Exception as e:
                    print(f"TTS synthesis error for sentence '{sentence[:50]}': {e}")
                    continue
        
        elif self._engine is not None:
            # pyttsx3 synthesis (blocking, chunked by sentence, COM-safe on Windows threads)
            sentences = self._split_into_sentences(text)
            pythoncom = None
            co_initialized = False
            try:
                import pythoncom as _pythoncom
                pythoncom = _pythoncom
                pythoncom.CoInitialize()
                co_initialized = True
            except Exception:
                pass

            try:
                for i, sentence in enumerate(sentences):
                    if self._stopped:
                        break

                    try:
                        start_time = time.time()
                        import tempfile
                        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                            temp_path = f.name

                        with self._lock:
                            self._engine.save_to_file(sentence, temp_path)
                            self._engine.runAndWait()

                        try:
                            import wave
                            with wave.open(temp_path, 'rb') as wf:
                                frames = wf.readframes(wf.getnframes())
                                audio_data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                                actual_sr = wf.getframerate()

                            duration_ms = (time.time() - start_time) * 1000
                            is_final = (i == len(sentences) - 1)

                            yield TTSChunk(
                                audio=audio_data,
                                text=sentence,
                                duration_ms=duration_ms,
                                sample_rate=actual_sr,
                                is_final=is_final,
                            )
                        except Exception as e:
                            print(f"Failed to read audio file: {e}")
                        finally:
                            try:
                                os.remove(temp_path)
                            except Exception:
                                pass

                    except Exception as e:
                        print(f"TTS synthesis error for sentence '{sentence[:50]}': {e}")
                        continue
            finally:
                if co_initialized and pythoncom is not None:
                    try:
                        pythoncom.CoUninitialize()
                    except Exception:
                        pass
        else:
            # No TTS engine available
            yield TTSChunk(
                audio=np.zeros(0, dtype=np.float32),
                text=text,
                duration_ms=0,
                sample_rate=self.sample_rate,
                is_final=True,
            )
    
    def speak(self, text: str, blocking: bool = False) -> None:
        """
        Speak text (non-blocking by default).
        
        Args:
            text: Text to speak
            blocking: Whether to block until synthesis is complete
        """
        self._stopped = False
        self._paused = False
        self._current_text = text
        
        if blocking:
            for chunk in self.synthesize(text):
                if self._stopped:
                    break
                if len(chunk.audio) == 0:
                    continue
                if self.direct_playback and self._output_queue is None:
                    try:
                        import sounddevice as sd
                        sd.play(chunk.audio.astype(np.float32), samplerate=chunk.sample_rate)
                        sd.wait()
                    except Exception as e:
                        logger.warning(f"Direct TTS playback failed: {e}")
                elif self._output_queue is not None:
                    audio_out = (
                        self._resample(chunk.audio, chunk.sample_rate, self.stream_sample_rate)
                        if self.stream_sample_rate
                        else chunk.audio.astype(np.float32)
                    )
                    self._output_queue.put(audio_out.tobytes())
        else:
            self._synthesis_thread = threading.Thread(
                target=self._synthesize_background,
                args=(text,),
                daemon=True,
            )
            self._synthesis_thread.start()
    
    def _synthesize_background(self, text: str):
        """Background synthesis thread."""
        self._playing = True
        try:
            for chunk in self.synthesize(text):
                if self._stopped:
                    break

                if self._paused:
                    while self._paused and not self._stopped:
                        time.sleep(0.1)

                if len(chunk.audio) == 0:
                    continue

                if self.direct_playback:
                    try:
                        import sounddevice as sd
                        sd.play(chunk.audio.astype(np.float32), samplerate=chunk.sample_rate)
                        sd.wait()
                    except Exception as e:
                        print(f"Direct TTS playback failed: {e}")
                elif self._output_queue is not None:
                    audio_out = (
                        self._resample(chunk.audio, chunk.sample_rate, self.stream_sample_rate)
                        if self.stream_sample_rate
                        else chunk.audio.astype(np.float32)
                    )
                    try:
                        self._output_queue.put_nowait(audio_out.tobytes())
                    except queue.Full:
                        pass
        finally:
            self._playing = False
            if self._on_playback_complete is not None:
                try:
                    self._on_playback_complete()
                except Exception:
                    pass
    
    def stop(self):
        """Stop current synthesis/playback."""
        self._stopped = True
        self._playing = False
        self._paused = False
        if self.direct_playback:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
    
    def pause(self):
        """Pause playback."""
        self._paused = True
    
    def resume(self):
        """Resume playback."""
        self._paused = False
    
    def is_playing(self) -> bool:
        """Check if TTS is currently playing."""
        return self._playing
    
    def set_output_queue(self, output_queue: queue.Queue):
        """Set the audio output queue for playback."""
        self._output_queue = output_queue
    
    def get_time_to_first_audio_ms(self, text: str) -> float:
        """
        Estimate time to first audio for a given text.
        
        Args:
            text: Text to synthesize
        
        Returns:
            Estimated time in milliseconds
        """
        sentences = self._split_into_sentences(text)
        if not sentences:
            return 0.0
        
        first_sentence = sentences[0]
        words = len(first_sentence.split())
        # pyttsx3 typically takes ~200-500ms for first chunk
        return 200 + words * 15
    
    def get_voice_info(self) -> Dict[str, Any]:
        """Get information about the current voice."""
        onnx_ready = self._kokoro_onnx_weights_ready()
        if self._onnx_kokoro is not None:
            engine_name = 'kokoro-onnx'
        elif self._pipeline is not None:
            engine_name = 'kokoro'
        elif self._engine is not None:
            engine_name = 'pyttsx3'
        else:
            engine_name = 'none'
        return {
            'voice': self.voice,
            'speed': self.speed,
            'sample_rate': self.sample_rate,
            'lang_code': self.lang_code,
            'kokoro_onnx_available': onnx_ready,
            'kokoro_available': bool(self._onnx_kokoro is not None or self._pipeline is not None or onnx_ready or KPIPELINE_AVAILABLE),
            'pyttsx3_available': PYTTSX3_AVAILABLE,
            'engine': engine_name,
        }


class TTSStreamer:
    """
    High-level TTS streamer with queue management.
    
    Manages the TTS engine and audio output queue for real-time streaming.
    """
    
    def __init__(
        self,
        voice: Optional[str] = None,
        speed: float = DEFAULT_SPEED,
        output_queue: Optional[queue.Queue] = None,
    ):
        self.engine = TTSEngine(voice=voice, speed=speed)
        
        if output_queue is None:
            output_queue = queue.Queue(maxsize=100)
        self.output_queue = output_queue
        self.engine.set_output_queue(output_queue)
    
    def speak(self, text: str, blocking: bool = False) -> None:
        """Speak text."""
        self.engine.speak(text, blocking=blocking)
    
    def stop(self):
        """Stop speaking."""
        self.engine.stop()
    
    def pause(self):
        """Pause speaking."""
        self.engine.pause()
    
    def resume(self):
        """Resume speaking."""
        self.engine.resume()
    
    def is_playing(self) -> bool:
        """Check if speaking."""
        return self.engine.is_playing()
    
    def get_queue(self) -> queue.Queue:
        """Get the audio output queue."""
        return self.output_queue
    
    def clear_queue(self):
        """Clear the audio output queue."""
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                break


if __name__ == "__main__":
    print("TTS Engine - Quick Test")
    
    engine = TTSEngine(voice="af_heart", speed=1.0)
    print(f"Voice: {engine.voice}")
    print(f"Available: {engine.get_voice_info()}")
    
    # Test sentence splitting
    text = "Hello world. This is a test. How are you?"
    sentences = engine._split_into_sentences(text)
    print(f"Sentences: {sentences}")
    
    # Test time to first audio estimate
    ttf = engine.get_time_to_first_audio_ms(text)
    print(f"Estimated time to first audio: {ttf:.1f}ms")
    
    print("Done!")
