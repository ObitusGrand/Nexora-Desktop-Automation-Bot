"""
NEXORA TTS Engine
=================
Text-to-speech engine with streaming synthesis.

Uses pyttsx3 for offline TTS (fallback when Kokoro unavailable).
Features:
- Sentence-chunked streaming for low time-to-first-audio (<300ms)
- Audio queue management for real-time playback
- Voice selection and speed control
- Pause/resume/stop functionality
"""

import os
import time
import queue
import threading
from typing import Optional, List, Generator, Dict, Any
from dataclasses import dataclass

import numpy as np

# TTS engine imports
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

# Kokoro TTS imports (optional, Python 3.13+ may not support)
try:
    import kokoro
    KOKORO_AVAILABLE = True
except ImportError:
    KOKORO_AVAILABLE = False

try:
    from kokoro import KPipeline
    KPIPELINE_AVAILABLE = True
except ImportError:
    KPIPELINE_AVAILABLE = False


# TTS configuration
DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 1.0
DEFAULT_SAMPLE_RATE = 24000  # Kokoro outputs 24kHz, pyttsx3 varies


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
    
    Uses pyttsx3 for offline synthesis when Kokoro is unavailable.
    Synthesizes text in sentence chunks and streams audio to an output queue
    for real-time playback with low time-to-first-audio.
    """
    
    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
        speed: float = DEFAULT_SPEED,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        lang_code: str = "a",
    ):
        """
        Initialize the TTS engine.
        
        Args:
            voice: Voice name (Kokoro voice or pyttsx3 voice ID)
            speed: Speech speed multiplier (1.0 = normal)
            sample_rate: Output sample rate
            lang_code: Language code ('a' = American English, 'b' = British English)
        """
        self.voice = voice
        self.speed = speed
        self.sample_rate = sample_rate
        self.lang_code = lang_code
        
        self._engine = None
        self._pipeline = None
        self._initialized = False
        
        # Playback state
        self._playing = False
        self._stopped = False
        self._paused = False
        self._current_text = ""
        
        # Audio output queue
        self._output_queue: Optional[queue.Queue] = None
        
        # Threading
        self._synthesis_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
    
    def _lazy_init(self):
        """Lazy load the TTS engine."""
        if self._initialized:
            return
        
        # Try Kokoro first
        if KPIPELINE_AVAILABLE:
            try:
                self._pipeline = KPipeline(lang_code=self.lang_code)
                self._initialized = True
                print(f"Kokoro TTS pipeline loaded (voice: {self.voice}, lang: {self.lang_code})")
                return
            except Exception as e:
                print(f"Kokoro init failed: {e}")
        
        # Fall back to pyttsx3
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
                print(f"pyttsx3 TTS engine loaded (speed: {self.speed})")
                return
            except Exception as e:
                print(f"pyttsx3 init failed: {e}")
        
        self._initialized = True
        print("No TTS engine available")
    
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
        
        if self._pipeline is not None:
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
                if self._output_queue is not None:
                    self._output_queue.put(chunk.audio.tobytes())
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
        
        for chunk in self.synthesize(text):
            if self._stopped:
                break
            
            if self._paused:
                while self._paused and not self._stopped:
                    time.sleep(0.1)
            
            if self._output_queue is not None:
                try:
                    self._output_queue.put_nowait(chunk.audio.tobytes())
                except queue.Full:
                    pass
        
        self._playing = False
    
    def stop(self):
        """Stop current synthesis/playback."""
        self._stopped = True
        self._playing = False
        self._paused = False
    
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
        return {
            'voice': self.voice,
            'speed': self.speed,
            'sample_rate': self.sample_rate,
            'lang_code': self.lang_code,
            'kokoro_available': KOKORO_AVAILABLE,
            'pyttsx3_available': PYTTSX3_AVAILABLE,
            'engine': 'kokoro' if self._pipeline is not None else ('pyttsx3' if self._engine is not None else 'none'),
        }


class TTSStreamer:
    """
    High-level TTS streamer with queue management.
    
    Manages the TTS engine and audio output queue for real-time streaming.
    """
    
    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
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
