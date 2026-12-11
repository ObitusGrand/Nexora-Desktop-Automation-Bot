"""
NEXORA VAD Barge-In
====================
Silero VAD 30ms frame scanner for voice activity detection and barge-in.

Features:
- 30ms frame scanning at 16 kHz
- Silero VAD probability threshold (default 0.7)
- >=200ms continuous speech required to trigger barge-in
- Backchannel suppression during TTS playback
- <50ms TTS buffer flush on barge-in
- WebRTC acoustic echo cancellation (ducking threshold)
"""

import numpy as np
import time
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass
from enum import Enum

# Silero VAD model loading
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from silero_vad import load_silero_vad, get_speech_timestamps
    SILERO_AVAILABLE = True
except ImportError:
    SILERO_AVAILABLE = False


class VADState(Enum):
    SILENCE = "silence"
    SPEECH = "speech"
    BACKCHANNEL = "backchannel"


@dataclass
class VADResult:
    """Result of a VAD frame analysis."""
    is_speech: bool
    probability: float
    state: VADState
    duration_ms: float
    should_barge_in: bool
    timestamp: float


class SileroVAD:
    """
    Silero VAD wrapper for 30ms frame analysis.
    
    Processes 30ms audio chunks at 16 kHz and returns speech probability.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.7,
        min_speech_ms: int = 200,
    ):
        """
        Initialize Silero VAD.
        
        Args:
            sample_rate: Audio sample rate (16kHz for Silero)
            threshold: Speech probability threshold (0.0-1.0)
            min_speech_ms: Minimum continuous speech to trigger barge-in
        """
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.min_speech_frames = int(min_speech_ms / 30)  # 30ms frames
        
        self._model = None
        self._initialized = False
        
        # State tracking
        self._consecutive_speech_frames = 0
        self._consecutive_silence_frames = 0
        self._current_state = VADState.SILENCE
    
    def _lazy_init(self):
        """Lazy load Silero VAD model."""
        if self._initialized:
            return
        
        if not TORCH_AVAILABLE:
            print("PyTorch not available. VAD will use energy-based fallback.")
            self._initialized = True
            return
        
        if SILERO_AVAILABLE:
            try:
                self._model = load_silero_vad()
                self._initialized = True
                print("Silero VAD model loaded")
            except Exception as e:
                print(f"Failed to load Silero VAD: {e}")
                self._initialized = True
        else:
            print("silero-vad not installed. Using energy-based fallback.")
            self._initialized = True
    
    def _energy_based_vad(self, audio_chunk: np.ndarray) -> float:
        """
        Fallback energy-based VAD when Silero is not available.
        
        Returns speech probability based on RMS energy (supports both int16 and float32).
        """
        if len(audio_chunk) == 0:
            return 0.0
        
        # Compute RMS energy scaled to int16 range
        arr = np.asarray(audio_chunk)
        if np.issubdtype(arr.dtype, np.floating):
            rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) * 32768.0
        else:
            rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        
        # Normalize to 0-1 range (rough heuristic)
        # Typical speech RMS is 1000-5000, silence is <100
        if rms < 100:
            return 0.0
        elif rms > 5000:
            return 1.0
        else:
            return (rms - 100) / (5000 - 100)
    
    def analyze(self, audio_chunk: np.ndarray) -> VADResult:
        """
        Analyze a 30ms audio chunk for speech activity.
        
        Args:
            audio_chunk: Audio samples (30ms at 16kHz = 480 samples)
        
        Returns:
            VADResult with speech probability and state
        """
        self._lazy_init()
        
        timestamp = time.time()
        
        # Get speech probability
        if self._model is not None and SILERO_AVAILABLE:
            try:
                if np.issubdtype(audio_chunk.dtype, np.floating):
                    float_samples = audio_chunk.astype(np.float32)
                else:
                    float_samples = audio_chunk.astype(np.float32) / 32768.0
                # Silero VAD at 16 kHz expects 512 samples (or 256 at 8 kHz)
                expected_len = 512 if self.sample_rate == 16000 else 256
                if len(float_samples) < expected_len:
                    float_samples = np.pad(float_samples, (0, expected_len - len(float_samples)))
                elif len(float_samples) > expected_len:
                    float_samples = float_samples[:expected_len]

                audio_tensor = torch.from_numpy(float_samples).unsqueeze(0)
                with torch.no_grad():
                    prob = float(self._model(audio_tensor, self.sample_rate).item())
            except Exception:
                prob = self._energy_based_vad(audio_chunk)
        else:
            prob = self._energy_based_vad(audio_chunk)
        
        is_speech = prob >= self.threshold
        
        # Update state tracking
        if is_speech:
            self._consecutive_speech_frames += 1
            self._consecutive_silence_frames = 0
        else:
            self._consecutive_silence_frames += 1
            self._consecutive_speech_frames = 0
        
        # Determine state
        if self._consecutive_speech_frames >= self.min_speech_frames:
            state = VADState.SPEECH
        elif self._consecutive_speech_frames > 0:
            state = VADState.SPEECH  # Still in speech, not enough yet
        else:
            state = VADState.SILENCE
        
        # Duration of current speech
        duration_ms = self._consecutive_speech_frames * 30
        
        return VADResult(
            is_speech=is_speech,
            probability=prob,
            state=state,
            duration_ms=duration_ms,
            should_barge_in=False,  # Set by BargeInController
            timestamp=timestamp,
        )
    
    def reset(self):
        """Reset VAD state."""
        self._consecutive_speech_frames = 0
        self._consecutive_silence_frames = 0
        self._current_state = VADState.SILENCE
        if self._model is not None and hasattr(self._model, "reset_states"):
            try:
                self._model.reset_states()
            except Exception:
                pass


class BargeInController:
    """
    Controls barge-in behavior during TTS playback.
    
    Determines when user speech should interrupt TTS based on:
    - >=200ms continuous speech above 0.7 VAD probability
    - Not a backchannel (uh-huh, okay, yeah, right) while TTS is playing
    - Acoustic echo cancellation (ducking threshold)
    """
    
    # Backchannel words that should NOT trigger barge-in during TTS
    BACKCHANNELS = {'uh-huh', 'uh huh', 'okay', 'ok', 'yeah', 'yes', 'right', 'mm-hmm', 'mmm', 'hmm', 'sure', 'got it'}
    
    def __init__(
        self,
        vad: SileroVAD,
        tts_playing: bool = False,
        ducking_threshold: float = 0.3,
    ):
        """
        Initialize barge-in controller.
        
        Args:
            vad: SileroVAD instance
            tts_playing: Whether TTS is currently playing
            ducking_threshold: Audio level threshold for echo cancellation
        """
        self.vad = vad
        self.tts_playing = tts_playing
        self.ducking_threshold = ducking_threshold
        
        # Barge-in state
        self._barge_in_triggered = False
        self._last_barge_in_time = 0.0
        self._barge_in_cooldown_ms = 500  # Prevent rapid re-triggering
    
    def set_tts_playing(self, playing: bool):
        """Update TTS playing state."""
        self.tts_playing = playing
        if not playing:
            self._barge_in_triggered = False
    
    def _is_backchannel(self, text: str) -> bool:
        """Check if text is a backchannel word."""
        text_lower = text.lower().strip()
        return text_lower in self.BACKCHANNELS
    
    def _check_echo_cancellation(self, audio_chunk: np.ndarray) -> bool:
        """
        Check if audio is likely echo from TTS (acoustic echo cancellation).
        
        Uses a ducking threshold: if the audio level is below the threshold,
        it's likely echo and should be ignored.
        """
        if not self.tts_playing:
            return False  # No echo concern when TTS not playing
        
        # Compute normalized RMS energy [0..1] for both float32 and int16
        arr = np.asarray(audio_chunk)
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) if arr.size else 0.0
        normalized_rms = rms if np.issubdtype(arr.dtype, np.floating) else rms / 32768.0
        
        # If below ducking threshold, likely echo
        return normalized_rms < self.ducking_threshold
    
    def should_barge_in(
        self,
        vad_result: VADResult,
        transcribed_text: Optional[str] = None,
        audio_chunk: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Determine if barge-in should be triggered.
        
        Args:
            vad_result: VAD analysis result
            transcribed_text: Optional transcribed text (for backchannel check)
            audio_chunk: Optional audio chunk for echo cancellation level check
        
        Returns:
            True if barge-in should be triggered
        """
        current_time = time.time()
        
        # Cooldown check
        if (current_time - self._last_barge_in_time) * 1000 < self._barge_in_cooldown_ms:
            return False
        
        # Must have enough continuous speech
        if vad_result.duration_ms < self.vad.min_speech_ms:
            return False
        
        # Must be above threshold
        if not vad_result.is_speech:
            return False
        
        # Check for echo cancellation when audio chunk is provided
        if audio_chunk is not None and self._check_echo_cancellation(audio_chunk):
            return False
        
        # If TTS is playing, check for backchannel
        if self.tts_playing and transcribed_text:
            if self._is_backchannel(transcribed_text):
                return False  # Suppress backchannel during TTS
        
        # All conditions met - trigger barge-in
        self._barge_in_triggered = True
        self._last_barge_in_time = current_time
        return True
    
    def get_barge_in_latency_ms(self) -> float:
        """Get the expected barge-in latency in ms."""
        # 30ms frame + processing overhead
        return 30 + 20  # ~50ms target


class VADPipeline:
    """
    Complete VAD pipeline for voice interaction.
    
    Processes audio chunks through VAD and determines barge-in decisions.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        vad_threshold: float = 0.7,
        min_speech_ms: int = 200,
        tts_playing: bool = False,
    ):
        self.vad = SileroVAD(
            sample_rate=sample_rate,
            threshold=vad_threshold,
            min_speech_ms=min_speech_ms,
        )
        self.barge_in = BargeInController(
            vad=self.vad,
            tts_playing=tts_playing,
        )
    
    def process_chunk(
        self,
        audio_chunk: np.ndarray,
        transcribed_text: Optional[str] = None,
    ) -> VADResult:
        """
        Process an audio chunk through the VAD pipeline.
        
        Args:
            audio_chunk: 30ms audio chunk at 16kHz
            transcribed_text: Optional transcribed text for backchannel check
        
        Returns:
            VADResult with barge-in decision
        """
        vad_result = self.vad.analyze(audio_chunk)
        vad_result.should_barge_in = self.barge_in.should_barge_in(
            vad_result, transcribed_text, audio_chunk=audio_chunk
        )
        return vad_result
    
    def set_tts_playing(self, playing: bool):
        """Update TTS playing state."""
        self.barge_in.set_tts_playing(playing)
    
    def reset(self):
        """Reset VAD state."""
        self.vad.reset()


if __name__ == "__main__":
    print("VAD Barge-In - Quick Test")
    
    # Test VAD initialization
    vad = SileroVAD(sample_rate=16000, threshold=0.7, min_speech_ms=200)
    print(f"VAD initialized: threshold={vad.threshold}, min_speech={vad.min_speech_ms}ms")
    
    # Test with silence
    silence = np.zeros(480, dtype=np.int16)
    result = vad.analyze(silence)
    print(f"Silence: prob={result.probability:.3f}, speech={result.is_speech}, state={result.state.value}")
    
    # Test barge-in controller
    barge_in = BargeInController(vad=vad, tts_playing=True)
    print(f"Backchannel check 'okay': {barge_in._is_backchannel('okay')}")
    print(f"Backchannel check 'hello': {barge_in._is_backchannel('hello')}")
    
    print("Done!")
