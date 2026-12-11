"""
NEXORA STT Engine
=================
Faster-Whisper transcription with filler and backchannel suppression.

Features:
- Faster-Whisper transcription (small.en or distil-large-v3 INT8)
- Filler stripper: removes isolated hesitation tokens (um, uh, er, ah, hmm, like)
- Backchannel classifier: suppresses barge-in for sub-400ms backchannels during TTS
- Token-level filtering before passing to orchestrator
"""

import re
import time
import numpy as np
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

# Faster-Whisper import
try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False


# Core hesitation tokens that should always be stripped when isolated
CORE_FILLER_TOKENS = {'um', 'uh', 'er', 'ah', 'hmm', 'hm'}

# Contextual filler tokens (stripped at utterance start or alongside other fillers)
CONTEXTUAL_FILLERS = {'like', 'so', 'well', 'basically', 'actually', 'literally'}

# Legacy combined set preserved for backwards compatibility
FILLER_TOKENS = CORE_FILLER_TOKENS | CONTEXTUAL_FILLERS | {'you know', 'i mean'}

# Backchannel words that suppress barge-in during TTS
BACKCHANNELS = {
    'uh-huh', 'uh huh', 'okay', 'ok', 'yeah', 'yes', 'right',
    'mm-hmm', 'mmm', 'hmm', 'sure', 'got it', 'i see',
    'go on', 'continue', 'mhm',
}

# Regex patterns for multi-word filler phrases
FILLER_PATTERNS = [
    r'\b(you know|i mean)\b',
    r'\b(basically|actually|literally)\b',
]


@dataclass
class TranscriptionResult:
    """Result of a transcription."""
    text: str
    raw_text: str
    language: str
    segments: List[Dict[str, Any]]
    duration_ms: float
    is_backchannel: bool
    filler_count: int
    confidence: float


class STTEngine:
    """
    Faster-Whisper speech-to-text engine with filler/backchannel suppression.
    
    Processes audio and returns clean transcripts with hesitation tokens removed.
    """
    
    def __init__(
        self,
        model_size: Optional[str] = None,
        compute_type: Optional[str] = None,
        device: Optional[str] = None,
        language: str = "en",
    ):
        """
        Initialize the STT engine.
        
        Args:
            model_size: Whisper model size (tiny.en, base.en, small.en, medium.en, large-v3, distil-large-v3)
            compute_type: Compute type (float16, int8, int8_float16)
            device: Device to use (auto, cuda, cpu)
            language: Language code (en for English)
        """
        cfg_model = "small.en"
        cfg_compute = "int8"
        cfg_device = "cpu"
        try:
            from backend.config import settings
            cfg_model = settings.whisper_model_size or "small.en"
            if settings.cuda_available:
                cfg_compute = settings.whisper_compute_type or "float16"
                cfg_device = "auto"
            else:
                cfg_compute = "int8"
                cfg_device = "cpu"
        except Exception:
            pass

        self.model_size = model_size or cfg_model
        self.compute_type = compute_type or cfg_compute
        self.device = device or cfg_device
        self.language = language
        
        self._model = None
        self._initialized = False
    
    def _lazy_init(self):
        """Lazy load the Whisper model."""
        if self._initialized:
            return
        
        if not FASTER_WHISPER_AVAILABLE:
            print("Faster-Whisper not installed. Install with: pip install faster-whisper")
            self._initialized = True
            return
        
        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
            self._initialized = True
            print(f"Faster-Whisper model loaded: {self.model_size} ({self.compute_type})")
        except Exception as e:
            if self.compute_type != "int8":
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                    )
                    self.compute_type = "int8"
                    self.device = "cpu"
                    self._initialized = True
                    print(f"Faster-Whisper model loaded with CPU int8 fallback: {self.model_size}")
                    return
                except Exception as fallback_err:
                    print(f"Failed to load Whisper model (and int8 fallback): {fallback_err}")
            else:
                print(f"Failed to load Whisper model: {e}")
            self._initialized = True
    
    @staticmethod
    def _prepare_audio(audio: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Convert raw audio (int16 or float) into normalized contiguous 1D float32 [-1.0, 1.0].
        Strips DC offset and gently boosts quiet microphone signals before Whisper/VAD.
        """
        arr = np.asarray(audio)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32), 0.0

        arr = arr.reshape(-1)
        if np.issubdtype(arr.dtype, np.floating):
            f32 = arr.astype(np.float32)
        else:
            max_val = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 32768.0
            f32 = arr.astype(np.float32) / max(1.0, max_val)

        # Replace NaN/Inf and remove DC bias from soundcard/browser inputs
        f32 = np.nan_to_num(f32, nan=0.0, posinf=1.0, neginf=-1.0)
        if len(f32) > 0:
            f32 = f32 - float(np.mean(f32))

        peak = float(np.max(np.abs(f32))) if len(f32) > 0 else 0.0
        if 0.004 < peak < 0.35:
            gain = min(12.0, 0.5 / peak)
            f32 = f32 * gain

        f32 = np.clip(f32, -1.0, 1.0).astype(np.float32)
        rms = float(np.sqrt(np.mean(f32 ** 2))) if len(f32) > 0 else 0.0
        return np.ascontiguousarray(f32), rms

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> TranscriptionResult:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio samples as numpy array
            sample_rate: Audio sample rate
            beam_size: Beam size for decoding
            vad_filter: Whether to apply VAD filtering
        
        Returns:
            TranscriptionResult with cleaned text
        """
        self._lazy_init()
        
        start_time = time.time()
        
        if self._model is None:
            return TranscriptionResult(
                text="",
                raw_text="",
                language=self.language,
                segments=[],
                duration_ms=(time.time() - start_time) * 1000,
                is_backchannel=False,
                filler_count=0,
                confidence=0.0,
            )
        
        try:
            prepared_audio, rms = self._prepare_audio(audio)
            if len(prepared_audio) == 0:
                return TranscriptionResult(
                    text="",
                    raw_text="",
                    language=self.language,
                    segments=[],
                    duration_ms=(time.time() - start_time) * 1000,
                    is_backchannel=False,
                    filler_count=0,
                    confidence=0.0,
                )

            vad_params = {
                "threshold": 0.35,
                "min_speech_duration_ms": 150,
                "min_silence_duration_ms": 600,
            }
            segments, info = self._model.transcribe(
                prepared_audio,
                beam_size=beam_size,
                language=self.language,
                vad_filter=vad_filter,
                vad_parameters=vad_params,
            )

            def _collect(segs):
                items = []
                txt = ""
                for segment in segs:
                    items.append({
                        'start': segment.start,
                        'end': segment.end,
                        'text': segment.text,
                        'avg_logprob': segment.avg_logprob,
                    })
                    txt += segment.text + " "
                return items, txt.strip()

            segment_list, raw_text = _collect(segments)

            # Retry without Whisper's internal Silero filter when signal clearly contains energy
            if not raw_text and vad_filter and rms > 0.008:
                segments, info = self._model.transcribe(
                    prepared_audio,
                    beam_size=beam_size,
                    language=self.language,
                    vad_filter=False,
                )
                segment_list, raw_text = _collect(segments)
            
            # Strip fillers
            cleaned_text, filler_count = self._strip_fillers(raw_text)
            
            # Check if backchannel
            is_backchannel = self._is_backchannel(cleaned_text)
            
            # Calculate confidence (average of segment logprobs)
            if segment_list:
                avg_logprob = sum(s.get('avg_logprob', 0) for s in segment_list) / len(segment_list)
                confidence = min(1.0, max(0.0, (avg_logprob + 1.0) / 2.0))  # Rough conversion
            else:
                confidence = 0.0
            
            duration_ms = (time.time() - start_time) * 1000
            
            return TranscriptionResult(
                text=cleaned_text,
                raw_text=raw_text,
                language=info.language if info else self.language,
                segments=segment_list,
                duration_ms=duration_ms,
                is_backchannel=is_backchannel,
                filler_count=filler_count,
                confidence=confidence,
            )
            
        except Exception as e:
            print(f"Transcription failed: {e}")
            return TranscriptionResult(
                text="",
                raw_text="",
                language=self.language,
                segments=[],
                duration_ms=(time.time() - start_time) * 1000,
                is_backchannel=False,
                filler_count=0,
                confidence=0.0,
            )
    
    def _strip_fillers(self, text: str) -> tuple:
        """
        Strip filler words from text without breaking legitimate commands like
        'click the like button'.
        """
        filler_count = 0
        cleaned_text = text

        # Multi-word / discourse phrase filtering first
        for pattern in FILLER_PATTERNS:
            matches = re.findall(pattern, cleaned_text, flags=re.IGNORECASE)
            filler_count += len(matches)
            cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE)

        words = cleaned_text.split()
        cleaned_words = []
        at_start = True

        for idx, word in enumerate(words):
            word_lower = word.lower().strip('.,!?;:')
            if word_lower in CORE_FILLER_TOKENS:
                filler_count += 1
                continue
            if word_lower in {'like', 'so', 'well'}:
                # Strip only at utterance start or immediately after/before another filler
                next_lower = words[idx + 1].lower().strip('.,!?;:') if idx + 1 < len(words) else ''
                if at_start or word.endswith(',') or next_lower in CORE_FILLER_TOKENS:
                    filler_count += 1
                    continue
            at_start = False
            cleaned_words.append(word)

        cleaned_text = ' '.join(cleaned_words)
        cleaned_text = ' '.join(cleaned_text.split())

        return cleaned_text, filler_count
    
    def _is_backchannel(self, text: str) -> bool:
        """
        Check if text is a backchannel (sub-400ms utterance during TTS).
        
        Args:
            text: Transcribed text
        
        Returns:
            True if text is a backchannel
        """
        text_lower = text.lower().strip()
        
        # Exact match
        if text_lower in BACKCHANNELS:
            return True
        
        # Check if any backchannel word is the entire utterance
        words = text_lower.split()
        if len(words) <= 2 and all(w in BACKCHANNELS for w in words):
            return True
        
        return False
    
    def is_backchannel_during_tts(
        self,
        text: str,
        tts_playing: bool,
        duration_ms: float,
    ) -> bool:
        """
        Determine if an utterance is a backchannel that should suppress barge-in.
        
        Args:
            text: Transcribed text
            tts_playing: Whether TTS is currently playing
            duration_ms: Duration of the utterance in ms
        
        Returns:
            True if this is a backchannel that should suppress barge-in
        """
        if not tts_playing:
            return False
        
        # Must be short (<400ms)
        if duration_ms > 400:
            return False
        
        # Must be a backchannel word
        return self._is_backchannel(text)
    
    def get_filler_stripped_text(self, text: str) -> str:
        """Get text with fillers stripped (convenience method)."""
        cleaned, _ = self._strip_fillers(text)
        return cleaned
    
    def estimate_duration_ms(self, text: str, wpm: int = 150) -> float:
        """
        Estimate speaking duration for text.
        
        Args:
            text: Text to estimate
            wpm: Words per minute (default 150)
        
        Returns:
            Estimated duration in milliseconds
        """
        words = len(text.split())
        return (words / wpm) * 60 * 1000


if __name__ == "__main__":
    print("STT Engine - Quick Test")
    
    engine = STTEngine(model_size="tiny.en", compute_type="int8", device="cpu")
    
    # Test filler stripping
    test_texts = [
        "um I want to uh go to the store",
        "like basically I think we should",
        "hello world",
        "uh-huh okay yeah",
    ]
    
    for text in test_texts:
        cleaned, count = engine._strip_fillers(text)
        is_bc = engine._is_backchannel(cleaned)
        print(f"  '{text}'")
        print(f"    -> '{cleaned}' (fillers removed: {count}, backchannel: {is_bc})")
    
    print("\nDone!")
