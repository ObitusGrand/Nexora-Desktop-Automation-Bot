"""
NEXORA Voice Pipeline
=====================
Full-duplex voice pipeline with STT, TTS, VAD barge-in, and filler suppression.

Pipeline modules:
- audio_stream: Full-duplex sounddevice input/output
- vad_bargein: Silero VAD with backchannel suppression
- stt_engine: Faster-Whisper transcription with filler removal
- tts_engine: pyttsx3 offline TTS with streaming support
"""

from backend.voice.audio_stream import AudioStream
from backend.voice.vad_bargein import SileroVAD, BargeInController, VADPipeline
from backend.voice.stt_engine import STTEngine, TranscriptionResult
from backend.voice.tts_engine import TTSEngine, TTSStreamer
from backend.voice.voice_pipeline import VoiceController

# Note: Kokoro TTS not available on Python 3.13; using pyttsx3 fallback
try:
    from backend.voice.tts_engine import TTSEngine as KokoroTTSEngine
    HAS_KOKORO = True
except:
    HAS_KOKORO = False

__all__ = [
    "AudioStream",
    "SileroVAD",
    "BargeInController",
    "VADPipeline",
    "STTEngine",
    "TranscriptionResult",
    "TTSEngine",
    "TTSStreamer",
    "VoiceController",
]