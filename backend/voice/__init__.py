"""
NEXORA Voice Pipeline
=====================
Full-duplex voice pipeline with STT, TTS, VAD barge-in, and filler suppression.

Pipeline modules:
- audio_stream: Full-duplex sounddevice input/output
- vad_bargein: Silero VAD with backchannel suppression
- stt_engine: Faster-Whisper transcription with filler removal
- tts_engine: Kokoro-82M (kokoro-onnx) / pyttsx3 offline TTS with streaming support
"""

from backend.voice.audio_stream import AudioStream
from backend.voice.vad_bargein import SileroVAD, BargeInController, VADPipeline
from backend.voice.stt_engine import STTEngine, TranscriptionResult
from backend.voice.tts_engine import TTSEngine, TTSStreamer, KOKORO_AVAILABLE
from backend.voice.voice_pipeline import VoiceController

HAS_KOKORO = KOKORO_AVAILABLE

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