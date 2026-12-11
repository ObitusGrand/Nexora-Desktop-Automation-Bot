"""
NEXORA Configuration Module
===========================
Pydantic settings management with VRAM budget tracking and hardware detection.
"""

import os
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import AliasChoices, Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ============================================================
    # Security
    # ============================================================
    session_token: str = Field(
        default="changeme_generate_secure_random_string",
        validation_alias=AliasChoices("NEXORA_SESSION_TOKEN", "SESSION_TOKEN"),
        description="Bearer token for WebSocket authentication",
    )

    # ============================================================
    # Hardware / Performance
    # ============================================================
    force_cpu: bool = Field(
        default=False,
        validation_alias=AliasChoices("NEXORA_FORCE_CPU", "FORCE_CPU"),
        description="Force CPU-only mode",
    )
    vram_budget_gb: float = Field(
        default=12.0,
        validation_alias=AliasChoices("NEXORA_VRAM_BUDGET_GB", "VRAM_BUDGET_GB"),
        description="Total VRAM budget in GB",
    )

    # ============================================================
    # VLM Provider
    # ============================================================
    vlm_provider: Literal["groq", "gemini", "claude", "ollama"] = Field(
        default="groq",
        validation_alias=AliasChoices("NEXORA_VLM_PROVIDER", "VLM_PROVIDER"),
        description="VLM/LLM provider for reasoning",
    )
    groq_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("NEXORA_GROQ_API_KEY", "GROQ_API_KEY"),
        description="Groq API key",
    )
    groq_model: str = Field(
        default="openai/gpt-oss-20b",
        validation_alias=AliasChoices("NEXORA_GROQ_MODEL", "GROQ_MODEL"),
        description="Groq model ID",
    )
    gemini_api_key: Optional[str] = Field(default=None, description="Google Gemini API key")
    claude_api_key: Optional[str] = Field(default=None, description="Anthropic Claude API key")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", description="Ollama base URL")
    ollama_vlm_model: str = Field(default="qwen2.5-vl-7b", description="Ollama VLM model name")

    # ============================================================
    # Voice Pipeline
    # ============================================================
    whisper_model_size: Literal[
        "tiny.en", "base.en", "small.en", "medium.en", "large-v3", "distil-large-v3"
    ] = Field(default="small.en", description="Faster-Whisper model size")
    whisper_compute_type: Literal["float16", "int8", "int8_float16"] = Field(
        default="float16", description="Whisper compute type"
    )
    kokoro_voice: str = Field(
        default="af_heart",
        validation_alias=AliasChoices("NEXORA_KOKORO_VOICE", "KOKORO_VOICE"),
        description="Kokoro TTS voice",
    )
    kokoro_model_path: str = Field(
        default="weights/kokoro/kokoro-v1.0.int8.onnx",
        validation_alias=AliasChoices("NEXORA_KOKORO_MODEL_PATH", "KOKORO_MODEL_PATH"),
        description="Kokoro ONNX model path",
    )
    kokoro_voices_path: str = Field(
        default="weights/kokoro/voices-v1.0.bin",
        validation_alias=AliasChoices("NEXORA_KOKORO_VOICES_PATH", "KOKORO_VOICES_PATH"),
        description="Kokoro ONNX voices file path",
    )
    silero_vad_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Silero VAD threshold")

    # ============================================================
    # Perception
    # ============================================================
    omniparser_icon_det_model: str = Field(default="weights/icon_detect_v3/model.pt", description="OmniParser icon detection model path (icon_detect_v3 TorchScript YOLOv9-E by default; legacy icon_detect.pt Ultralytics checkpoint also supported)")
    omniparser_ocr_model: str = Field(default="weights/ocr.pt", description="OmniParser OCR model path")
    paddle_ocr_lang: str = Field(default="en", description="PaddleOCR language")

    # ============================================================
    # Execution
    # ============================================================
    mouse_move_min_ms: int = Field(default=150, ge=50, description="Minimum mouse movement duration")
    mouse_move_max_ms: int = Field(default=250, ge=50, description="Maximum mouse movement duration")
    click_hold_ms: int = Field(default=35, ge=10, description="Mouse click hold duration")

    # ============================================================
    # Paths
    # ============================================================
    data_dir: str = Field(
        default="./data",
        validation_alias=AliasChoices("NEXORA_DATA_DIR", "DATA_DIR"),
        description="Base directory for data",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")

    # ============================================================
    # Network
    # ============================================================
    host: str = Field(default="127.0.0.1", description="Bind address (MUST be 127.0.0.1)")
    port: int = Field(default=8765, description="WebSocket server port")

    # ============================================================
    # Computed Properties
    # ============================================================
    @computed_field
    @property
    def cuda_available(self) -> bool:
        """Check if CUDA is available (respects force_cpu flag)."""
        if self.force_cpu:
            return False
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    @computed_field
    @property
    def vram_allocations(self) -> dict[str, float]:
        """VRAM allocation breakdown in GB."""
        # These are estimates for model loading decisions
        return {
            "vision_parsing": 2.5,  # OmniParser (YOLO + PaddleOCR)
            "stt": 1.2,              # Faster-Whisper
            "tts": 0.4,              # Kokoro-82M
            "reasoning_vlm": 0.0,    # Cloud API = 0 VRAM, local = ~8GB
            "headroom": 1.0,         # Safety margin
        }

    @computed_field
    @property
    def estimated_vram_usage_gb(self) -> float:
        """Total estimated VRAM usage."""
        allocations = self.vram_allocations
        total = sum(allocations.values())
        if self.vlm_provider == "ollama":
            total += 8.0  # Local VLM estimate
        return total

    @computed_field
    @property
    def can_run_local_vlm(self) -> bool:
        """Check if local VLM fits in VRAM budget."""
        return self.estimated_vram_usage_gb <= self.vram_budget_gb

    @computed_field
    @property
    def data_path(self) -> Path:
        """Resolved data directory path."""
        path = Path(self.data_dir).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path


# Global settings instance
settings = Settings()


def validate_environment() -> list[str]:
    """
    Validate the runtime environment and return a list of warnings/errors.
    Call this at startup to catch configuration issues early.
    """
    issues = []

    # Security check
    if settings.session_token == "changeme_generate_secure_random_string":
        issues.append(
            "SECURITY: Default session token detected! Generate a secure token and set NEXORA_SESSION_TOKEN in .env"
        )

    # Host binding check
    if settings.host != "127.0.0.1":
        issues.append(
            f"SECURITY: Host is bound to {settings.host} instead of 127.0.0.1! This exposes the daemon to the network."
        )

    # CUDA check
    if not settings.force_cpu and not settings.cuda_available:
        issues.append(
            "PERFORMANCE: CUDA not available but force_cpu=False. "
            "Install PyTorch with CUDA: pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio"
        )

    # VRAM budget check
    if settings.estimated_vram_usage_gb > settings.vram_budget_gb:
        issues.append(
            f"VRAM: Estimated usage ({settings.estimated_vram_usage_gb:.1f}GB) exceeds budget ({settings.vram_budget_gb}GB). "
            f"Consider using cloud VLM provider or reducing model sizes."
        )

    # VLM provider validation
    if settings.vlm_provider == "groq" and (
        not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here"
    ):
        issues.append("CONFIG: Groq provider selected but GROQ_API_KEY not set")
    if settings.vlm_provider == "gemini" and not settings.gemini_api_key:
        issues.append("CONFIG: Gemini provider selected but GEMINI_API_KEY not set")
    if settings.vlm_provider == "claude" and not settings.claude_api_key:
        issues.append("CONFIG: Claude provider selected but CLAUDE_API_KEY not set")

    # Model weights check
    icon_model = Path(settings.omniparser_icon_det_model)
    if not icon_model.exists():
        issues.append(f"MODEL: OmniParser icon detection model not found at {icon_model}")

    return issues


def print_startup_banner() -> None:
    """Print a nice startup banner with configuration summary."""
    banner = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                            NEXORA Desktop Automation Agent                   ║
║                       Phase 7 - Full Automation Orchestration                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Host:                    {settings.host}:{settings.port:<5}                                    ║
║  VLM Provider:            {settings.vlm_provider:<10}                                             ║
║  Groq Model:              {settings.groq_model:<24}                               ║
║  CUDA Available:          {'Yes' if settings.cuda_available else 'No':<5}                                              ║
║  VRAM Budget:             {settings.vram_budget_gb:.1f} GB                                                 ║
║  Est. VRAM Usage:         {settings.estimated_vram_usage_gb:.1f} GB                                            ║
║  Local VLM Capable:       {'Yes' if settings.can_run_local_vlm else 'No':<5}                                              ║
║  Whisper Model:           {settings.whisper_model_size:<12}                                       ║
║  Log Level:               {settings.log_level:<8}                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
    try:
        print(banner)
    except UnicodeEncodeError:
        print(banner.encode("ascii", errors="replace").decode("ascii"))

    # Print any validation issues
    issues = validate_environment()
    if issues:
        print("\n[!] STARTUP VALIDATION ISSUES:")
        for issue in issues:
            print(f"  - {issue}")
        print()


if __name__ == "__main__":
    print_startup_banner()