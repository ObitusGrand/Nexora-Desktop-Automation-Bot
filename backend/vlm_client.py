"""
NEXORA VLM Client
=================
Vision-Language Model client integration supporting multiple providers.

Features:
- Gemini API integration (Google)
- Claude API integration (Anthropic)
- Ollama local VLM integration
- Unified interface with consistent response format
- Token usage tracking
- Cost estimation
"""

import os
import json
import time
import base64
from enum import Enum
import numpy as np
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass

import requests


# ============================================================
# Response Format
# ============================================================

@dataclass
class VLMResponse:
    """Unified VLM response format."""
    text: str
    success: bool
    provider: str
    model: str
    raw_response: Any = None
    latency_ms: float = 0.0
    token_usage: Optional[Dict[str, int]] = None
    error: Optional[str] = None


# ============================================================
# Provider Enums
# ============================================================

class VLMProvider(str, Enum):
    GROQ = "groq"
    GEMINI = "gemini"
    CLAUDE = "claude"
    OLLAMA = "ollama"
    OPENAI = "openai"


# ============================================================
# VLM Client
# ============================================================

class VLMClient:
    """
    Unified VLM client supporting multiple providers.
    
    Supports:
    - Google Gemini (via API key)
    - Anthropic Claude (via API key)
    - Ollama local VLM (local server required)
    """
    
    def __init__(
        self,
        provider: Union[VLMProvider, str] = VLMProvider.GEMINI,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: str = "http://127.0.0.1:11434",
    ):
        """
        Initialize VLM client.

        Args:
            provider: VLM provider (gemini, claude, ollama, openai)
            api_key: API key for cloud providers (None to read from env)
            model: Model name (defaults per provider)
            base_url: Ollama base URL (ignored for cloud providers)
        """
        if isinstance(provider, str):
            try:
                provider = VLMProvider(provider.lower())
            except ValueError:
                provider = VLMProvider.GEMINI
        self.provider = provider
        self.base_url = base_url

        # Set API keys
        if api_key:
            self.api_key = api_key
        else:
            if provider == VLMProvider.GROQ:
                self.api_key = os.environ.get("GROQ_API_KEY", "") or os.environ.get("NEXORA_GROQ_API_KEY", "")
            elif provider == VLMProvider.GEMINI:
                self.api_key = os.environ.get("GEMINI_API_KEY", "")
            elif provider == VLMProvider.CLAUDE:
                self.api_key = os.environ.get("CLAUDE_API_KEY", "")
            elif provider == VLMProvider.OPENAI:
                self.api_key = os.environ.get("OPENAI_API_KEY", "")
            else:
                self.api_key = ""

        # Set model defaults
        if model:
            self.model = model
        else:
            if provider == VLMProvider.GROQ:
                self.model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
            elif provider == VLMProvider.GEMINI:
                self.model = "gemini-2.5-flash"
            elif provider == VLMProvider.CLAUDE:
                self.model = "claude-sonnet-4-20250514"
            elif provider == VLMProvider.OLLAMA:
                self.model = "qwen2.5-vl-7b"
            else:
                self.model = "gpt-4o-mini"
    
    def _is_available(self) -> bool:
        """Check if the VLM provider is available/configured."""
        if self.provider in (VLMProvider.GROQ, VLMProvider.GEMINI, VLMProvider.CLAUDE, VLMProvider.OPENAI):
            return bool(self.api_key and not self.api_key.startswith("your_"))
        elif self.provider == VLMProvider.OLLAMA:
            try:
                r = requests.get(f"{self.base_url}/api/tags", timeout=2)
                return r.status_code == 200
            except Exception:
                return False
        return False
    
    def encode_image(self, image: np.ndarray) -> str:
        """
        Encode a BGR numpy image to base64 JPEG string.

        Args:
            image: BGR numpy array (OpenCV format)

        Returns:
            Base64-encoded JPEG string
        """
        try:
            import cv2
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            _, buffer = cv2.imencode('.jpg', rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            b64 = base64.b64encode(buffer).decode('utf-8')
        except ImportError:
            from io import BytesIO
            from PIL import Image
            rgb = image[:, :, ::-1] if image.ndim == 3 and image.shape[2] >= 3 else image
            pil_img = Image.fromarray(rgb.astype(np.uint8))
            buf = BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        return f"data:image/jpeg;base64,{b64}"
    
    def analyze(
        self,
        image: np.ndarray,
        prompt: str,
    ) -> VLMResponse:
        """
        Analyze an image with a text prompt.
        
        Args:
            image: BGR numpy array
            prompt: Text prompt for the VLM
        
        Returns:
            VLMResponse with the analysis result
        """
        start_time = time.time()
        
        if not self._is_available():
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"{self.provider.value} not available. Check configuration.",
            )
        
        try:
            if self.provider == VLMProvider.GROQ:
                return self._analyze_groq(image, prompt)
            elif self.provider == VLMProvider.GEMINI:
                return self._analyze_gemini(image, prompt)
            elif self.provider == VLMProvider.CLAUDE:
                return self._analyze_claude(image, prompt)
            elif self.provider == VLMProvider.OLLAMA:
                return self._analyze_ollama(image, prompt)
            elif self.provider == VLMProvider.OPENAI:
                return self._analyze_openai(image, prompt)
            else:
                return VLMResponse(
                    text="",
                    success=False,
                    provider=self.provider.value,
                    model=self.model,
                    error=f"Provider {self.provider.value} not implemented",
                )
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                latency_ms=latency_ms,
                error=f"VLM analysis failed: {e}",
            )
    
    def _analyze_gemini(self, image: np.ndarray, prompt: str) -> VLMResponse:
        """Analyze using Google Gemini API."""
        b64_image = self.encode_image(image)
        
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_image.split(',')[1]}}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1000,
            }
        }
        
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        
        try:
            response = requests.post(url, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                # Extract text from Gemini response
                text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                
                # Extract token usage
                token_usage = None
                usage_meta = result.get("usageMetadata", {})
                if usage_meta:
                    token_usage = {
                        "input": usage_meta.get("promptTokenCount", 0),
                        "output": usage_meta.get("candidatesTokenCount", 0),
                    }
                
                return VLMResponse(
                    text=text or "",
                    success=True,
                    provider=self.provider.value,
                    model=self.model,
                    raw_response=result,
                    token_usage=token_usage,
                )
            else:
                return VLMResponse(
                    text="",
                    success=False,
                    provider=self.provider.value,
                    model=self.model,
                    error=f"Gemini API error {response.status_code}: {response.text}",
                )
        except Exception as e:
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"Gemini API exception: {e}",
            )
    
    def _analyze_claude(self, image: np.ndarray, prompt: str) -> VLMResponse:
        """Analyze using Anthropic Claude API."""
        b64_image = self.encode_image(image)
        
        payload = {
            "model": self.model,
            "max_tokens": 1000,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": b64_image.split(',')[1],
                            },
                        },
                    ],
                }
            ],
        }
        
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                text = result.get("content", [{}])[0].get("text", "")
                
                # Extract token usage
                token_usage = None
                if "usage" in result:
                    token_usage = {
                        "input": result["usage"].get("input_tokens", 0),
                        "output": result["usage"].get("output_tokens", 0),
                    }
                
                return VLMResponse(
                    text=text or "",
                    success=True,
                    provider=self.provider.value,
                    model=self.model,
                    raw_response=result,
                    token_usage=token_usage,
                )
            else:
                return VLMResponse(
                    text="",
                    success=False,
                    provider=self.provider.value,
                    model=self.model,
                    error=f"Claude API error {response.status_code}: {response.text}",
                )
        except Exception as e:
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"Claude API exception: {e}",
            )
    
    def _analyze_ollama(self, image: np.ndarray, prompt: str) -> VLMResponse:
        """Analyze using local Ollama VLM."""
        b64_image = self.encode_image(image)
        
        payload = {
            "model": self.model,
            "prompt": f"{prompt}\n\nImage: [base64 encoded]",
            "stream": False,
            "images": [b64_image.split(',')[1]],  # Send raw base64 without data URI prefix
        }
        
        url = f"{self.base_url}/api/generate"
        
        try:
            response = requests.post(url, json=payload, timeout=60)
            if response.status_code == 200:
                result = response.json()
                text = result.get("response", "")
                
                # Estimate tokens (rough)
                token_usage = {
                    "input": len(b64_image),  # rough estimate
                    "output": len(text),
                }
                
                return VLMResponse(
                    text=text or "",
                    success=True,
                    provider=self.provider.value,
                    model=self.model,
                    raw_response=result,
                    token_usage=token_usage,
                )
            else:
                return VLMResponse(
                    text="",
                    success=False,
                    provider=self.provider.value,
                    model=self.model,
                    error=f"Ollama API error {response.status_code}: {response.text}",
                )
        except Exception as e:
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"Ollama API exception: {e}",
            )

    def _analyze_groq(self, image: Optional[np.ndarray], prompt: str) -> VLMResponse:
        """Analyze using Groq Chat Completions API (text-first for openai/gpt-oss-20b)."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        img_note = ""
        if image is not None and hasattr(image, "shape"):
            h, w = image.shape[:2]
            img_note = f"\n[Screen resolution context: {w}x{h} pixels]"
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": 0.0,
            "messages": [
                {"role": "user", "content": f"{prompt}{img_note}"},
            ],
        }
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30,
            )
            if response.status_code == 200:
                result = response.json()
                text = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                usage = result.get("usage")
                token_usage = (
                    {"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0)}
                    if usage else None
                )
                return VLMResponse(
                    text=text or "",
                    success=True,
                    provider=self.provider.value,
                    model=self.model,
                    raw_response=result,
                    token_usage=token_usage,
                )
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"Groq API error {response.status_code}: {response.text}",
            )
        except Exception as e:
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"Groq API exception: {e}",
            )

    def _analyze_openai(self, image: np.ndarray, prompt: str) -> VLMResponse:
        """Analyze using OpenAI Vision Chat Completions API."""
        b64_image = self.encode_image(image)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 1000,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": b64_image}},
                    ],
                }
            ],
        }
        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30,
            )
            if response.status_code == 200:
                result = response.json()
                text = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                usage = result.get("usage")
                token_usage = (
                    {"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0)}
                    if usage else None
                )
                return VLMResponse(
                    text=text or "",
                    success=True,
                    provider=self.provider.value,
                    model=self.model,
                    raw_response=result,
                    token_usage=token_usage,
                )
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"OpenAI API error {response.status_code}: {response.text}",
            )
        except Exception as e:
            return VLMResponse(
                text="",
                success=False,
                provider=self.provider.value,
                model=self.model,
                error=f"OpenAI API exception: {e}",
            )


# ============================================================
# Convenience Functions
# ============================================================

def create_vlm_client(
    provider: str = "gemini",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> VLMClient:
    """
    Factory function to create a VLM client.
    
    Args:
        provider: "gemini", "claude", or "ollama"
        api_key: API key (reads from env if not provided)
        model: Model name (uses defaults if not provided)
    
    Returns:
        Configured VLMClient instance
    """
    from enum import Enum
    from backend.vlm_client import VLMProvider
    
    try:
        prov = VLMProvider(provider)
    except ValueError:
        prov = VLMProvider.GEMINI
    
    return VLMClient(
        provider=prov,
        api_key=api_key,
        model=model,
    )


def quick_analyze(
    image: np.ndarray,
    prompt: str,
    provider: str = "gemini",
    api_key: Optional[str] = None,
) -> str:
    """
    Quick one-off VLM analysis.
    
    Args:
        image: BGR numpy array
        prompt: Text prompt
        provider: "gemini", "claude", or "ollama"
        api_key: API key (reads from env if not provided)
    
    Returns:
        Analysis text response
    """
    client = create_vlm_client(provider, api_key)
    response = client.analyze(image, prompt)
    if response.success:
        return response.text
    else:
        return f"Error: {response.error}"


if __name__ == "__main__":
    print("VLM Client - Quick Test")
    
    # Test client creation
    client = VLMClient(provider="gemini", api_key=os.environ.get("GEMINI_API_KEY", ""))
    print(f"Client: {client.provider.value}, model: {client.model}")
    print(f"Available: {client._is_available()}")
    
    # Test encode_image with a simple numpy array
    import numpy as np
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    b64 = client.encode_image(img)
    print(f"Encoded image length: {len(b64)} chars")
    
    print("Done!")
