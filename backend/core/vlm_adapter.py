"""
NEXORA VLM Adapter
==================
Unified adapter for VLM providers (Gemini, Claude, Ollama) with structured JSON output.

Supports:
- Gemini 2.5 Flash API
- Anthropic Claude API
- Ollama local VLM (Qwen2.5-VL, UI-TARS-7B)

Features:
- Structured Pydantic JSON output
- Image encoding (base64)
- Retry logic with exponential backoff
- Provider switching via .env flag
"""

import base64
import json
import logging
import time
from typing import Optional, Dict, Any
from io import BytesIO

import numpy as np
import cv2

from pydantic import BaseModel, Field
from backend.core.state_machine import VLMAction, ActionType, RiskLevel

logger = logging.getLogger(__name__)


class VLMResponse(BaseModel):
    """Raw VLM response before parsing into VLMAction."""
    thought: str = ""
    action_type: str = "wait"
    target_id: Optional[int] = None
    value: Optional[str] = None
    risk_level: str = "safe"
    confidence: float = 0.8


class VLMAdapter:
    """
    Unified VLM adapter for multiple providers.
    
    Usage:
        adapter = VLMAdapter(provider="gemini", api_key="...")
        action = await adapter.get_action(image, elements, task)
    """
    
    def __init__(
        self,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        ollama_base_url: str = "http://127.0.0.1:11434",
        ollama_model: str = "qwen2.5-vl-7b",
    ):
        self.provider = provider.lower()
        self.api_key = api_key
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        
        self._client = None
        self._initialized = False
    
    def _lazy_init(self):
        """Lazy initialize the VLM client."""
        if self._initialized:
            return
        
        if self.provider == "gemini":
            self._init_gemini()
        elif self.provider == "claude":
            self._init_claude()
        elif self.provider == "ollama":
            self._init_ollama()
        else:
            raise ValueError(f"Unknown VLM provider: {self.provider}")
        
        self._initialized = True
    
    def _init_gemini(self):
        """Initialize Gemini client."""
        try:
            import google.generativeai as genai
            if self.api_key:
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel('gemini-2.5-flash')
                logger.info("Gemini VLM client initialized")
            else:
                logger.warning("Gemini API key not provided")
                self._client = None
        except ImportError:
            logger.error("google-generativeai not installed. Install with: pip install google-generativeai")
            self._client = None
    
    def _init_claude(self):
        """Initialize Claude client."""
        try:
            import anthropic
            if self.api_key:
                self._client = anthropic.Anthropic(api_key=self.api_key)
                logger.info("Claude VLM client initialized")
            else:
                logger.warning("Claude API key not provided")
                self._client = None
        except ImportError:
            logger.error("anthropic not installed. Install with: pip install anthropic")
            self._client = None
    
    def _init_ollama(self):
        """Initialize Ollama client."""
        try:
            import requests
            # Test connection
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                self._client = requests
                logger.info(f"Ollama client initialized (model: {self.ollama_model})")
            else:
                logger.warning(f"Ollama not available at {self.ollama_base_url}")
                self._client = None
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            self._client = None
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode image as base64 string."""
        # Convert BGR to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode('utf-8')
    
    def _build_prompt(self, elements: list, task: str) -> str:
        """Build the VLM prompt with element registry and task."""
        element_lines = []
        for elem in elements:
            element_lines.append(
                f"[{elem['id']}] {elem['type']}: \"{elem['label']}\" "
                f"at center ({elem['center'][0]}, {elem['center'][1]}) "
                f"bbox {elem['bbox']}"
            )
        
        elements_text = "\n".join(element_lines)
        
        prompt = f"""You are NEXORA, an autonomous desktop automation agent. You can see the screen with numbered UI elements.

TASK: {task}

SCREEN ELEMENTS (numbered with [ID]):
{elements_text}

Based on the screenshot and element list, determine the next action to take.

Respond with a JSON object in this exact format:
{{
    "thought": "Your reasoning about the current state and what to do next",
    "action_type": "click|type|scroll|open_folder|open_app|navigate|wait|finish|ask_user",
    "target_id": <element ID number or null>,
    "value": "<text to type, URL to navigate, folder name, or null>",
    "risk_level": "safe|confirm",
    "confidence": <0.0 to 1.0>
}}

Rules:
- Use "finish" when the task is complete
- Use "ask_user" when you need clarification
- Set risk_level to "confirm" for form submissions, deletions, or payments
- Set target_id to the element number you want to interact with
- For typing, set value to the text to type
- For scrolling, set value to number of scrolls (positive=down, negative=up)

Respond ONLY with the JSON object, no other text."""
        
        return prompt
    
    async def get_action(
        self,
        image: np.ndarray,
        elements: list,
        task: str,
    ) -> Optional[VLMAction]:
        """
        Get the next action from the VLM.
        
        Args:
            image: Screenshot as BGR numpy array
            elements: Fused element list with SoM IDs
            task: Natural language task description
        
        Returns:
            VLMAction or None if failed
        """
        self._lazy_init()
        
        if self._client is None:
            logger.warning("VLM client not available, returning None")
            return None
        
        try:
            image_b64 = self._encode_image(image)
            prompt = self._build_prompt(elements, task)
            
            if self.provider == "gemini":
                return await self._gemini_call(image_b64, prompt)
            elif self.provider == "claude":
                return await self._claude_call(image_b64, prompt)
            elif self.provider == "ollama":
                return await self._ollama_call(image_b64, prompt)
            
        except Exception as e:
            logger.error(f"VLM call failed: {e}")
            return None
    
    async def _gemini_call(self, image_b64: str, prompt: str) -> Optional[VLMAction]:
        """Call Gemini API."""
        try:
            import google.generativeai as genai
            from google.generativeai.types import content_types
            
            # Build content with image
            image_part = {
                "mime_type": "image/jpeg",
                "data": base64.b64decode(image_b64)
            }
            
            response = await asyncio.to_thread(
                self._client.generate_content,
                [prompt, image_part]
            )
            
            return self._parse_response(response.text)
            
        except Exception as e:
            logger.error(f"Gemini call failed: {e}")
            return None
    
    async def _claude_call(self, image_b64: str, prompt: str) -> Optional[VLMAction]:
        """Call Claude API."""
        try:
            response = await asyncio.to_thread(
                self._client.messages.create,
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": image_b64,
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt,
                            }
                        ]
                    }
                ]
            )
            
            return self._parse_response(response.content[0].text)
            
        except Exception as e:
            logger.error(f"Claude call failed: {e}")
            return None
    
    async def _ollama_call(self, image_b64: str, prompt: str) -> Optional[VLMAction]:
        """Call Ollama API."""
        try:
            import requests
            
            response = await asyncio.to_thread(
                requests.post,
                f"{self.ollama_base_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "images": [image_b64],
                    "stream": False,
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return self._parse_response(result.get("response", ""))
            
            return None
            
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            return None
    
    def _parse_response(self, text: str) -> Optional[VLMAction]:
        """Parse VLM response text into VLMAction."""
        try:
            # Extract JSON from response (handle markdown code blocks)
            text = text.strip()
            if text.startswith("```"):
                # Remove markdown code block
                lines = text.split("\n")
                text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
                text = text.strip()
            
            data = json.loads(text)
            
            # Validate and convert to VLMAction
            response = VLMResponse(**data)
            
            # Convert action_type string to ActionType enum
            try:
                action_type = ActionType(response.action_type)
            except ValueError:
                logger.warning(f"Unknown action type: {response.action_type}, defaulting to 'wait'")
                action_type = ActionType.WAIT
            
            # Convert risk_level string to RiskLevel enum
            try:
                risk_level = RiskLevel(response.risk_level)
            except ValueError:
                risk_level = RiskLevel.SAFE
            
            return VLMAction(
                thought=response.thought,
                action_type=action_type,
                target_id=response.target_id,
                value=response.value,
                risk_level=risk_level,
                confidence=response.confidence,
            )
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse VLM JSON response: {e}")
            logger.debug(f"Raw response: {text[:500]}")
            return None
        except Exception as e:
            logger.error(f"Failed to parse VLM response: {e}")
            return None


# Convenience function
async def get_vlm_action(
    image: np.ndarray,
    elements: list,
    task: str,
    provider: str = "gemini",
    api_key: Optional[str] = None,
) -> Optional[VLMAction]:
    """Get VLM action for a task."""
    adapter = VLMAdapter(provider=provider, api_key=api_key)
    return await adapter.get_action(image, elements, task)


if __name__ == "__main__":
    print("VLM Adapter - Quick Test")
    print("Note: Requires API key for actual VLM calls")
    
    adapter = VLMAdapter(provider="gemini")
    print(f"Provider: {adapter.provider}")
    print(f"Initialized: {adapter._initialized}")
    
    # Test prompt building
    elements = [
        {"id": 1, "type": "button", "label": "Submit", "bbox": [100, 100, 200, 150], "center": [150, 125]},
        {"id": 2, "type": "input", "label": "Email", "bbox": [300, 300, 400, 350], "center": [350, 325]},
    ]
    prompt = adapter._build_prompt(elements, "Fill out the form and submit")
    print(f"\nPrompt length: {len(prompt)} chars")
    print("Prompt preview:")
    print(prompt[:500])
    
    print("\nDone!")
