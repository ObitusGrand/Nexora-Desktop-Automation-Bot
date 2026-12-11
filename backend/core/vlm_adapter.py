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

import asyncio
import base64
import json
import logging
import time
from typing import Optional, Dict, Any, List
from io import BytesIO

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    CV2_AVAILABLE = False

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
        adapter = VLMAdapter(provider="groq", api_key="...")
        action = await adapter.get_action(image, elements, task)
    """
    
    def __init__(
        self,
        provider: str = "groq",
        api_key: Optional[str] = None,
        groq_model: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
        ollama_model: Optional[str] = None,
    ):
        self.provider = provider.lower()
        self.api_key = api_key
        self.groq_model = groq_model or "openai/gpt-oss-20b"
        self.ollama_base_url = ollama_base_url or "http://127.0.0.1:11434"
        self.ollama_model = ollama_model or "qwen2.5-vl-7b"
        self.last_error: Optional[str] = None

        try:
            from backend.config import settings
            if not self.api_key:
                if self.provider == "groq":
                    self.api_key = settings.groq_api_key
                elif self.provider == "gemini":
                    self.api_key = settings.gemini_api_key
                elif self.provider == "claude":
                    self.api_key = settings.claude_api_key
            if groq_model is None:
                self.groq_model = settings.groq_model
            if ollama_base_url is None:
                self.ollama_base_url = settings.ollama_base_url
            if ollama_model is None:
                self.ollama_model = settings.ollama_vlm_model
        except Exception:
            pass

        self._client = None
        self._rest_mode = False
        self._initialized = False
    
    def _lazy_init(self):
        """Lazy initialize the VLM client."""
        if self._initialized:
            return
        
        if self.provider == "groq":
            self._init_groq()
        elif self.provider == "gemini":
            self._init_gemini()
        elif self.provider == "claude":
            self._init_claude()
        elif self.provider == "ollama":
            self._init_ollama()
        else:
            raise ValueError(f"Unknown VLM provider: {self.provider}")
        
        self._initialized = True

    def _init_groq(self):
        """Initialize Groq API REST client."""
        if not self.api_key or self.api_key == "your_groq_api_key_here":
            self.last_error = "GROQ_API_KEY is not configured. Set GROQ_API_KEY in .env or Settings."
            logger.warning(self.last_error)
            self._client = None
            return
        import requests
        self._client = requests
        self._rest_mode = True
        self.last_error = None
        logger.info(f"Groq client initialized (model: {self.groq_model})")
    
    def _init_gemini(self):
        """Initialize Gemini client (SDK with REST fallback)."""
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            logger.warning("Gemini API key not provided")
            self._client = None
            return
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._client = genai.GenerativeModel('gemini-2.5-flash')
            self._rest_mode = False
            logger.info("Gemini VLM client initialized")
        except ImportError:
            import requests
            self._client = requests
            self._rest_mode = True
            logger.info("Gemini VLM initialized in REST fallback mode")

    def _init_claude(self):
        """Initialize Claude client (SDK with REST fallback)."""
        if not self.api_key or self.api_key == "your_claude_api_key_here":
            logger.warning("Claude API key not provided")
            self._client = None
            return
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)
            self._rest_mode = False
            logger.info("Claude VLM client initialized")
        except ImportError:
            import requests
            self._client = requests
            self._rest_mode = True
            logger.info("Claude VLM initialized in REST fallback mode")
    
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
        if CV2_AVAILABLE:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            _, buffer = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return base64.b64encode(buffer).decode('utf-8')
        from PIL import Image
        rgb = image[:, :, ::-1] if image.ndim == 3 and image.shape[2] >= 3 else image
        pil_img = Image.fromarray(rgb.astype(np.uint8))
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    
    DECORATIVE_TYPES = {
        "pane", "group", "separator", "scrollbar", "thumb",
        "titlebar", "statusbar", "tooltip", "window", "custom",
    }
    INTERACTIVE_TYPES = {
        "button", "edit", "input", "textbox", "combobox", "checkbox",
        "radiobutton", "hyperlink", "menuitem", "tabitem", "listitem",
        "splitbutton", "treeitem", "slider", "spinner",
    }
    MAX_PROMPT_ELEMENTS = 65

    def _select_prompt_elements(self, elements: list, task: str, max_elements: int = MAX_PROMPT_ELEMENTS) -> list:
        """Filter invisible/noisy UI elements, deduplicate static labels, and cap count while preserving IDs."""
        task_words = {w for w in task.lower().split() if len(w) >= 3}
        filtered = []
        seen_static = set()
        unlabeled_icons = 0

        for elem in elements:
            if elem.get("is_visible") is False or elem.get("is_offscreen") is True:
                continue
            bbox = elem.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                if (bbox[2] - bbox[0]) <= 2 or (bbox[3] - bbox[1]) <= 2:
                    continue

            etype = str(elem.get("type", "unknown")).strip()
            etype_low = etype.lower()
            label = str(elem.get("label", "") or "").strip()
            is_unlabeled_icon = etype_low == "icon" and label.lower() in {"", "icon"}

            if is_unlabeled_icon:
                # Text-only Groq has no image input, so generic "icon" boxes carry zero semantic signal
                if self.provider == "groq":
                    continue
                unlabeled_icons += 1
                if unlabeled_icons > 10:
                    continue
            elif not label:
                if etype_low in self.DECORATIVE_TYPES or etype_low in {"text", "document", "image"}:
                    continue
            elif etype_low not in self.INTERACTIVE_TYPES:
                dedup_key = (etype_low, label.lower())
                if dedup_key in seen_static:
                    continue
                seen_static.add(dedup_key)

            filtered.append(elem)

        if len(filtered) <= max_elements:
            return filtered

        def _score(elem: dict) -> tuple[int, int]:
            etype_low = str(elem.get("type", "")).lower()
            label_low = str(elem.get("label", "") or "").lower()
            score = 0
            if label_low and any(w in label_low for w in task_words):
                score += 5
            if etype_low in self.INTERACTIVE_TYPES:
                score += 3
            if label_low:
                score += 1
            return (score, -int(elem.get("id", 0) or 0))

        top = sorted(filtered, key=_score, reverse=True)[:max_elements]
        top.sort(key=lambda e: int(e.get("id", 0) or 0))
        return top

    def _build_prompt(
        self,
        elements: list,
        task: str,
        history: Optional[List[Dict[str, Any]]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build a compact VLM prompt with pruned element registry, window context, history, and task."""
        selected = self._select_prompt_elements(elements, task)
        element_lines = []
        for elem in selected:
            label = str(elem.get("label", "") or "").strip().replace("\n", " ")
            if len(label) > 80:
                label = label[:77] + "..."
            if label:
                element_lines.append(f"[{elem['id']}] {elem['type']} \"{label}\"")
            else:
                element_lines.append(f"[{elem['id']}] {elem['type']}")

        elements_text = "\n".join(element_lines) if element_lines else "(none)"

        context_lines = []
        if context:
            if context.get("window_title"):
                context_lines.append(f"ACTIVE WINDOW: {str(context['window_title']).strip()[:120]}")
            if context.get("screen_size"):
                context_lines.append(f"SCREEN: {context['screen_size']}")
            mem_fields = context.get("memory_fields")
            if isinstance(mem_fields, dict) and mem_fields:
                mem_pairs = ", ".join(f"{k}={str(v)[:80]}" for k, v in list(mem_fields.items())[:20])
                context_lines.append(f"USER VAULT MEMORY: {mem_pairs}")
            vec_mems = context.get("vector_memories")
            if isinstance(vec_mems, list) and vec_mems:
                vec_str = " | ".join(str(m)[:140] for m in vec_mems[:5])
                context_lines.append(f"USER EPISODIC MEMORY: {vec_str}")
        context_text = ("\n".join(context_lines) + "\n") if context_lines else ""

        history_text = ""
        if history:
            start_idx = max(0, len(history) - 8)
            recent = history[-8:]
            lines = []
            for idx, item in enumerate(recent):
                step_no = start_idx + idx + 1
                t_lbl = str(item.get("target_label") or "").strip()
                lbl_part = f', label="{t_lbl[:40]}"' if t_lbl else ""
                if not item.get("success"):
                    status = "fail"
                elif item.get("verification_passed") is False:
                    status = "no_change"
                else:
                    status = "ok"
                err = str(item.get("error") or "").strip()
                err_part = f" ({err[:80]})" if err else ""
                det = str(item.get("details") or "").strip()
                det_part = f" [{det[:90]}]" if det else ""
                lines.append(
                    f"{step_no}. {item.get('action')}(id={item.get('target_id')}{lbl_part}, val={item.get('value')}) -> {status}{err_part}{det_part}"
                )
            history_text = "PREVIOUS ACTIONS:\n" + "\n".join(lines) + "\n"

        prompt = (
            f"TASK: {task}\n"
            f"{context_text}"
            f"{history_text}"
            f"ELEMENTS:\n{elements_text}\n\n"
            "Return ONLY valid JSON for the single next action:\n"
            '{"thought":"brief reason","action_type":"click|type|press_key|hotkey|scroll|open_folder|open_app|navigate|fill_form|wait|finish|ask_user",'
            '"target_id":<int|null>,"value":"<str|null>","risk_level":"safe|confirm","confidence":<0..1>}\n'
            "Rules:\n"
            "- Execute chained tasks step-by-step; do not repeat ok/failed steps in PREVIOUS ACTIONS; emit \"finish\" ONLY when all parts of TASK are done.\n"
            "- If ACTIVE WINDOW is \"NEXORA Console\" or \"NEXORA Overlay\" and TASK targets another app or website, use open_app, navigate, or click the target window/tab first.\n"
            "- NEVER click \"Address and search bar\", browser tabs, or bookmarks (such as YouTube) unless TASK explicitly asks to open/search a different website.\n"
            "- open_app: value=calc|notepad|chrome|msedge|explorer|code, target_id=null.\n"
            "- navigate: value=https://... (opens tab once; never repeat an ok navigate).\n"
            "- type: target_id=<id> to click field first, or null to type into active app; value=text.\n"
            "- press_key: value=enter|tab|escape|backspace; hotkey: value=\"ctrl+c\".\n"
            "- fill_form: run ONCE to batch-autofill visible form fields from USER MEMORY (set risk_level=\"safe\"; it automatically pauses before Submit). NEVER call fill_form twice in a row — if already filled and Submit is offscreen, scroll down or emit \"finish\". When typing into an individual field, ALWAYS use exact values from USER VAULT MEMORY / USER EPISODIC MEMORY — NEVER invent placeholder text.\n"
            "- confirm: submissions/deletions/payments."
        )
        return prompt
    
    async def get_action(
        self,
        image: np.ndarray,
        elements: list,
        task: str,
        history: Optional[List[Dict[str, Any]]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[VLMAction]:
        """
        Get the next action from the VLM.
        
        Args:
            image: Screenshot as BGR numpy array
            elements: Fused element list with SoM IDs
            task: Natural language task description
            history: Optional recent execution history
            context: Optional screen/window context (window_title, screen_size)
        
        Returns:
            VLMAction or None if failed
        """
        self._lazy_init()
        
        if self._client is None:
            if not self.last_error:
                self.last_error = f"VLM client not configured for provider '{self.provider}'"
            logger.warning("VLM client not available, returning None")
            return None
        
        try:
            self.last_error = None
            prompt = self._build_prompt(elements, task, history=history, context=context)
            
            if self.provider == "groq":
                return await self._groq_call(prompt)

            image_b64 = self._encode_image(image)
            if self.provider == "gemini":
                return await self._gemini_call(image_b64, prompt)
            elif self.provider == "claude":
                return await self._claude_call(image_b64, prompt)
            elif self.provider == "ollama":
                return await self._ollama_call(image_b64, prompt)
            
        except Exception as e:
            self.last_error = f"VLM call failed: {e}"
            logger.error(self.last_error)
            return None

    async def _groq_call(self, prompt: str) -> Optional[VLMAction]:
        """Call Groq Chat Completions API (openai/gpt-oss-20b text/reasoning model)."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.groq_model,
            "temperature": 0.0,
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "NEXORA desktop automation planner. Output strictly valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        if "gpt-oss" in self.groq_model.lower():
            payload["reasoning_effort"] = "low"
        url = "https://api.groq.com/openai/v1/chat/completions"
        try:
            response = await asyncio.to_thread(
                self._client.post, url, headers=headers, json=payload, timeout=30
            )
            if response.status_code == 400 and ("response_format" in response.text or "reasoning_effort" in response.text):
                payload.pop("response_format", None)
                payload.pop("reasoning_effort", None)
                response = await asyncio.to_thread(
                    self._client.post, url, headers=headers, json=payload, timeout=30
                )
            if response.status_code == 200:
                data = response.json()
                text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                parsed = self._parse_response(text)
                if parsed is None:
                    self.last_error = f"Groq returned unparseable action JSON: {text[:200]}"
                return parsed
            self.last_error = f"Groq API error {response.status_code}: {response.text[:300]}"
            logger.error(self.last_error)
            return None
        except Exception as e:
            self.last_error = f"Groq call failed: {e}"
            logger.error(self.last_error)
            return None
    
    async def _gemini_call(self, image_b64: str, prompt: str) -> Optional[VLMAction]:
        """Call Gemini API (SDK or REST fallback)."""
        try:
            if self._rest_mode:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.5-flash:generateContent?key={self.api_key}"
                )
                payload = {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": prompt},
                                {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                            ],
                        }
                    ],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1024},
                }
                response = await asyncio.to_thread(
                    self._client.post, url, json=payload, timeout=30
                )
                if response.status_code == 200:
                    data = response.json()
                    text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                    return self._parse_response(text)
                logger.error(f"Gemini REST error {response.status_code}: {response.text[:300]}")
                return None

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
        """Call Claude API (SDK or REST fallback)."""
        try:
            if self._rest_mode:
                headers = {
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 1024,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": image_b64,
                                    },
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                }
                response = await asyncio.to_thread(
                    self._client.post,
                    "https://api.anthropic.com/v1/messages",
                    headers=headers,
                    json=payload,
                    timeout=30,
                )
                if response.status_code == 200:
                    data = response.json()
                    text = data.get("content", [{}])[0].get("text", "")
                    return self._parse_response(text)
                logger.error(f"Claude REST error {response.status_code}: {response.text[:300]}")
                return None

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
            text = text.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
                text = text.strip()

            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                # Extract first balanced JSON object when wrapped in prose
                start_idx = text.find("{")
                end_idx = text.rfind("}")
                if start_idx == -1 or end_idx <= start_idx:
                    raise
                data = json.loads(text[start_idx : end_idx + 1])
            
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
