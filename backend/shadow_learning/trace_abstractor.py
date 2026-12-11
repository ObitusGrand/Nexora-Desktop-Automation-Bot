"""
NEXORA Trace Abstractor (Subphase 4.2)
======================================
Converts raw demonstration event traces into parameterized JSON SkillTemplates.
Supports LLM-assisted abstraction with deterministic structural fallback.
"""

import json
import logging
import re
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from pydantic import BaseModel, Field

from backend.config import settings
from backend.shadow_learning.event_recorder import RecordedEvent

logger = logging.getLogger(__name__)


class SkillParameter(BaseModel):
    """A variable parameter extracted from a demonstration trace."""
    name: str
    description: str = ""
    default_value: Optional[str] = None
    inferred_from: str = ""


class SkillStep(BaseModel):
    """Single parameterized step inside an executable SkillTemplate."""
    step_index: int
    action_type: str  # click | type | key_enter | key_tab | open_app | navigate | wait
    target_role: str = ""
    target_label: str = ""
    automation_id: str = ""
    coordinates: List[int] = Field(default_factory=lambda: [0, 0])
    value_template: Optional[str] = None
    is_parameterized: bool = False


class SkillTemplate(BaseModel):
    """Parameterized JSON skill compiled from demonstration traces."""
    skill_id: str = Field(default_factory=lambda: f"skill_{secrets.token_hex(5)}")
    name: str
    description: str = ""
    process_name: str = "unknown"
    parameters: List[SkillParameter] = Field(default_factory=list)
    steps: List[SkillStep] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    source_trace_length: int = 0

    def instantiate(self, params: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """
        Bind parameter values into concrete executable steps.
        Falls back to parameter default_value if omitted.
        """
        bound: Dict[str, str] = {}
        for p in self.parameters:
            if params and p.name in params:
                bound[p.name] = str(params[p.name])
            elif p.default_value is not None:
                bound[p.name] = str(p.default_value)

        concrete_steps: List[Dict[str, Any]] = []
        for step in self.steps:
            val = step.value_template
            if val is not None:
                for k, v in bound.items():
                    val = val.replace(f"{{{{{k}}}}}", v)
            concrete_steps.append({
                "step_index": step.step_index,
                "action_type": step.action_type,
                "target_role": step.target_role,
                "target_label": step.target_label,
                "automation_id": step.automation_id,
                "coordinates": list(step.coordinates),
                "value": val,
            })
        return concrete_steps


def _to_event_dict(ev: Any) -> Dict[str, Any]:
    if isinstance(ev, RecordedEvent):
        return ev.to_dict()
    if isinstance(ev, dict):
        return ev
    return {
        "action_type": getattr(ev, "action_type", "click"),
        "process_name": getattr(ev, "process_name", "unknown"),
        "window_title": getattr(ev, "window_title", ""),
        "element_role": getattr(ev, "element_role", ""),
        "element_label": getattr(ev, "element_label", ""),
        "automation_id": getattr(ev, "automation_id", ""),
        "cursor_pos": list(getattr(ev, "cursor_pos", (0, 0))),
        "value": getattr(ev, "value", None),
    }


def _infer_param_name(label: str, value: str, used_names: set[str]) -> str:
    """Infer a clean snake_case parameter name from UI label or typed value."""
    lbl = (label or "").lower()
    if any(k in lbl for k in ("file", "filename", "path", "document")):
        base = "filename"
    elif any(k in lbl for k in ("recipient", "to", "receiver")):
        base = "recipient"
    elif "email" in lbl or "@" in (value or ""):
        base = "email"
    elif any(k in lbl for k in ("search", "query", "find")):
        base = "query"
    elif any(k in lbl for k in ("subject", "title")):
        base = "subject"
    elif any(k in lbl for k in ("name", "user")):
        base = "name"
    elif lbl:
        cleaned = re.sub(r"[^a-z0-9]+", "_", lbl).strip("_")
        base = cleaned[:24] or "input_value"
    else:
        base = "input_value"

    name = base
    idx = 2
    while name in used_names:
        name = f"{base}_{idx}"
        idx += 1
    used_names.add(name)
    return name


class TraceAbstractor:
    """
    Compiles raw recorded demonstration traces into parameterized SkillTemplates.
    """

    def __init__(self, skills_dir: Optional[str] = None):
        self.skills_dir = Path(skills_dir or "./data/skills")

    def abstract_trace(
        self,
        events: List[Any],
        skill_name: Optional[str] = None,
        use_llm: bool = True,
        comparison_traces: Optional[List[List[Any]]] = None,
    ) -> SkillTemplate:
        """
        Convert a recorded trace (and optional repeated comparison traces) into a SkillTemplate.
        """
        trace_dicts = [_to_event_dict(e) for e in events]
        if not trace_dicts:
            raise ValueError("Cannot abstract an empty demonstration trace")

        if use_llm:
            llm_skill = self._try_llm_abstraction(trace_dicts, skill_name=skill_name)
            if llm_skill is not None:
                return llm_skill

        return self._deterministic_abstract(
            trace_dicts,
            skill_name=skill_name,
            comparison_traces=comparison_traces,
        )

    def _try_llm_abstraction(
        self,
        trace_dicts: List[Dict[str, Any]],
        skill_name: Optional[str] = None,
    ) -> Optional[SkillTemplate]:
        """Attempt LLM-based abstraction when a provider API key or Ollama is configured."""
        provider = settings.vlm_provider
        prompt = self._build_abstraction_prompt(trace_dicts, skill_name)
        raw_text: Optional[str] = None

        try:
            if provider == "groq" and settings.groq_api_key and settings.groq_api_key != "your_groq_api_key_here":
                r = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {settings.groq_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": settings.groq_model,
                        "temperature": 0.0,
                        "max_tokens": 1024,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=20,
                )
                if r.status_code == 200:
                    raw_text = r.json().get("choices", [{}])[0].get("message", {}).get("content")
            elif provider == "gemini" and settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here":
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.5-flash:generateContent?key={settings.gemini_api_key}"
                )
                r = requests.post(
                    url,
                    json={"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
                    timeout=20,
                )
                if r.status_code == 200:
                    raw_text = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text")
            elif provider == "claude" and settings.claude_api_key and settings.claude_api_key != "your_claude_api_key_here":
                r = requests.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": settings.claude_api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": "claude-sonnet-4-20250514",
                        "max_tokens": 1024,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=20,
                )
                if r.status_code == 200:
                    raw_text = r.json().get("content", [{}])[0].get("text")
            elif provider == "ollama":
                r = requests.post(
                    f"{settings.ollama_base_url}/api/generate",
                    json={"model": settings.ollama_vlm_model, "prompt": prompt, "stream": False},
                    timeout=20,
                )
                if r.status_code == 200:
                    raw_text = r.json().get("response")
        except Exception as e:
            logger.debug(f"LLM trace abstraction skipped/failed: {e}")
            return None

        if not raw_text:
            return None

        try:
            start = raw_text.find("{")
            end = raw_text.rfind("}")
            if start == -1 or end <= start:
                return None
            parsed = json.loads(raw_text[start : end + 1])
            parsed.setdefault("process_name", trace_dicts[0].get("process_name", "unknown"))
            parsed.setdefault("source_trace_length", len(trace_dicts))
            return SkillTemplate(**parsed)
        except Exception as e:
            logger.debug(f"Failed to parse LLM skill JSON: {e}")
            return None

    def _build_abstraction_prompt(
        self,
        trace_dicts: List[Dict[str, Any]],
        skill_name: Optional[str],
    ) -> str:
        compact = [
            {
                "action_type": t.get("action_type"),
                "process_name": t.get("process_name"),
                "element_role": t.get("element_role"),
                "element_label": t.get("element_label"),
                "coordinates": t.get("cursor_pos"),
                "value": t.get("value"),
            }
            for t in trace_dicts
        ]
        return (
            "Convert this recorded UI demonstration trace into a parameterized JSON skill.\n"
            "Replace variable text inputs with {{parameter_name}} placeholders while keeping button clicks fixed.\n"
            f"Suggested name: {skill_name or 'learned_workflow'}\n"
            f"Trace: {json.dumps(compact)}\n"
            'Respond ONLY with JSON matching: {"name": "...", "description": "...", '
            '"parameters": [{"name": "...", "description": "...", "default_value": "..."}], '
            '"steps": [{"step_index": 0, "action_type": "...", "target_role": "...", '
            '"target_label": "...", "coordinates": [0, 0], "value_template": "...", "is_parameterized": true}]}'
        )

    def _deterministic_abstract(
        self,
        trace_dicts: List[Dict[str, Any]],
        skill_name: Optional[str] = None,
        comparison_traces: Optional[List[List[Any]]] = None,
    ) -> SkillTemplate:
        """
        Deterministically extract parameters and SkillSteps from traces.
        When comparison_traces are supplied, values that differ across demonstrations
        are automatically promoted to {{parameters}}.
        """
        comp_dicts: List[List[Dict[str, Any]]] = []
        if comparison_traces:
            comp_dicts = [[_to_event_dict(ev) for ev in tr] for tr in comparison_traces if len(tr) == len(trace_dicts)]

        used_names: set[str] = set()
        parameters: List[SkillParameter] = []
        steps: List[SkillStep] = []
        primary_process = trace_dicts[0].get("process_name", "unknown")

        for idx, ev in enumerate(trace_dicts):
            action_type = ev.get("action_type", "click")
            role = ev.get("element_role", "")
            label = ev.get("element_label", "")
            auto_id = ev.get("automation_id", "")
            coords = list(ev.get("cursor_pos", [0, 0]))
            val = ev.get("value")

            is_param = False
            value_template = val

            if action_type == "type" and val:
                should_parameterize = True
                if comp_dicts:
                    observed_vals = {tr[idx].get("value") for tr in comp_dicts}
                    # Constant typed text across all runs stays hardcoded unless distinct
                    should_parameterize = len(observed_vals) > 1 or len(val) > 0
                if should_parameterize:
                    param_name = _infer_param_name(label, val, used_names)
                    parameters.append(
                        SkillParameter(
                            name=param_name,
                            description=f"Input for '{label or role or 'field'}'",
                            default_value=val,
                            inferred_from=label or role,
                        )
                    )
                    value_template = f"{{{{{param_name}}}}}"
                    is_param = True

            steps.append(
                SkillStep(
                    step_index=idx,
                    action_type=action_type,
                    target_role=role,
                    target_label=label,
                    automation_id=auto_id,
                    coordinates=coords,
                    value_template=value_template,
                    is_parameterized=is_param,
                )
            )

        inferred_name = skill_name or f"{primary_process.replace('.exe', '')}_workflow_{len(steps)}steps"
        return SkillTemplate(
            name=inferred_name,
            description=f"Learned {len(steps)}-step workflow in {primary_process}",
            process_name=primary_process,
            parameters=parameters,
            steps=steps,
            source_trace_length=len(trace_dicts),
        )

    def save_skill(self, skill: SkillTemplate, directory: Optional[str] = None) -> Path:
        """Persist a SkillTemplate to disk as JSON."""
        target_dir = Path(directory) if directory else self.skills_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{skill.skill_id}.json"
        out_path.write_text(skill.model_dump_json(indent=2), encoding="utf-8")
        return out_path

    def load_skills(self, directory: Optional[str] = None) -> List[SkillTemplate]:
        """Load all saved SkillTemplate JSON files from directory."""
        target_dir = Path(directory) if directory else self.skills_dir
        if not target_dir.exists():
            return []
        loaded: List[SkillTemplate] = []
        for path in sorted(target_dir.glob("*.json")):
            try:
                loaded.append(SkillTemplate.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception as e:
                logger.warning(f"Failed to load skill {path}: {e}")
        return loaded
