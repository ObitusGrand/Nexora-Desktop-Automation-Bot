"""
NEXORA Repetitive Pattern Miner (Subphase 4.3)
=============================================
Detects repetitive user workflows using a rolling-window hash of
(ProcessName, ElementRole, ActionType). When a sequence of >=4 actions
repeats >=3 times within a session, abstracts it into a parameterized
SkillTemplate and emits a SKILL_PROPOSAL event.
"""

import hashlib
import logging
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import xxhash
    XXHASH_AVAILABLE = True
except ImportError:
    xxhash = None
    XXHASH_AVAILABLE = False

from backend.shadow_learning.event_recorder import RecordedEvent
from backend.shadow_learning.trace_abstractor import SkillTemplate, TraceAbstractor

logger = logging.getLogger(__name__)


@dataclass
class SKILL_PROPOSAL:
    """Event emitted when a repetitive workflow pattern is mined."""
    skill: SkillTemplate
    pattern_hash: str
    occurrences: int
    sequence_length: int
    process_name: str
    timestamp: float = field(default_factory=time.time)
    proposal_id: str = field(default_factory=lambda: f"skillprop_{secrets.token_hex(5)}")
    status: str = "pending"  # "pending" | "accepted" | "rejected"


def _step_signature(event: Any) -> Tuple[str, str, str]:
    """Extract normalized (ProcessName, ElementRole, ActionType) tuple."""
    if isinstance(event, RecordedEvent):
        return (
            event.process_name.lower().strip(),
            event.element_role.lower().strip(),
            event.action_type.lower().strip(),
        )
    if isinstance(event, dict):
        return (
            str(event.get("process_name", "unknown")).lower().strip(),
            str(event.get("element_role", "unknown")).lower().strip(),
            str(event.get("action_type", "click")).lower().strip(),
        )
    return (
        str(getattr(event, "process_name", "unknown")).lower().strip(),
        str(getattr(event, "element_role", "unknown")).lower().strip(),
        str(getattr(event, "action_type", "click")).lower().strip(),
    )


def _hash_sequence(signatures: List[Tuple[str, str, str]]) -> str:
    """Hash a sequence of (ProcessName, ElementRole, ActionType) tuples."""
    payload = "|".join(f"{p}:{r}:{a}" for p, r, a in signatures).encode("utf-8")
    if XXHASH_AVAILABLE:
        return xxhash.xxh64(payload).hexdigest()
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


class PatternMiner:
    """
    Rolling n-gram sequence detector for repetitive workflows.
    """

    def __init__(
        self,
        min_sequence_length: int = 4,
        min_repetitions: int = 3,
        max_sequence_length: int = 10,
        abstractor: Optional[TraceAbstractor] = None,
        on_proposal: Optional[Callable[[SKILL_PROPOSAL], Any]] = None,
        use_llm_abstraction: bool = False,
    ):
        self.min_sequence_length = max(2, min_sequence_length)
        self.min_repetitions = max(2, min_repetitions)
        self.max_sequence_length = max(self.min_sequence_length, max_sequence_length)
        self.abstractor = abstractor or TraceAbstractor()
        self.on_proposal = on_proposal
        self.use_llm_abstraction = use_llm_abstraction

        self._history: List[Tuple[Any, Tuple[str, str, str]]] = []
        self._emitted_hashes: set[str] = set()
        self._proposals: Dict[str, SKILL_PROPOSAL] = {}
        self._accepted_skills: Dict[str, SkillTemplate] = {}

    def set_proposal_callback(self, callback: Callable[[SKILL_PROPOSAL], Any]) -> None:
        self.on_proposal = callback

    def observe_event(self, event: Any) -> Optional[SKILL_PROPOSAL]:
        """
        Observe a new user action event and check whether a repeated sequence
        of >= min_sequence_length actions has occurred >= min_repetitions times.
        """
        sig = _step_signature(event)
        self._history.append((event, sig))

        total = len(self._history)
        if total < self.min_sequence_length * self.min_repetitions:
            return None

        max_len = min(self.max_sequence_length, total // self.min_repetitions)
        all_sigs = [item[1] for item in self._history]

        # Prefer longest repeated suffix workflow matching >= min_repetitions non-overlapping slices
        for seq_len in range(max_len, self.min_sequence_length - 1, -1):
            candidate_sigs = all_sigs[-seq_len:]
            pat_hash = _hash_sequence(candidate_sigs)
            if pat_hash in self._emitted_hashes:
                continue

            matched_slices = self._find_non_overlapping_matches(all_sigs, candidate_sigs)
            if len(matched_slices) >= self.min_repetitions:
                trace_slices = [
                    [self._history[i][0] for i in range(start, start + seq_len)]
                    for start in matched_slices
                ]
                latest_trace = trace_slices[-1]
                skill = self.abstractor.abstract_trace(
                    latest_trace,
                    use_llm=self.use_llm_abstraction,
                    comparison_traces=trace_slices,
                )
                proposal = SKILL_PROPOSAL(
                    skill=skill,
                    pattern_hash=pat_hash,
                    occurrences=len(matched_slices),
                    sequence_length=seq_len,
                    process_name=skill.process_name,
                )
                self._emitted_hashes.add(pat_hash)
                self._proposals[proposal.proposal_id] = proposal

                if self.on_proposal is not None:
                    try:
                        self.on_proposal(proposal)
                    except Exception as e:
                        logger.debug(f"SKILL_PROPOSAL callback error: {e}")

                logger.info(
                    f"Detected repetitive pattern: {seq_len} steps x{len(matched_slices)} "
                    f"(hash={pat_hash}, skill={skill.name})"
                )
                return proposal

        return None

    def _find_non_overlapping_matches(
        self,
        all_sigs: List[Tuple[str, str, str]],
        target: List[Tuple[str, str, str]],
    ) -> List[int]:
        """Find all non-overlapping start indices of target inside all_sigs."""
        m = len(target)
        matches: List[int] = []
        i = 0
        limit = len(all_sigs) - m
        while i <= limit:
            if all_sigs[i : i + m] == target:
                matches.append(i)
                i += m
            else:
                i += 1
        return matches

    def accept_proposal(self, proposal_id: str, persist: bool = True) -> Optional[SkillTemplate]:
        """Accept a pending skill proposal and optionally save it to disk."""
        proposal = self._proposals.get(proposal_id)
        if not proposal:
            return None
        proposal.status = "accepted"
        self._accepted_skills[proposal.skill.skill_id] = proposal.skill
        if persist:
            try:
                self.abstractor.save_skill(proposal.skill)
            except Exception as e:
                logger.warning(f"Failed to persist accepted skill: {e}")
        return proposal.skill

    def reject_proposal(self, proposal_id: str) -> bool:
        """Reject a pending skill proposal."""
        proposal = self._proposals.get(proposal_id)
        if not proposal:
            return False
        proposal.status = "rejected"
        return True

    def get_pending_proposals(self) -> List[SKILL_PROPOSAL]:
        return [p for p in self._proposals.values() if p.status == "pending"]

    def get_accepted_skills(self) -> List[SkillTemplate]:
        return list(self._accepted_skills.values())

    def get_skill(self, skill_id: str) -> Optional[SkillTemplate]:
        return self._accepted_skills.get(skill_id)

    def reset(self) -> None:
        self._history.clear()
        self._emitted_hashes.clear()
        self._proposals.clear()
