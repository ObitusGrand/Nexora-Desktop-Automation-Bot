"""
NEXORA Shadow Learning Pipeline
===============================
Captures user behavior patterns and stores them in the structured vault.

Features:
- Captures Label → Typed Value pairs from form fills
- Emits MEMORY_PROPOSAL events for new/unseen fields
- Stores behavior patterns with timestamps and confidence
- Supports pattern replay for automation
- Integrates with form mapper for proactive pre-filling
"""

import time
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

from backend.memory_vault.structured_db import StructuredVault
from backend.memory_vault.form_mapper import FormMapper, FieldMatch


# ============================================================
# Pattern dataclasses
# ============================================================

@dataclass
class BehaviorPattern:
    """A captured user behavior pattern."""
    pattern_id: str
    key: str  # Vault field key
    value: str  # User-typed value
    source: str  # "manual_fill" | "form_submission" | "import"
    timestamp: float
    confidence: float = 1.0  # How confident we are this is the right value
    times_seen: int = 1  # How many times this pattern was observed
    last_seen: float = field(default_factory=time.time)
    context: Dict[str, Any] = field(default_factory=dict)  # Additional context (app, window, etc.)


@dataclass
class MEMORY_PROPOSAL:
    """Event emitted when a new fill pattern is detected."""
    key: str
    value: str
    confidence: float
    source_field: str  # The form label that triggered this
    timestamp: float


# ============================================================
# Shadow Learning Pipeline
# ============================================================

class ShadowLearningPipeline:
    """
    Shadow learning pipeline for user behavior capture.

    Detects Label → Typed Value pairs when user manually fills unknown fields,
    emits MEMORY_PROPOSAL events, and stores patterns in the vault.
    """

    def __init__(self, vault: Optional[StructuredVault] = None, mapper: Optional[FormMapper] = None):
        """
        Initialize the shadow learning pipeline.

        Args:
            vault: StructuredVault instance for pattern storage
            mapper: FormMapper instance for label-key matching
        """
        self.vault = vault or StructuredVault()
        self.mapper = mapper or FormMapper()
        
        # Pattern storage
        self._patterns: Dict[str, BehaviorPattern] = {}
        self._proposal_callback: Optional[Callable[[MEMORY_PROPOSAL], None]] = None
        
        # Statistics
        self._total_proposals = 0
        self._accepted_proposals = 0
        self._rejected_proposals = 0

    def set_proposal_callback(self, callback: Callable[[MEMORY_PROPOSAL], None]) -> None:
        """
        Set callback for MEMORY_PROPOSAL events.
    
        Args:
            callback: Function that takes a MEMORY_PROPOSAL dict
        """
        self._proposal_callback = callback

    def emit_proposal(self, proposal: MEMORY_PROPOSAL) -> None:
        """
        Emit a MEMORY_PROPOSAL event.
    
        Args:
            proposal: The proposal to emit
        """
        if self._proposal_callback:
            self._proposal_callback(proposal)
        
        self._total_proposals += 1
        if proposal.confidence > 0.5:
            self._accepted_proposals += 1
        else:
            self._rejected_proposals += 1
        
        logger.debug(f"MEMORY_PROPOSAL emitted: {proposal.key} = {proposal.value} (conf: {proposal.confidence:.2f})")

    def capture_label_value(self, label: str, value: str, source: str = "manual_fill") -> Optional[BehaviorPattern]:
        """
        Capture a Label → Typed Value pair from user interaction.
        
        Args:
            label: The form label (e.g., "Enter your Roll Number")
            value: The user-typed value
            source: Source of the capture ("manual_fill", "form_submission", "import")
        
        Returns:
            BehaviorPattern if captured, None otherwise
        """
        # Map label to vault key
        match = self.mapper.match_label_to_key(label)
        if not match:
            logger.debug(f"No vault key mapping for label: '{label}'")
            return None
        
        key = match.key
        confidence = match.confidence
        
        # Check if we already have this pattern
        existing = self._get_pattern(key)
        if existing:
            # Update existing pattern
            existing.times_seen += 1
            existing.last_seen = time.time()
            
            # Update value if this is different (track both)
            if existing.value != value:
                # Store both as separate patterns or merge based on confidence
                if confidence > existing.confidence:
                    existing.value = value
                    existing.confidence = confidence
            return existing
        
        # Create new pattern
        pattern_id = f"pattern_{key}_{int(time.time() * 1000)}"
        pattern = BehaviorPattern(
            pattern_id=pattern_id,
            key=key,
            value=value,
            source=source,
            timestamp=time.time(),
            confidence=confidence,
        )
        
        # Try to set in vault
        existing_vault_value = self.vault.get_field(key)
        if existing_vault_value:
            # Vault already has a value - check if this is different
            if existing_vault_value != value:
                # This is a new observation - store with higher confidence if user-filled
                pattern.times_seen = 2
                pattern.confidence = max(confidence, pattern.confidence)
                # Emit proposal for the new value
                self._emit_proposal(key, value, confidence, label)
        else:
            # No existing vault value - this is a new field observation
            # Store to vault
            self.vault.set_field(key, value)
            self._emit_proposal(key, value, confidence, label)
        
        # Store in memory
        self._patterns[pattern_id] = pattern
        
        return pattern
    
    def _emit_proposal(self, key: str, value: str, confidence: float, source_field: str) -> None:
        """Emit a MEMORY_PROPOSAL event."""
        proposal = MEMORY_PROPOSAL(
            key=key,
            value=value,
            confidence=confidence,
            source_field=source_field,
            timestamp=time.time(),
        )
        self.emit_proposal(proposal)
    
    def _get_pattern(self, key: str) -> Optional[BehaviorPattern]:
        """Get existing pattern for a vault key."""
        for pattern in self._patterns.values():
            if pattern.key == key:
                return pattern
        return None
    
    def get_patterns_for_key(self, key: str) -> List[BehaviorPattern]:
        """Get all patterns for a vault key."""
        return [p for p in self._patterns.values() if p.key == key]
    
    def get_pattern_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        return {
            "total_patterns": len(self._patterns),
            "total_proposals": self._total_proposals,
            "accepted_proposals": self._accepted_proposals,
            "rejected_proposals": self._rejected_proposals,
            "registered_keys": len(self._patterns),
        }
    
    def get_vault_stats_integration(self) -> Dict[str, Any]:
        """Get vault stats combined with shadow learning data."""
        vault_stats = self.vault.get_vault_stats()
        pipeline_stats = self.get_pattern_stats()
        
        # Count filled fields
        filled_fields = vault_stats.get("filled_fields", 0)
        standard_fields = vault_stats.get("standard_fields", 15)
        
        return {
            **vault_stats,
            "shadow_patterns": pipeline_stats,
            "field_fill_ratio": filled_fields / standard_fields if standard_fields > 0 else 0,
            "patterns_by_key": {
                key: {
                    "times_seen": p.times_seen,
                    "confidence": p.confidence,
                    "source": p.source,
                    "last_seen": p.last_seen,
                }
                for key, p in self._patterns.items()
            },
        }


# ============================================================
# Convenience functions
# ============================================================

def create_shadow_pipeline(vault=None, mapper=None) -> ShadowLearningPipeline:
    """Create a shadow learning pipeline instance."""
    return ShadowLearningPipeline(vault=vault, mapper=mapper)


def capture_fill_event(label: str, value: str, source: str = "manual_fill", pipeline=None) -> Optional[BehaviorPattern]:
    """
    Convenience function to capture a fill event.
    
    Args:
        label: Form label
        value: User-typed value
        source: Source type
        pipeline: Optional ShadowLearningPipeline instance
    
    Returns:
        BehaviorPattern if captured
    """
    pl = pipeline or create_shadow_pipeline()
    return pl.capture_label_value(label, value, source)


# ============================================================
# Main block
# ============================================================

if __name__ == "__main__":
    print("Shadow Learning Pipeline - Quick Test")
    
    pipeline = create_shadow_pipeline()
    
    # Test capturing fill events
    test_cases = [
        ("Enter your Full Name", "John Doe"),
        ("Email Address", "john@example.com"),
        ("PRN / Roll Number", "12345"),
        ("Phone Number", "+1-555-123-4567"),
    ]
    
    for label, value in test_cases:
        pattern = pipeline.capture_label_value(label, value)
        if pattern:
            print(f'  Captured: "{label}" -> "{value}" (key: {pattern.key}, conf: {pattern.confidence:.2f})')
        else:
            print(f'  No match for: "{label}"')
    
    # Show stats
    stats = pipeline.get_pattern_stats()
    print(f'  Total proposals: {stats["total_proposals"]}')
    print(f'  Registered patterns: {stats["total_patterns"]}')
    
    # Vault integration stats
    vault_stats = pipeline.get_vault_stats_integration()
    print(f'  Vault fields: {vault_stats.get("filled_fields", 0)}/{vault_stats.get("standard_fields", 15)}')
    print(f'  Field fill ratio: {vault_stats.get("field_fill_ratio", 0):.2f}')
    
    pipeline.close() if hasattr(pipeline, 'close') else None
    print("Done!")
