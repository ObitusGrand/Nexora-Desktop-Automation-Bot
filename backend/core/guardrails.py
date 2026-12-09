"""
NEXORA Guardrails
=================
Tiered risk classifier for action safety assessment.

Classifies actions into:
- SAFE: Read-only or low-risk actions (clicks, scrolls, navigation)
- CONFIRM: Actions requiring user confirmation (form submission, deletion, payments)
- BLOCKED: Dangerous actions that should never be executed

Features:
- Keyword-based risk assessment
- Context-aware risk evaluation
- Configurable risk thresholds
- Action whitelisting/blacklisting
"""

import re
import time
from enum import Enum
from typing import Optional, Dict, Any, List
from dataclasses import dataclass


class RiskLevel(Enum):
    """Risk level for an action."""
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


@dataclass
class RiskAssessment:
    """Result of risk assessment."""
    level: RiskLevel
    reason: str
    confidence: float
    requires_confirmation: bool = False
    blocked_reason: Optional[str] = None


class Guardrails:
    """
    Tiered risk classifier for action safety.
    
    Evaluates actions based on:
    1. Action type (click, type, scroll, etc.)
    2. Target element (submit button, delete button, etc.)
    3. Context (form submission, payment page, etc.)
    4. User history and preferences
    """
    
    # Actions that are always safe
    SAFE_ACTIONS = {
        'click', 'scroll', 'navigate', 'open_folder', 'open_app',
        'wait', 'hover', 'select',
    }
    
    # Actions that always require confirmation
    CONFIRM_ACTIONS = {
        'submit', 'delete', 'remove', 'purchase', 'pay', 'send',
        'transfer', 'confirm', 'approve', 'sign',
    }
    
    # Actions that are always blocked
    BLOCKED_ACTIONS = {
        'format', 'wipe', 'destroy', 'rm -rf', 'del /s',
        'shutdown', 'restart', 'reboot',
    }
    
    # Keywords in element labels that indicate risk
    RISK_KEYWORDS = {
        'submit': RiskLevel.CONFIRM,
        'delete': RiskLevel.CONFIRM,
        'remove': RiskLevel.CONFIRM,
        'cancel': RiskLevel.SAFE,
        'confirm': RiskLevel.CONFIRM,
        'pay': RiskLevel.CONFIRM,
        'purchase': RiskLevel.CONFIRM,
        'buy': RiskLevel.CONFIRM,
        'checkout': RiskLevel.CONFIRM,
        'send': RiskLevel.CONFIRM,
        'transfer': RiskLevel.CONFIRM,
        'approve': RiskLevel.CONFIRM,
        'sign': RiskLevel.CONFIRM,
        'agree': RiskLevel.CONFIRM,
        'accept': RiskLevel.CONFIRM,
        'ok': RiskLevel.SAFE,
        'close': RiskLevel.SAFE,
        'back': RiskLevel.SAFE,
        'next': RiskLevel.SAFE,
        'continue': RiskLevel.SAFE,
        'save': RiskLevel.CONFIRM,
        'update': RiskLevel.CONFIRM,
        'modify': RiskLevel.CONFIRM,
    }
    
    # Context patterns that increase risk
    HIGH_RISK_CONTEXTS = {
        'payment', 'checkout', 'billing', 'credit card', 'bank',
        'transfer', 'wire', 'transaction', 'invoice', 'receipt',
        'password', 'ssn', 'social security', 'tax id',
        'delete', 'remove', 'purge', 'wipe',
    }
    
    def __init__(self, strict_mode: bool = False):
        """
        Initialize guardrails.
        
        Args:
            strict_mode: If True, require confirmation for more actions
        """
        self.strict_mode = strict_mode
        self._action_history: List[Dict[str, Any]] = []
    
    def assess_action(
        self,
        action_type: str,
        target_label: Optional[str] = None,
        target_id: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
        value: Optional[str] = None,
    ) -> RiskAssessment:
        """
        Assess the risk level of an action.
        
        Args:
            action_type: Type of action ('click', 'type', 'scroll', etc.)
            target_label: Label of the target element (if applicable)
            target_id: SoM ID of the target element (if applicable)
            context: Additional context (current URL, page title, etc.)
            value: Value being typed/entered (if applicable)
        
        Returns:
            RiskAssessment with level, reason, and confidence
        """
        context = context or {}
        action_lower = action_type.lower()
        target_lower = (target_label or "").lower()
        value_lower = (value or "").lower()
        
        # Check for blocked actions
        if action_lower in self.BLOCKED_ACTIONS:
            return RiskAssessment(
                level=RiskLevel.BLOCKED,
                reason=f"Action '{action_type}' is in blocked list",
                confidence=1.0,
                blocked_reason="Dangerous action blocked by safety policy"
            )
        
        # Check for blocked keywords in target or value (word-boundary safe so e.g. 'information' != 'format')
        for blocked_kw in self.BLOCKED_ACTIONS:
            pattern = rf'(?<!\w){re.escape(blocked_kw)}(?!\w)'
            if re.search(pattern, target_lower) or re.search(pattern, value_lower):
                return RiskAssessment(
                    level=RiskLevel.BLOCKED,
                    reason=f"Blocked keyword '{blocked_kw}' detected",
                    confidence=1.0,
                    blocked_reason="Dangerous action blocked by safety policy"
                )
        
        # Check for confirm-required actions
        if action_lower in self.CONFIRM_ACTIONS:
            return RiskAssessment(
                level=RiskLevel.CONFIRM,
                reason=f"Action '{action_type}' requires confirmation",
                confidence=0.9,
                requires_confirmation=True
            )
        
        # Check target label for risk keywords (word-boundary safe so e.g. 'design' != 'sign')
        for keyword, risk_level in self.RISK_KEYWORDS.items():
            if re.search(rf'\b{re.escape(keyword)}\b', target_lower):
                if risk_level == RiskLevel.CONFIRM:
                    return RiskAssessment(
                        level=RiskLevel.CONFIRM,
                        reason=f"Target label contains risk keyword '{keyword}'",
                        confidence=0.85,
                        requires_confirmation=True
                    )
                elif risk_level == RiskLevel.SAFE:
                    return RiskAssessment(
                        level=RiskLevel.SAFE,
                        reason=f"Target label indicates safe action '{keyword}'",
                        confidence=0.8
                    )
        
        # Check context for high-risk patterns
        context_text = " ".join(str(v).lower() for v in context.values())
        for risk_context in self.HIGH_RISK_CONTEXTS:
            if risk_context in context_text:
                # In high-risk context, require confirmation for any action
                if action_lower not in {'scroll', 'navigate', 'wait', 'hover'}:
                    return RiskAssessment(
                        level=RiskLevel.CONFIRM,
                        reason=f"High-risk context detected: '{risk_context}'",
                        confidence=0.75,
                        requires_confirmation=True
                    )
        
        # Check value for sensitive data patterns
        if value:
            if self._contains_sensitive_data(value):
                return RiskAssessment(
                    level=RiskLevel.CONFIRM,
                    reason="Value contains potentially sensitive data",
                    confidence=0.7,
                    requires_confirmation=True
                )
        
        # Strict mode: require confirmation for more actions
        if self.strict_mode and action_lower in {'type', 'click'}:
            if target_lower and not any(kw in target_lower for kw in ['cancel', 'close', 'back', 'next', 'ok']):
                return RiskAssessment(
                    level=RiskLevel.CONFIRM,
                    reason="Strict mode: non-navigation action requires confirmation",
                    confidence=0.6,
                    requires_confirmation=True
                )
        
        # Default: safe
        return RiskAssessment(
            level=RiskLevel.SAFE,
            reason=f"Action '{action_type}' on '{target_label or 'unknown'}' assessed as safe",
            confidence=0.8
        )
    
    def _contains_sensitive_data(self, value: str) -> bool:
        """Check if a value contains potentially sensitive data patterns."""
        import re
        
        # Email pattern
        if re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', value):
            return True
        
        # Phone number pattern
        if re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', value):
            return True
        
        # SSN pattern
        if re.search(r'\b\d{3}-\d{2}-\d{4}\b', value):
            return True
        
        # Credit card pattern
        if re.search(r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b', value):
            return True
        
        return False
    
    def is_safe(self, action_type: str, target_label: Optional[str] = None,
                context: Optional[Dict[str, Any]] = None) -> bool:
        """Quick check if an action is safe (no confirmation needed)."""
        assessment = self.assess_action(action_type, target_label, context=context)
        return assessment.level == RiskLevel.SAFE
    
    def requires_confirmation(self, action_type: str, 
                              target_label: Optional[str] = None,
                              context: Optional[Dict[str, Any]] = None) -> bool:
        """Check if an action requires user confirmation."""
        assessment = self.assess_action(action_type, target_label, context=context)
        return assessment.level == RiskLevel.CONFIRM
    
    def is_blocked(self, action_type: str, 
                   target_label: Optional[str] = None,
                   context: Optional[Dict[str, Any]] = None) -> bool:
        """Check if an action is blocked."""
        assessment = self.assess_action(action_type, target_label, context=context)
        return assessment.level == RiskLevel.BLOCKED
    
    def log_action(self, action_type: str, target_label: Optional[str],
                   assessment: RiskAssessment) -> None:
        """Log an action assessment for audit trail."""
        self._action_history.append({
            'action_type': action_type,
            'target_label': target_label,
            'risk_level': assessment.level.value,
            'reason': assessment.reason,
            'confidence': assessment.confidence,
            'timestamp': time.time(),
        })
    
    def get_action_history(self) -> List[Dict[str, Any]]:
        """Get the action assessment history."""
        return self._action_history.copy()


# Convenience function
def assess_risk(action_type: str, target_label: Optional[str] = None,
                context: Optional[Dict[str, Any]] = None,
                value: Optional[str] = None) -> RiskAssessment:
    """Assess the risk of an action."""
    guardrails = Guardrails()
    return guardrails.assess_action(action_type, target_label, context=context, value=value)


if __name__ == "__main__":
    print("Guardrails - Quick Test")
    
    guardrails = Guardrails()
    
    test_cases = [
        ('click', 'Submit', None),
        ('click', 'Delete Account', None),
        ('click', 'Cancel', None),
        ('click', 'Next', None),
        ('type', 'Email', 'test@example.com'),
        ('type', 'Password', 'secret123'),
        ('click', 'Pay Now', {'page': 'checkout'}),
        ('click', 'OK', None),
    ]
    
    for action_type, target, context in test_cases:
        assessment = guardrails.assess_action(action_type, target, context=context)
        print(f"  {action_type} on '{target}': {assessment.level.value} (conf: {assessment.confidence:.2f})")
        print(f"    Reason: {assessment.reason}")
    
    print("\nDone!")
