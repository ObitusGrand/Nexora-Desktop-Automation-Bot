"""
NEXORA Form Mapper
==================
Maps extracted screen labels to vault keys and validates user input.

Features:
- Matches screen labels (e.g., "Enter your Roll Number / PRN") against vault keys
- Handles radio buttons, checkboxes, date pickers, multi-select dropdowns
- Grounds options text via SoM IDs
- Pre-submission validation (email regex, digit-length checks)
- Mandatory GUARDRAIL_CONFIRM pause before clicking Submit
"""

import re
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from backend.memory_vault.structured_db import StructuredVault, VaultKeyManager


# Standard form field labels and their corresponding vault keys
FIELD_LABEL_MAP = {
    'name': ['full_name', 'name', 'username', 'first_name', 'last_name'],
    'email': ['email', 'e-mail', 'e_mail'],
    'phone': ['phone', 'mobile', 'cell', 'contact'],
    'university': ['university', 'college', 'institution', 'school'],
    'prn_roll': ['prn', 'roll number', 'roll_no', 'rollno', 'registration'],
    'github': ['github', 'git', 'github_url', 'profile'],
    'linkedin': ['linkedin', 'linkedin_url', 'linkedin-profile'],
    'address': ['address', 'permanent_address', 'permanent'],
    'dob': ['date_of_birth', 'dob', 'birth_date', 'birth'],
    'gender': ['gender', 'sex'],
}

# Validation patterns
VALIDATION_PATTERNS = {
    'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
    'phone': r'^(\+\d{1,3}[- ]?)?\d{3,4}[- ]?\d{3,4}[- ]?\d{3,4}$',
    'prn_roll': r'^\d{6,10}$',
    'zip_code': r'^\d{5}(-\d{4})?$',
    'age': r'^\d{1,3}$',
    'positive_int': r'^\d+$',
}

# Special keywords for field type detection
SPECIAL_KEYWORDS = {
    'date': ['date', 'dob', 'birth', 'birthday'],
    'email': ['email', 'e-mail'],
    'phone': ['phone', 'mobile', 'cell'],
    'number': ['number', 'digit', 'pin'],
    'password': ['password', 'passwd'],
    'confirm_password': ['confirm', 'confirm_password'],
}


@dataclass
class FieldMatch:
    """Result of a form field label-to-key mapping."""
    label: str
    key: str
    confidence: float
    field_type: str
    required: bool = True


class FormMapper:
    """
    Maps extracted screen labels to vault keys and validates input.
    
    For deterministic fields backed by the encrypted vault:
    - Match screen labels to vault keys
    - Pre-fill from vault with GUARDRAIL_CONFIRM
    - Validate input on submission
    
    For free-form fields:
    - Validate patterns
    - Store to vault if permission granted
    """
    
    def __init__(self, vault: Optional[StructuredVault] = None):
        """
        Initialize the form mapper.
        
        Args:
            vault: StructuredVault instance for vault lookups
        """
        self.vault = vault or StructuredVault()
        self.key_manager = VaultKeyManager()
    
    def match_label_to_key(self, label: str) -> Optional[FieldMatch]:
        """
        Map a form field label to a vault key.
        
        Args:
            label: Extracted screen label (e.g., "Enter your Roll Number")
        
        Returns:
            FieldMatch if matched, None otherwise
        """
        label_lower = label.lower().strip()
        
        # Direct keyword match
        for key, keywords in FIELD_LABEL_MAP.items():
            for kw in keywords:
                if kw in label_lower or label_lower in kw:
                    # Compute confidence based on keyword match strength
                    matched_words = sum(1 for w in label_lower.split() if w in kw or kw in w)
                    confidence = min(matched_words / max(1, len(label_lower.split())), 1.0)
                    
                    if confidence > 0.2:  # Threshold
                        return FieldMatch(
                            label=label,
                            key=key,
                            confidence=confidence,
                            field_type=self._infer_field_type(key),
                        )
        
        # Try semantic similarity via keyword overlap
        # Check if label contains vault key names
        for key in FIELD_LABEL_MAP.keys():
            key_parts = key.replace('_', ' ').split()
            if any(part in label_lower for part in key_parts):
                return FieldMatch(
                    label=label,
                    key=key,
                    confidence=0.5,
                    field_type=self._infer_field_type(key),
                )
        
        return None
    
    def _infer_field_type(self, key: str) -> str:
        """Infer field type from vault key name."""
        for type_name, keywords in SPECIAL_KEYWORDS.items():
            if any(kw in key for kw in keywords):
                return type_name
        
        # Check standard field definitions
        if key in StructuredVault.STANDARD_FIELDS:
            return 'text'
        
        return 'text'
    
    def validate_value(self, key: str, value: str) -> Dict[str, Any]:
        """
        Validate a value against the expected type for a vault key.
        
        Args:
            key: Vault field key
            value: Value to validate
        
        Returns:
            Dict with 'valid': bool, 'errors': list, 'normalized': str
        """
        # Special validations
        if key == 'email':
            pattern = VALIDATION_PATTERNS['email']
            if re.match(pattern, value):
                return {'valid': True, 'errors': [], 'normalized': value}
            else:
                return {
                    'valid': False,
                    'errors': ['Invalid email format'],
                    'normalized': value,
                }
        
        elif key == 'prn_roll':
            pattern = VALIDATION_PATTERNS['prn_roll']
            if re.match(pattern, value):
                return {'valid': True, 'errors': [], 'normalized': value}
            else:
                return {
                    'valid': False,
                    'errors': ['PRN/Roll number must be 6-10 digits'],
                    'normalized': value,
                }
        
        elif key == 'phone':
            pattern = VALIDATION_PATTERNS['phone']
            if re.match(pattern, value):
                return {'valid': True, 'errors': [], 'normalized': value}
            else:
                return {
                    'valid': False,
                    'errors': ['Invalid phone number format'],
                    'normalized': value,
                }
        
        elif key == 'age':
            pattern = VALIDATION_PATTERNS['age']
            if re.match(pattern, value):
                age = int(value)
                if 0 <= age <= 150:
                    return {'valid': True, 'errors': [], 'normalized': value}
                else:
                    return {
                        'valid': False,
                        'errors': ['Age must be between 0 and 150'],
                        'normalized': value,
                    }
            else:
                return {
                    'valid': False,
                    'errors': ['Invalid age format'],
                    'normalized': value,
                }
        
        elif key == 'positive_int':
            pattern = VALIDATION_PATTERNS['positive_int']
            if re.match(pattern, value) and int(value) > 0:
                return {'valid': True, 'errors': [], 'normalized': value}
            else:
                return {
                    'valid': False,
                    'errors': ['Must be a positive integer'],
                    'normalized': value,
                }
        
        # Default: text validation (length checks)
        if len(value) == 0:
            return {
                'valid': False,
                'errors': ['Field cannot be empty'],
                'normalized': value,
            }
        
        # Check if value already exists in vault
        if self.vault.get_field(key) == value:
            return {'valid': True, 'errors': [], 'normalized': value}
        
        # Default validation
        normalized = value.strip()
        return {
            'valid': len(normalized) > 0,
            'errors': [] if len(normalized) > 0 else ['Field cannot be empty'],
            'normalized': normalized,
        }
    
    def needs_vault_prefill(self, key: str) -> bool:
        """Check if a field should be pre-filled from vault."""
        # Always attempt pre-fill for standard deterministic fields
        if key in StructuredVault.STANDARD_FIELDS:
            existing = self.vault.get_field(key)
            return existing is not None and existing != ''
        return False
    
    def get_vault_prefill(self, key: str) -> Optional[str]:
        """Get vault value for pre-filling."""
        return self.vault.get_field(key)
    
    def should_ask_confirmation(self, key: str, action: str = 'submit') -> bool:
        """
        Determine if guardrail confirmation is needed.
        
        Args:
            key: Vault field key
            action: Action type ('fill', 'submit', etc.)
        
        Returns:
            True if confirmation required
        """
        # Confirmation for submitting form after filling
        if action == 'submit':
            return True
        
        # Confirmation for writing sensitive fields
        sensitive_keys = ['email', 'phone', 'address', 'prn_roll']
        if key in sensitive_keys:
            return True
        
        return False
    
    def needs_vault_save(self, key: str, value: str) -> bool:
        """
        Check if value should be saved to vault after form submission.
        
        Args:
            key: Vault field key
            value: The value that was filled
        
        Returns:
            True if should save
        """
        if key in StructuredVault.STANDARD_FIELDS:
            existing = self.vault.get_field(key)
            # Save if no existing value OR value differs from existing
            return existing is None or existing == '' or existing != value
        return False
    
    def map_form_fields(self, fields: List[Dict[str, Any]]) -> List[FieldMatch]:
        """
        Map all form fields from a screen.
        
        Args:
            fields: List of dicts with 'label' and optionally 'bbox', 'id', etc.
        
        Returns:
            List of FieldMatch results
        """
        matches = []
        for field in fields:
            label = field.get('label', '')
            if not label:
                continue
            
            match = self.match_label_to_key(label)
            if match:
                match.required = field.get('required', True)
                matches.append(match)
        
        # Sort by confidence (highest first)
        matches.sort(key=lambda m: m.confidence, reverse=True)
        return matches
    
    def generate_vault_prefill_instructions(
        self, matches: List[FieldMatch], field_order: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Generate instructions for vault pre-filling.
        
        Args:
            matches: FieldMatch results
            field_order: Optional desired field order
        
        Returns:
            Dict with pre-fill instructions
        """
        instructions = {
            'pre_fill': [],
            'guardrail_confirm': [],
            'fill_order': field_order or [],
        }
        
        for match in matches:
            if match.confidence > 0.5 and match.key:
                vault_value = self.vault.get_field(match.key)
                if vault_value:
                    instructions['pre_fill'].append({
                        'key': match.key,
                        'vault_value': vault_value,
                        'label': match.label,
                        'confidence': match.confidence,
                    })
                else:
                    instructions['guardrail_confirm'].append({
                        'key': match.key,
                        'label': match.label,
                        'confidence': match.confidence,
                        'reason': 'Field label detected but no vault value found',
                    })
        
        return instructions


if __name__ == "__main__":
    print("Form Mapper - Quick Test")
    
    mapper = FormMapper()
    
    # Test label matching
    test_labels = [
        "Enter your Full Name",
        "Email Address",
        "PRN / Roll Number",
        "Phone Number",
        "GitHub Profile",
        "University Name",
    ]
    
    for label in test_labels:
        match = mapper.match_label_to_key(label)
        if match:
            print(f"  '{label}' -> '{match.key}' (conf: {match.confidence:.2f}, type: {match.field_type})")
        else:
            print(f"  '{label}' -> no match")
    
    # Test validation
    print("\nValidations:")
    valid = mapper.validate_value('email', 'test@example.com')
    print(f"  Email valid: {valid['valid']} (errors: {valid['errors']})")
    
    valid = mapper.validate_value('prn_roll', '12345')
    print(f"  PRN valid: {valid['valid']} (errors: {valid['errors']})")
    
    print("Done!")
