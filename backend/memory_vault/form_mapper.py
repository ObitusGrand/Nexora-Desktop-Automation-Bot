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


# Aliases between FormMapper keys and StructuredVault.STANDARD_FIELDS
VAULT_KEY_ALIASES = {
    'name': ['full_name', 'name'],
    'first_name': ['first_name', 'firstname'],
    'last_name': ['last_name', 'lastname', 'surname'],
    'prn_roll': ['prn', 'prn_roll', 'roll_number', 'roll_no'],
    'github': ['github_url', 'github'],
    'linkedin': ['linkedin_url', 'linkedin'],
    'dob': ['date_of_birth', 'dob'],
    'zip_code': ['zip_code', 'postal_code', 'pincode', 'pin_code'],
    'university': ['university', 'college', 'institution', 'school'],
    'company': ['company', 'organization', 'employer'],
    'website': ['website', 'portfolio', 'portfolio_url', 'github_url'],
}

# Standard form field labels and their corresponding vault keys
FIELD_LABEL_MAP = {
    'first_name': ['first name', 'first_name', 'firstname', 'given name'],
    'last_name': ['last name', 'last_name', 'lastname', 'surname', 'family name'],
    'name': ['full_name', 'full name', 'name', 'your name', 'username', 'applicant name'],
    'email': ['email', 'e-mail', 'e_mail', 'email address', 'mail'],
    'phone': ['phone', 'phone number', 'mobile', 'mobile number', 'cell', 'contact number', 'contact'],
    'university': ['university', 'college', 'institution', 'school', 'institute'],
    'prn_roll': ['prn', 'roll number', 'roll no', 'roll_no', 'rollno', 'registration', 'registration number'],
    'github': ['github', 'git', 'github_url', 'github profile', 'github link'],
    'linkedin': ['linkedin', 'linkedin_url', 'linkedin-profile', 'linkedin profile', 'linkedin link'],
    'address': ['address', 'permanent_address', 'permanent address', 'street address', 'mailing address'],
    'city': ['city', 'town', 'hometown'],
    'state': ['state', 'province', 'region'],
    'zip_code': ['zip', 'zip code', 'zip_code', 'postal code', 'pincode', 'pin code'],
    'country': ['country', 'nation'],
    'nationality': ['nationality', 'citizenship'],
    'dob': ['date_of_birth', 'dob', 'birth_date', 'date of birth', 'birthday'],
    'gender': ['gender', 'sex'],
    'company': ['company', 'organization', 'employer', 'workplace'],
    'role': ['role', 'job title', 'position', 'designation'],
    'website': ['website', 'portfolio', 'personal site', 'blog', 'url'],
    'subject': ['subject', 'topic', 'title'],
    'message': ['message', 'comments', 'comment', 'note', 'notes', 'description', 'about you', 'bio'],
}

# Validation patterns
VALIDATION_PATTERNS = {
    'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
    'phone': r'^(\+\d{1,3}[- ]?)?\d{3,4}[- ]?\d{3,4}[- ]?\d{3,4}$',
    'prn_roll': r'^[A-Za-z0-9-]{4,16}$',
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
    
    NON_FORM_CHROME_LABELS = {
        "address and search bar",
        "search google or type a url",
        "search or enter web address",
        "search tabs",
        "find in page",
        "talk or chat with nexora",
        "filter ui elements",
        "bookmarks",
        "new tab",
    }

    @staticmethod
    def _normalize_label(label: str) -> str:
        """Lowercase and strip form decorators (*, :, required tags) from a label."""
        cleaned = (label or "").lower().strip()
        cleaned = re.sub(r"\(\s*(?:required|optional|\*)\s*\)", " ", cleaned)
        cleaned = re.sub(r"[*:?]+", " ", cleaned)
        return " ".join(cleaned.split())

    def match_label_to_key(self, label: str) -> Optional[FieldMatch]:
        """
        Map a form field label to a vault key (including dynamic user vault keys).

        Args:
            label: Extracted screen label (e.g., "Enter your Roll Number")

        Returns:
            FieldMatch if matched, None otherwise
        """
        label_lower = self._normalize_label(label)
        if not label_lower:
            return None
        if (
            label_lower in self.NON_FORM_CHROME_LABELS
            or "address and search bar" in label_lower
            or "type a url" in label_lower
            or "enter web address" in label_lower
            or "search tabs" in label_lower
            or "find in page" in label_lower
        ):
            return None

        best_match: Optional[FieldMatch] = None
        best_score = 0.0

        # Build candidate map combining standard FIELD_LABEL_MAP + custom keys in vault
        candidate_map: Dict[str, List[str]] = {k: list(v) for k, v in FIELD_LABEL_MAP.items()}
        try:
            vault_fields = self.vault.get_all_fields() if self.vault else {}
        except Exception:
            vault_fields = {}

        for vkey in vault_fields.keys():
            norm_vk = vkey.lower().strip()
            if not norm_vk:
                continue
            phrase = norm_vk.replace("_", " ")
            matched_existing = False
            for std_key, aliases in VAULT_KEY_ALIASES.items():
                if norm_vk in aliases or norm_vk == std_key:
                    candidate_map.setdefault(std_key, [])
                    if phrase not in candidate_map[std_key]:
                        candidate_map[std_key].append(phrase)
                    matched_existing = True
            if not matched_existing:
                candidate_map.setdefault(vkey, [])
                if phrase not in candidate_map[vkey]:
                    candidate_map[vkey].append(phrase)
                if norm_vk not in candidate_map[vkey]:
                    candidate_map[vkey].append(norm_vk)

        for key, keywords in candidate_map.items():
            for kw in keywords:
                kw_norm = kw.replace('_', ' ').strip()
                if not kw_norm:
                    continue
                score = 0.0
                if label_lower == kw or label_lower == kw_norm:
                    score = 1.0
                elif re.search(rf'\b{re.escape(kw_norm)}\b', label_lower) or re.search(rf'\b{re.escape(kw)}\b', label_lower):
                    # Prefer more specific multi-word phrase matches over generic single words (e.g. "first name" vs "name")
                    word_bonus = min(0.1, 0.05 * max(0, len(kw_norm.split()) - 1))
                    score = 0.85 + word_bonus
                elif kw_norm in label_lower or label_lower in kw_norm:
                    matched_words = sum(1 for w in label_lower.split() if w in kw_norm or kw_norm in w)
                    ratio = matched_words / max(1, len(label_lower.split()))
                    score = max(0.6, min(ratio, 0.8))

                if score > best_score and score > 0.2:
                    best_score = score
                    best_match = FieldMatch(
                        label=label,
                        key=key,
                        confidence=min(1.0, score),
                        field_type=self._infer_field_type(key),
                    )

        if best_match is not None:
            return best_match

        # Fallback: check if label contains vault key parts
        for key in candidate_map.keys():
            key_parts = [p for p in key.lower().replace('_', ' ').split() if len(p) >= 3]
            if any(re.search(rf'\b{re.escape(part)}\b', label_lower) for part in key_parts):
                return FieldMatch(
                    label=label,
                    key=key,
                    confidence=0.55,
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
        value_clean = (value or "").strip()
        if key == 'email':
            pattern = VALIDATION_PATTERNS['email']
            if re.match(pattern, value_clean):
                return {'valid': True, 'errors': [], 'normalized': value_clean}
            else:
                return {
                    'valid': False,
                    'errors': ['Invalid email format'],
                    'normalized': value_clean,
                }
        
        elif key == 'prn_roll':
            pattern = VALIDATION_PATTERNS['prn_roll']
            if re.match(pattern, value_clean):
                return {'valid': True, 'errors': [], 'normalized': value_clean}
            else:
                return {
                    'valid': False,
                    'errors': ['PRN/Roll number must be 4-16 alphanumeric characters'],
                    'normalized': value_clean,
                }
        
        elif key == 'phone':
            digits_only = re.sub(r'[\s\-\(\)\.]+', '', value_clean)
            if re.match(r'^\+?\d{7,15}$', digits_only):
                return {'valid': True, 'errors': [], 'normalized': value_clean}
            else:
                return {
                    'valid': False,
                    'errors': ['Invalid phone number format'],
                    'normalized': value_clean,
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
    
    def _get_vault_value_with_aliases(self, key: str) -> Optional[str]:
        """Look up a key in the vault, checking aliases and full_name derivation."""
        val = self.vault.get_field(key)
        if val:
            return val
        for alias in VAULT_KEY_ALIASES.get(key, []):
            val = self.vault.get_field(alias)
            if val:
                return val
        if key in ("first_name", "last_name"):
            full_name = self.vault.get_field("full_name") or self.vault.get_field("name")
            if full_name and full_name.strip():
                parts = full_name.strip().split()
                if key == "first_name":
                    return parts[0]
                if len(parts) > 1:
                    return " ".join(parts[1:])
        return None

    def needs_vault_prefill(self, key: str) -> bool:
        """Check if a field should be pre-filled from vault."""
        existing = self._get_vault_value_with_aliases(key)
        return existing is not None and existing != ''

    def get_vault_prefill(self, key: str) -> Optional[str]:
        """Get vault value for pre-filling."""
        return self._get_vault_value_with_aliases(key)
    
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
            if match.confidence >= 0.5 and match.key:
                vault_value = self._get_vault_value_with_aliases(match.key)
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

    def match_option_to_element(
        self,
        desired_option: str,
        elements: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """
        Ground a radio button, checkbox, or dropdown option value via SoM elements.
        """
        target_norm = (desired_option or "").strip().lower()
        if not target_norm:
            return None

        best_elem: Optional[Dict[str, Any]] = None
        best_score = 0.0
        for elem in elements:
            label = str(elem.get("label", "")).strip().lower()
            if not label:
                continue
            if label == target_norm:
                return elem
            if target_norm in label or label in target_norm:
                score = len(target_norm) / max(1, len(label))
                if score > best_score:
                    best_score = score
                    best_elem = elem
        return best_elem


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
