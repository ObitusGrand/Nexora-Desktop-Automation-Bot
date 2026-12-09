"""
NEXORA Structured Database
==========================
Encrypted SQLite database for deterministic user profile fields.

Uses cryptography.fernet (AES-128/256) encryption for all stored values.
Key is derived via PBKDF2HMAC and stored in OS keyring (keyring library).

Deterministic fields:
- full_name, email, phone, university, prn, github_url, linkedin_url, address

Features:
- AES-encrypted values at rest
- Key management via OS keyring
- CRUD operations for profile fields
- Search by field name or value
- Export/import for backup
"""

import os
import sqlite3
import json
import base64
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    Fernet = None
    hashes = None
    PBKDF2HMAC = None
    CRYPTOGRAPHY_AVAILABLE = False

# Try to import keyring for OS keyring storage
try:
    import keyring
    KEYRING_AVAILABLE = True
except ImportError:
    KEYRING_AVAILABLE = False


# Default vault location
DEFAULT_VAULT_PATH = Path("./data/vault/nexora_vault.db")
KEYRING_SERVICE = "nexora"
KEYRING_USERNAME = "vault_master_key"


class VaultKeyManager:
    """
    Manages the master encryption key for the vault.
    
    Uses OS keyring (Windows Credential Manager, macOS Keychain, Linux Secret Service)
    to store the master key securely. Falls back to environment variable or file.
    """
    
    def __init__(self, service: str = KEYRING_SERVICE, username: str = KEYRING_USERNAME):
        self.service = service
        self.username = username
        self._cached_key: Optional[bytes] = None
    
    def get_or_create_key(self, password: Optional[str] = None) -> bytes:
        """
        Get the master key from keyring, or create a new one.
        
        Args:
            password: Optional password for key derivation (PBKDF2)
        
        Returns:
            Fernet-compatible key (32 bytes, base64-encoded)
        """
        if not CRYPTOGRAPHY_AVAILABLE:
            raise ImportError("cryptography is required for VaultKeyManager")
        if self._cached_key:
            return self._cached_key
        
        # Try to get from keyring
        if KEYRING_AVAILABLE:
            try:
                stored_key = keyring.get_password(self.service, self.username)
                if stored_key:
                    self._cached_key = stored_key.encode('utf-8')
                    return self._cached_key
            except Exception:
                pass
        
        # Try environment variable
        env_key = os.environ.get("NEXORA_VAULT_KEY")
        if env_key:
            self._cached_key = env_key.encode('utf-8')
            return self._cached_key
        
        # Generate new key
        if password:
            # Derive key from password using PBKDF2
            salt = os.urandom(16)
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=32,
                salt=salt,
                iterations=480000,
            )
            key = base64.urlsafe_b64encode(kdf.derive(password.encode('utf-8')))
            self._cached_key = key
        else:
            # Generate random key
            key = Fernet.generate_key()
            self._cached_key = key
        
        # Store in keyring if available
        if KEYRING_AVAILABLE:
            try:
                keyring.set_password(self.service, self.username, self._cached_key.decode('utf-8'))
            except Exception:
                pass
        
        return self._cached_key
    
    def derive_key_from_password(self, password: str, salt: Optional[bytes] = None) -> tuple:
        """
        Derive a Fernet key from a password using PBKDF2.
        
        Returns:
            (key, salt) tuple
        """
        if salt is None:
            salt = os.urandom(16)
        
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=480000,
        )
        key = base64.urlsafe_b64encode(kdf.derive(password.encode('utf-8')))
        return key, salt


class StructuredVault:
    """
    Encrypted SQLite database for user profile fields.
    
    All values are encrypted with Fernet (AES-128/256) before storage.
    """
    
    # Standard profile fields
    STANDARD_FIELDS = {
        'full_name': 'Full name',
        'email': 'Email address',
        'phone': 'Phone number',
        'university': 'University/Institution',
        'prn': 'PRN/Roll number',
        'github_url': 'GitHub URL',
        'linkedin_url': 'LinkedIn URL',
        'address': 'Physical address',
        'date_of_birth': 'Date of birth',
        'gender': 'Gender',
        'nationality': 'Nationality',
        'city': 'City',
        'state': 'State/Province',
        'zip_code': 'ZIP/Postal code',
        'country': 'Country',
    }
    
    def __init__(
        self,
        db_path: Optional[str] = None,
        master_key: Optional[bytes] = None,
        password: Optional[str] = None,
    ):
        """
        Initialize the structured vault.
        
        Args:
            db_path: Path to SQLite database file
            master_key: Fernet key (32 bytes, base64-encoded). If None, uses keyring.
            password: Password for key derivation (alternative to master_key)
        """
        if not CRYPTOGRAPHY_AVAILABLE:
            raise ImportError("cryptography is required for StructuredVault")
        self.db_path = Path(db_path) if db_path else DEFAULT_VAULT_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize key manager
        self.key_manager = VaultKeyManager()
        
        if master_key:
            self._key = master_key
        elif password:
            salt_path = self.db_path.with_suffix(self.db_path.suffix + ".salt")
            if salt_path.exists():
                salt = salt_path.read_bytes()
                self._key, _ = self.key_manager.derive_key_from_password(password, salt=salt)
            else:
                self._key, salt = self.key_manager.derive_key_from_password(password)
                salt_path.write_bytes(salt)
        else:
            self._key = self.key_manager.get_or_create_key()
        
        self._fernet = Fernet(self._key)
        
        # Initialize database
        self._init_db()
    
    def _init_db(self):
        """Initialize the SQLite database schema."""
        conn = sqlite3.connect(str(self.db_path))
        try:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS profile_fields (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    field_name TEXT UNIQUE NOT NULL,
                    field_value_encrypted TEXT NOT NULL,
                    field_type TEXT DEFAULT 'text',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}'
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS vault_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            cursor.execute("""
                INSERT OR IGNORE INTO vault_metadata (key, value) VALUES ('created_at', ?)
            """, (datetime.now().isoformat(),))
            conn.commit()
        finally:
            conn.close()
    
    def _encrypt(self, value: str) -> str:
        """Encrypt a value using Fernet."""
        return self._fernet.encrypt(value.encode('utf-8')).decode('utf-8')
    
    def _decrypt(self, encrypted: str) -> str:
        """Decrypt a value using Fernet."""
        return self._fernet.decrypt(encrypted.encode('utf-8')).decode('utf-8')
    
    def set_field(self, field_name: str, value: str, 
                  field_type: str = 'text', metadata: Optional[Dict] = None) -> bool:
        """
        Set a profile field value (encrypted at rest).
        
        Args:
            field_name: Field name (e.g., 'email', 'full_name')
            value: Value to store
            field_type: Type of field ('text', 'url', 'phone', 'date', etc.)
            metadata: Optional metadata dict
        
        Returns:
            True if successful
        """
        try:
            encrypted = self._encrypt(value)
            now = datetime.now().isoformat()
            metadata_json = json.dumps(metadata or {})
            
            conn = sqlite3.connect(str(self.db_path))
            try:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO profile_fields (field_name, field_value_encrypted, field_type, created_at, updated_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(field_name) DO UPDATE SET
                        field_value_encrypted = excluded.field_value_encrypted,
                        field_type = excluded.field_type,
                        updated_at = excluded.updated_at,
                        metadata = excluded.metadata
                """, (field_name, encrypted, field_type, now, now, metadata_json))
                conn.commit()
            finally:
                conn.close()
            return True
        except Exception as e:
            print(f"Failed to set field {field_name}: {e}")
            return False
    
    def get_field(self, field_name: str) -> Optional[str]:
        """
        Get a profile field value (decrypted).
        
        Args:
            field_name: Field name
        
        Returns:
            Decrypted value, or None if not found
        """
        try:
            conn = sqlite3.connect(str(self.db_path))
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT field_value_encrypted FROM profile_fields WHERE field_name = ?",
                    (field_name,)
                )
                row = cursor.fetchone()
            finally:
                conn.close()
            
            if row:
                return self._decrypt(row[0])
            return None
        except Exception as e:
            print(f"Failed to get field {field_name}: {e}")
            return None
    
    def get_all_fields(self) -> Dict[str, str]:
        """
        Get all profile fields (decrypted).
        
        Returns:
            Dictionary of field_name -> value
        """
        result = {}
        try:
            conn = sqlite3.connect(str(self.db_path))
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT field_name, field_value_encrypted FROM profile_fields")
                rows = cursor.fetchall()
            finally:
                conn.close()

            for row in rows:
                try:
                    result[row[0]] = self._decrypt(row[1])
                except Exception:
                    pass
        except Exception as e:
            print(f"Failed to get all fields: {e}")
        
        return result
    
    def delete_field(self, field_name: str) -> bool:
        """Delete a profile field."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            try:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM profile_fields WHERE field_name = ?", (field_name,))
                conn.commit()
            finally:
                conn.close()
            return True
        except Exception as e:
            print(f"Failed to delete field {field_name}: {e}")
            return False
    
    def field_exists(self, field_name: str) -> bool:
        """Check if a field exists."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT 1 FROM profile_fields WHERE field_name = ?", (field_name,))
                exists = cursor.fetchone() is not None
            finally:
                conn.close()
            return exists
        except Exception:
            return False
    
    def search_fields(self, query: str) -> List[Dict[str, Any]]:
        """
        Search fields by name or value (decrypted search).
        
        Args:
            query: Search query
        
        Returns:
            List of matching field dicts
        """
        results = []
        query_lower = query.lower()
        
        for field_name, value in self.get_all_fields().items():
            if query_lower in field_name.lower() or query_lower in value.lower():
                results.append({
                    'field_name': field_name,
                    'value': value,
                    'description': self.STANDARD_FIELDS.get(field_name, field_name),
                })
        
        return results
    
    def get_field_metadata(self, field_name: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a field."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute(
                "SELECT field_type, created_at, updated_at, metadata FROM profile_fields WHERE field_name = ?",
                (field_name,)
            )
            row = cursor.fetchone()
            conn.close()
            
            if row:
                return {
                    'field_type': row[0],
                    'created_at': row[1],
                    'updated_at': row[2],
                    'metadata': json.loads(row[3]) if row[3] else {},
                }
            return None
        except Exception:
            return None
    
    def export_vault(self, export_path: str, password: Optional[str] = None) -> bool:
        """
        Export vault data to an encrypted file.
        
        Args:
            export_path: Path to export file
            password: Optional password for export encryption
        
        Returns:
            True if successful
        """
        try:
            data = self.get_all_fields()
            export_data = json.dumps(data, indent=2)
            
            if password:
                key, salt = self.key_manager.derive_key_from_password(password)
                fernet = Fernet(key)
                encrypted = fernet.encrypt(export_data.encode('utf-8'))
                # Prepend salt for decryption
                output = salt + encrypted
            else:
                output = export_data.encode('utf-8')
            
            with open(export_path, 'wb') as f:
                f.write(output)
            
            return True
        except Exception as e:
            print(f"Export failed: {e}")
            return False
    
    def import_vault(self, import_path: str, password: Optional[str] = None) -> bool:
        """
        Import vault data from an encrypted file.
        
        Args:
            import_path: Path to import file
            password: Password used for export encryption
        
        Returns:
            True if successful
        """
        try:
            with open(import_path, 'rb') as f:
                data = f.read()
            
            if password:
                salt = data[:16]
                encrypted = data[16:]
                key, _ = self.key_manager.derive_key_from_password(password, salt)
                fernet = Fernet(key)
                decrypted = fernet.decrypt(encrypted)
                import_data = json.loads(decrypted.decode('utf-8'))
            else:
                import_data = json.loads(data.decode('utf-8'))
            
            for field_name, value in import_data.items():
                self.set_field(field_name, value)
            
            return True
        except Exception as e:
            print(f"Import failed: {e}")
            return False
    
    def get_vault_stats(self) -> Dict[str, Any]:
        """Get vault statistics."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM profile_fields")
            count = cursor.fetchone()[0]
            conn.close()
            
            return {
                'total_fields': count,
                'db_path': str(self.db_path),
                'db_size_bytes': self.db_path.stat().st_size if self.db_path.exists() else 0,
                'standard_fields': len(self.STANDARD_FIELDS),
                'filled_fields': len(self.get_all_fields()),
            }
        except Exception:
            return {}


if __name__ == "__main__":
    print("Structured Vault - Quick Test")
    
    vault = StructuredVault()
    
    # Set some fields
    vault.set_field('full_name', 'John Doe')
    vault.set_field('email', 'john@example.com')
    vault.set_field('university', 'MIT')
    vault.set_field('prn', '12345')
    
    # Get fields
    print(f"Full name: {vault.get_field('full_name')}")
    print(f"Email: {vault.get_field('email')}")
    print(f"All fields: {vault.get_all_fields()}")
    
    # Search
    results = vault.search_fields('john')
    print(f"Search 'john': {results}")
    
    # Stats
    print(f"Stats: {vault.get_vault_stats()}")
    
    print("Done!")
