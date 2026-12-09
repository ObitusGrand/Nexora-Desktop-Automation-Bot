"""
NEXORA Memory Vault Package
===========================
Encrypted structured SQLite vault, ChromaDB vector store, and semantic form mapper.
"""

from backend.memory_vault.form_mapper import FieldMatch, FormMapper
from backend.memory_vault.structured_db import StructuredVault, VaultKeyManager


def __getattr__(name: str):
    if name == "VectorStore":
        from backend.memory_vault.vector_store import VectorStore
        return VectorStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FieldMatch",
    "FormMapper",
    "StructuredVault",
    "VaultKeyManager",
    "VectorStore",
]
