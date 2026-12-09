"""
NEXORA Vector Store
===================
Local ChromaDB vector store for long-form biographical/project context.

Stores:
- Long-form answers (e.g., "Describe your experience with AI projects")
- Episodic memory (past form fills, user preferences)
- Project descriptions, skills, achievements

Features:
- Local ChromaDB (no cloud dependency)
- Semantic search via embeddings
- Metadata filtering (category, date, source)
- CRUD operations
- Persistent storage
"""

import os
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
import hashlib

# ChromaDB imports
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


DEFAULT_CHROMA_PATH = Path("./data/vault/chroma_db")
COLLECTION_NAME = "nexora_memory"


class VectorStore:
    """
    ChromaDB-based vector store for long-form context and episodic memory.
    
    Uses local ChromaDB with persistent storage. Embeddings are computed
    using ChromaDB's default embedding function (all-MiniLM-L6-v2).
    """
    
    def __init__(
        self,
        persist_path: Optional[str] = None,
        collection_name: str = COLLECTION_NAME,
    ):
        """
        Initialize the vector store.
        
        Args:
            persist_path: Path for persistent storage
            collection_name: Name of the ChromaDB collection
        """
        if not CHROMADB_AVAILABLE:
            raise ImportError("ChromaDB not installed. Install with: pip install chromadb")
        
        self.persist_path = Path(persist_path) if persist_path else DEFAULT_CHROMA_PATH
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        
        # Initialize ChromaDB client with persistent storage
        self._client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )
        
        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_memory(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        memory_id: Optional[str] = None,
    ) -> str:
        """
        Add a memory entry to the vector store.
        
        Args:
            text: The text content to store
            metadata: Optional metadata (category, source, date, etc.)
            memory_id: Optional unique ID (auto-generated if None)
        
        Returns:
            The memory ID
        """
        if memory_id is None:
            # Generate ID from content hash + timestamp
            content_hash = hashlib.md5(text.encode('utf-8')).hexdigest()[:8]
            memory_id = f"mem_{content_hash}_{int(datetime.now().timestamp())}"
        
        metadata = metadata or {}
        metadata['created_at'] = datetime.now().isoformat()
        metadata['text_length'] = len(text)
        
        # ChromaDB requires string values in metadata
        clean_metadata = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                clean_metadata[k] = v
            else:
                clean_metadata[k] = str(v)
        
        self._collection.add(
            documents=[text],
            metadatas=[clean_metadata],
            ids=[memory_id]
        )
        
        return memory_id
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search for memories.
        
        Args:
            query: Search query
            n_results: Number of results to return
            filter_metadata: Optional metadata filter
        
        Returns:
            List of matching memories with scores
        """
        try:
            total = self.count()
            if total <= 0:
                return []
            where = filter_metadata if filter_metadata else None
            effective_n = max(1, min(n_results, total))

            results = self._collection.query(
                query_texts=[query],
                n_results=effective_n,
                where=where,
            )
            
            memories = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    memory = {
                        'id': results['ids'][0][i] if results['ids'] else None,
                        'text': doc,
                        'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                        'distance': results['distances'][0][i] if results['distances'] else None,
                    }
                    memories.append(memory)
            
            return memories
        except Exception as e:
            print(f"Search failed: {e}")
            return []
    
    def get_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific memory by ID."""
        try:
            result = self._collection.get(ids=[memory_id])
            if result['documents'] and result['documents'][0]:
                return {
                    'id': memory_id,
                    'text': result['documents'][0],
                    'metadata': result['metadatas'][0] if result['metadatas'] else {},
                }
            return None
        except Exception:
            return None
    
    def update_memory(
        self,
        memory_id: str,
        text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Update an existing memory."""
        try:
            existing = self.get_memory(memory_id)
            if not existing:
                return False
            
            new_text = text if text is not None else existing['text']
            new_metadata = existing['metadata'].copy()
            if metadata:
                new_metadata.update(metadata)
            new_metadata['updated_at'] = datetime.now().isoformat()
            
            # ChromaDB requires string values in metadata
            clean_metadata = {}
            for k, v in new_metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_metadata[k] = v
                else:
                    clean_metadata[k] = str(v)
            
            self._collection.update(
                ids=[memory_id],
                documents=[new_text],
                metadatas=[clean_metadata],
            )
            return True
        except Exception as e:
            print(f"Update failed: {e}")
            return False
    
    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        try:
            self._collection.delete(ids=[memory_id])
            return True
        except Exception as e:
            print(f"Delete failed: {e}")
            return False
    
    def list_memories(
        self,
        filter_metadata: Optional[Dict[str, Any]] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """List all memories, optionally filtered."""
        try:
            where = filter_metadata if filter_metadata else None
            result = self._collection.get(where=where, limit=limit)
            
            memories = []
            if result['documents']:
                for i, doc in enumerate(result['documents']):
                    memories.append({
                        'id': result['ids'][i] if result['ids'] else None,
                        'text': doc,
                        'metadata': result['metadatas'][i] if result['metadatas'] else {},
                    })
            
            return memories
        except Exception as e:
            print(f"List failed: {e}")
            return []
    
    def count(self) -> int:
        """Get total number of memories."""
        try:
            return self._collection.count()
        except Exception:
            return 0
    
    def clear(self) -> bool:
        """Clear all memories (use with caution)."""
        try:
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            return True
        except Exception as e:
            print(f"Clear failed: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        return {
            'total_memories': self.count(),
            'collection_name': self.collection_name,
            'persist_path': str(self.persist_path),
            'available': CHROMADB_AVAILABLE,
        }


# Convenience functions for common memory types
def store_bio_context(store: VectorStore, question: str, answer: str, 
                     category: str = "bio") -> str:
    """Store a biographical Q&A pair."""
    text = f"Q: {question}\nA: {answer}"
    return store.add_memory(text, metadata={'category': category, 'type': 'qa'})


def store_project_context(store: VectorStore, project_name: str, 
                         description: str) -> str:
    """Store a project description."""
    text = f"Project: {project_name}\nDescription: {description}"
    return store.add_memory(text, metadata={'category': 'project', 'type': 'description'})


def store_skill(store: VectorStore, skill_name: str, 
                proficiency: str = "intermediate") -> str:
    """Store a skill entry."""
    text = f"Skill: {skill_name} (Proficiency: {proficiency})"
    return store.add_memory(text, metadata={'category': 'skill', 'type': 'skill'})


def search_context(store: VectorStore, query: str, 
                   n_results: int = 3) -> List[str]:
    """Search for relevant context and return text snippets."""
    memories = store.search(query, n_results=n_results)
    return [m['text'] for m in memories]


if __name__ == "__main__":
    print("Vector Store - Quick Test")
    
    store = VectorStore()
    
    # Add some memories
    store.add_memory("I have 3 years of experience with Python and machine learning", 
                     metadata={'category': 'bio', 'type': 'experience'})
    store.add_memory("Built a desktop automation agent using computer vision and LLMs",
                     metadata={'category': 'project', 'type': 'description'})
    store.add_memory("Proficient in PyTorch, TensorFlow, and scikit-learn",
                     metadata={'category': 'skill', 'type': 'skill'})
    
    # Search
    results = store.search("machine learning experience", n_results=2)
    print(f"Search results: {len(results)}")
    for r in results:
        print(f"  - {r['text'][:80]}... (distance: {r['distance']:.4f})")
    
    # Stats
    print(f"Stats: {store.get_stats()}")
    
    print("Done!")
