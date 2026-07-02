"""
Global VectorStore instance shared across all agents.
Initialised once in main.py before the pipeline runs.
"""
from tools.vector_store import VectorStore

_store: VectorStore | None = None

def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store

def set_store(store: VectorStore) -> None:
    global _store
    _store = store