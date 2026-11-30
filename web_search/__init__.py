"""Web knowledge integration (inference-time retrieval only — not training).

Flow: question -> router (needs external info?) -> search provider -> retrieve
-> summarize -> answer with citations distinguishing retrieved vs internal
knowledge.
"""

__all__ = ["router", "search", "retrieve", "summarize", "rag"]