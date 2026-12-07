"""KG Entity Resolution Merger: canonicalize entities and deduplicate graph triples."""
from .core import (
    CanonicalEntity,
    CanonicalRelation,
    EntityRecord,
    KnowledgeGraphMerger,
    MergedKnowledgeGraph,
    ProvenanceEntry,
    RelationRecord,
    jaro_similarity,
    jaro_winkler_similarity,
    normalize_canonical_key,
)

__version__ = "0.1.0"
__all__ = [
    "CanonicalEntity",
    "CanonicalRelation",
    "EntityRecord",
    "KnowledgeGraphMerger",
    "MergedKnowledgeGraph",
    "ProvenanceEntry",
    "RelationRecord",
    "jaro_similarity",
    "jaro_winkler_similarity",
    "normalize_canonical_key",
]
