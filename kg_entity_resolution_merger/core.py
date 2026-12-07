"""Core entity resolution, Jaro-Winkler matching, and provenance-preserving KG merger."""
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


_CORPORATE_SUFFIXES = frozenset({
    "inc",
    "incorporated",
    "llc",
    "ltd",
    "limited",
    "corp",
    "corporation",
    "co",
    "company",
    "gmbh",
    "plc",
    "sa",
    "ag",
})

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_canonical_key(text: str, strip_suffixes: bool = True) -> str:
    """Normalize an entity name using NFKD folding, punctuation removal, and suffix stripping."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = _PUNCT_RE.sub(" ", ascii_only.lower())
    tokens = [tok for tok in _SPACE_RE.sub(" ", cleaned).strip().split(" ") if tok]
    if strip_suffixes and len(tokens) > 1:
        while len(tokens) > 1 and tokens[-1] in _CORPORATE_SUFFIXES:
            tokens.pop()
    return " ".join(tokens)


def jaro_similarity(s1: str, s2: str) -> float:
    """Compute exact Jaro similarity in [0.0, 1.0]."""
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0

    match_dist = max(0, max(len1, len2) // 2 - 1)
    s1_matches = [False] * len1
    s2_matches = [False] * len2

    matches = 0
    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if not s2_matches[j] and s1[i] == s2[j]:
                s1_matches[i] = True
                s2_matches[j] = True
                matches += 1
                break

    if matches == 0:
        return 0.0

    transpositions = 0
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1

    return (
        (matches / len1) + (matches / len2) + ((matches - transpositions / 2.0) / matches)
    ) / 3.0


def jaro_winkler_similarity(s1: str, s2: str, prefix_weight: float = 0.1, max_prefix: int = 4) -> float:
    """Compute Jaro-Winkler similarity with common-prefix boost."""
    base = jaro_similarity(s1, s2)
    if base <= 0.0:
        return 0.0
    prefix = 0
    limit = min(max_prefix, len(s1), len(s2))
    for i in range(limit):
        if s1[i] == s2[i]:
            prefix += 1
        else:
            break
    return min(1.0, base + prefix * prefix_weight * (1.0 - base))


def _token_jaccard(a: str, b: str) -> float:
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass(frozen=True)
class EntityRecord:
    entity_id: str
    name: str
    entity_type: str = "ENTITY"
    aliases: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)
    source: str = "unknown"
    confidence: float = 0.8
    timestamp: str = ""

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EntityRecord":
        return cls(
            entity_id=str(raw["entity_id"]),
            name=str(raw["name"]),
            entity_type=str(raw.get("entity_type", "ENTITY")),
            aliases=list(raw.get("aliases", [])),
            attributes=dict(raw.get("attributes", {})),
            source=str(raw.get("source", "unknown")),
            confidence=float(raw.get("confidence", 0.8)),
            timestamp=str(raw.get("timestamp", "")),
        )


@dataclass(frozen=True)
class RelationRecord:
    subject: str
    predicate: str
    object: str
    source: str = "unknown"
    confidence: float = 0.8
    timestamp: str = ""
    evidence: str = ""

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "RelationRecord":
        return cls(
            subject=str(raw["subject"]),
            predicate=str(raw["predicate"]),
            object=str(raw["object"]),
            source=str(raw.get("source", "unknown")),
            confidence=float(raw.get("confidence", 0.8)),
            timestamp=str(raw.get("timestamp", "")),
            evidence=str(raw.get("evidence", "")),
        )


@dataclass(frozen=True)
class ProvenanceEntry:
    source: str
    confidence: float
    timestamp: str = ""
    evidence: str = ""
    original_id: Optional[str] = None


@dataclass
class CanonicalEntity:
    canonical_id: str
    canonical_name: str
    entity_type: str
    canonical_key: str
    aliases: List[str]
    merged_source_ids: List[str]
    attributes: Dict[str, Any]
    attribute_provenance: Dict[str, List[Dict[str, Any]]]
    sources: List[ProvenanceEntry]
    confidence: float


@dataclass
class CanonicalRelation:
    subject_id: str
    predicate: str
    object_id: str
    confidence: float
    sources: List[ProvenanceEntry]


@dataclass
class MergedKnowledgeGraph:
    entities: List[CanonicalEntity]
    relations: List[CanonicalRelation]
    id_mapping: Dict[str, str]
    stats: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stats": self.stats,
            "idMapping": self.id_mapping,
            "entities": [
                {
                    "canonicalId": e.canonical_id,
                    "canonicalName": e.canonical_name,
                    "entityType": e.entity_type,
                    "canonicalKey": e.canonical_key,
                    "aliases": e.aliases,
                    "mergedSourceIds": e.merged_source_ids,
                    "attributes": e.attributes,
                    "confidence": round(e.confidence, 4),
                    "sources": [
                        {
                            "source": p.source,
                            "confidence": round(p.confidence, 4),
                            "timestamp": p.timestamp,
                            "originalId": p.original_id,
                        }
                        for p in e.sources
                    ],
                }
                for e in self.entities
            ],
            "relations": [
                {
                    "subjectId": r.subject_id,
                    "predicate": r.predicate,
                    "objectId": r.object_id,
                    "confidence": round(r.confidence, 4),
                    "sources": [
                        {
                            "source": p.source,
                            "confidence": round(p.confidence, 4),
                            "evidence": p.evidence,
                        }
                        for p in r.sources
                    ],
                }
                for r in self.relations
            ],
        }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _noisy_or(confidences: Iterable[float]) -> float:
    prod = 1.0
    for c in confidences:
        clamped = max(0.0, min(1.0, c))
        prod *= (1.0 - clamped)
    return 1.0 - prod


class KnowledgeGraphMerger:
    """Resolves entity aliases via canonical keys + Jaro-Winkler and merges KG triples."""

    def __init__(
        self,
        similarity_threshold: float = 0.88,
        require_type_match: bool = True,
        strip_corporate_suffixes: bool = True,
    ) -> None:
        if not (0.0 <= similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in [0.0, 1.0]")
        self.similarity_threshold = similarity_threshold
        self.require_type_match = require_type_match
        self.strip_corporate_suffixes = strip_corporate_suffixes

    def _normalized_surface_forms(self, rec: EntityRecord) -> List[str]:
        forms = [rec.name] + list(rec.aliases)
        out: List[str] = []
        seen: Set[str] = set()
        for f in forms:
            norm = normalize_canonical_key(f, strip_suffixes=self.strip_corporate_suffixes)
            if norm and norm not in seen:
                seen.add(norm)
                out.append(norm)
        return out

    def _pair_similarity(self, forms_a: Sequence[str], forms_b: Sequence[str]) -> float:
        best = 0.0
        for fa in forms_a:
            compact_a = fa.replace(" ", "")
            for fb in forms_b:
                if fa == fb:
                    return 1.0
                jw = jaro_winkler_similarity(fa, fb)
                jw_compact = jaro_winkler_similarity(compact_a, fb.replace(" ", ""))
                jac = _token_jaccard(fa, fb)
                score = max(jw, jw_compact, 0.7 * jw + 0.3 * jac)
                if score > best:
                    best = score
        return best

    def _blocking_keys(self, rec: EntityRecord, forms: Sequence[str]) -> Set[str]:
        type_prefix = rec.entity_type.upper() if self.require_type_match else "*"
        keys: Set[str] = set()
        for f in forms:
            keys.add(f"{type_prefix}:exact:{f}")
            compact = f.replace(" ", "")
            if compact:
                keys.add(f"{type_prefix}:p2:{compact[:2]}")
            for tok in f.split():
                if len(tok) >= 2:
                    keys.add(f"{type_prefix}:tok:{tok[:3]}")
        return keys

    def merge(
        self,
        entities: Sequence[EntityRecord],
        relations: Sequence[RelationRecord] = (),
    ) -> MergedKnowledgeGraph:
        """Cluster matching entities and deduplicate remapped relations with provenance."""
        n = len(entities)
        uf = _UnionFind(n)
        forms_by_idx = [self._normalized_surface_forms(e) for e in entities]

        buckets: Dict[str, List[int]] = {}
        for idx, rec in enumerate(entities):
            for bk in self._blocking_keys(rec, forms_by_idx[idx]):
                buckets.setdefault(bk, []).append(idx)

        compared_pairs: Set[Tuple[int, int]] = set()
        for idxs in buckets.values():
            if len(idxs) < 2:
                continue
            for pos_a in range(len(idxs)):
                i = idxs[pos_a]
                for pos_b in range(pos_a + 1, len(idxs)):
                    j = idxs[pos_b]
                    pair = (i, j) if i < j else (j, i)
                    if pair in compared_pairs:
                        continue
                    compared_pairs.add(pair)
                    if self.require_type_match and (
                        entities[i].entity_type.upper() != entities[j].entity_type.upper()
                    ):
                        continue
                    sim = self._pair_similarity(forms_by_idx[i], forms_by_idx[j])
                    if sim >= self.similarity_threshold:
                        uf.union(i, j)

        clusters: Dict[int, List[int]] = {}
        for idx in range(n):
            clusters.setdefault(uf.find(idx), []).append(idx)

        canonical_entities: List[CanonicalEntity] = []
        id_mapping: Dict[str, str] = {}

        for root_idx in sorted(clusters):
            member_idxs = clusters[root_idx]
            members = [entities[i] for i in member_idxs]
            rep = max(members, key=lambda m: (m.confidence, -len(m.name), m.entity_id))
            canonical_id = rep.entity_id

            all_aliases: Set[str] = set()
            merged_ids: List[str] = []
            sources: List[ProvenanceEntry] = []
            merged_attrs: Dict[str, Any] = {}
            attr_scores: Dict[str, float] = {}
            attr_prov: Dict[str, List[Dict[str, Any]]] = {}

            for m in members:
                id_mapping[m.entity_id] = canonical_id
                merged_ids.append(m.entity_id)
                all_aliases.add(m.name)
                for a in m.aliases:
                    all_aliases.add(a)
                sources.append(ProvenanceEntry(
                    source=m.source,
                    confidence=m.confidence,
                    timestamp=m.timestamp,
                    original_id=m.entity_id,
                ))
                for k, v in m.attributes.items():
                    attr_prov.setdefault(k, []).append({
                        "value": v,
                        "source": m.source,
                        "confidence": m.confidence,
                    })
                    if k not in attr_scores or m.confidence > attr_scores[k]:
                        attr_scores[k] = m.confidence
                        merged_attrs[k] = v

            all_aliases.discard(rep.name)
            canonical_entities.append(CanonicalEntity(
                canonical_id=canonical_id,
                canonical_name=rep.name,
                entity_type=rep.entity_type,
                canonical_key=normalize_canonical_key(rep.name, strip_suffixes=self.strip_corporate_suffixes),
                aliases=sorted(all_aliases),
                merged_source_ids=sorted(set(merged_ids)),
                attributes=merged_attrs,
                attribute_provenance=attr_prov,
                sources=sources,
                confidence=_noisy_or(m.confidence for m in members),
            ))

        rel_groups: Dict[Tuple[str, str, str], List[RelationRecord]] = {}
        for rel in relations:
            subj = id_mapping.get(rel.subject, rel.subject)
            obj = id_mapping.get(rel.object, rel.object)
            pred = rel.predicate.strip().upper().replace(" ", "_")
            rel_groups.setdefault((subj, pred, obj), []).append(rel)

        canonical_relations: List[CanonicalRelation] = []
        for (subj, pred, obj) in sorted(rel_groups):
            group = rel_groups[(subj, pred, obj)]
            prov = [
                ProvenanceEntry(
                    source=r.source,
                    confidence=r.confidence,
                    timestamp=r.timestamp,
                    evidence=r.evidence,
                )
                for r in group
            ]
            canonical_relations.append(CanonicalRelation(
                subject_id=subj,
                predicate=pred,
                object_id=obj,
                confidence=_noisy_or(r.confidence for r in group),
                sources=prov,
            ))

        stats = {
            "inputEntities": len(entities),
            "canonicalEntities": len(canonical_entities),
            "entitiesMerged": len(entities) - len(canonical_entities),
            "inputRelations": len(relations),
            "canonicalRelations": len(canonical_relations),
            "relationsDeduplicated": len(relations) - len(canonical_relations),
        }
        return MergedKnowledgeGraph(
            entities=canonical_entities,
            relations=canonical_relations,
            id_mapping=id_mapping,
            stats=stats,
        )
