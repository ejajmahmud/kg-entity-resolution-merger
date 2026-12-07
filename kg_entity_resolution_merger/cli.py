"""CLI for KG Entity Resolution Merger."""
import argparse
import json
from typing import List, Optional
from .core import EntityRecord, KnowledgeGraphMerger, RelationRecord


def _demo_payload():
    entities = [
        EntityRecord("e1", "Anthropic, Inc.", "ORG", aliases=["Anthropic PBC"], source="extract_1", confidence=0.90),
        EntityRecord("e2", "Anthropic", "ORG", aliases=["Anthropic AI"], source="extract_2", confidence=0.95),
        EntityRecord("e3", "Claude 3.5 Sonnet", "MODEL", source="extract_1", confidence=0.93),
    ]
    relations = [
        RelationRecord("e1", "developed", "e3", source="extract_1", confidence=0.88, evidence="doc1"),
        RelationRecord("e2", "developed", "e3", source="extract_2", confidence=0.91, evidence="doc2"),
    ]
    return entities, relations


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Merge incremental agent KG extractions with provenance")
    parser.add_argument("--input", help="Path to JSON file containing entities and relations")
    parser.add_argument("--threshold", type=float, default=0.88, help="Jaro-Winkler merge threshold")
    args = parser.parse_args(argv)

    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        entities = [EntityRecord.from_dict(e) for e in raw.get("entities", [])]
        relations = [RelationRecord.from_dict(r) for r in raw.get("relations", [])]
    else:
        entities, relations = _demo_payload()

    merged = KnowledgeGraphMerger(similarity_threshold=args.threshold).merge(entities, relations)
    print(json.dumps(merged.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
