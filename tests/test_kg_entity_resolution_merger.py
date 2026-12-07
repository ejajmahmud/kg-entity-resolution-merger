import contextlib
import io
import json
import os
import tempfile
import unittest
from kg_entity_resolution_merger import (
    EntityRecord,
    KnowledgeGraphMerger,
    RelationRecord,
    jaro_winkler_similarity,
    normalize_canonical_key,
)
from kg_entity_resolution_merger.cli import main


class TestKgEntityResolutionMerger(unittest.TestCase):
    def test_canonical_key_normalization_and_jaro_winkler(self):
        self.assertEqual(normalize_canonical_key("OpenAI, Inc."), "openai")
        self.assertEqual(normalize_canonical_key("Café-Labs GmbH"), "cafe labs")
        self.assertGreater(jaro_winkler_similarity("anthropic", "anthopic"), 0.90)

    def test_merges_corporate_variants_and_aliases(self):
        entities = [
            EntityRecord("e1", "Acme Robotics, Inc.", "ORG", source="s1", confidence=0.85),
            EntityRecord("e2", "Acme Robotics", "ORG", aliases=["Acme Robo"], source="s2", confidence=0.95),
        ]
        merged = KnowledgeGraphMerger().merge(entities)
        self.assertEqual(len(merged.entities), 1)
        ce = merged.entities[0]
        self.assertEqual(ce.canonical_id, "e2")
        self.assertIn("Acme Robotics, Inc.", ce.aliases)
        self.assertEqual(len(ce.sources), 2)

    def test_respects_entity_type_isolation(self):
        entities = [
            EntityRecord("e1", "Mercury", "PLANET", source="s1", confidence=0.9),
            EntityRecord("e2", "Mercury", "ELEMENT", source="s2", confidence=0.9),
        ]
        merged = KnowledgeGraphMerger(require_type_match=True).merge(entities)
        self.assertEqual(len(merged.entities), 2)

    def test_deduplicates_remapped_relations_and_retains_provenance(self):
        entities = [
            EntityRecord("e1", "Google DeepMind", "ORG", source="a", confidence=0.9),
            EntityRecord("e2", "Google DeepMind LLC", "ORG", source="b", confidence=0.8),
            EntityRecord("e3", "Gemini", "MODEL", source="a", confidence=0.9),
        ]
        relations = [
            RelationRecord("e1", "built", "e3", source="a", confidence=0.8, evidence="paper A"),
            RelationRecord("e2", "built", "e3", source="b", confidence=0.7, evidence="blog B"),
        ]
        merged = KnowledgeGraphMerger().merge(entities, relations)
        self.assertEqual(len(merged.relations), 1)
        rel = merged.relations[0]
        self.assertEqual(rel.subject_id, "e1")
        self.assertEqual(len(rel.sources), 2)
        self.assertGreater(rel.confidence, 0.9)

    def test_attribute_conflict_prefers_highest_confidence_with_provenance(self):
        entities = [
            EntityRecord("e1", "LangChain", "ORG", attributes={"hq": "SF"}, source="s1", confidence=0.7),
            EntityRecord("e2", "LangChain Inc", "ORG", attributes={"hq": "San Francisco"}, source="s2", confidence=0.95),
        ]
        merged = KnowledgeGraphMerger().merge(entities)
        ce = merged.entities[0]
        self.assertEqual(ce.attributes["hq"], "San Francisco")
        self.assertEqual(len(ce.attribute_provenance["hq"]), 2)

    def test_cli_demo_and_input_file(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["stats"]["canonicalEntities"], 2)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump({
                "entities": [
                    {"entity_id": "1", "name": "Foo Corp", "entity_type": "ORG"},
                    {"entity_id": "2", "name": "Foo", "entity_type": "ORG"},
                ],
                "relations": [],
            }, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--input", path])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["stats"]["entitiesMerged"], 1)
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
