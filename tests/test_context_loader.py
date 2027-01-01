
import json
import tempfile
import unittest
from pathlib import Path

from src.agent.context_loader import (
    ContextLoadError,
    load_research_context,
)


class TestContextLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "context.json"

        self.context = {
            "project": {"title": "Test project"},
            "cohort_summary": {
                "total_isolates": 63,
                "spore_forming": 55,
                "non_spore_forming": 8,
            },
            "data_audit": {},
            "feature_profile": {},
            "pca_evidence": {},
            "dataset_inventory": [],
            "genus_variance_decomposition": [],
            "pca_group_descriptives": [],
            "pca_group_exploratory_tests": [],
            "redundancy_summary": [],
            "panaroo_pattern_mapping": "mapping.csv",
            "scientific_constraints": ["Do not claim causality."],
        }

        self.write_context()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_context(self):
        self.path.write_text(
            json.dumps(self.context),
            encoding="utf-8",
        )

    def test_load_valid_context(self):
        result = load_research_context(self.path)
        self.assertEqual(result, self.context)

    def test_reject_missing_section(self):
        del self.context["pca_evidence"]
        self.write_context()

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)

    def test_reject_invalid_section_type(self):
        self.context["dataset_inventory"] = {}
        self.write_context()

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)

    def test_reject_empty_project(self):
        self.context["project"] = {}
        self.write_context()

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)

    def test_reject_missing_constraints(self):
        self.context["scientific_constraints"] = []
        self.write_context()

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)

    def test_reject_invalid_constraint(self):
        self.context["scientific_constraints"] = ["Valid", 123]
        self.write_context()

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)

    def test_reject_invalid_json(self):
        self.path.write_text("{invalid json", encoding="utf-8")

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)

    def test_reject_missing_cohort_summary(self):
        del self.context["cohort_summary"]
        self.write_context()

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)

    def test_reject_non_object_json(self):
        self.path.write_text("[]", encoding="utf-8")

        with self.assertRaises(ContextLoadError):
            load_research_context(self.path)


if __name__ == "__main__":
    unittest.main()
