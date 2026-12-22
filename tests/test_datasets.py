"""Small synthetic fixtures only; no real corpus preparation or medical assertions."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.datasets.inspection import inspect_datasets
from src.datasets.pipeline import SPLITS, build_benchmarks, load_sources, prepare, protect_storage, validate_outputs, validate_records
from src.datasets.quality import cluster
from src.datasets.readers import adapt, inside, raw_records


def config():
    return {"seed": 42, "validation_fraction": 0.1, "filter_training_topics": True,
            "topics": {"domain": ["diabetes"]}, "sources": [], "inspection": [],
            "targets": {"domain": 2, "other": 2, "science": 2, "retention": 2, "open": 2}}


def record(identity, question, split="train", source="MedQA", adapter="medqa", document=""):
    raw = {"question": question, "answer": "Unchanged reference ≤ 5 mg.",
           "options": {"A": "Unchanged reference ≤ 5 mg.", "B": "Other"}, "answer_idx": "A"}
    if document:
        raw["document_id"] = document
    result = adapt(raw, {"name": source, "adapter": adapter, "split": split}, Path(identity + ".jsonl"), "1", Path("."))
    result["matched_topics"] = ["domain"] if "diabetes" in question.lower() else []
    result["normalized"] = {"question": question}
    return result


class DatasetTests(unittest.TestCase):
    def test_exact_and_document_leakage_reserve_official_test(self):
        rows = [record("train", "Diabetes question"), record("test", "Diabetes question", "test"),
                record("sibling", "Independent wording", "train", document="doc"),
                record("doc_test", "Entirely separate wording", "test", document="doc")]
        result, removed, _, _ = build_benchmarks(rows, config())
        self.assertEqual(len(result["train"]), 0)
        self.assertEqual(len(result["final_test"]), 2)
        self.assertEqual(len(removed), 2)
        self.assertTrue(validate_records(result)["valid"])

    def test_near_duplicate_across_sources(self):
        q = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
        rows = [record("a", q, source="First"), record("b", q + " seventeen", source="Second")]
        groups, report = cluster(rows)
        self.assertEqual(len(groups), 1)
        self.assertTrue(any(r["kind"] == "near_question" for r in report["relations"]))

    def test_official_splits_and_retention_only(self):
        rows = [record("a", "Diabetes train"), record("b", "Diabetes validation", "validation"),
                record("c", "Reasoning retention", "retention", "General", "generic_jsonl")]
        cfg = config()
        cfg["validation_fraction"] = 0.99
        result, _, _, _ = build_benchmarks(rows, cfg)
        self.assertEqual([len(result[s]) for s in ("train", "validation", "retention_test")], [1, 1, 1])
        self.assertTrue(validate_records(result)["valid"])

    def test_independent_qualitative_documents_and_determinism(self):
        rows = [record(str(i), f"Diabetes question {i}", "unsplit", "MedQuAD", "medquad_jsonl", str(i//2))
                for i in range(12)]
        before = copy.deepcopy(rows)
        first = build_benchmarks(copy.deepcopy(rows), config())
        second = build_benchmarks(copy.deepcopy(rows), config())
        self.assertEqual(first, second)
        self.assertEqual(len(first[0]["open_questions"]), 2)
        self.assertTrue(validate_records(first[0])["valid"])
        for split in SPLITS:
            for item in first[0][split]:
                original = next(r for r in before if r["id"] == item["id"])
                self.assertEqual(item["original"], original["original"])

    def test_schema_errors_and_pubmed_context(self):
        spec = {"name": "PubMedQA", "adapter": "pubmedqa"}
        raw = {"QUESTION": "Question", "CONTEXTS": ["Evidence"], "final_decision": "yes", "LONG_ANSWER": "Reference rationale"}
        r = adapt(raw, spec, Path("data.json"), "123", Path("."), {"123"})
        self.assertEqual(r["source_split"], "test")
        self.assertEqual(r["context"], ["Evidence"])
        self.assertEqual(r["original"]["LONG_ANSWER"], "Reference rationale")
        for bad in [{**raw, "CONTEXTS": []}, {**raw, "final_decision": "unknown"}, {**raw, "QUESTION": " "}]:
            with self.assertRaises(ValueError):
                adapt(bad, spec, Path("data.json"), "123", Path("."))

    def test_cross_split_validator_recomputes_leakage(self):
        a = record("a", "Diabetes question")
        b = record("b", "Diabetes question", "validation")
        a["split"], b["split"] = "train", "validation"
        a["group_id"], b["group_id"] = "fabricated1", "fabricated2"
        outputs = {s: [] for s in SPLITS}
        outputs["train"], outputs["validation"] = [a], [b]
        self.assertFalse(validate_records(outputs)["valid"])

    def test_contradictory_answers_quarantined(self):
        a = record("a", "Diabetes question")
        b = record("b", "Diabetes question", "test")
        b["reference_answer"] = "Contradiction"
        result, removed, _, _ = build_benchmarks([a, b], config())
        self.assertEqual(sum(map(len, result.values())), 0)
        self.assertEqual(len(removed), 2)

    def test_paths_reject_escape_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in ("../escape", "models/model.safetensors"):
                with self.assertRaises(ValueError):
                    inside(tmp, path)

    def test_end_to_end_and_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"question": "Diabetes fixture", "answer": "Reference ≤ 5 mg.", "options": {"A": "Reference ≤ 5 mg.", "B": "Other"}, "answer_idx": "A"}]
            (root / "train.jsonl").write_text(json.dumps(rows[0]) + '\n{"bad":true}\nnot json\n', encoding="utf-8")
            cfg = config()
            cfg["sources"] = [{"name": "MedQA", "adapter": "medqa", "path": "train.jsonl", "split": "train"}]
            original_bytes = (root / "train.jsonl").read_bytes()
            report = prepare(root, cfg, "results/run1")
            self.assertEqual((root / "train.jsonl").read_bytes(), original_bytes)
            self.assertEqual(report["validation"]["counts"]["train"], 1)
            self.assertEqual(len(report["removed_records"]), 2)
            self.assertTrue(validate_outputs(root, "results/run1")["valid"])
            with self.assertRaises(ValueError):
                prepare(root, cfg, "results/run1")
            path = root / "results/run1/train.jsonl"
            path.write_text(path.read_text(encoding="utf-8").replace("Reference ≤", "Altered ≤"), encoding="utf-8")
            self.assertFalse(validate_outputs(root, "results/run1")["valid"])

    def test_pubmed_official_ids_and_inspection_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = {str(i): {"QUESTION": f"Diabetes {i}", "CONTEXTS": ["Context"], "final_decision": "yes"} for i in range(3)}
            (root / "ori_pqal.json").write_text(json.dumps(raw), encoding="utf-8")
            (root / "ids.json").write_text('{"1":"yes"}', encoding="utf-8")
            cfg = config()
            cfg["sources"] = [{"name": "PubMedQA", "adapter": "pubmedqa", "path": "ori_pqal.json", "test_ids": "ids.json"}]
            rows, _, _, _ = load_sources(root, cfg)
            self.assertEqual(next(r for r in rows if r["source_id"] == "1")["source_split"], "test")
            cfg["inspection"] = [{"name": "PubMedQA", "adapter": "pubmedqa", "path": "."}]
            result = inspect_datasets(root, cfg, "inventory.json", sample_records=1)
            detail = next(r for r in result["datasets"][0]["content"] if r["path"] == "ori_pqal.json")
            self.assertEqual(detail["record_count"], 3)
            self.assertEqual(detail["sample_records"], 1)

    def test_xml_empty_answers_and_entities(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.xml"
            path.write_text('<Document><QAPairs><QAPair><Question>Question</Question><Answer/></QAPair></QAPairs></Document>', encoding="utf-8")
            key, raw, error = next(raw_records(path, "medquad_xml"))
            self.assertIsNone(error)
            with self.assertRaises(ValueError):
                adapt(raw, {"name": "MedQuAD", "adapter": "medquad_xml"}, path, key, Path(tmp))
            path.write_text('<!DOCTYPE foo><Document/>', encoding="utf-8")
            self.assertIsNotNone(next(raw_records(path, "medquad_xml"))[2])

    def test_mmlu_csv_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "formal_logic_test.csv").write_text('"Question, with comma",one,two,three,four,B\n', encoding="utf-8")
            cfg = config()
            cfg["sources"] = [{"name": "MMLU", "adapter": "mmlu_csv", "path": "*_test.csv", "split": "retention", "subjects": ["formal_logic"]}]
            rows, removed, _, _ = load_sources(root, cfg)
            self.assertFalse(removed)
            self.assertEqual(rows[0]["reference_answer"], "two")
            result, _, _, _ = build_benchmarks(rows, cfg)
            self.assertEqual(len(result["retention_test"]), 1)
            self.assertFalse(result["train"])

    def test_tracked_storage_is_rejected_without_git_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            responses = [SimpleNamespace(returncode=0, stdout=str(Path(tmp).parent)),
                         SimpleNamespace(returncode=0, stdout="tracked-file.jsonl"),
                         SimpleNamespace(returncode=0)]
            with patch("src.datasets.pipeline.subprocess.run", side_effect=responses):
                with self.assertRaisesRegex(ValueError, "tracked/staged"):
                    protect_storage(tmp)

    def test_truncated_matching_is_reported(self):
        q = "one two three four five six seven eight nine ten eleven twelve"
        _, report = cluster([record(str(i), q + str(i)) for i in range(8)], candidate_limit=1)
        self.assertGreater(report["candidate_truncations"], 0)

    def test_invalid_prepared_schema_reports_errors(self):
        outputs = {s: [] for s in SPLITS}
        outputs["train"] = [[], {"id": []}, {"id": "missing-fields"}]
        self.assertFalse(validate_records(outputs)["valid"])
        row = record("a", "Diabetes question")
        row["question"] = None
        row["split"] = "train"
        outputs["train"] = [row]
        self.assertFalse(validate_records(outputs)["valid"])
        raw = {"question": "Question", "answer": "One", "options": {"A": "One", "B": "Two"}, "answer_idx": []}
        with self.assertRaises(ValueError):
            adapt(raw, {"name": "MedQA", "adapter": "medqa"}, Path("file"), "1", Path("."))


if __name__ == "__main__":
    unittest.main()
