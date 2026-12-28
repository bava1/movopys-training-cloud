"""CPU-only orchestration simulations and notebook checks; no GPU libraries."""

import ast
import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.datasets.quality import digest
from src.evaluation.benchmarks import build_plan, compare, evaluate, parse_response, reference
from src.experiments.controller import Controller, RecoverableError, Stage
from src.experiments.runner import Experiment
from src.experiments.storage import atomic_json, atomic_text, load_state, publish_tree, read_json, save_state, valid_tree
from src.training.checkpoints import REQUIRED, latest_checkpoint, publish_checkpoint
from src.training.qlora import TokenizedRecords, encode_record

REPO = Path(__file__).resolve().parents[1]


def minimal_config():
    return {"experiment": "fixture", "seed": 42}


def example(identity="a", split="validation", group="one", question="Synthetic diabetes question"):
    return {"id": identity, "question": question, "options": {"A": "One", "B": "Two"}, "answer_idx": "A",
            "reference_answer": "One", "context": [], "source": "fixture", "adapter": "medqa",
            "source_split": split, "group_id": group, "matched_topics": ["domain"]}


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        result = "".join(f"[{m['role']}]{m['content']}" for m in messages)
        return result + ("[assistant]" if add_generation_prompt else "[end]")

    def __call__(self, value, **kwargs):
        return {"input_ids": list(value.encode())}


class FakeBackend:
    """Simulates stage contracts, not actual model inference or training."""
    def __init__(self):
        self.trained, self.calls = [], []

    def initialize(self):
        self.calls.append("initialize")
        return {"test_backend": True}

    def activate(self, adapter=None):
        self.calls.append(("activate", str(adapter)))

    def train(self, version, train, validation, work, checkpoints, adapters, identity, progress, previous=None, compatibility=False):
        self.trained.append(version)
        work.mkdir(parents=True, exist_ok=True)
        (work / "adapter_config.json").write_text('{}')
        (work / "adapter_model.safetensors").write_bytes(b"synthetic adapter fixture")
        metrics = {"train": {"train_loss": 0.1}, "validation": {"eval_loss": 0.2}}
        atomic_json(work / "training_metrics.json", metrics)
        target = publish_tree(work, adapters / "fixture", identity)
        return target, metrics

    def generate(self, record):
        self.calls.append(("generate", record["id"]))
        return reference(record), "generated"

    def validation_loss(self, records):
        return {"loss": 0.2, "status": "synthetic fixture"}

    def resources(self):
        return {"test_backend": True}

    def release(self):
        pass


def fixture_config(root):
    config = read_json(REPO / "experiments/EXP-001/runner.json")
    config["experiment"] = "fixture"
    config["runner"]["versions"] = ["V1", "V2"]
    config["evaluation"]["final_version"] = "V2"
    config["runner"]["retries"] = 0
    config["provenance"] = {"source_revision": "fixture", "code_sha256": {}}
    config.pop("dataset_config_path")
    datasets = read_json(REPO / "experiments/EXP-001/datasets.json")
    datasets["sources"], datasets["inspection"] = [], [{"name": "MedQA", "adapter": "medqa", "path": "raw"}]
    for split in ("train", "validation", "test"):
        directory = root / "raw"
        directory.mkdir(exist_ok=True)
        raw = {"question": f"Synthetic diabetes {split}", "answer": "One", "options": {"A": "One", "B": "Two"}, "answer_idx": "A"}
        (directory / f"{split}.jsonl").write_text(json.dumps(raw) + "\n", encoding="utf-8")
        datasets["sources"].append({"name": "MedQA", "adapter": "medqa", "path": f"raw/{split}.jsonl", "split": split})
    config["dataset_config"] = datasets
    return config


def fake_resources(*args):
    return {"gpu": "SYNTHETIC", "versions": {"torch": "fixture", "python": "fixture"}}


class ControllerTests(unittest.TestCase):
    def test_completed_stage_skipped_and_running_stage_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            def first(controller):
                calls.append("first")
                atomic_text(root / "first.txt", "done")
                return {"ok": True}, [root / "first.txt"]
            def second(controller):
                calls.append("second")
                if calls.count("second") == 1:
                    raise KeyboardInterrupt()
                atomic_text(root / "second.txt", "done")
                return {}, [root / "second.txt"]
            stages = [Stage("first", first), Stage("second", second)]
            controller = Controller(root, minimal_config(), stages, retries=0)
            with self.assertRaises(KeyboardInterrupt):
                controller.run()
            self.assertEqual(controller.state["stages"]["second"]["state"], "INTERRUPTED")
            resumed = Controller(root, minimal_config(), stages, retries=0)
            self.assertEqual(resumed.run()["status"], "COMPLETED")
            self.assertEqual(calls, ["first", "second", "second"])

    def test_runtime_destruction_and_corrupt_state_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            controller = Controller(root, minimal_config(), [Stage("stage", None)])
            controller.state["stages"]["stage"]["state"] = "RUNNING"
            controller.event("simulated_runtime_loss")
            save_state(root / "state.json", controller.state)
            (root / "state.json").write_text("truncated")
            resumed = Controller(root, minimal_config(), [Stage("stage", None)])
            self.assertEqual(resumed.state["stages"]["stage"]["state"], "INTERRUPTED")
            self.assertTrue(any(e.get("recovered_backup") for e in resumed.state["history"]))

    def test_corrupt_completed_artifact_stays_blocked_until_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def action(controller):
                atomic_text(root / "out", "valid")
                return {}, [root / "out"]
            stages = [Stage("one", action)]
            Controller(root, minimal_config(), stages).run()
            atomic_text(root / "out", "damaged")
            for _ in range(2):
                with self.assertRaises(ValueError):
                    Controller(root, minimal_config(), stages).run()
            atomic_text(root / "out", "valid")
            self.assertEqual(Controller(root, minimal_config(), stages).run()["status"], "COMPLETED")

    def test_recoverable_retry_and_configuration_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            def action(controller):
                calls.append(1)
                if len(calls) == 1:
                    raise RecoverableError("synthetic transient error")
                atomic_text(root / "out", "ok")
                return {}, [root / "out"]
            with patch("src.experiments.controller.time.sleep"):
                controller = Controller(root, minimal_config(), [Stage("one", action)], retries=1)
                controller.run()
            self.assertEqual(controller.state["errors"], 1)
            self.assertEqual(len(calls), 2)
            with self.assertRaises(ValueError):
                Controller(root, {**minimal_config(), "seed": 5}, [Stage("one", action)])

    def test_checkpoint_adapters_are_not_full_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work, persistent = root / "work", root / "checkpoints"
            work.mkdir()
            for name in REQUIRED:
                (work / name).write_bytes(b"fixture")
            atomic_json(work / "trainer_state.json", {"global_step": 5})
            valid = publish_checkpoint(work, persistent, "identity")
            atomic_json(work / "trainer_state.json", {"global_step": 10})
            newest = publish_checkpoint(work, persistent, "identity")
            (newest / "optimizer.pt").write_bytes(b"truncated")
            self.assertEqual(latest_checkpoint(persistent, "identity"), valid)
            self.assertIsNone(latest_checkpoint(persistent, "different-config"))
            (work / "optimizer.pt").unlink()
            with self.assertRaises(ValueError):
                publish_checkpoint(work, persistent, "identity")
            self.assertIsNone(latest_checkpoint(persistent, "identity", fp16=True))

    def test_partial_publication_is_not_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_model.safetensors").write_bytes(b"partial fixture")
            self.assertFalse(valid_tree(root))


class EvaluationTests(unittest.TestCase):
    def test_strict_parsing_and_paired_changes(self):
        row = example()
        self.assertEqual(parse_response("Answer: A", row), "A")
        for text in ("A or B", "The answer is A because B.", "E", ""):
            self.assertIsNone(parse_response(text, row))
        baseline = [{"id": "a", "correct": False, "objective": True}, {"id": "b", "correct": True, "objective": True}]
        candidate = [{"id": "a", "correct": True, "objective": True}, {"id": "b", "correct": False, "objective": True}]
        result = compare(baseline, candidate)
        self.assertEqual(result["improved"], ["a"])
        self.assertEqual(result["regressed"], ["b"])

    def test_final_holdout_never_in_monitoring_and_group_partition(self):
        rows = {s: [] for s in ("train", "validation", "final_test", "retention_test", "open_questions")}
        rows["validation"] = [example("validation")]
        rows["final_test"] = [example("final", "test")]
        rows["retention_test"] = [example(str(i), "retention", str(i // 2)) for i in range(8)]
        settings = read_json(REPO / "experiments/EXP-001/runner.json")["evaluation"]
        plan = build_plan(rows, settings, 42)
        self.assertNotIn("final", [r["id"] for r in plan["monitoring"]])
        self.assertIn("final", [r["id"] for r in plan["final"]])
        monitoring_groups = {r["group_id"] for r in plan["monitoring"] if r["source_split"] == "retention"}
        final_groups = {r["group_id"] for r in plan["final"] if r["source_split"] == "retention"}
        self.assertFalse(monitoring_groups & final_groups)
        self.assertEqual(plan, build_plan(rows, settings, 42))

    def test_atomic_evaluation_cache_and_missing_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            def generate(row):
                calls.append(row["id"])
                return "A", "generated"
            directory = Path(tmp)
            result = evaluate([example()], generate, directory, "same")
            self.assertEqual(result["categories"]["domain"]["accuracy"], 1)
            self.assertIn("retention", result["unavailable_categories"])
            evaluate([example()], generate, directory, "same")
            self.assertEqual(len(calls), 1)
            path = next((directory / "records").glob("*.json"))
            path.write_text("partial")
            with self.assertRaises(ValueError):
                evaluate([example()], generate, directory, "same")
            self.assertEqual(path.read_text(), "partial")
            self.assertEqual(len(calls), 1)

    def test_response_mask_and_no_truncation(self):
        feature, reason = encode_record(FakeTokenizer(), example(), 1000, {})
        self.assertIsNone(reason)
        supervised = [v for v in feature["labels"] if v != -100]
        self.assertEqual(bytes(supervised), b"A[end]")
        self.assertTrue(all(v == -100 for v in feature["labels"][:-len(supervised)]))
        feature, reason = encode_record(FakeTokenizer(), example(), 10, {})
        self.assertIsNone(feature)
        self.assertIn("overlength", reason)


class IntegrationTests(unittest.TestCase):
    def test_small_fixture_pipeline_and_resume_no_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture_config(root)
            backend = FakeBackend()
            experiment = Experiment(root, config, backend, fake_resources)
            experiment.run(stop_after="evaluation_V1")
            self.assertFalse(any(c[0] == "generate" and "test.jsonl" in c[1] for c in backend.calls if isinstance(c, tuple)))
            resumed_backend = FakeBackend()
            resumed = Experiment(root, config, resumed_backend, fake_resources)
            self.assertEqual(resumed.run()["status"], "COMPLETED")
            self.assertEqual(resumed_backend.trained, ["V2"])
            self.assertEqual(backend.trained, ["compatibility", "V1"])
            self.assertTrue((experiment.root / "reports/report.html").is_file())
            report = read_json(experiment.root / "reports/report.json")
            self.assertIn("retention", report["versions"]["V0"]["unavailable_categories"])
            self.assertEqual(report["final"]["paired_changes"]["paired_questions"], 1)

    def test_notebook_structure_and_cells_compile(self):
        notebook = read_json(REPO / "notebooks/BavaVita-AutoTraining-001.ipynb")
        self.assertEqual(notebook["nbformat"], 4)
        source = []
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                text = "".join(cell["source"])
                ast.parse(text)
                source.append(text)
        text = "\n".join(source)
        self.assertIn('userdata.get("GITHUB_TOKEN")', text)
        self.assertIn("Experiment(research, configuration)", text)
        self.assertNotRegex(text, r"gh[pousr]_[A-Za-z0-9]{20,}")

    def test_gpu_failure_records_diagnostic_without_model_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture_config(root)
            class FailedBackend(FakeBackend):
                def initialize(self):
                    raise RuntimeError("synthetic architecture incompatibility")
            experiment = Experiment(root, config, FailedBackend(), fake_resources)
            with self.assertRaises(RuntimeError):
                experiment.run()
            self.assertEqual(experiment.controller.state["status"], "FAILED")
            self.assertFalse(experiment.backend.trained)
            self.assertTrue(list((experiment.root / "logs/diagnostics").glob("*.json")))
            self.assertIn("architecture incompatibility", (experiment.root / "reports/report.html").read_text())

    def test_lora_regex_targets_only_language_layers(self):
        pattern = read_json(REPO / "experiments/EXP-001/runner.json")["training"]["target_module_regex"]
        self.assertTrue(re.fullmatch(pattern, "model.language_model.layers.0.self_attn.q_proj"))
        self.assertFalse(re.fullmatch(pattern, "model.vision_tower.layers.0.self_attn.q_proj"))

    def test_preflight_failure_marks_stage_failed_before_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture_config(root)
            def unavailable(*args):
                raise RuntimeError("synthetic GPU unavailable")
            experiment = Experiment(root, config, FakeBackend(), unavailable)
            with self.assertRaises(RuntimeError):
                experiment.run()
            stages = experiment.controller.state["stages"]
            self.assertEqual(stages["runtime_checks"]["state"], "FAILED")
            self.assertEqual(stages["dataset_preparation"]["state"], "PENDING")


if __name__ == "__main__":
    unittest.main()
