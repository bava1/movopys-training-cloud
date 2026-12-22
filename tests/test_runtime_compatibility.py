"""Task 004: synthetic Secrets, dependency, loading, and failed-run recovery checks."""

import ast
import copy
import importlib.metadata
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.datasets.pipeline import file_hash
from src.experiments.reuse import existing_dataset_reference
from src.experiments.runner import Experiment
from src.experiments.storage import read_json
from src.runtime import colab
from src.training.model import LocalModel
from test_runner import FakeBackend, REPO, fake_resources, fixture_config


def notebook_functions():
    notebook = read_json(REPO / "notebooks/BavaVita-AutoTraining-001.ipynb")
    text = "".join(notebook["cells"][3]["source"])
    tree = ast.parse(text)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"get_github_secret", "github_failure_message"}]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "notebook-helpers", "exec"), namespace)
    return namespace


class SecretsTests(unittest.TestCase):
    def setUp(self):
        self.helpers = notebook_functions()
        self.userdata = types.SimpleNamespace(TimeoutException=type("TimeoutException", (Exception,), {}),
                                             SecretNotFoundError=type("SecretNotFoundError", (Exception,), {}),
                                             NotebookAccessError=type("NotebookAccessError", (Exception,), {}))

    def test_timeout_recovers_without_logging_secret(self):
        secret = "private-synthetic-value"
        self.userdata.get = Mock(side_effect=[self.userdata.TimeoutException(secret), secret])
        sleep, notify = Mock(), Mock()
        token, state = self.helpers["get_github_secret"](self.userdata, 3, 2, sleep, notify)
        self.assertEqual((token, state), (secret, "available"))
        sleep.assert_called_once_with(2)
        self.assertNotIn(secret, str(notify.call_args_list))

    def test_timeout_exhaustion_and_denied_access_have_actionable_diagnostics(self):
        self.userdata.get = Mock(side_effect=self.userdata.TimeoutException("do-not-log-this"))
        sleep, notify = Mock(), Mock()
        with self.assertRaisesRegex(RuntimeError, "Refresh the Colab page") as error:
            self.helpers["get_github_secret"](self.userdata, 3, 0, sleep, notify)
        self.assertEqual(self.userdata.get.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertNotIn("do-not-log-this", str(error.exception))
        self.userdata.get = Mock(side_effect=self.userdata.NotebookAccessError("private-value"))
        with self.assertRaisesRegex(RuntimeError, "Enable access"):
            self.helpers["get_github_secret"](self.userdata, 3, 0, sleep, notify)
        self.assertEqual(self.userdata.get.call_count, 1)

    def test_missing_secret_allows_only_public_fallback_and_http_diagnostics_differ(self):
        self.userdata.get = Mock(side_effect=self.userdata.SecretNotFoundError())
        self.assertEqual(self.helpers["get_github_secret"](self.userdata, 3, 0, Mock(), Mock()), (None, "missing"))
        message = self.helpers["github_failure_message"]
        self.assertIn("unexpired", message(401, "available"))
        self.assertIn("permissions", message(403, "available"))
        self.assertIn("missing", message(404, "missing"))
        self.assertNotEqual(message(401, "available"), message(403, "available"))


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.versions = {name: "1.0" for name in colab.PACKAGES}
        self.versions["python"] = "3.13.18"
        self.health = {"validated_packages": {"torch": "2.14.1", "jedi": "0.19.2"}, "required_errors": []}

    def test_unrelated_conflicts_are_reported_but_not_blocking(self):
        result = types.SimpleNamespace(returncode=1, stdout="unrelated 1.0 requires other, which is not installed.\n")
        with patch.object(colab, "dependency_health", return_value=copy.deepcopy(self.health)), \
             patch.object(colab, "versions", return_value=self.versions), patch.object(colab.subprocess, "run", return_value=result):
            with tempfile.TemporaryDirectory() as tmp, self.assertWarnsRegex(RuntimeWarning, "Unrelated Colab"):
                path = Path(tmp) / "report.json"
                report = colab.check_dependencies("unused", path)
                self.assertEqual(len(report["unrelated_conflicts"]), 1)
                self.assertEqual(read_json(path)["core_versions"]["python"], "3.13.18")

    def test_required_conflicts_and_missing_jedi_remain_fatal(self):
        for health, output in [(self.health, "torch 2.14.1 requires required, which is not installed."),
                               ({**self.health, "required_errors": ["jedi: missing"]}, "")]:
            with patch.object(colab, "dependency_health", return_value=copy.deepcopy(health)), \
                 patch.object(colab, "versions", return_value=self.versions), \
                 patch.object(colab.subprocess, "run", return_value=types.SimpleNamespace(returncode=1 if output else 0, stdout=output)):
                with self.assertRaisesRegex(RuntimeError, "Experiment dependency validation failed"):
                    colab.check_dependencies("unused")

    def test_transitive_requirements_and_extras_are_checked(self):
        installed = {name: "1.0" for name in colab.PACKAGES}
        installed.update(parent="1.0", child="1.0")
        requirements = {"parent": ['child>=2; extra == "test"', 'not-needed; python_version < "1"']}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requirements.txt"
            path.write_text("parent[test]>=1\n")
            with patch.object(colab.importlib.metadata, "version", side_effect=lambda name: installed[name]), \
                 patch.object(colab.importlib.metadata, "requires", side_effect=lambda name: requirements.get(name, [])):
                health = colab.dependency_health(path)
            self.assertTrue(any("child" in message and ">=2" in message for message in health["required_errors"]))
            self.assertNotIn("not-needed", health["validated_packages"])

    def test_existing_torch_is_constrained_and_requirements_install_repairs_jedi(self):
        with tempfile.TemporaryDirectory() as tmp:
            requirement = Path(tmp) / "requirements.txt"
            requirement.write_text("jedi>=0.19,<1\n")
            installed = {**self.versions, "torch": "2.14.1+cu130", "jedi": "0.19.2"}
            calls = []
            def run(command, **kwargs):
                calls.append(command)
                if "install" in command:
                    self.assertIn("torch==2.14.1+cu130", Path(command[command.index("-c") + 1]).read_text())
                return types.SimpleNamespace(returncode=0, stdout="No broken requirements found.")
            with patch.object(colab, "sys", types.SimpleNamespace(modules={}, executable=sys.executable)), \
                 patch.object(colab, "versions", return_value=installed), \
                 patch.object(colab, "check_dependencies") as check, \
                 patch.object(colab.subprocess, "run", side_effect=run):
                result = colab.setup_dependencies(requirement)
            self.assertEqual(result, installed)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("--upgrade", calls[0])
            check.assert_called_once()

    def test_repeated_live_runtime_still_checks_dependencies(self):
        installed = self.versions
        runtime = types.SimpleNamespace(modules={"transformers": types.SimpleNamespace(__version__="1.0")})
        with patch.object(colab, "sys", runtime), \
             patch.object(colab, "versions", return_value=installed), patch.object(colab, "check_dependencies") as check, \
             patch.object(colab.subprocess, "run") as run:
            self.assertEqual(colab.setup_dependencies("unused", locked=installed), installed)
            check.assert_called_once()
            run.assert_not_called()


class ModelLoadingTests(unittest.TestCase):
    def test_eager_is_forwarded_for_base_probe_training_and_adapter_loading(self):
        config = read_json(REPO / "experiments/EXP-001/runner.json")
        self.assertEqual(config["model"]["attention_implementation"], "eager")
        class Gemma4ForConditionalGeneration:
            is_loaded_in_4bit = True
            def __init__(self):
                self.config = types.SimpleNamespace(model_type="gemma4", get_text_config=lambda: types.SimpleNamespace())
                self.trainable = False
            def named_parameters(self):
                return [("lora_fixture", types.SimpleNamespace(requires_grad=self.trainable))]
            def named_modules(self):
                return [("model.language_model.layers.0.self_attn.q_proj", object())]
        loader = Mock(side_effect=lambda *a, **k: Gemma4ForConditionalGeneration())
        fake_transformers = types.SimpleNamespace(
            set_seed=Mock(), BitsAndBytesConfig=Mock(), Gemma4ForConditionalGeneration=object(),
            AutoModelForImageTextToText=types.SimpleNamespace(from_pretrained=loader),
            AutoTokenizer=types.SimpleNamespace(from_pretrained=Mock(return_value=types.SimpleNamespace(chat_template="template", pad_token_id=0))))
        def adapted(model, *args, **kwargs):
            model.trainable = kwargs.get("is_trainable", True)
            return model
        fake_peft = types.SimpleNamespace(LoraConfig=Mock(), PeftModel=types.SimpleNamespace(from_pretrained=adapted),
                                         get_peft_model=adapted)
        fake_torch = types.SimpleNamespace(bfloat16="bf16")
        local = LocalModel(Path("unused"), config["model"], config["training"], config["resources"], 42)
        with patch.dict(sys.modules, torch=fake_torch, transformers=fake_transformers, peft=fake_peft), \
             patch("src.training.model.inspect_model"), patch.object(local, "release"), \
             patch("src.training.gemma4.verify_quantization", return_value=(["q_proj"], {})), \
             patch("src.training.gemma4.prepare") as prepare, patch("src.training.gemma4.verify_adapter") as verify:
            for arguments in ({}, {"training": True, "new_adapter": True},
                              {"training": True, "adapter": "previous"}, {"adapter": "selected"}):
                local.load(**arguments)
        self.assertEqual(loader.call_count, 4)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(verify.call_count, 2)
        for call in loader.call_args_list:
            self.assertEqual(call.kwargs["attn_implementation"], "eager")
            self.assertTrue(call.kwargs["local_files_only"])
            self.assertNotIn("audio_config", call.kwargs)
            self.assertNotIn("vision_config", call.kwargs)
        local.config = {**config["model"], "attention_implementation": {"audio_config": "eager", "text_config": "sdpa"}}
        self.assertEqual(local.attention_implementation()["text_config"], "sdpa")


class RepairRecoveryTests(unittest.TestCase):
    def donor(self, root):
        config = fixture_config(root)
        config["model"]["attention_implementation"] = "sdpa"
        config["provenance"]["code_sha256"] = {p.relative_to(REPO).as_posix(): file_hash(p)
            for p in (REPO / "src/datasets").glob("*.py")}
        class FailedInitialization(FakeBackend):
            def initialize(self):
                raise RuntimeError("synthetic SDPA audio incompatibility")
        experiment = Experiment(root, config, FailedInitialization(), fake_resources)
        with self.assertRaisesRegex(RuntimeError, "SDPA audio"):
            experiment.run(stop_after="qlora_compatibility")
        self.assertEqual(experiment.controller.state["stages"]["model_initialization"]["state"], "FAILED")
        repaired = copy.deepcopy(config)
        repaired["experiment"] = "fixture-runtime004"
        repaired["dataset_reuse_from"] = "fixture"
        repaired["provenance"]["source_revision"] = "corrected-fixture-revision"
        repaired["model"]["attention_implementation"] = "eager"
        return experiment, repaired

    def test_repair_reuses_only_verified_data_preserving_failed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            donor, config = self.donor(root)
            before = {p.relative_to(donor.root): p.read_bytes() for p in donor.root.rglob("*") if p.is_file()}
            with patch("src.experiments.runner.prepare", side_effect=AssertionError("must reuse, not reprepare")):
                repair = Experiment(root, config, FakeBackend(), fake_resources)
                repair.run(stop_after="qlora_compatibility")
            self.assertEqual(repair.controller.result("dataset_preparation")["donor"], "fixture")
            self.assertFalse(list((repair.root / "datasets").rglob("*.jsonl")))
            self.assertEqual(repair.backend.trained, ["compatibility"])
            self.assertEqual(repair.controller.state["stages"]["baseline_V0"]["state"], "PENDING")
            self.assertEqual(before, {p.relative_to(donor.root): p.read_bytes() for p in donor.root.rglob("*") if p.is_file()})
            prepared = donor._prepared_directory()
            (prepared / "train.jsonl").write_text("damaged donor fixture")
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                Experiment(root, config, FakeBackend(), fake_resources).run(stop_after="qlora_compatibility")

    def test_changed_selection_or_processing_code_cannot_reuse_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            donor, config = self.donor(root)
            changed = copy.deepcopy(config)
            changed["dataset_config"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                existing_dataset_reference(root, "fixture", changed)
            changed = copy.deepcopy(config)
            changed["provenance"]["code_sha256"]["src/datasets/pipeline.py"] = "changed"
            with self.assertRaisesRegex(ValueError, "processing code changed"):
                existing_dataset_reference(root, "fixture", changed)
            same_directory = {**config, "experiment": "fixture"}
            with self.assertRaisesRegex(ValueError, "Saved configuration differs"):
                Experiment(root, same_directory, FakeBackend(), fake_resources)

    def test_notebook_defaults_stop_at_probe_and_do_not_override_original_source_pin(self):
        notebook = read_json(REPO / "notebooks/BavaVita-AutoTraining-001.ipynb")
        namespace = {}
        exec(compile("".join(notebook["cells"][1]["source"]), "settings", "exec"), namespace)
        self.assertEqual(namespace["STOP_AFTER"], "qlora_compatibility")
        self.assertEqual(namespace["EXPERIMENT"], "EXP-001-runtime006")
        self.assertIsNone(namespace["ALLOCATOR_CONF"])
        self.assertIn('configuration["resources"]["allocator_settings"]', "".join(notebook["cells"][5]["source"]))
        self.assertEqual(namespace["REUSE_DATASETS_FROM"], "EXP-001")
        self.assertIn('saved_config = experiment_dir / "config.json"', "".join(notebook["cells"][3]["source"]))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertEqual(cell["outputs"], [])

    def test_allocator_requires_early_configuration(self):
        import os
        notebook = read_json(REPO / "notebooks/BavaVita-AutoTraining-001.ipynb")
        code = "".join(notebook["cells"][1]["source"]).replace(
            "ALLOCATOR_CONF = None", 'ALLOCATOR_CONF = "expandable_segments:True"')
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules):
            sys.modules.pop("torch", None)
            namespace = {}
            exec(code, namespace)
            self.assertEqual(namespace["ALLOCATOR_SETTINGS"]["PYTORCH_ALLOC_CONF"], "expandable_segments:True")
            sys.modules["torch"] = object()
            with self.assertRaisesRegex(RuntimeError, "fresh runtime"):
                exec(code, {})

    def test_source_selection_uses_new_revision_once_then_pins_repair_run(self):
        notebook = read_json(REPO / "notebooks/BavaVita-AutoTraining-001.ipynb")
        tree = ast.parse("".join(notebook["cells"][3]["source"]))
        selection = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"saved_config", "requested_revision"}:
                selection.append(node)
            elif isinstance(node, ast.If) and ast.unparse(node.test) == "saved_config.exists()":
                selection.append(node)
        compiled = compile(ast.Module(body=selection, type_ignores=[]), "source-selection", "exec")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, repaired = root / "EXP-001", root / "EXP-001-runtime006"
            original.mkdir()
            repaired.mkdir()
            (original / "config.json").write_text(json.dumps({"provenance": {"source_revision": "old-failing-source"}}))
            namespace = {"experiment_dir": repaired, "REVISION": "main", "json": json}
            exec(compiled, namespace)
            self.assertEqual(namespace["requested_revision"], "main")
            (repaired / "config.json").write_text(json.dumps({"provenance": {"source_revision": "corrected-source"}}))
            exec(compiled, namespace)
            self.assertEqual(namespace["requested_revision"], "corrected-source")


if __name__ == "__main__":
    unittest.main()
