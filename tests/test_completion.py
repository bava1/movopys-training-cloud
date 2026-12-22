"""CPU-only checks of generation propagation and the pinned step-20 repair."""

import copy
import importlib.util
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.datasets.quality import digest
from src.experiments.runner import load_config
from src.experiments.storage import atomic_json, load_state, publish_tree, receipts, save_state
from src.training.backend import QLoRABackend
from src.training.checkpoints import REQUIRED
from test_runner import REPO

spec = importlib.util.spec_from_file_location("completion", REPO / "experiments/EXP-001-runtime007/complete.py")
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


def config():
    return load_config(REPO, "experiments/EXP-001-runtime007/runner.json", repair.ORIGINAL)


def history():
    saved = {"adapter_sha256": "a"*64, "adam_sha256": "b"*64, "scheduler_sha256": "c"*64,
             "global_step": 10, "scheduler_epoch": 10, "adam_step": 10, "lr": [0.1]}
    boundary = {"training": saved, "rng_sha256": "d"*64}
    events = [{"phase": "trainer_placed"}, {"phase": "rng_restored", "step": 10}]
    for step in range(11, 21):
        events.extend([dict(phase="before_forward", training=True, tokens=700, time_ns=step*10)] * 8)
        events.append(dict(phase="after_optimizer", time_ns=step*10+1, step=step, update=dict(
            adam_step_min=step, adam_step_max=step, lr=0.1, skipped=False, gradient_norm=1, max_abs_delta=0.01)))
        if step % 5 == 0:
            events.append(dict(phase="after_checkpoint", step=step))
    events.extend([dict(phase="before_forward", training=False, tokens=500)] * 8)
    events.extend([dict(phase="after_validation", loss=0.2488734871149063),
                   dict(phase="adapter_reloaded"), dict(phase="before_generation")])
    return events, boundary, {"log_history": [dict(step=i, loss=0.3) for i in range(11, 21)]}


class CompletionTests(unittest.TestCase):
    def test_template_and_limits_reach_tokenizer_and_generator(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=SimpleNamespace(inference_mode=nullcontext)):
            backend = QLoRABackend(tmp, config())
            tokens = MagicMock(shape=(1, 5))
            tokenizer = MagicMock(return_value={"input_ids": tokens}, pad_token_id=0)
            tokenizer.decode.return_value = "A"
            backend.local.model = MagicMock()
            backend.local.tokenizer = tokenizer
            self.assertEqual(backend.generate({"question": "test"}), ("A", "generated"))
            self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])
            self.assertEqual(backend.local.model.generate.call_args.kwargs["max_new_tokens"], 16)
            backend.config["evaluation"]["max_prompt_tokens"] = 4
            self.assertEqual(backend.generate({"question": "test"})[0], "")
            backend.local.model.generate.assert_called_once()

    def test_shared_contract(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.training.backend.training_cycle") as cycle, \
                patch("src.training.backend.generate_answer") as generate:
            backend = QLoRABackend(tmp, config())
            backend.train("V1", [], [], None, None, None, {}, None, recovery={"phase": "B"})
            backend.generate({"question": "test"})
            settings = cycle.call_args.args[-1]["generation"]
            self.assertEqual(settings, generate.call_args.args[-1])
            self.assertEqual(settings, {"template_kwargs": {"enable_thinking": False},
                                        "max_prompt_tokens": 2048, "max_new_tokens": 16})
            backend.config["evaluation"]["max_new_tokens"] = 0
            with self.assertRaises(ValueError):
                backend.generation_settings()
            del backend.config["model"]["template_kwargs"]
            with self.assertRaises(KeyError):
                backend.generate({})

    def test_source_scope(self):
        current = config()
        saved = copy.deepcopy(current)
        saved["provenance"]["code_sha256"]["src/training/backend.py"] = "old"
        old = copy.deepcopy(saved)
        saved.update(dataset_reuse_from="EXP-001")
        saved["resources"]["allocator_settings"] = {}
        with patch.object(repair, "load_config", side_effect=[copy.deepcopy(old), copy.deepcopy(current)]):
            repair.verify_source(None, None, "a"*40, saved, {})
        current["provenance"]["code_sha256"]["src/training/qlora.py"] = "changed"
        with patch.object(repair, "load_config", side_effect=[old, current]), self.assertRaises(ValueError):
            repair.verify_source(None, None, "a"*40, saved, {})

    def test_restore_gates(self):
        self.assertEqual(len(repair.phase_b_evidence(*history())["updates"]), 10)
        for key in ("rng_restored", "trainer_placed", "after_optimizer", "after_checkpoint", "after_validation"):
            events, boundary, trainer = history()
            events.pop(next(i for i, e in enumerate(events) if e["phase"] == key))
            with self.subTest(key=key), self.assertRaises(ValueError):
                repair.phase_b_evidence(events, boundary, trainer)
        events, boundary, trainer = history()
        boundary["training"]["lr"] = [0.2]
        with self.assertRaises(ValueError):
            repair.phase_b_evidence(events, boundary, trainer)

    def test_only_completion_actions_and_no_checkpoint_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "experiments" / repair.RUN
            cfg = config()
            hw = {"gpu": "NVIDIA L4", "versions": {"torch": "fixture"}}
            atomic_json(root / "config.json", cfg)
            atomic_json(root / "dependency-lock.json", hw["versions"])
            artifact = root / "marker.json"
            atomic_json(artifact, {})
            stages = {name: dict(state="COMPLETED", result={}, artifacts=receipts(root, [artifact]))
                      for name in repair.PRIOR}
            stages["runtime_checks"]["result"]["hardware"] = hw
            stages["phase_A"]["result"] = {"checkpoint": "checkpoints/V1/ten", "metrics": {"recovery": {
                "to_step": 10, "boundary": history()[1]}}}
            stages.update(phase_B=dict(state="FAILED", attempts=1),
                          comparative_report=dict(state="PENDING", attempts=0))
            source = root / "source"
            source.mkdir()
            identity = dict(experiment=digest(cfg), environment=hw["versions"], version="V1")
            for step, name in [(10, "ten"), (20, repair.FINAL)]:
                for key in REQUIRED:
                    (source / key).write_bytes(b"fixture")
                atomic_json(source / "trainer_state.json", dict(global_step=step, max_steps=20))
                path = publish_tree(source, root / "checkpoints/V1" / name, identity)
            state = dict(stages=stages, config_hash=digest(cfg), last_checkpoint=str(path), experiment=repair.RUN,
                         status="FAILED", history=[], errors=1, elapsed_seconds=5, progress={}, hardware=hw)
            save_state(root / "state.json", state)
            args = (tmp, None, repair.ORIGINAL, "a"*40, {})
            with patch.object(repair, "verify_source", return_value={}), patch.object(repair, "check_resources", return_value=hw), \
                 patch.object(QLoRABackend, "verify_identity"), patch.object(QLoRABackend, "verify_probe"), \
                 patch.object(QLoRABackend, "train", side_effect=AssertionError("training forbidden")), \
                 patch.object(repair, "read_attempt", return_value=(artifact, {})), \
                 patch.object(repair, "finish_adapter", return_value=(artifact, {"migration": {
                     "checkpoint_manifest_sha256": repair.file_hash(path / "READY.json")}, "memory_log": "fixture"})) as finish, \
                 patch.object(repair, "report", return_value=({"report": "marker.json"}, [artifact])):
                atomic_json(root / "logs/memory/fixture", {})
                (path / "optimizer.pt").write_bytes(b"damaged")
                with self.assertRaises(ValueError):
                    repair.complete(*args)
                finish.assert_not_called()
                (path / "optimizer.pt").write_bytes(b"fixture")
                repair.complete(*args)
                repair.complete(*args)
                finish.assert_called_once()
                self.assertEqual(load_state(root / "state.json")[0]["status"], "COMPLETED")
