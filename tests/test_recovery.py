"""Task 007 control flow with synthetic checkpoints and simulated Trainer events only."""

import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from src.experiments.runner import Experiment, load_config
from src.experiments.storage import atomic_json, read_json
from src.training.backend import QLoRABackend
from src.training.checkpoints import REQUIRED, publish_checkpoint
from src.training.recovery import Recovery, training_state, verify_checkpoint
from test_runner import FakeBackend, FakeTokenizer, REPO, fake_resources, fixture_config


def settings():
    return load_config(REPO, "experiments/EXP-001-runtime007/runner.json", "fixture")


def files(directory, step, horizon=20):
    directory.mkdir(exist_ok=True, parents=True)
    for name in REQUIRED:
        (directory / name).write_bytes(b"fixture")
    atomic_json(directory / "trainer_state.json", {"global_step": step, "max_steps": horizon})


class Events:
    """Invoke callbacks without any tensor operations, forward pass or optimizer."""
    def __init__(self, model, args, callbacks, **kwargs):
        self.model, self.args, self.callback = model, args, callbacks[0]
        self.accelerator = Mock()

    def evaluate(self, **kwargs):
        return {"eval_loss": 1.0}

    def training_step(self, *args):
        pass

    def _save_rng_state(self, *args):
        pass

    def _load_rng_state(self, *args):
        pass

    def _save_checkpoint(self, path):
        files(path, self.state.global_step, self.args.max_steps)
        self._save_rng_state(path)

    def remove_callback(self, callback):
        pass

    def train(self, resume_from_checkpoint):
        start = read_json(Path(resume_from_checkpoint) / "trainer_state.json")["global_step"] if resume_from_checkpoint else 0
        args = self.args
        assert args.max_steps == 20 and args.seed == 42 and args.gradient_accumulation_steps == 8
        self.state = NS(global_step=start, max_steps=args.max_steps, log_history=[])
        control = NS(should_training_stop=False)
        cb = self.callback
        common = (args, self.state, control)
        cb.on_train_begin(*common, self.model, None, None)
        if args.eval_on_start:
            self.evaluate()
        if resume_from_checkpoint:
            self._load_rng_state(resume_from_checkpoint)
        while self.state.global_step < args.max_steps and not control.should_training_stop:
            cb.on_step_begin(*common)
            for _ in range(args.gradient_accumulation_steps):
                self.training_step(self.model, {"input_ids": NS(shape=(1, 900))})
            cb.on_pre_optimizer_step(*common, self.model, None)
            cb.on_optimizer_step(*common, self.model, None)
            self.state.global_step += 1
            cb.on_step_end(*common)
            if self.state.global_step % args.save_steps == 0:
                self._save_checkpoint(Path(args.output_dir) / f"checkpoint-{self.state.global_step}")
                cb.on_save(*common, self.model, None, None)
        return NS(metrics={"train_loss": 1.2})


class FixtureBackend(FakeBackend):
    def __init__(self, root, config):
        super().__init__()
        self.backend = QLoRABackend(root, config)
        local = self.backend.local
        self.loads = []

        def load(**kwargs):
            self.loads.append(kwargs)
            local.model = Mock()
            local.model.named_parameters.return_value = []
            local.model.save_pretrained.side_effect = lambda path, **kw: files(Path(path), 20)
            local.mark("before_load")
            tokenizer = FakeTokenizer()
            tokenizer.save_pretrained = Mock()
            return local.model, tokenizer

        local.load = load

    def train(self, version, train, validation, work, checkpoints, adapters, identity, progress,
              previous=None, compatibility=False, recovery=None):
        if compatibility:
            return super().train(version, train, validation, work, checkpoints, adapters, identity, progress)
        return self.backend.train(version, train * 8, validation, work, checkpoints, adapters, identity, progress,
                                  previous, compatibility, recovery)


class RecoveryTests(unittest.TestCase):
    def test_live_state_detects_adapter_moments_and_rate_changes(self):
        def tensor(value):
            part = Mock(shape=(1,))
            part.detach.return_value.cpu.return_value.contiguous.return_value.numpy.return_value.tobytes.return_value = value
            return part

        p = tensor(b"matrix")
        state = {"step": 10, "exp_avg": tensor(b"first"), "exp_avg_sq": tensor(b"second")}
        optimizer = NS(state={p: state}, param_groups=[{"lr": 0.1}])
        scheduler = NS(state_dict=lambda: {"last_epoch": 10}, get_last_lr=lambda: [0.1])
        original = training_state(10, {"A": p}, optimizer, scheduler)
        state["exp_avg"] = tensor(b"different")
        self.assertNotEqual(original["adam_sha256"], training_state(10, {"A": p}, optimizer, scheduler)["adam_sha256"])
        q = tensor(b"new")
        optimizer.state[q] = state
        self.assertNotEqual(original["adapter_sha256"], training_state(10, {"A": q}, optimizer, scheduler)["adapter_sha256"])
        optimizer.param_groups[0]["lr"] = 0.2
        with self.assertRaises(RuntimeError):
            training_state(10, {"A": p}, optimizer, scheduler)

    def test_isolated_config(self):
        original = load_config(REPO, "experiments/EXP-001/runner.json", "fixture")
        current = settings()
        self.assertEqual(original["model"], current["model"])
        self.assertEqual(original["resources"], current["resources"])
        self.assertEqual(original["training"]["max_steps"], 100)
        self.assertNotIn("interrupt_after", original["training"])
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "matching"):
            Experiment(tmp, dict(original, experiment=current["experiment"]))
        self.assertEqual(current["training"], dict(original["training"], max_steps=20, checkpoint_steps=5,
                                                  interrupt_after=10, validation_records=8, logging_steps=1))

    def test_fail_closed_on_invalid_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, BAVAVITA_RUNTIME_ID="second"):
            root = Path(tmp)
            config = settings()["training"]
            identity = {"version": "V1"}
            files(root / "source", 10)
            saved = publish_checkpoint(root / "source", root, identity)
            previous = {"runtime": "first", "boundary": {"training": {"lr": [0.1]}, "rng_sha256": "rng"}}
            req = {"phase": "B", "prior": {"checkpoint": saved.name, "metrics": {"recovery": previous}}}
            for path in (None, root / "checkpoint-5"):
                with self.assertRaises(ValueError):
                    Recovery(req, config, root, identity, path)
            for step, horizon in ((5, 20), (10, 10)):
                with self.assertRaises(ValueError):
                    verify_checkpoint(saved, identity, step, horizon)
            trial = Recovery(req, config, root, identity, saved)
            with self.assertRaisesRegex(RuntimeError, "progress"):
                trial.begin(NS(global_step=0, max_steps=20), {}, None, None)
            with patch("src.training.recovery.training_state", return_value={"lr": [0.2]}), self.assertRaises(RuntimeError):
                trial.begin(NS(global_step=10, max_steps=20), {}, None, None)
            with patch("src.training.recovery.rng_fingerprint", return_value="changed"), self.assertRaises(RuntimeError):
                trial.verify_rng()
            with self.assertRaises(RuntimeError):
                trial.begin_step(10)
            previous["runtime"] = "second"
            with self.assertRaisesRegex(RuntimeError, "fresh Colab"):
                Recovery(req, config, root, identity, saved)
            (saved / "optimizer.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "damaged"):
                verify_checkpoint(saved, identity, 10, 20)

    def test_two_launches(self):
        def memory(log, phase, **details):
            row = dict(phase=phase, time_ns=1, allocated=1, reserved=2, peak_allocated=2, peak_reserved=3)
            with log.path.open("a") as out:
                out.write(json.dumps(row) + "\n")

        trainer = NS(Trainer=Events, TrainerCallback=object, TrainerState=object, TrainingArguments=NS, set_seed=Mock())
        check = Mock(probe=True, norm=1, updates=[{"lr": 0.1}])
        check.evidence.return_value = {"updates": [{"lr": 0.1}] * 10, "weight_update_verified": True}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, BAVAVITA_RUNTIME_ID="first"), \
             patch("src.training.recovery.time", NS(monotonic=itertools.count().__next__)), \
             patch.dict(sys.modules, transformers=trainer), patch("src.training.diagnostics.MemoryLog.mark", memory), \
             patch("src.training.qlora.UpdateCheck", return_value=check), patch("src.training.qlora.reload_probe"), \
             patch("src.training.qlora.generate_answer", return_value=("A", "generated")), \
             patch("src.training.qlora.rng_fingerprint", return_value="rng"), \
             patch("src.training.recovery.rng_fingerprint", return_value="rng"), \
             patch("src.training.recovery.training_state", side_effect=lambda step, *a: {"step": step, "lr": [0.1]}):
            root = Path(tmp)
            config, donor = settings(), fixture_config(root)
            donor["provenance"] = config["provenance"]
            Experiment(root, donor, FakeBackend(), fake_resources).run("dataset_preparation")
            config.update(dataset_config=donor["dataset_config"], dataset_reuse_from="fixture")
            resources = lambda *args: dict(fake_resources(), gpu="NVIDIA L4")
            backend = FixtureBackend(root, config)
            experiment = Experiment(root, config, backend, resources)
            state = experiment.run()
            self.assertEqual(state["status"], "INTERRUPTED")
            self.assertEqual(state["stages"]["phase_B"]["state"], "PENDING")
            self.assertTrue(backend.loads[0]["new_adapter"])
            self.assertIsNone(backend.loads[0]["adapter"])
            self.assertIn("terminate", (experiment.root / "status.txt").read_text())
            os.environ["BAVAVITA_RUNTIME_ID"] = "second"
            resumed = FixtureBackend(root, config)
            state = Experiment(root, config, resumed, resources).run()
            self.assertEqual(state["status"], "COMPLETED")
            self.assertEqual(state["stages"]["phase_A"]["attempts"], 1)
            self.assertTrue(resumed.loads[0]["adapter"].name.startswith("checkpoint-10-"))
            report = read_json(experiment.root / "reports/report.json")
            self.assertEqual(report["phase_B"]["sequence_lengths"], [900] * 80)
            self.assertEqual(report["phase_B"]["from_step"], 10)
            self.assertEqual(report["phase_B"]["to_step"], 20)
            self.assertAlmostEqual(report["estimated_training_hours_500_steps"],
                                   report["seconds_per_optimizer_step"] * 500 / 3600)
            self.assertTrue(report["phase_B"]["rng_verified"])
            self.assertEqual(Experiment(root, config, resumed, resources).run()["status"], "COMPLETED")
            self.assertEqual(len(resumed.loads), 1)
