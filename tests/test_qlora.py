"""Synthetic CPU fixtures only. No pretrained assets, Trainer execution or network."""

import json
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from src.experiments.runner import Experiment
from src.experiments.storage import atomic_json, publish_tree, read_json
from src.training import gemma4
from src.training.backend import QLoRABackend
from src.training.diagnostics import MemoryLog, inventory
from src.training.verification import UpdateCheck, reload_probe, require_loss
from test_runner import REPO, fake_resources, fixture_config

try:
    import torch
except ImportError:
    torch = None


def config():
    return read_json(REPO / "experiments/EXP-001/runner.json")


class LifecycleTests(unittest.TestCase):
    def test_completed_probe_rechecks_evidence_and_memory_receipt(self):
        def finish(local, train, validation, settings, work, checkpoints, adapters, identity, *args):
            local.mark("before_load")
            local.mark("adapter_reloaded")
            update = {"lr": 0.01, "skipped": False, "max_abs_delta": 0.02,
                      "gradient_norm": 0.1, "adam_step_min": 2, "adam_step_max": 2}
            metrics = {"training_configuration": settings, "global_step": 2,
                       "train": {"train_loss": 1.0}, "validation": {"eval_loss": 1.5},
                       "memory_log": local.log.path.name,
                       "loaded_model": {"loaded_class": "Gemma4ForConditionalGeneration", "loaded_4bit": True,
                                        "nested": True, "quant_type": "nf4", "targets": 258},
                       "compatibility": {"weight_update_verified": True, "reload_verified": True,
                                         "finite_gradient_steps": 2, "updates": [
                                             dict(update, lr=0, max_abs_delta=0, adam_step_min=1, adam_step_max=1),
                                             update]}}
            atomic_json(work / "training_metrics.json", metrics)
            (work / "adapter_model.safetensors").write_bytes(b"fixture")
            atomic_json(work / "adapter_config.json", {})
            return publish_tree(work, adapters / "probe", identity), metrics

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=NS(cuda=NS(is_available=lambda: False))):
            root = Path(tmp)
            settings = fixture_config(root)
            backend = QLoRABackend(root, settings)
            with patch.object(backend, "initialize", return_value={"mode": "metadata_only"}), \
                 patch("src.training.backend.training_cycle", side_effect=finish) as train:
                first = Experiment(root, settings, backend, fake_resources)
                first.run("qlora_compatibility")
                Experiment(root, settings, backend, fake_resources).run("qlora_compatibility")
                train.assert_called_once()
                stage = first.controller.state["stages"]["qlora_compatibility"]
                log, = (first.root / "logs/memory").glob("*.jsonl")
                self.assertIn(log.relative_to(first.root).as_posix(), stage["artifacts"])
                with self.assertRaises(ValueError):
                    backend.verify_probe(stage["result"], {"version": "V1"})
                log.write_text("changed after publication")
                with self.assertRaisesRegex(ValueError, "damaged"):
                    Experiment(root, settings, backend, fake_resources).run("qlora_compatibility")

    def test_metadata_only_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = config()
            backend = QLoRABackend(root, settings)
            backend.local.path.mkdir(parents=True)
            atomic_json(backend.local.path / "config.json",
                        {"model_type": "gemma4", "architectures": [settings["model"]["architecture"]]})
            weights = backend.local.path / "fixture.safetensors"
            weights.write_bytes(b"fixture")
            with patch.object(backend.local, "load") as load:
                metadata = backend.initialize()
                backend.verify_identity(metadata)
                self.assertEqual(metadata["mode"], "metadata_only")
                self.assertNotIn("loaded_class", metadata)
                load.assert_not_called()
            weights.write_bytes(b"changed fixture")
            with self.assertRaises(ValueError):
                backend.verify_identity(metadata)

    def test_failed_attempt_drops_references_and_keeps_diagnostics(self):
        class Fixture:
            pass

        class OutOfMemoryError(RuntimeError):
            pass

        refs = []

        def fail(local, *args):
            local.model = Fixture()
            trainer = Fixture()
            trainer.model = local.model
            refs.extend([weakref.ref(local.model), weakref.ref(trainer)])
            local.mark("before_adapter")
            try:
                raise ValueError("password=do-not-log")
            except ValueError as exc:
                raise OutOfMemoryError("synthetic OOM") from exc

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=NS(cuda=NS(is_available=lambda: False))):
            root = Path(tmp)
            settings = fixture_config(root)
            settings["runner"]["retries"] = 2
            backend = QLoRABackend(root, settings)
            experiment = Experiment(root, settings, backend, fake_resources)
            with patch.object(backend, "initialize", return_value={"mode": "metadata_only"}), \
                 patch("src.training.backend.training_cycle", new=fail):
                with self.assertRaises(OutOfMemoryError):
                    experiment.run("qlora_compatibility")
            self.assertEqual(experiment.controller.state["stages"]["qlora_compatibility"]["attempts"], 1)
            self.assertTrue(all(ref() is None for ref in refs))
            path, = (experiment.root / "logs/memory").glob("*.jsonl")
            events = [json.loads(row) for row in path.read_text().splitlines()]
            self.assertEqual([e["phase"] for e in events], ["before_adapter", "failure", "cleanup"])
            self.assertFalse(events[-1]["model_alive"])
            self.assertIn("in fail", events[1]["traceback"])
            diagnostic, = (experiment.root / "logs/diagnostics").glob("*.json")
            self.assertIn("in run", read_json(diagnostic)["traceback"])
            self.assertNotIn("do-not-log", path.read_text() + diagnostic.read_text()
                             + (experiment.root / "state.json").read_text())

    def test_memory_counters_persist_across_phase_resets(self):
        cuda = Mock()
        cuda.memory_stats.return_value = {"inactive_split_bytes.all.current": 17,
                                          "num_alloc_retries": 2, "num_ooms": 1}
        cuda.mem_get_info.return_value = (10, 100)
        cuda.memory_allocated.return_value = 40
        cuda.memory_reserved.return_value = 81
        cuda.max_memory_allocated.return_value = 77
        cuda.max_memory_reserved.return_value = 89
        cuda.get_allocator_backend.return_value = "native"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=NS(cuda=cuda)):
            log = MemoryLog(Path(tmp), "probe")
            log.mark("before_load")
            log.mark("after_load")
            entry = json.loads(log.path.read_text().splitlines()[-1])
            self.assertEqual([entry[k] for k in ("allocated", "reserved", "peak_allocated", "peak_reserved",
                                                  "free", "total", "inactive_split_bytes", "allocation_retries", "ooms")],
                             [40, 81, 77, 89, 10, 100, 17, 2, 1])
            self.assertEqual(cuda.reset_peak_memory_stats.call_count, 3)
            self.assertEqual(log.peak, 77)

    def test_independent_losses(self):
        for key in ("train_loss", "eval_loss"):
            for metrics in ({}, {key: None}, {key: float("nan")}, {key: float("inf")}):
                with self.assertRaises(RuntimeError):
                    require_loss(metrics, key)

    def test_expected_nf4_coverage(self):
        class Params:
            device = NS(type="cuda")
            dtype = "uint8"
            quant_state = NS(quant_type="nf4", nested=True)

        class Linear:
            weight = Params()
            compute_dtype = "bf16"

        text = NS(kv_sharing_modes=["store", "reuse"])
        modules = {}
        for i in range(2):
            prefix = f"model.language_model.layers.{i}."
            for name in ("q_proj", "o_proj", "gate_proj", "down_proj", "up_proj", "k_proj", "v_proj"):
                if i == 1 and name in ("k_proj", "v_proj"):
                    continue
                group = "mlp." if name.startswith(("gate", "down", "up")) else "self_attn."
                modules[prefix + group + name] = Linear()
        fake = NS(config=NS(get_text_config=lambda: text), named_modules=modules.items)
        training = dict(config()["training"], expected_lora_targets=12)
        with patch.dict(sys.modules, bitsandbytes=NS(nn=NS(Linear4bit=Linear, Params4bit=Params)),
                        torch=NS(uint8="uint8")):
            targets, evidence = gemma4.verify_quantization(fake, training, "bf16")
            self.assertEqual(evidence["packed_linear"], {"language_model": 12})
            Params.quant_state.nested = False
            with self.assertRaises(RuntimeError):
                gemma4.verify_quantization(fake, training, "bf16")
            Params.quant_state.nested = True
            del modules[targets[0]]
            with self.assertRaises(RuntimeError):
                gemma4.verify_quantization(fake, training, "bf16")


@unittest.skipUnless(torch is not None, "optional CPU PyTorch fixtures")
class TensorTests(unittest.TestCase):
    def test_selective_precision_and_tied_embeddings(self):
        class Gemma4RMSNorm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))

        model = torch.nn.Module()
        text = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.language_model = text
        text.embed_tokens = torch.nn.Embedding(8, 2, dtype=torch.bfloat16)
        text.embed_tokens_per_layer = torch.nn.Embedding(8, 4, dtype=torch.bfloat16)
        text.norm = Gemma4RMSNorm()
        text.packed = torch.nn.Parameter(torch.tensor([1, 2], dtype=torch.uint8), requires_grad=False)
        model.audio_tower = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
        model.get_output_embeddings = lambda: text.embed_tokens
        model.config = NS(model_type="gemma4", get_text_config=lambda: text)
        model.activation_checkpointing_enable = Mock()
        model.is_activation_checkpointing = True
        pointers = [p.data_ptr() for p in (text.embed_tokens.weight, text.embed_tokens_per_layer.weight, text.packed)]
        storage = gemma4.prepare(model, config()["training"])
        self.assertEqual([*storage, text.packed.data_ptr()], pointers)
        self.assertEqual(gemma4.embedding_storage(model), storage)
        self.assertEqual(text.norm.weight.dtype, torch.float32)
        self.assertEqual(model.audio_tower.weight.dtype, torch.bfloat16)
        self.assertEqual(text.packed.dtype, torch.uint8)
        self.assertEqual(inventory(model)["trainable"], 0)
        self.assertFalse(model.config.use_cache or text.use_cache)
        model.activation_checkpointing_enable.assert_called_once_with(
            activation_checkpointing_kwargs={"use_reentrant": False})
        model.get_output_embeddings = lambda: text.embed_tokens_per_layer
        with self.assertRaisesRegex(RuntimeError, "tied"):
            gemma4.embedding_storage(model)

    def test_positive_step_required_and_each_delta_is_local(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.ones_like(p)
        opt = NS(param_groups=[{"params": [p], "lr": 0.0}], state={})
        check = UpdateCheck(True)
        params = {"lora": p}
        check.begin(opt, params)
        opt.state[p] = {"step": torch.tensor(1)}
        check.finish(opt, params)
        with self.assertRaises(RuntimeError):
            check.evidence(1)
        opt.param_groups[0]["lr"] = 0.01
        check.begin(opt, params)
        opt.state[p]["step"] += 1
        p.detach().add_(0.01)
        check.finish(opt, params)
        self.assertEqual(check.evidence(2)["updates"][1]["adam_step_min"], 2)

    def test_adapter_coverage_rejects_trainable_base_and_missing_matrix(self):
        base = torch.nn.Module()
        base.model = torch.nn.Module()
        text = base.model.language_model = torch.nn.Module()
        text.embed_tokens = torch.nn.Embedding(2, 1, dtype=torch.bfloat16)
        text.embed_tokens_per_layer = torch.nn.Embedding(2, 1, dtype=torch.bfloat16)
        base.get_output_embeddings = lambda: text.embed_tokens
        base.get_base_model = lambda: base
        base.requires_grad_(False)
        storage = gemma4.embedding_storage(base)
        base.projection = torch.nn.Module()
        for side in ("lora_A", "lora_B"):
            setattr(base.projection, side, torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)}))
        args = (base, ["projection"], {"expected_lora_parameters": 2}, storage)
        gemma4.verify_adapter(*args)
        base.other = torch.nn.Parameter(torch.ones(1))
        with self.assertRaises(RuntimeError):
            gemma4.verify_adapter(*args)
        del base.other
        del base.projection.lora_A
        with self.assertRaises(RuntimeError):
            gemma4.verify_adapter(*args)

    def test_bad_gradients_and_invalid_updates(self):
        p = torch.nn.Parameter(torch.zeros(1))
        params = {"lora": p}
        opt = NS(param_groups=[{"params": [p], "lr": 0.01}], state={})
        for grad in (None, torch.zeros(1), torch.tensor([float("inf")]), torch.tensor([float("nan")])):
            p.grad = grad
            with self.assertRaises(RuntimeError):
                UpdateCheck(True).begin(opt, params)
        p.grad = torch.ones(1)
        for case in ("skipped", "stale", "unchanged", "nan"):
            with self.subTest(case=case):
                check = UpdateCheck(True)
                opt.state.clear()
                check.begin(opt, params)
                opt.step_was_skipped = case == "skipped"
                opt.state[p] = {"step": int(case != "stale")}
                if case != "unchanged":
                    p.detach().fill_(float("nan") if case == "nan" else 1.0)
                with self.assertRaises(RuntimeError):
                    check.finish(opt, params)

    def test_isolated_peft_round_trip(self):
        try:
            from peft import get_peft_model, LoraConfig
        except ImportError:
            self.skipTest("optional PEFT fixture")
        base = torch.nn.Sequential(torch.nn.Linear(3, 2))
        model = get_peft_model(base, LoraConfig(r=1, target_modules=["0"]))
        local = NS(model=model)
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp, save_embedding_layers=False)
            reload_probe(local, tmp)
            self.assertIsNot(local.model, model)
            self.assertFalse(any(p.requires_grad for p in local.model.parameters()))
            local.model.set_adapter("default")
            next(p for p in local.model.parameters() if p.requires_grad).detach().add_(1)
            with self.assertRaisesRegex(RuntimeError, "reload verification"):
                reload_probe(local, tmp)
