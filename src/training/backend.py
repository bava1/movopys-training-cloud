"""Model/training adapter used by the general experiment workflow."""

import math
import sys
import traceback
from contextlib import suppress
from pathlib import Path

from src.datasets.quality import digest
from src.experiments.controller import formatted_traceback
from src.experiments.storage import contained, read_json, valid_tree, read_path
from .diagnostics import MemoryLog
from .model import LocalModel, inspect_model
from .qlora import ResponseCollator, TokenizedRecords, generate_answer, training_cycle
from .verification import require_loss


class QLoRABackend:
    def __init__(self, storage_root, config):
        self.root, self.config = Path(storage_root), config
        self.experiment = self.root / "experiments" / config["experiment"]
        path = read_path(self.root / config["model"]["path"])
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Model path must be inside research storage")
        self.local = LocalModel(path, config["model"], config["training"], config["resources"], config["seed"])

    def initialize(self):
        return {"mode": "metadata_only", **inspect_model(self.local.path, self.config["model"])}

    def verify_identity(self, recorded):
        if recorded != self.initialize():
            raise ValueError("Original model metadata changed since initialization; restore it before resuming")

    def verify_probe(self, result, identity):
        metrics = result["metrics"]
        loaded, evidence = metrics["loaded_model"], metrics["compatibility"]
        training = self.config["training"]
        steps = training["compatibility_steps"]
        require_loss(metrics["train"], "train_loss")
        require_loss(metrics["validation"], "eval_loss")
        adapter = contained(self.experiment, result["adapter"])
        if (adapter.parent != (self.experiment / "adapters/compatibility").resolve()
                or not valid_tree(adapter, identity) or read_json(adapter / "training_metrics.json") != metrics
                or loaded["loaded_class"] != self.config["model"]["architecture"]
                or not loaded["loaded_4bit"] or loaded["quant_type"] != "nf4" or not loaded["nested"]
                or loaded["targets"] != training["expected_lora_targets"]
                or metrics["training_configuration"]["preparation"] != training["preparation"]
                or metrics["global_step"] != steps or evidence["finite_gradient_steps"] != steps
                or len(evidence["updates"]) != steps
                or not any(u["lr"] > 0 and not u["skipped"] and u["max_abs_delta"] > 0
                           and u["gradient_norm"] > 0 and u["adam_step_min"] == i == u["adam_step_max"]
                           for i, u in enumerate(evidence["updates"], 1))
                or not evidence["weight_update_verified"] or not evidence["reload_verified"]):
            raise ValueError("Incompatible or incomplete saved probe evidence")

    def activate(self, adapter=None):
        self.local.log = MemoryLog(self.experiment / "logs/memory", "V0" if adapter is None else adapter.parent.name)
        self.local.load(adapter=adapter)

    def generation_settings(self):
        evaluation = self.config["evaluation"]
        template = self.config["model"]["template_kwargs"]
        if not isinstance(template, dict) or not all(isinstance(k, str) for k in template):
            raise ValueError("Model template_kwargs must be a mapping with string keys")
        if template.keys() & {"conversation", "tokenize", "add_generation_prompt"}:
            raise ValueError("Template settings conflict with explicit generation arguments")
        limits = {key: evaluation[key] for key in ("max_prompt_tokens", "max_new_tokens")}
        if any(type(value) is not int or value <= 0 for value in limits.values()):
            raise ValueError("Generation token limits must be positive integers")
        return {**limits, "template_kwargs": dict(template)}

    def train(self, version, train, validation, work, checkpoints, adapters, identity, progress, previous=None,
              compatibility=False, recovery=None):
        self.local.log = MemoryLog(self.experiment / "logs/memory", version)
        config = {**self.config["training"], "compute_dtype": self.config["resources"]["compute_dtype"],
                  "seed": self.config["seed"] + (0 if compatibility or recovery or self.config["training"].get("continuous") else int(version[1:])),
                  "template_kwargs": self.config["model"]["template_kwargs"]}
        if config.get('continuous'):
            config['stop_at_step'] = config['version_steps'][version]
        if recovery:
            recovery = {**recovery, "generation": self.generation_settings()}
        return training_cycle(self.local, train, validation, config, work, checkpoints, adapters,
                              identity, progress, previous, compatibility, recovery)

    def generate(self, record):
        return generate_answer(self.local, record, self.generation_settings())

    def validation_loss(self, records):
        import torch
        settings = self.config["evaluation"]
        records = sorted(records, key=lambda row: row["id"])[:settings["loss_max_records"]]
        dataset = TokenizedRecords(records, self.local.tokenizer, self.config["training"]["max_length"],
                                   self.config["model"]["template_kwargs"])
        collate = ResponseCollator(self.local.tokenizer)
        weighted_loss, tokens = 0.0, 0
        self.local.model.eval()
        for feature in dataset:
            batch = {key: value.to("cuda:0") for key, value in collate([feature]).items()}
            count = int((batch["labels"][:, 1:] != -100).sum().item())
            with torch.inference_mode(), torch.autocast("cuda", dtype=getattr(torch, self.config["resources"]["compute_dtype"])):
                loss = float(self.local.model(**batch, use_cache=False).loss.item())
            if not math.isfinite(loss):
                raise RuntimeError("Non-finite fixed-validation loss")
            weighted_loss += loss * count
            tokens += count
        return {"loss": weighted_loss / tokens if tokens else None, "response_tokens": tokens,
                "examples": len(dataset), "excluded": dataset.excluded,
                "selection_sha256": digest([r["id"] for r in records]),
                "status": "measured" if tokens else "unavailable"}

    def resources(self):
        import torch
        return {"gpu_allocated_gib": torch.cuda.memory_allocated() / 1024**3,
                "gpu_peak_allocated_gib": max(self.local.log.peak, torch.cuda.max_memory_allocated()) / 1024**3}

    def release(self):
        log, error = self.local.log, sys.exception()
        try:
            if log is not None and error is not None:
                # The failed training frame can retain Trainer, optimizer and GPU tensors.
                with suppress(Exception):
                    log.mark("failure", last_phase=log.last, traceback=formatted_traceback(error))
                seen = set()
                while error is not None and id(error) not in seen:
                    seen.add(id(error))
                    traceback.clear_frames(error.__traceback__)
                    error = error.__cause__ or error.__context__
                with suppress(Exception):
                    self.local.release()
            else:
                self.local.release()
        finally:
            self.local.log = None


def configure_movopys_model(storage_root, config):
    """Derive LoRA coverage from local original tensor headers, not MedGemma constants."""
    import json
    import re
    import struct
    import transformers
    from src.experiments.storage import read_path

    path = read_path(Path(storage_root) / config['model']['path'])
    metadata = read_json(path / 'config.json')
    architectures = metadata.get('architectures', [])
    if (metadata.get('model_type') != 'gemma4' or len(architectures) != 1
            or not hasattr(transformers, architectures[0]) or metadata.get('quantization_config')):
        raise ValueError('Unsupported local original Gemma architecture or pre-quantized base')
    config['model'].update(model_type='gemma4', architecture=architectures[0],
                           auto_class=architectures[0], attention_implementation='eager')
    training = config['training']
    expression = r'.*language_model\.layers\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
    text_config = transformers.AutoConfig.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False).get_text_config()
    shapes = {}
    for shard in sorted(path.glob('*.safetensors')):
        with read_path(shard).open('rb') as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError('Truncated original safetensors header')
            size = struct.unpack('<Q', prefix)[0]
            if not 2 <= size <= 32 * 1024**2:
                raise ValueError('Unexpected safetensors header size')
            header = json.loads(stream.read(size))
        for name, value in header.items():
            if name.endswith('.weight') and re.fullmatch(expression, name[:-7]):
                layer = int(name.split('.layers.')[1].split('.')[0])
                if text_config.kv_sharing_modes[layer] == 'reuse' and name.endswith(('.k_proj.weight', '.v_proj.weight')):
                    continue
                if name in shapes or len(value['shape']) != 2 or value['dtype'] != 'BF16':
                    raise ValueError('Unexpected duplicate, shape, or dtype in original LoRA projections')
                shapes[name] = value['shape']
    if not shapes:
        raise ValueError('No supported text LoRA projections in local original weights')
    training.update(preparation='gemma4-bf16-v1', target_module_regex=expression,
                    expected_lora_targets=len(shapes),
                    expected_lora_parameters=training['lora']['r'] * sum(sum(shape) for shape in shapes.values()))
    # LocalModel still independently verifies the actual loaded NF4 modules,
    # architecture, KV-sharing projection set, tied BF16 embeddings and rank.
    return config
