"""Explicit local model loading; no Hub fallback or base-weight writes."""

import gc
import weakref
from contextlib import suppress
from pathlib import Path

from src.datasets.pipeline import file_hash
from src.experiments.storage import read_json
from . import gemma4


def inspect_model(path, config):
    path = Path(path).resolve()
    value = read_json(path / "config.json")
    if value.get("model_type") != config["model_type"] or config["architecture"] not in value.get("architectures", []):
        raise ValueError(f"Model architecture differs from configuration: {value.get('model_type')}, {value.get('architectures')}")
    weights = sorted(path.glob("*.safetensors"))
    if not weights or not all(p.stat().st_size for p in weights):
        raise ValueError("Existing safetensors weights are missing or empty; no automatic download is permitted")
    return {"identity": config["id"], "architecture": value["architectures"], "model_type": value["model_type"],
            "saved_transformers_version": value.get("transformers_version"),
            "config_sha256": file_hash(path / "config.json"),
            "metadata_sha256": {p.name: file_hash(p) for p in path.iterdir()
                                if p.name in {"tokenizer_config.json", "chat_template.jinja", "generation_config.json"}},
            "weights": [{"file": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in weights],
            "weight_identity_limit": "Weight contents are not fingerprinted; original Drive files must remain immutable."}


class LocalModel:
    def __init__(self, path, config, training_config, resource_config, seed):
        self.path, self.config, self.training_config = Path(path), config, training_config
        self.resource_config, self.seed = resource_config, seed
        self.model, self.tokenizer = None, None
        self.log = None
        self.loaded = None

    def mark(self, phase, **details):
        if self.log is not None:
            self.log.mark(phase, **details)

    def attention_implementation(self):
        value = self.config["attention_implementation"]
        if not isinstance(value, (str, dict)) or not value:
            raise ValueError("Configure a nonempty attention backend or per-component mapping")
        if isinstance(value, dict) and any(not isinstance(k, str) or not isinstance(v, str) or not v
                                           for k, v in value.items()):
            raise ValueError("Attention component mappings must contain backend strings")
        return value

    def release(self):
        if self.model is None and self.tokenizer is None and (self.log is None or self.log.last is None):
            return
        ref = weakref.ref(self.model) if self.model is not None else None
        if getattr(self.model, "_require_grads_hook", None) is not None:
            with suppress(Exception):
                self.model.disable_input_require_grads()
        self.model, self.tokenizer = None, None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.mark("cleanup", model_alive=ref is not None and ref() is not None)

    def load(self, adapter=None, training=False, new_adapter=False):
        import torch
        import transformers
        from peft import LoraConfig, PeftModel, get_peft_model
        self.release()
        self.loaded = None
        self.mark("before_load")
        inspect_model(self.path, self.config)
        transformers.set_seed(self.seed)
        dtype = getattr(torch, self.resource_config["compute_dtype"])
        loader = getattr(transformers, self.config["auto_class"], None)
        if loader is None or not hasattr(transformers, self.config["architecture"]):
            raise RuntimeError("Installed Transformers lacks the configured Gemma 4 architecture; check dependency diagnostics")
        quantization = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(self.path), local_files_only=True, trust_remote_code=False)
        if not self.tokenizer.chat_template:
            raise ValueError("The local tokenizer has no chat template; refusing to invent one")
        if self.tokenizer.pad_token_id is None:
            raise ValueError("The local tokenizer has no padding token")
        self.tokenizer.padding_side = "right"
        self.model = loader.from_pretrained(
            str(self.path), local_files_only=True, trust_remote_code=False, dtype=dtype,
            quantization_config=quantization, device_map={"": 0},
            attn_implementation=self.attention_implementation())
        self.mark("after_load", model=self.model, loaded_class=type(self.model).__name__)
        if (self.model.config.model_type != self.config["model_type"]
                or type(self.model).__name__ != self.config["architecture"]):
            raise RuntimeError("Loaded model identity differs from requested architecture")
        if not getattr(self.model, "is_loaded_in_4bit", False):
            raise RuntimeError("Model was not loaded in 4-bit; QLoRA cannot proceed")
        targets, self.loaded = gemma4.verify_quantization(self.model, self.training_config, dtype)
        self.mark("quantization_verified", **self.loaded)
        if training:
            storage = gemma4.prepare(self.model, self.training_config)
            self.mark("prepared", model=self.model, policy=self.training_config["preparation"],
                      tied=True, checkpointing=self.training_config["gradient_checkpointing"])
        if adapter or new_adapter:
            self.mark("before_adapter")
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, str(adapter), is_trainable=training,
                                                  local_files_only=True)
        elif new_adapter:
            lora = self.training_config["lora"]
            self.model = get_peft_model(self.model, LoraConfig(
                r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                target_modules=targets, bias="none", task_type="CAUSAL_LM"))
        if training:
            gemma4.verify_adapter(self.model, targets, self.training_config, storage)
        if adapter or new_adapter:
            self.mark("after_adapter", model=self.model)
        return self.model, self.tokenizer
