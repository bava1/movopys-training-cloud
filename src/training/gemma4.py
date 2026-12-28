"""Gemma 4 text QLoRA policy. Never cast the full model or its embedding tables."""

import re
from collections import Counter


POLICY = "gemma4-bf16-v1"


def embedding_storage(model, precision="bfloat16"):
    import torch

    text = model.model.language_model
    tables = (text.embed_tokens.weight, text.embed_tokens_per_layer.weight)
    if any(p.dtype != getattr(torch, precision) or p.requires_grad for p in tables):
        raise RuntimeError("Unexpected frozen embedding precision or gradient setting")
    if model.get_output_embeddings().weight.data_ptr() != tables[0].data_ptr():
        raise RuntimeError("Token embedding and output head must remain tied")
    return tuple(p.data_ptr() for p in tables)


def prepare(model, config):
    if config["preparation"] != POLICY or model.config.model_type != "gemma4":
        raise ValueError("Unsupported Gemma training preparation policy")
    model.requires_grad_(False)
    storage = embedding_storage(model, config.get("embedding_dtype", "bfloat16"))
    model.config.use_cache = False
    model.config.get_text_config().use_cache = False
    # Gemma computes RMS normalization in FP32. Keep only its small text scales there.
    for module in model.model.language_model.modules():
        if type(module).__name__ == "Gemma4RMSNorm" and hasattr(module, "weight"):
            module.float()
    if config["gradient_checkpointing"]:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            active = model.is_activation_checkpointing
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            active = model.is_gradient_checkpointing
        if not active:
            raise RuntimeError("Activation checkpointing did not activate")
    if storage != embedding_storage(model, config.get("embedding_dtype", "bfloat16")):
        raise RuntimeError("Preparation replaced embedding storage")
    return storage


def verify_quantization(model, config, dtype):
    import bitsandbytes as bnb
    import torch

    text = model.config.get_text_config()
    expected = set()
    for i, mode in enumerate(text.kv_sharing_modes):
        layer = f"model.language_model.layers.{i}."
        projections = ["q_proj", "o_proj"]
        if mode != "reuse":
            projections.extend(["k_proj", "v_proj"])
        expected.update(layer + "self_attn." + p for p in projections)
        expected.update(layer + "mlp." + p for p in ("gate_proj", "up_proj", "down_proj"))

    packed, dense, targets = Counter(), Counter(), set()
    for name, module in model.named_modules():
        component = name.split(".")[1] if name.startswith("model.") else name.split(".")[0]
        if re.fullmatch(config["target_module_regex"], name):
            targets.add(name)
        if isinstance(module, bnb.nn.Linear4bit):
            weight = module.weight
            state = weight.quant_state
            if (not isinstance(weight, bnb.nn.Params4bit) or weight.dtype != torch.uint8
                    or weight.device.type != "cuda" or state is None or state.quant_type != "nf4"
                    or not state.nested or module.compute_dtype != dtype):
                raise RuntimeError(f"Invalid packed NF4, nested scales, device or compute dtype at {name}")
            packed[component] += 1
        elif name in expected:
            raise RuntimeError(f"LoRA projection is not quantized at {name}")
        elif isinstance(module, torch.nn.Linear):
            dense[component] += 1
    if targets != expected or len(targets) != config["expected_lora_targets"]:
        raise RuntimeError(f"Unexpected Gemma language projection coverage ({len(targets)} targets)")
    return sorted(targets), {"loaded_class": type(model).__name__, "loaded_4bit": True,
                             "quant_type": "nf4", "nested": True, "compute_dtype": str(dtype),
                             "packed_linear": dict(packed), "dense_linear": dict(dense),
                             "targets": len(targets)}


def verify_adapter(model, targets, config, storage):
    import torch

    base = model.get_base_model()
    if storage != embedding_storage(base, config.get("embedding_dtype", "bfloat16")):
        raise RuntimeError("Adapter injection replaced embedding storage")
    expected = set()
    for name in targets:
        layer = base.get_submodule(name)
        for side in ("lora_A", "lora_B"):
            weights = getattr(layer, side, {})
            if "default" not in weights:
                raise RuntimeError(f"Missing adapter matrix at {name}.{side}")
            parameter = weights["default"].weight
            if parameter.dtype != torch.float32:
                raise RuntimeError("LoRA matrices must train in FP32")
            expected.add(id(parameter))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if ({id(p) for p in trainable} != expected or len(expected) != 2 * len(targets)
            or sum(p.numel() for p in trainable) != config["expected_lora_parameters"]):
        raise RuntimeError("Incomplete adapter coverage or unfrozen base weights")
