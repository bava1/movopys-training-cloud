"""Attempt-scoped, tensor-free telemetry for the single-GPU backend."""

import json
import math
import os
import time
import uuid
from collections import Counter
from contextlib import suppress


def inventory(model):
    counts, devices, components = Counter(), Counter(), Counter()
    seen = set()
    storage_bytes = trainable = logical = 0
    for name, p in model.named_parameters():
        state = getattr(p, "quant_state", None)
        size = math.prod(state.shape) if state is not None else p.numel()
        counts[str(p.dtype)] += size
        devices[str(p.device)] += size
        logical += size
        if p.requires_grad:
            trainable += size
        storage = p.untyped_storage()
        key = (str(p.device), storage.data_ptr())
        if key not in seen:
            storage_bytes += storage.nbytes()
            component = next((part for part in name.split(".") if part in {
                "audio_tower", "vision_tower", "language_model", "lm_head"}), "other")
            components[component] += storage.nbytes()
            seen.add(key)
    return {"parameters": logical, "trainable": trainable, "logical_by_dtype": dict(counts),
            "logical_by_device": dict(devices), "parameter_storage_bytes": storage_bytes,
            "parameter_storage_by_component": dict(components),
            "buffer_bytes": sum(b.numel() * b.element_size() for b in model.buffers())}


class MemoryLog:
    def __init__(self, directory, stage):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{stage}-{uuid.uuid4().hex}.jsonl"
        self.peak = 0
        self.last = None

    def mark(self, phase, model=None, **details):
        import torch
        cuda = torch.cuda
        record = {"time_ns": time.time_ns(), "phase": phase, **details}
        if cuda.is_available():
            if phase == "failure":
                with suppress(Exception):
                    record["memory_summary"] = cuda.memory_summary(abbreviated=True)
            else:
                cuda.synchronize()
            if self.last is None:
                cuda.reset_peak_memory_stats()
            stats = cuda.memory_stats()
            free, total = cuda.mem_get_info()
            record.update(allocated=cuda.memory_allocated(), reserved=cuda.memory_reserved(),
                          peak_allocated=cuda.max_memory_allocated(), peak_reserved=cuda.max_memory_reserved(),
                          free=free, total=total, allocator=cuda.get_allocator_backend(),
                          inactive_split_bytes=stats.get("inactive_split_bytes.all.current"),
                          allocation_retries=stats.get("num_alloc_retries"), ooms=stats.get("num_ooms"))
            self.peak = max(self.peak, record["peak_allocated"])
            cuda.reset_peak_memory_stats()
        if model is not None:
            record["inventory"] = inventory(model)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.last = phase
