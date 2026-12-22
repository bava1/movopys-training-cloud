"""Complete Trainer checkpoints, distinct from adapter-only publications."""

import uuid
from pathlib import Path

from src.experiments.storage import publish_tree, read_json, valid_tree

REQUIRED = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
            "adapter_config.json", "adapter_model.safetensors", "training_args.bin")


def checkpoint_complete(path, fp16=False):
    required = REQUIRED + (("scaler.pt",) if fp16 else ())
    return all((Path(path) / name).is_file() and (Path(path) / name).stat().st_size > 0 for name in required)


def publish_checkpoint(source, directory, identity, fp16=False):
    source = Path(source)
    if not checkpoint_complete(source, fp16):
        raise ValueError("Trainer checkpoint lacks optimizer/scheduler/RNG/model state; cannot resume exactly")
    step = read_json(source / "trainer_state.json")["global_step"]
    target = Path(directory) / f"checkpoint-{step}-{uuid.uuid4().hex}"
    return publish_tree(source, target, identity, REQUIRED + (("scaler.pt",) if fp16 else ()))


def latest_checkpoint(directory, identity, fp16=False):
    valid = []
    for path in Path(directory).glob("checkpoint-*"):
        if checkpoint_complete(path, fp16) and valid_tree(path, identity):
            try:
                valid.append((int(read_json(path / "trainer_state.json")["global_step"]), path.name, path))
            except (ValueError, KeyError, OSError):
                continue
    return max(valid)[2] if valid else None
