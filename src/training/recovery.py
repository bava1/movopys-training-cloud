"""Strict two-phase validation around the existing single-GPU Trainer checkpoints."""

import hashlib
import os
import random
import time
import uuid
from pathlib import Path

from src.datasets.quality import digest
from src.experiments.storage import read_json, valid_tree
from .checkpoints import REQUIRED, checkpoint_complete


def rng_fingerprint():
    import numpy as np
    import torch

    numpy_state = np.random.get_state()
    return digest([random.getstate(), numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:],
                   torch.random.get_rng_state().tolist(), torch.cuda.get_rng_state().tolist()])


def training_state(step, parameters, optimizer, scheduler):
    """Compare live tensors by name, independently of optimizer parameter IDs."""
    weights, moments = hashlib.sha256(), hashlib.sha256()
    for name, parameter in sorted(parameters.items()):
        state = optimizer.state.get(parameter, {})
        if int(state.get("step", -1)) != step:
            raise RuntimeError("Adam step counter differs from Trainer progress")
        weights.update(name.encode())
        weights.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        moments.update(name.encode())
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key]
            if value.shape != parameter.shape:
                raise RuntimeError("Invalid Adam moment shape")
            moments.update(value.detach().cpu().contiguous().numpy().tobytes())
    rates = [float(g["lr"]) for g in optimizer.param_groups]
    schedule = scheduler.state_dict()
    if not parameters or schedule["last_epoch"] != step or rates != list(scheduler.get_last_lr()):
        raise RuntimeError("Scheduler position or learning rates disagree with optimizer")
    return {"global_step": step, "adapter_sha256": weights.hexdigest(), "adam_sha256": moments.hexdigest(),
            "adam_step": step, "scheduler_epoch": schedule["last_epoch"], "lr": rates,
            "scheduler_sha256": digest(schedule)}


def verify_checkpoint(path, identity, step, horizon):
    if (path is None or not checkpoint_complete(path) or not valid_tree(path, identity)
            or not set(REQUIRED).issubset(read_json(path / "READY.json")["files"])):
        raise ValueError("Missing or damaged full recovery checkpoint")
    state = read_json(path / "trainer_state.json")
    if state["global_step"] != step or state["max_steps"] != horizon:
        raise ValueError("Checkpoint progress or scheduler horizon mismatch")


class Recovery:
    def __init__(self, request, config, directory, identity, resume):
        self.phase = request["phase"]
        self.identity = identity
        self.runtime = os.environ.setdefault("BAVAVITA_RUNTIME_ID", uuid.uuid4().hex)
        self.horizon = config["max_steps"]
        self.interval = config["checkpoint_steps"]
        self.accumulation = config["gradient_accumulation_steps"]
        stop = config["interrupt_after"]
        if not 0 < stop < self.horizon or stop % self.interval or self.horizon % self.interval:
            raise ValueError("Phase boundaries must be scheduled checkpoints")
        self.start, self.end = (0, stop) if self.phase == "A" else (stop, self.horizon)
        self.expected = None
        if self.phase == "A":
            if resume or any(Path(directory).glob("checkpoint-*")):
                raise ValueError("Phase A requires a fresh adapter and empty checkpoint history")
        elif self.phase == "B":
            prior = request["prior"]
            if not prior or resume is None or resume != Path(directory) / Path(prior["checkpoint"]).name:
                raise ValueError("Latest complete checkpoint must match the Phase A handoff")
            verify_checkpoint(resume, identity, stop, self.horizon)
            previous = prior["metrics"]["recovery"]
            if previous["runtime"] == self.runtime:
                raise RuntimeError("Phase B requires a fresh Colab runtime")
            self.expected = previous["boundary"]
            if not self.expected or not self.expected.get("rng_sha256") or not self.expected.get("training"):
                raise ValueError("Missing recovery evidence at the Phase A boundary")
        else:
            raise ValueError("Unknown validation phase")
        self.restored = self.boundary = self.checkpoint = self.saved_rng = None
        self.rng_verified = False
        self.durations, self.checkpoints, self.lengths = [], [], []

    def begin(self, state, parameters, optimizer, scheduler):
        if state.global_step != self.start or state.max_steps != self.horizon:
            raise RuntimeError("Trainer did not restore the expected progress and horizon")
        if self.expected:
            self.restored = training_state(self.start, parameters, optimizer, scheduler)
            if self.restored != self.expected["training"]:
                raise RuntimeError("Restored adapter, Adam or scheduler state differs from Phase A")

    def verify_rng(self):
        if rng_fingerprint() != self.expected["rng_sha256"]:
            raise RuntimeError("Restored RNG state differs from Phase A")
        self.rng_verified = True

    def begin_step(self, step):
        if step != self.start + len(self.durations):
            raise RuntimeError("Unexpected optimizer step sequence")
        if self.phase == "B" and not (self.restored and self.rng_verified):
            raise RuntimeError("Full checkpoint restoration was not verified before training")
        self.started = time.monotonic()

    def end_step(self, step):
        self.durations.append(time.monotonic() - self.started)
        if step != self.start + len(self.durations) or len(self.lengths) != self.accumulation * len(self.durations):
            raise RuntimeError("Unexpected optimizer step or partial gradient accumulation")

    def saved(self, path, step, parameters, optimizer, scheduler):
        verify_checkpoint(path, self.identity, step, self.horizon)
        self.checkpoint = path
        self.checkpoints.append({"step": step, "directory": path.name, "integrity_verified": True})
        if step == self.end:
            if not self.saved_rng:
                raise RuntimeError("Trainer did not save RNG state")
            self.boundary = {"training": training_state(step, parameters, optimizer, scheduler),
                             "rng_sha256": self.saved_rng}
        self.saved_rng = None
        return self.phase == "A" and step == self.end

    def summary(self, evidence):
        if (not self.boundary or len(self.durations) != self.end - self.start
                or [c["step"] for c in self.checkpoints] != list(range(self.start + self.interval, self.end + 1, self.interval))):
            raise RuntimeError("Incomplete checkpoint history or training phase")
        updates = evidence["updates"]
        if self.expected and any(rate != updates[0]["lr"] for rate in self.expected["training"]["lr"]):
            raise RuntimeError("First resumed learning rate differs from the saved schedule")
        return {"phase": self.phase, "runtime": self.runtime, "from_step": self.start, "to_step": self.end,
                "horizon": self.horizon, "step_seconds": self.durations, "sequence_lengths": self.lengths,
                "checkpoints": self.checkpoints, "boundary": self.boundary, "restored": self.restored,
                "rng_verified": self.rng_verified, "updates": updates,
                "weight_update_verified": evidence["weight_update_verified"]}
