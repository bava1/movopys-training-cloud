"""One-off, inference-only completion of the original Task 007 Phase B failure."""

import html
import json
import math
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from src.datasets.pipeline import file_hash
from src.datasets.quality import digest
from src.experiments.controller import Controller, Stage
from src.experiments.reuse import verify_dataset_reference
from src.experiments.runner import load_config
from src.experiments.storage import (atomic_json, atomic_text, contained, load_state, publish_tree,
                                     read_json, verify_receipts)
from src.reporting.recovery import phase_summary
from src.runtime.colab import check_resources
from src.training.backend import QLoRABackend
from src.training.recovery import verify_checkpoint

RUN = "EXP-001-runtime007"
ORIGINAL = "3c95931a4321d191a62b769c3154c3c1bbf4ff0c"
FINAL = "checkpoint-20-670d5c05357548b0a78b0c90c87159ef"
PRIOR = ("runtime_checks", "dataset_inspection", "dataset_preparation", "dataset_validation",
         "model_initialization", "qlora_compatibility", "phase_A")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_source(original, fixed, revision, saved, allocator):
    require(re.fullmatch("[0-9a-f]{40}", revision) and revision != ORIGINAL, "Pin the exact repair commit")
    path = f"experiments/{RUN}/runner.json"
    old = load_config(original, path, ORIGINAL)
    new = load_config(fixed, path, revision)
    for config in (old, new):
        config["resources"]["allocator_settings"] = allocator
        config["dataset_reuse_from"] = saved["dataset_reuse_from"]
    require(old == saved, "Original source, configuration or allocator differs")
    changed = new["provenance"]["code_sha256"]
    before = old["provenance"]["code_sha256"]
    require(set(before) == set(changed) and {k for k in before if before[k] != changed[k]} ==
            {"src/training/backend.py"}, "Unexpected repair source changes")
    provenance = new.pop("provenance")
    require(new == {k: v for k, v in old.items() if k != "provenance"}
            and provenance["requirements_sha256"] == old["provenance"]["requirements_sha256"],
            "Repair changes configuration or dependencies")
    return {"original": ORIGINAL, "repair": revision, "backend_sha256": changed["src/training/backend.py"],
            "completion_sha256": file_hash(Path(__file__))}


def phase_b_evidence(events, boundary, trainer):
    # The pinned code only reaches trainer_placed after comparing the entire live
    # state, and emits rng_restored only after all four RNG fingerprints match.
    saved = boundary["training"]
    require(all(saved[k] == 10 for k in ("global_step", "adam_step", "scheduler_epoch"))
            and all(re.fullmatch("[0-9a-f]{64}", value) for value in
                    (saved["adapter_sha256"], saved["adam_sha256"], saved["scheduler_sha256"],
                     boundary["rng_sha256"])), "Incomplete Phase A restoration evidence")
    phases = [e["phase"] for e in events]
    require(phases.index("trainer_placed") < phases.index("rng_restored") < phases.index("before_forward")
            and events[phases.index("rng_restored")]["step"] == 10, "Missing restoration gates")
    updates, lengths, validation, windows = [], [], [], []
    start = None
    for event in events:
        phase = event["phase"]
        if phase == "before_forward":
            if event["training"]:
                lengths.append(event["tokens"])
                if start is None:
                    start = event["time_ns"]
            else:
                validation.append(event["tokens"])
        if phase == "after_optimizer":
            step, u = 11 + len(updates), event["update"]
            require(event["step"] == step == u["adam_step_min"] == u["adam_step_max"]
                    and not u["skipped"] and len(lengths) == 8 * (step - 10)
                    and all(math.isfinite(u[k]) and u[k] > 0 for k in ("lr", "gradient_norm", "max_abs_delta")),
                    "Invalid optimizer evidence")
            windows.append((event["time_ns"] - start) / 1e9)
            updates.append(u)
            start = None
    require(len(updates) == 10 and len(lengths) == 80 and min(windows) > 0 and saved["lr"]
            and all(rate == updates[0]["lr"] for rate in saved["lr"]), "Step or rate discontinuity")
    require([e["step"] for e in events if e["phase"] == "after_checkpoint"] == [15, 20]
            and phases.index("after_validation") > max(i for i, p in enumerate(phases) if p == "after_checkpoint")
            and phases.index("before_generation") > phases.index("adapter_reloaded") > phases.index("after_validation")
            and len(validation) == 8, "Unexpected Phase B completion history")
    loss = events[phases.index("after_validation")]["loss"]
    require(loss == 0.2488734871149063, "Unexpected recorded validation loss")
    logs = {e["step"]: e["loss"] for e in trainer["log_history"] if "loss" in e and e["step"] > 10}
    require(sorted(logs) == list(range(11, 21)) and all(map(math.isfinite, logs.values())),
            "Missing per-step training losses")
    return {"phase": "B", "from_step": 10, "to_step": 20, "sequence_lengths": lengths,
            "step_seconds": windows, "updates": updates, "validation_lengths": validation,
            "mean_logged_train_loss": sum(logs.values()) / len(logs),
            "validation_loss": loss, "logged_step_losses": logs, "phase_A_boundary": boundary,
            "restoration_evidence": "Original trainer_placed and rng_restored gates passed before step 11. "
            "Adam counters 11 through 20 and first resumed rate checked. No independent live Phase B "
            "fingerprint was persisted. No optimizer or RNG restoration performed during completion."}


def read_attempt(root, boundary, checkpoint):
    matches = []
    for path in (root / "logs/memory").glob("V1-*.jsonl"):
        if "before_generation" not in path.read_text(encoding="utf-8"):
            continue
        events = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
        if any(e["phase"] == "failure" and e.get("last_phase") == "before_generation"
               and "KeyError" in e["traceback"] and "generate_answer" in e["traceback"] for e in events):
            matches.append((path, events))
    require(len(matches) == 1, "Expected exactly one failed Phase B generation attempt")
    path, events = matches[0]
    evidence = phase_b_evidence(events, boundary, read_json(checkpoint / "trainer_state.json"))
    evidence.update(memory_log=path.name, log_sha256=file_hash(path),
                    gpu_max_bytes={k: max(e[k] for e in events) for k in
                                   ("allocated", "reserved", "peak_allocated", "peak_reserved")})
    return path, evidence

def finish_adapter(backend, checkpoint, identity, migration):
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch

    local = backend.local
    record = {"question": "Which organ pumps blood?", "options": {"A": "Heart", "B": "Lung"}}
    try:
        backend.activate(checkpoint)
        expected = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
        require(len(expected) == 2 * backend.config["training"]["expected_lora_targets"],
                "Unexpected saved adapter coverage")
        with tempfile.TemporaryDirectory() as tmp:
            local.mark("before_adapter_save")
            local.model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
            local.tokenizer.save_pretrained(tmp)
            local.mark("after_adapter_save")
            local.model = local.model.unload()
            local.model = PeftModel.from_pretrained(local.model, tmp, local_files_only=True, is_trainable=False)
            actual = get_peft_model_state_dict(local.model, save_embedding_layers=False)
            require(actual.keys() == expected.keys() and all(
                torch.isfinite(v).all().item() and torch.equal(v, actual[k].detach().cpu())
                for k, v in expected.items()), "Reloaded adapter differs from step 20")
            del actual, expected
            local.mark("adapter_reloaded", model=local.model)
            local.mark("before_generation")
            text, status = backend.generate(record)
            require(status == "generated" and text.strip(), "No response from reloaded adapter")
            local.mark("after_generation", characters=len(text.strip()))
            result = {"migration": migration, "checkpoint": FINAL, "optimizer_updates_during_completion": 0,
                      "reload_verified": True, "generation_verified": True, "response": text,
                      "generation_settings": backend.generation_settings(), "memory_log": local.log.path.name}
            atomic_json(Path(tmp) / "completion.json", result)
            target = backend.experiment / "adapters/V1" / f"completion-{uuid.uuid4().hex}"
            publish_tree(tmp, target, identity, ("adapter_config.json", "adapter_model.safetensors", "completion.json"))
            return target, result
    finally:
        backend.release()


def report(root, controller):
    a = phase_summary(root, controller.result("phase_A")["metrics"])
    b = controller.result("phase_B")
    detail = b["evidence"]
    log = contained(root / "logs/memory", b["completion"]["memory_log"])
    events = [json.loads(row) for row in log.read_text(encoding="utf-8").splitlines()]
    generation = next(e for e in events if e["phase"] == "after_generation")
    seconds = a["training_seconds"] + sum(detail["step_seconds"])
    hours = seconds / 20 * 500 / 3600
    data = {"experiment": RUN, "status": "COMPLETED", "phase_A": a, "phase_B": b,
            "training": controller.config["training"], "seed": controller.config["seed"],
            "generation_memory": generation, "active_seconds_to_report": controller.elapsed(),
            "errors": controller.state["errors"], "hardware": controller.state["hardware"],
            "seconds_per_step": seconds / 20, "estimated_training_hours_500_steps": hours,
            "tokens_per_second": (a["input_tokens"] + sum(detail["sequence_lengths"])) / seconds,
            "timing_scope": "Phase B reconstructed from first forward to optimizer completion per step. "
            "Original exact timers were lost. Estimate excludes setup, checkpoint writes, evaluation and downtime."}
    directory = root / "reports" / f"completion-{uuid.uuid4().hex}"
    atomic_json(directory / "report.json", data)
    summary = f"""<!doctype html><meta charset="utf-8"><title>Task 007 completion</title>
<h1>Task 007 · Step 20 completion</h1>
<p>Steps 1–10 and 11–20 finished before this repair. The recovery checks passed in the original run.
No additional optimizer steps. Saved adapter reload and nonempty generation verified.</p>
<p>Mean logged loss for steps 11–20 was {detail['mean_logged_train_loss']:.6g}.
Validation loss {detail['validation_loss']} on eight examples. No medical improvement assessed.</p>
<p>Generation peak allocated {generation['peak_allocated']/2**30:.2f} GiB.
Response to the heart/lung smoke test: {html.escape(b['completion']['response'])}</p>
<p>Estimated training time for 500 steps {hours:.2f} hours. {data['timing_scope']}</p>
<a href="report.json">Technical evidence</a><pre>{html.escape(json.dumps(data, indent=2))}</pre>"""
    atomic_text(directory / "report.html", summary)
    return {"report": str(directory.relative_to(root) / "report.html")}, [directory]


def complete(storage, original, original_revision, revision, allocator):
    root = Path(storage) / "experiments" / RUN
    fixed = Path(__file__).resolve().parents[2]
    require(original_revision == ORIGINAL and Path(QLoRABackend.generation_settings.__code__.co_filename).resolve()
            == fixed / "src/training/backend.py", "Wrong training or repair checkout")
    config = read_json(root / "config.json")
    migration = verify_source(original, fixed, revision, config, allocator)
    state, backup = load_state(root / "state.json")
    require(state and not backup and state["config_hash"] == digest(config), "Invalid primary state")
    stages = state["stages"]
    require(list(stages) == [*PRIOR, "phase_B", "comparative_report"], "Unexpected stage plan")
    for name in PRIOR:
        item = stages[name]
        require(item["state"] == "COMPLETED" and verify_receipts(root, item["artifacts"]),
                f"Damaged prerequisite {name}")
    hardware = stages["runtime_checks"]["result"]["hardware"]
    live = check_resources(storage, config["resources"])
    require(hardware["gpu"] == live["gpu"] and live["gpu"].endswith("L4")
            and hardware["versions"] == live["versions"] == read_json(root / "dependency-lock.json"),
            "Hardware or dependency lock mismatch")
    prepared = stages["dataset_preparation"]["result"]
    if prepared.get("reference"):
        verify_dataset_reference(storage, read_json(contained(root, prepared["reference"])))
    backend = QLoRABackend(storage, config)
    backend.verify_identity(stages["model_initialization"]["result"])
    backend.generation_settings()
    identity = {"experiment": digest(config), "environment": hardware["versions"], "version": "V1"}
    backend.verify_probe(stages["qlora_compatibility"]["result"], dict(identity, version="compatibility"))
    a = stages["phase_A"]["result"]
    checkpoint = root / "checkpoints/V1" / FINAL
    require(Path(state["last_checkpoint"]).resolve() == checkpoint.resolve(), "Unrecognized last checkpoint")
    verify_checkpoint(contained(root, a["checkpoint"]), identity, 10, 20)
    verify_checkpoint(checkpoint, identity, 20, 20)
    require(a["metrics"]["recovery"]["to_step"] == 10, "Invalid Phase A boundary")
    log, evidence = read_attempt(root, a["metrics"]["recovery"]["boundary"], checkpoint)
    migration["checkpoint_manifest_sha256"] = file_hash(checkpoint / "READY.json")
    if stages["phase_B"]["state"] == "COMPLETED":
        require(stages["phase_B"]["result"]["completion"]["migration"] == migration, "Different repair pin")
    else:
        require(stages["phase_B"]["state"] in ("FAILED", "INTERRUPTED", "RUNNING")
                and stages["comparative_report"]["state"] == "PENDING", "Unexpected failure state")

    def blocked(controller):
        raise RuntimeError("Completion cannot run earlier stages")

    def finish(controller):
        adapter, result = finish_adapter(backend, checkpoint, identity, migration)
        controller.progress(training_step=20, max_steps=20, instruction="Step 20 generation verified")
        return {"adapter": str(adapter.relative_to(root)), "completion": result, "evidence": evidence}, [
            adapter, log, root / "logs/memory" / result["memory_log"], checkpoint / "READY.json"]

    archive = root / "logs/completion" / uuid.uuid4().hex
    archive.mkdir(parents=True)
    for name in ("state.json", "state.backup.json", "status.txt"):
        if (root / name).exists():
            shutil.copy2(root / name, archive / name)
    atomic_json(archive / "migration.json", migration)
    plan = [Stage(name, blocked) for name in PRIOR] + [
        Stage("phase_B", finish), Stage("comparative_report", lambda c: report(root, c))]
    controller = Controller(root, config, plan, config["runner"]["heartbeat_seconds"], retries=0)
    controller.run()
    print("Completed without training. Report", root / controller.result("comparative_report")["report"])
