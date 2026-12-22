"""Technical recovery measurements. No benchmark or holdout evaluation."""

import html
import json

from src.experiments.storage import atomic_json, atomic_text, contained


def phase_summary(root, metrics):
    detail = metrics["recovery"]
    log = contained(root / "logs/memory", metrics["memory_log"])
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    clocks, elapsed = {}, {}
    pairs = {"before_load": "trainer_placed", "before_checkpoint": "after_checkpoint",
             "before_validation": "after_validation", "before_generation": "after_generation"}
    for event in events:
        phase = event["phase"]
        if phase in pairs:
            clocks[pairs[phase]] = event["time_ns"]
        if phase in clocks:
            elapsed[phase] = elapsed.get(phase, 0) + (event["time_ns"] - clocks.pop(phase)) / 1e9
    memory = {key: max(row[key] for row in events) for key in
              ("allocated", "reserved", "peak_allocated", "peak_reserved")}
    generation = next((row for row in events if row["phase"] == "after_generation"), None)
    lengths, durations = detail["sequence_lengths"], detail["step_seconds"]
    seconds = sum(durations)
    return {**detail, "memory_log": metrics["memory_log"], "gpu_max_bytes": memory,
            "generation": generation, "training_seconds": seconds,
            "seconds_per_step": seconds / len(durations), "steps_per_second": len(durations) / seconds,
            "input_tokens_per_second": sum(lengths) / seconds, "input_tokens": sum(lengths),
            "initialization_seconds": elapsed["trainer_placed"], "checkpoint_seconds": elapsed["after_checkpoint"],
            "validation_seconds": elapsed["after_validation"], "generation_seconds": elapsed.get("after_generation", 0),
            "train_loss": metrics["train"]["train_loss"], "validation_step": metrics["validation_step"],
            "validation_lengths": metrics["validation_lengths"], "validation_loss": metrics["validation"]["eval_loss"]}


def write_recovery_report(root, config, controller):
    first, second = (controller.result(f"phase_{key}") for key in ("A", "B"))
    a, b = [phase_summary(root, stage["metrics"]) for stage in (first, second)]
    if (a["to_step"] != b["from_step"] or b["to_step"] != config["training"]["max_steps"]
            or a["runtime"] == b["runtime"] or a["boundary"]["training"] != b["restored"]
            or not a["weight_update_verified"] or not b["weight_update_verified"]
            or not b["rng_verified"] or not second["metrics"]["compatibility"]["reload_verified"]
            or not second["metrics"]["generation_verified"] or not b["generation"]):
        raise ValueError("Incomplete cross-runtime verification")
    seconds = a["training_seconds"] + b["training_seconds"]
    average = seconds / (len(a["step_seconds"]) + len(b["step_seconds"]))
    report = {"experiment": config["experiment"], "status": "RECOVERY_VERIFIED",
              "hardware": controller.state["hardware"], "provenance": config["provenance"],
              "training": config["training"], "seed": config["seed"], "errors": controller.state["errors"],
              "active_seconds_to_report": controller.elapsed(), "phase_A": a, "phase_B": b,
              "handoff_checkpoint": first["checkpoint"], "adapter": second["adapter"],
              "restored_components": ["adapter", "optimizer", "scheduler", "trainer_progress",
                                      "python_rng", "numpy_rng", "torch_cpu_rng", "torch_cuda_rng"],
              "reload_verified": True, "generation_verified": True,
              "seconds_per_optimizer_step": average, "estimated_training_hours_500_steps": average * 500 / 3600,
              "estimate_scope": "Observed optimizer windows include accumulation, update checks and memory logging. "
                                "Initialization, evaluation, checkpoint publication, generation and downtime excluded."}
    rows = []
    for phase in (a, b):
        memory = phase["gpu_max_bytes"]
        lengths = phase["sequence_lengths"]
        rows.append(f"<tr><td>{phase['phase']}</td><td>{phase['from_step'] + 1}–{phase['to_step']}</td>"
                    f"<td>{phase['train_loss']:.5g}</td><td>{phase['validation_loss']:.5g} at {phase['validation_step']}</td>"
                    f"<td>{min(lengths)}–{max(lengths)}</td><td>{phase['seconds_per_step']:.2f}</td>"
                    f"<td>{phase['input_tokens_per_second']:.1f}</td><td>{memory['peak_allocated']/2**30:.2f}</td>"
                    f"<td>{memory['peak_reserved']/2**30:.2f}</td></tr>")
    content = f"""<!doctype html><meta charset="utf-8"><title>Recovery validation</title>
<style>body{{font:16px/1.5 system-ui;margin:3rem auto;max-width:70rem}}td,th{{padding:.5rem;text-align:right}}</style>
<h1>{html.escape(config['experiment'])} · Recovery verified</h1>
<p>Full checkpoint restored in a fresh process. Adapter weights, Adam moments and counters, scheduler,
learning rate and RNG matched. Adapter reload and basic generation passed. This test measures technical
continuity only. It establishes no task-quality improvement.</p>
<table><tr><th>Phase</th><th>Steps</th><th>Train loss</th><th>Validation loss at step</th>
<th>Tokens</th><th>s/step</th><th>tokens/s</th><th>Peak allocated GiB</th><th>Peak reserved GiB</th></tr>
{''.join(rows)}</table>
<p>Learning rate at step 10 was {a['updates'][-1]['lr']:.8g}. Saved next rate {a['boundary']['training']['lr'][0]:.8g}
matched the first resumed step at {b['updates'][0]['lr']:.8g}. Checkpoints verified at 5, 10, 15 and 20.
Generation peaked at {b['generation']['peak_allocated']/2**30:.2f} GiB allocated.</p>
<h2>500-step training estimate · {report['estimated_training_hours_500_steps']:.2f} hours</h2>
<p>{report['estimate_scope']} Different input lengths and Drive speed can change the estimate.</p>
<p>Measured active time to report {report['active_seconds_to_report']:.1f} s, including compatibility checks.
The two extended phases used {seconds:.1f} s in optimizer windows,
{a['initialization_seconds']+b['initialization_seconds']:.1f} s for setup,
{a['validation_seconds']+b['validation_seconds']:.1f} s for validation,
{a['checkpoint_seconds']+b['checkpoint_seconds']:.1f} s for checkpoints and
{b['generation_seconds']:.1f} s for generation. Errors recorded {report['errors']}.</p>
<a href="report.json">Full measurements and continuity evidence</a> · <a href="../status.txt">Status</a>"""
    directory = root / "reports"
    atomic_json(directory / "report.json", report)
    atomic_text(directory / "report.html", content)
    return [directory / "report.json", directory / "report.html"]
