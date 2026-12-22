"""Connect Task 002 datasets, QLoRA, evaluation, monitoring, and reports."""

import copy
import json
import logging
import os
import tempfile
import uuid
from pathlib import Path

from src.datasets import inspect_datasets, prepare, validate_outputs
from src.datasets.pipeline import SPLITS, file_hash, protect_storage
from src.datasets.quality import digest
from src.evaluation.benchmarks import build_plan, compare, evaluate
from src.reporting.experiment import write_report
from src.runtime.colab import check_resources
from .controller import Controller, Stage, formatted_traceback, safe_message
from .storage import atomic_json, contained, read_json
from .reuse import existing_dataset_reference, verify_dataset_reference


def load_config(repository, config_path, source_revision):
    repository = Path(repository).resolve()
    config = read_json(repository / config_path)
    config["dataset_config"] = read_json(repository / config.pop("dataset_config_path"))
    files = sorted((repository / "src").rglob("*.py"))
    config["provenance"] = {"source_revision": source_revision,
                            "code_sha256": {p.relative_to(repository).as_posix(): file_hash(p) for p in files},
                            "requirements_sha256": file_hash(repository / "requirements-colab.txt")}
    return config


class Experiment:
    def __init__(self, storage_root, config, backend=None, resource_checker=check_resources):
        self.storage = protect_storage(storage_root)
        self.config = copy.deepcopy(config)
        identifier = config["experiment"]
        self.recovery_test = "interrupt_after" in config["training"]
        if self.recovery_test != (identifier == "EXP-001-runtime007"):
            raise ValueError("Select the matching recovery validation configuration and experiment ID")
        if self.recovery_test and not config.get("dataset_reuse_from"):
            raise ValueError("Recovery validation requires a prepared dataset donor")
        if not identifier or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in identifier):
            raise ValueError("Experiment identifier must be a simple directory name")
        self.root = self.storage / "experiments" / identifier
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("datasets", "checkpoints", "adapters", "evaluation", "logs", "reports"):
            (self.root / name).mkdir(exist_ok=True)
        path = self.root / "config.json"
        if path.exists():
            if read_json(path) != self.config:
                raise ValueError("Saved configuration differs; restore the original settings or use a new experiment identifier")
        else:
            atomic_json(path, self.config)
        self.versions = config["runner"]["versions"]
        if self.versions != [f"V{i}" for i in range(1, len(self.versions) + 1)] or not self.versions:
            raise ValueError("Training versions must be a nonempty contiguous V1..Vn sequence")
        if config["evaluation"]["final_version"] not in self.versions:
            raise ValueError("Final version must be chosen in advance from the configured training versions")
        if not 0 < config["evaluation"]["holdout_fraction"] < 1:
            raise ValueError("holdout_fraction must be between zero and one")
        if config["resources"]["compute_dtype"] not in {"bfloat16", "float16"}:
            raise ValueError("Only explicit BF16 or FP16 compute is supported")
        self.resource_checker = resource_checker
        self.backend = backend
        self.fingerprint = digest(config)
        stages = [Stage("runtime_checks", self.runtime_checks), Stage("dataset_inspection", self.inspect),
                  Stage("dataset_preparation", self.prepare), Stage("dataset_validation", self.validate)]
        if not self.recovery_test:
            stages.append(Stage("evaluation_plan", self.plan))
        stages += [Stage("model_initialization", self.initialize), Stage("qlora_compatibility", self.compatibility)]
        if self.recovery_test:
            stages += [Stage("phase_A", lambda c: self._training(c, "V1", phase="A")),
                       Stage("phase_B", lambda c: self._training(c, "V1", phase="B")),
                       Stage("comparative_report", self.technical_report)]
        else:
            stages.append(Stage("baseline_V0", self.baseline))
            for version in self.versions:
                stages += [Stage(f"training_{version}", lambda c, v=version: self.train(c, v)),
                           Stage(f"evaluation_{version}", lambda c, v=version: self.version_evaluation(c, v))]
            if config["runner"]["final_evaluation"]:
                stages.append(Stage("final_evaluation", self.final_evaluation))
            stages += [Stage("comparative_report", self.report), Stage("clean_completion", self.complete)]
        self.controller = Controller(self.root, self.config, stages,
                                     config["runner"]["heartbeat_seconds"], config["runner"]["retries"])

    def _backend(self):
        if self.backend is None:
            from src.training.backend import QLoRABackend
            self.backend = QLoRABackend(self.storage, self.config)
        return self.backend

    def _relative(self, path):
        return Path(path).relative_to(self.storage).as_posix()

    def _artifact(self, path):
        return Path(path).relative_to(self.root).as_posix()

    def _record(self, label, value):
        path = self.root / "logs" / label / f"{uuid.uuid4().hex}.json"
        atomic_json(path, value)
        return value, [path]

    def _rows(self):
        directory = self._prepared_directory()
        outputs = {}
        for split in (("train", "validation") if self.recovery_test else SPLITS):
            with (directory / f"{split}.jsonl").open(encoding="utf-8") as handle:
                outputs[split] = [json.loads(line) for line in handle]
        return outputs

    def _prepared_directory(self):
        result = self.controller.result("dataset_preparation")
        if result.get("reference"):
            reference = read_json(contained(self.root, result["reference"]))
            return verify_dataset_reference(self.storage, reference)
        return contained(self.root, result["directory"])

    def _plan(self):
        return read_json(contained(self.root, self.controller.result("evaluation_plan")["path"]))

    def _adapter(self, version):
        return None if version == "V0" else contained(self.root, self.controller.result(f"training_{version}")["adapter"])

    def _resources(self):
        hardware = self.resource_checker(self.storage, self.config["resources"])
        if self.recovery_test and hardware["gpu"].split()[-1] != "L4":
            raise RuntimeError("Recovery validation requires an NVIDIA L4")
        return hardware

    def runtime_checks(self, controller):
        hardware = self._resources()
        controller.state["hardware"] = hardware
        return self._record("environment", {"hardware": hardware, "provenance": self.config["provenance"],
                                            "model": self.config["model"], "seed": self.config["seed"],
                                            "network_policy": "No model or benchmark downloads; dependencies and source only."})

    def inspect(self, controller):
        path = self.root / "logs/inventory" / f"{uuid.uuid4().hex}.json"
        inspect_datasets(self.storage, self.config["dataset_config"], self._relative(path))
        return {"inventory": self._artifact(path)}, [path]

    def prepare(self, controller):
        donor = self.config.get("dataset_reuse_from")
        if donor:
            reference = existing_dataset_reference(self.storage, donor, self.config)
            if reference:
                path = self.root / "datasets" / f"reused-{uuid.uuid4().hex}.json"
                atomic_json(path, reference)
                controller.event("datasets_reused", donor=donor, directory=reference["storage_directory"])
                return {"reference": self._artifact(path), "counts": reference["counts"], "donor": donor}, [path]
            if self.recovery_test:
                raise ValueError("Recovery validation needs completed prepared data from the original donor")
            controller.event("dataset_reuse_unavailable", donor=donor, reason="No completed preparation; preparing a new attempt")
        directory = self.root / "datasets" / f".preparing-{uuid.uuid4().hex}"
        report = prepare(self.storage, self.config["dataset_config"], self._relative(directory))
        target = directory.with_name("prepared-" + uuid.uuid4().hex)
        os.replace(directory, target)
        return {"directory": self._artifact(target), "counts": report["validation"]["counts"],
                "shortages": report["target_shortages"], "missing": report["missing_data"]}, [target]

    def validate(self, controller):
        directory = self._prepared_directory()
        result = validate_outputs(self.storage, self._relative(directory))
        if not result["valid"]:
            raise ValueError(f"Dataset validation failed: {result['errors'][:5]}")
        if result["counts"]["train"] < 1 or result["counts"]["validation"] < 1:
            raise ValueError("Independent training and validation records are required")
        if self.config["runner"]["fail_on_matching_truncation"] and result["candidate_truncations"]:
            raise ValueError("Near-duplicate candidate limit reached; review configuration and leakage report")
        return self._record("dataset-validation", result)

    def plan(self, controller):
        plan = build_plan(self._rows(), self.config["evaluation"], self.config["seed"])
        if not any(row.get("options") or row.get("adapter") == "pubmedqa" for row in plan["monitoring"]):
            raise ValueError("No objective validation questions are available for V0-V5 comparisons")
        path = self.root / "datasets" / f"evaluation-plan-{uuid.uuid4().hex}.json"
        atomic_json(path, plan)
        return {"path": self._artifact(path), "composition": plan["composition"],
                "unavailable": plan["unavailable_monitoring_categories"]}, [path]

    def initialize(self, controller):
        try:
            return self._record("model-initialization", self._backend().initialize())
        finally:
            self._backend().release()

    def _training_identity(self, version):
        return {"experiment": self.fingerprint, "version": version,
                "environment": self.controller.result("runtime_checks")["hardware"]["versions"]}

    def _training(self, controller, version, compatibility=False, phase=None):
        rows = self._rows()
        previous = None if compatibility or version == "V1" else self._adapter(f"V{int(version[1:]) - 1}")
        identity = self._training_identity(version)
        options = {}
        if phase:
            prior = controller.result("phase_A") if phase == "B" else None
            if prior:
                controller.progress(training_step=prior["metrics"]["recovery"]["to_step"],
                                    max_steps=self.config["training"]["max_steps"],
                                    instruction="Phase B is verifying the saved checkpoint.")
            options["recovery"] = {"phase": phase, "prior": prior}
        try:
            with tempfile.TemporaryDirectory(prefix="bavavita-training-") as temporary:
                adapter, metrics = self._backend().train(
                    version, rows["train"], rows["validation"], Path(temporary),
                    self.root / "checkpoints" / version, self.root / "adapters" / version,
                    identity, controller.progress, previous, compatibility, **options)
            artifacts = [adapter]
            if "memory_log" in metrics:
                artifacts.append(contained(self.root / "logs/memory", metrics["memory_log"]))
            result = {"checkpoint" if phase == "A" else "adapter": self._artifact(adapter), "metrics": metrics}
            if phase:
                artifacts.extend(self._record(f"phase-{phase}", result)[1])
            if compatibility and hasattr(self.backend, "verify_probe"):
                self.backend.verify_probe(result, identity)
            return result, artifacts
        finally:
            self._backend().release()

    def compatibility(self, controller):
        return self._training(controller, "compatibility", True)

    def technical_report(self, controller):
        from src.reporting.recovery import write_recovery_report
        paths = write_recovery_report(self.root, self.config, controller)
        return {"report": self._artifact(paths[1])}, paths

    def train(self, controller, version):
        return self._training(controller, version)

    def _evaluate(self, controller, version, mode, rows, measure_loss=False):
        backend = self._backend()
        directory = self.root / "evaluation" / mode / version
        identity = digest([self.fingerprint, version, mode, [r["id"] for r in rows]])
        try:
            backend.activate(self._adapter(version))
            summary = evaluate(rows, backend.generate, directory, identity, controller.progress)
            if measure_loss:
                summary["fixed_validation_loss"] = backend.validation_loss(self._rows()["validation"])
            summary["resources"] = backend.resources()
            summary["version"] = version
            if version != "V0":
                summary["training_loss"] = controller.result(f"training_{version}")["metrics"]["train"].get("train_loss")
            atomic_json(directory / "summary.json", summary)
            return summary, directory
        finally:
            backend.release()

    def baseline(self, controller):
        plan = self._plan()
        summary, directory = self._evaluate(controller, "V0", "monitoring", plan["monitoring"] + plan["qualitative"], True)
        return {"summary": self._artifact(directory / "summary.json"), "categories": summary["categories"]}, [directory]

    def version_evaluation(self, controller, version):
        plan = self._plan()
        summary, directory = self._evaluate(controller, version, "monitoring", plan["monitoring"] + plan["qualitative"], True)
        baseline = read_json(contained(self.root, controller.result("baseline_V0")["summary"]))
        summary["comparison_with_V0"] = compare(baseline["predictions"], summary["predictions"])
        summary["accuracy_delta_vs_V0"] = {key: value["accuracy"] - baseline["categories"][key]["accuracy"]
                                          for key, value in summary["categories"].items() if key in baseline["categories"]}
        summary["regression_warnings"] = [key for key, delta in summary["accuracy_delta_vs_V0"].items()
                                           if delta < -self.config["evaluation"]["regression_warning_drop"]]
        atomic_json(directory / "summary.json", summary)
        print(f"{version}: {summary['categories']}; regression warnings: {summary['regression_warnings']}")
        return {"summary": self._artifact(directory / "summary.json"), "categories": summary["categories"]}, [directory]

    def final_evaluation(self, controller):
        plan = self._plan()
        rows = plan["final"] + plan["final_qualitative"]
        baseline, base_dir = self._evaluate(controller, "V0", "final", rows)
        selected = self.config["evaluation"]["final_version"]
        result, selected_dir = self._evaluate(controller, selected, "final", rows)
        comparison = {"version": selected, "selection_policy": "Version fixed in configuration before training",
                      "baseline": baseline["categories"], "selected": result["categories"],
                      "paired_changes": compare(baseline["predictions"], result["predictions"]),
                      "unavailable_categories": result["unavailable_categories"],
                      "qualitative_count": result["qualitative_count"], "status": "measured" if rows else "unavailable"}
        base_answers = {row["id"]: row for row in baseline["predictions"]}
        comparison["qualitative_comparisons"] = [
            {"id": row["id"], "question": row["question"], "reference": row["reference"],
             "V0": base_answers[row["id"]]["response"], selected: row["response"],
             "assessment": "Unscored; independent medical review required"}
            for row in result["predictions"] if not row["objective"]]
        path = self.root / "evaluation/final/comparison.json"
        atomic_json(path, comparison)
        return {"comparison": self._artifact(path)}, [base_dir, selected_dir, path]

    def report(self, controller):
        versions, comparisons = {}, {}
        for version in ["V0", *self.versions]:
            stage = "baseline_V0" if version == "V0" else f"evaluation_{version}"
            result = read_json(contained(self.root, controller.result(stage)["summary"]))
            versions[version] = result
            if version != "V0":
                comparisons[version] = result["comparison_with_V0"]
        final = (read_json(contained(self.root, controller.result("final_evaluation")["comparison"]))
                 if self.config["runner"]["final_evaluation"] else "Disabled by configuration; not measured")
        report = {"experiment": self.config["experiment"], "status": "MEASUREMENTS_COMPLETED",
                  "versions": versions, "comparisons": comparisons, "final": final,
                  "provenance": self.config["provenance"], "hardware": controller.state["hardware"],
                  "dataset_preparation": controller.result("dataset_preparation"),
                  "dataset_validation": controller.result("dataset_validation"),
                  "evaluation_plan": controller.result("evaluation_plan"),
                  "elapsed_active_seconds": controller.elapsed(),
                  "limitations": ["No automatic clinical correctness assessment.",
                                  "Public-data pretraining contamination is unknown.",
                                  "Absent retention categories cannot establish capability preservation.",
                                  "Compatibility is verified only for this execution's tested settings."]}
        paths = write_report(self.root / "reports", report)
        return {"report": self._artifact(paths[1])}, paths

    def complete(self, controller):
        self._backend().release()
        return self._record("completion", {"status": "COMPLETED", "final_evaluation_enabled": self.config["runner"]["final_evaluation"],
                                            "report": controller.result("comparative_report")["report"]})

    def run(self, stop_after=None):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        try:
            # Recheck the live runtime even when its original stage is already completed.
            stage = self.controller.state["stages"]["runtime_checks"]
            if stage["state"] == "COMPLETED":
                live = self._resources()
                previous = stage["result"]["hardware"]
                if previous["versions"] != live["versions"]:
                    raise ValueError("Runtime library versions changed; restore the saved dependency lock before resuming")
                if previous["gpu"] != live["gpu"]:
                    self.controller.event("hardware_changed", previous=previous["gpu"], current=live["gpu"],
                                          note="Numerically identical recovery across hardware is not guaranteed")
                self.controller.state["hardware"] = live
            model_stage = self.controller.state["stages"]["model_initialization"]
            preparation = self.controller.state["stages"]["dataset_preparation"]
            if preparation["state"] == "COMPLETED" and preparation["result"].get("reference"):
                self._prepared_directory()  # References must be revalidated even if every stage will be skipped.
            if model_stage["state"] == "COMPLETED" and hasattr(self._backend(), "verify_identity"):
                self._backend().verify_identity(model_stage["result"])
            probe = self.controller.state["stages"]["qlora_compatibility"]
            if probe["state"] == "COMPLETED" and hasattr(self._backend(), "verify_probe"):
                self._backend().verify_probe(probe["result"], self._training_identity("compatibility"))
            if self.recovery_test and "result" not in self.controller.state["stages"]["phase_A"]:
                if stop_after in (None, "phase_B", "comparative_report"):
                    stop_after = "phase_A"
            state = self.controller.run(stop_after)
            if self.recovery_test and stop_after == "phase_A":
                step = self.controller.result("phase_A")["metrics"]["recovery"]["to_step"]
                message = f"Phase A complete. Step {step} checkpoint verified. You may now terminate the Colab runtime."
                self.controller.progress(training_step=step, max_steps=self.config["training"]["max_steps"],
                                         instruction=message)
                print(message)
            return state
        except BaseException as exc:
            self.controller.state["status"] = "INTERRUPTED" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "FAILED"
            diagnostic = {"experiment": self.config["experiment"], "status": self.controller.state["status"],
                          "error_type": type(exc).__name__, "message": safe_message(exc),
                          "traceback": formatted_traceback(exc),
                          "advice": "Inspect the last phase in logs/memory and the traceback before retrying. Restart the runtime after OOM.",
                          "hardware": self.controller.state["hardware"]}
            path = self.root / "logs/diagnostics" / f"{uuid.uuid4().hex}.json"
            atomic_json(path, diagnostic)
            report_stage = self.controller.state["stages"]["comparative_report"]
            if report_stage["state"] != "COMPLETED" and not report_stage.get("integrity_failure"):
                partial_versions = {}
                for version in ([] if self.recovery_test else ["V0", *self.versions]):
                    stage_name = "baseline_V0" if version == "V0" else f"evaluation_{version}"
                    item = self.controller.state["stages"][stage_name]
                    if item["state"] == "COMPLETED":
                        try:
                            partial_versions[version] = read_json(contained(self.root, item["result"]["summary"]))
                        except (OSError, KeyError, ValueError):
                            pass
                write_report(self.root / "reports", {**diagnostic, "versions": partial_versions,
                                                      "final": "Not completed; see persistent execution history"})
            self.controller.event("diagnostic_saved", path=self._artifact(path))
            raise
        finally:
            if self.backend is not None:
                self.backend.release()
