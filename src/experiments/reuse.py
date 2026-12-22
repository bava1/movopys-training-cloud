"""Read-only reuse of compatible prepared data across explicitly separate runs."""

from src.datasets.pipeline import protect_storage
from src.datasets.quality import digest
from src.datasets.readers import inside
from .storage import contained, load_state, read_json, verify_receipts


def dataset_code(config):
    return {name: checksum for name, checksum in config["provenance"]["code_sha256"].items()
            if name.startswith("src/datasets/")}


def existing_dataset_reference(storage_root, donor, config):
    storage = protect_storage(storage_root)
    if not donor or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in donor):
        raise ValueError("Dataset donor must be a simple experiment identifier")
    if donor == config["experiment"]:
        raise ValueError("A repair run must use a different experiment directory from its donor")
    root = inside(storage, f"experiments/{donor}")
    state, _ = load_state(root / "state.json")
    if state is None:
        return None  # The old run did not reach the controller/preparation yet.
    item = state["stages"].get("dataset_preparation", {})
    if item.get("state") != "COMPLETED":
        return None  # Partial attempts are preserved, never adopted as complete.
    previous = read_json(root / "config.json")
    if state["config_hash"] != digest(previous):
        raise ValueError("Donor state/configuration mismatch; preserve and inspect the old run")
    if previous["dataset_config"] != config["dataset_config"]:
        raise ValueError("Donor dataset selection/configuration differs; cannot reuse prepared data")
    if not dataset_code(config) or dataset_code(previous) != dataset_code(config):
        raise ValueError("Dataset processing code changed or lacks provenance; reuse requires review")
    if item.get("integrity_failure") or not verify_receipts(root, item.get("artifacts")):
        raise ValueError("Donor prepared artifacts failed integrity verification; no reuse performed")
    if "directory" not in item["result"]:
        raise ValueError("Use the original preparation run as donor, not a chained dataset reference")
    directory = contained(root, item["result"]["directory"])
    manifest = read_json(directory / "dataset_manifest.json")
    if manifest["config"] != config["dataset_config"] or manifest["config_sha256"] != digest(config["dataset_config"]):
        raise ValueError("Prepared dataset manifest does not match the requested configuration")
    prefix = directory.relative_to(root).as_posix() + "/"
    files = {path.removeprefix(prefix): checksum for path, checksum in item["artifacts"].items()
             if path.startswith(prefix)}
    reference = {"donor": donor, "storage_directory": directory.relative_to(storage).as_posix(),
                 "donor_config_sha256": digest(previous),
                 "donor_source_revision": previous["provenance"]["source_revision"],
                 "dataset_code_sha256": dataset_code(config), "files": files,
                 "counts": manifest["counts"], "policy": "Read-only reference; no model/checkpoint/evaluation artifacts reused"}
    verify_dataset_reference(storage, reference)
    return reference


def verify_dataset_reference(storage, reference):
    directory = inside(storage, reference["storage_directory"])
    required = {"train.jsonl", "validation.jsonl", "final_test.jsonl", "retention_test.jsonl",
                "open_questions.jsonl", "dataset_manifest.json", "dataset_report.json"}
    if not required.issubset(reference["files"]) or not verify_receipts(directory, reference["files"]):
        raise ValueError("Referenced prepared dataset is missing or changed; restore it before resuming")
    return directory
