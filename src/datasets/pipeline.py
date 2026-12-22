"""Preparation, benchmark selection, persistence, and independent validation."""

import hashlib
import json
import platform
import random
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .quality import cluster, content_key, digest, normalize, topic_matches
from .readers import adapt, inside, raw_records, source_files

SPLITS = ("train", "validation", "final_test", "retention_test", "open_questions")


def protect_storage(root):
    """Require Git exclusion if storage is inside a Git worktree; never alter Git."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Storage root does not exist: {root}")
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                                capture_output=True, text=True, check=False)
    except FileNotFoundError:
        # A standalone cloud storage directory need not have Git installed.
        if any((p / ".git").exists() for p in (root, *root.parents)):
            raise ValueError("Git is required to verify research storage exclusion")
        return root
    if result.returncode == 0:
        repo = Path(result.stdout.strip()).resolve()
        relative = root.relative_to(repo).as_posix()
        tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--", relative],
                                 capture_output=True, text=True, check=True)
        ignored = subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", "--", relative + "/"])
        if tracked.stdout.strip() or ignored.returncode != 0:
            raise ValueError("Research storage must be entirely ignored and contain no tracked/staged files")
    return root


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def load_sources(root, config):
    records, exclusions, sources, missing = [], [], [], []
    for spec in config["sources"]:
        paths = source_files(root, spec)
        if not paths:
            missing.append({"source": spec["name"], "path": spec["path"]})
        test_ids = set()
        if spec.get("test_ids"):
            path = inside(root, spec["test_ids"])
            with path.open(encoding="utf-8-sig") as handle:
                labels = json.load(handle)
            test_ids = set(labels)
            sources.append({"path": spec["test_ids"], "sha256": file_hash(path), "purpose": "official test IDs"})
        seen_ids = set()
        for path in paths:
            count = 0
            for key, raw, error in raw_records(path, spec["adapter"]):
                count += 1
                identity = f"{spec['name']}:{path.relative_to(root).as_posix()}:{key}"
                try:
                    if error:
                        raise ValueError(error)
                    record = adapt(raw, spec, path, key, root, test_ids)
                    if spec["adapter"] == "mmlu_csv":
                        if raw["subject"] not in spec.get("subjects", []):
                            raise ValueError("Subject outside explicit non-medical allowlist")
                        if record["source_split"] != "retention":
                            raise ValueError("MMLU must be retention-only")
                    record["matched_topics"] = topic_matches(record, config.get("topics", {}))
                    # Preserve original text and add whitespace/NFC-normalized views only.
                    record["normalized"] = {"question": normalize(record["question"]),
                                            "reference_answer": normalize(record["reference_answer"])}
                    records.append(record)
                    seen_ids.add(key)
                except ValueError as exc:
                    exclusions.append({"id": identity, "reason": str(exc)})
            sources.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                            "sha256": file_hash(path), "records_read": count,
                            "version": spec.get("version", "unverified")})
        if test_ids - seen_ids:
            missing.append({"source": spec["name"], "unavailable_or_invalid_test_ids": sorted(test_ids - seen_ids)})
    return records, exclusions, sources, missing


def build_benchmarks(records, config):
    seed = config["seed"]
    rng = random.Random(seed)
    ordered = sorted(records, key=lambda r: r["id"])
    if len({r["id"] for r in ordered}) != len(ordered):
        raise ValueError("Nonunique record IDs; check overlapping source configurations")
    groups, leakage = cluster(ordered, **config.get("near_duplicates", {}))
    rng.shuffle(groups)
    outputs = {split: [] for split in SPLITS}
    excluded, duplicates = [], {}
    candidates = {"domain": [], "other": [], "science": [], "open": [], "retention": []}
    eligible_training = []
    priority = {"retention": 0, "test": 1, "validation": 2, "unsplit": 3, "train": 4}
    for group in groups:
        members = sorted((ordered[i] for i in group), key=lambda r: (priority[r["source_split"]], r["id"]))
        split = members[0]["source_split"]
        group_id = digest(sorted(r["id"] for r in members))
        # Quarantine contradictory references for otherwise identical prompts.
        answers = {}
        for r in members:
            prompt = digest([r["normalized"]["question"].casefold(), r["options"], r["context"]])
            answers.setdefault(prompt, set()).add(r["reference_answer"])
        if any(len(values) > 1 for values in answers.values()):
            excluded.extend({"id": r["id"], "reason": "Conflicting references in leakage group"} for r in members)
            continue
        kept = []
        for r in members:
            key = content_key(r)
            if key in duplicates:
                excluded.append({"id": r["id"], "reason": "Exact duplicate", "duplicate_of": duplicates[key]})
                continue
            duplicates[key] = r["id"]
            r["group_id"] = group_id
            # A lower-priority official split never moves into another official split.
            if split != r["source_split"] and r["source_split"] in {"train", "validation", "test"}:
                excluded.append({"id": r["id"], "reason": f"Group reserved for {split}; official split conflict"})
                continue
            kept.append(r)
        if split == "retention":
            candidates["retention"].extend(kept)
        elif split == "test":
            for r in kept:
                category = ("science" if r["adapter"] == "pubmedqa" else
                            "domain" if r["matched_topics"] else "other")
                if r["adapter"] not in {"medqa", "pubmedqa"}:
                    excluded.append({"id": r["id"], "reason": "No objective benchmark adapter"})
                else:
                    candidates[category].append(r)
        elif split == "validation":
            outputs["validation"].extend(kept)
        elif any(r["adapter"].startswith("medquad") for r in kept) and split == "unsplit":
            candidates["open"].append(kept)
        else:
            eligible_training.append(kept)

    targets = config["targets"]
    for category, target_key, output in [("domain", "domain", "final_test"), ("other", "other", "final_test"),
                                          ("science", "science", "final_test"), ("retention", "retention", "retention_test")]:
        pool = candidates[category]
        rng.shuffle(pool)
        selected = pool[:targets.get(target_key, 0)]
        for r in selected:
            r["benchmark_category"] = category
        outputs[output].extend(selected)
        excluded.extend({"id": r["id"], "reason": f"Unselected reserved {category} evaluation record"}
                        for r in pool[len(selected):])

    # Reserve entire MedQuAD documents before creating training/validation data.
    open_count = 0
    for group in candidates["open"]:
        if open_count < targets["open"]:
            n = min(len(group), targets["open"] - open_count)
            outputs["open_questions"].extend(group[:n])
            open_count += n
            excluded.extend({"id": r["id"], "reason": "Sibling of reserved qualitative record"} for r in group[n:])
        else:
            eligible_training.append(group)

    for group in eligible_training:
        # Official train groups remain train unless reserved for derived validation.
        destination = ("validation" if group[0]["source_split"] == "unsplit"
                       and rng.random() < config["validation_fraction"] else "train")
        for r in group:
            if config.get("filter_training_topics", True) and not r["matched_topics"]:
                excluded.append({"id": r["id"], "reason": "Outside training topic filter"})
            else:
                outputs[destination].append(r)
    for split, rows in outputs.items():
        for r in rows:
            r["split"] = split
        rows.sort(key=lambda r: r["id"])
    shortages = {key: {"target": targets[key], "actual": actual} for key, actual in {
        "domain": sum(r.get("benchmark_category") == "domain" for r in outputs["final_test"]),
        "other": sum(r.get("benchmark_category") == "other" for r in outputs["final_test"]),
        "science": sum(r.get("benchmark_category") == "science" for r in outputs["final_test"]),
        "retention": len(outputs["retention_test"]), "open": len(outputs["open_questions"])}.items()
        if actual < targets[key]}
    return outputs, excluded, leakage, shortages


def validate_records(outputs, near_duplicates=None):
    records, locations, errors = [], [], []
    seen = set()
    for split in SPLITS:
        for record in outputs[split]:
            if not isinstance(record, dict):
                errors.append(f"Prepared record in {split} must be an object")
                continue
            identity = record.get("id")
            if not isinstance(identity, str):
                errors.append(f"Missing or non-string ID in {split}")
                continue
            if identity in seen:
                errors.append(f"Missing or duplicate ID: {identity}")
            seen.add(identity)
            try:
                rebuilt = adapt(record["original"], {"name": record["source"], "adapter": record["adapter"],
                                "split": record["source_split"]}, Path(record["source_file"]),
                                record["source_id"], Path("."))
                content_changed = False
                for field in ("question", "reference_answer", "options", "context", "answer_idx",
                              "document_id", "source_url", "topics"):
                    if record[field] != rebuilt[field]:
                        errors.append(f"Content changed: {identity}:{field}")
                        content_changed = True
                if content_changed:
                    continue
                if record["split"] != split:
                    errors.append(f"Split field mismatch: {identity}")
                if record["source_split"] == "test" and split != "final_test":
                    errors.append(f"Official test record used outside final test: {identity}")
                if record["source_split"] == "validation" and split != "validation":
                    errors.append(f"Official validation record moved: {identity}")
                if record["source_split"] == "retention" and split != "retention_test":
                    errors.append(f"Retention record moved: {identity}")
                if record["adapter"] == "mmlu_csv" and split != "retention_test":
                    errors.append(f"MMLU used outside retention test: {identity}")
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"Invalid prepared record {identity}: {exc}")
                continue
            records.append(record)
            locations.append(split)
    groups, leakage = cluster(records, **(near_duplicates or {}))
    for group in groups:
        splits = {locations[i] for i in group}
        if len(splits) > 1:
            errors.append(f"Cross-split leakage group: {sorted(splits)}; {[records[i]['id'] for i in group]}")
    return {"valid": not errors, "errors": errors, "counts": {s: len(outputs[s]) for s in SPLITS},
            "candidate_truncations": leakage["candidate_truncations"],
            "limitations": "Practical matching is not semantic or medical validation and cannot establish pretraining independence."}


def prepare(storage_root, config, output):
    root = protect_storage(storage_root)
    destination = inside(root, output)
    if destination.exists():
        raise ValueError("Output already exists; choose a new run directory to preserve history")
    if not 0 <= config["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if any(not isinstance(n, int) or n < 0 for n in config["targets"].values()):
        raise ValueError("Targets must be nonnegative integers")
    records, removed, sources, missing = load_sources(root, config)
    outputs, excluded, leakage, shortages = build_benchmarks(records, config)
    checks = validate_records(outputs, config.get("near_duplicates"))
    if not checks["valid"]:
        raise ValueError(f"Prepared data failed validation: {checks['errors'][:5]}")
    report = {"status": "structural preparation only; medical suitability unverified",
              "input_records": len(records) + len(removed), "valid_input_records": len(records),
              "source_inventory": sources,
              "composition": {s: dict(Counter(r["source"] for r in rows)) for s, rows in outputs.items()},
              "topics": dict(Counter(t for r in records for t in r["matched_topics"])),
              "removed_records": removed + excluded,
              "removal_reasons": dict(Counter(r["reason"] for r in removed + excluded)),
              "missing_data": missing, "target_shortages": shortages, "leakage": leakage,
              "validation": checks,
              "recommendations": ["Review medical correctness, licensing, topic matches, and benchmark coverage before training.",
                                  "Supply an approved non-medical retention benchmark if absent.",
                                  "Keep final test data out of model and hyperparameter selection."]}
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                "config_sha256": digest(config), "sources": sources,
                "implementation_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                            "dependencies": "Python standard library only"},
                "counts": checks["counts"], "files": {}}
    # New directories and exclusive file creation prevent overwriting earlier runs.
    destination.mkdir(parents=True, exist_ok=False)
    for split, rows in outputs.items():
        path = destination / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["files"][path.name] = file_hash(path)
    write_json(destination / "dataset_report.json", report)
    write_json(destination / "dataset_manifest.json", manifest)
    return report


def validate_outputs(storage_root, output):
    root = protect_storage(storage_root)
    directory = inside(root, output)
    with (directory / "dataset_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    outputs = {}
    for split in SPLITS:
        with (directory / f"{split}.jsonl").open(encoding="utf-8") as handle:
            outputs[split] = [json.loads(line) for line in handle]
    result = validate_records(outputs, manifest["config"].get("near_duplicates"))
    for name in [f"{s}.jsonl" for s in SPLITS]:
        if file_hash(directory / name) != manifest["files"].get(name):
            result["errors"].append(f"Manifest checksum mismatch: {name}")
    if result["counts"] != manifest["counts"]:
        result["errors"].append("Manifest count mismatch")
    result["valid"] = not result["errors"]
    return result
