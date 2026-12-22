"""Read-only bounded content inspection plus exact file/JSONL counts."""

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from .pipeline import protect_storage, write_json
from .quality import normalize
from .readers import adapt, inside, raw_records


def inspect_datasets(storage_root, config, output, sample_records=200, xml_files_per_directory=3):
    root = protect_storage(storage_root)
    destination = inside(root, output)
    if destination.exists():
        raise ValueError("Inventory already exists; choose a new output file")
    if sample_records < 1 or xml_files_per_directory < 1:
        raise ValueError("Inspection sample limits must be positive")
    inventory = {"created_utc": datetime.now(timezone.utc).isoformat(),
                 "scope": "Exact filesystem sizes and JSONL line counts; bounded content samples, not full validation.",
                 "sample_records_per_file": sample_records, "xml_files_per_directory": xml_files_per_directory,
                 "datasets": [], "missing": [], "models": "Not accessed"}
    for spec in config["inspection"]:
        base = inside(root, spec["path"])
        if not base.exists():
            inventory["missing"].append(spec["path"])
            continue
        files = sorted(p for p in base.rglob("*") if p.is_file() and ".git" not in p.parts)
        summary = {"path": spec["path"], "files": len(files),
                   "bytes": sum(p.stat().st_size for p in files),
                   "formats": dict(Counter(p.suffix or "<none>" for p in files)),
                   "directories": dict(Counter(p.parent.relative_to(base).as_posix() for p in files)),
                   "file_inventory": [], "content": []}
        for path in files:
            summary["file_inventory"].append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size})
        xml_seen = Counter()
        for path in files:
            kind = spec["adapter"]
            if path.suffix == ".xml":
                xml_seen[path.parent] += 1
                if xml_seen[path.parent] > xml_files_per_directory:
                    continue
                kind = "medquad_xml"
            elif path.suffix not in {".jsonl", ".json", ".csv"}:
                continue
            detail = {"path": path.relative_to(root).as_posix(), "schema_sample": {}, "topics_sample": {},
                      "issues_sample": {}, "sample_records": 0, "duplicates_sample": 0}
            rows = None
            if path.suffix == ".json":
                with path.open(encoding="utf-8-sig") as handle:
                    value = json.load(handle)
                detail["record_count"] = len(value) if isinstance(value, (dict, list)) else None
                detail["top_level_type"] = type(value).__name__
                if path.name != "ori_pqal.json":
                    detail["purpose"] = "Test-ID/label mapping" if path.name == "test_ground_truth.json" else "Metadata, not a QA corpus"
                    summary["content"].append(detail)
                    continue
                rows = ((str(k), v, None) for k, v in value.items())
                kind = "pubmedqa"
            elif path.suffix == ".jsonl":
                with path.open(encoding="utf-8-sig") as handle:
                    detail["record_count"] = sum(1 for _ in handle)
                kind = "medquad_jsonl" if "processed" in path.parts else kind
            if rows is None:
                rows = raw_records(path, kind)
            schemas, topics, issues = Counter(), Counter(), Counter()
            lengths, keys = defaultdict(list), set()
            for key, raw, error in islice(rows, sample_records):
                detail["sample_records"] += 1
                if isinstance(raw, dict):
                    schemas.update(f"{k}:{type(v).__name__}" for k, v in raw.items())
                    for field in ("question", "answer", "QUESTION", "LONG_ANSWER"):
                        if isinstance(raw.get(field), str):
                            lengths[field].append(len(raw[field]))
                    for field in ("focus", "meta_info", "question_type", "MESHES"):
                        value = raw.get(field)
                        topics.update(value if isinstance(value, list) else [value] if isinstance(value, str) and value else [])
                try:
                    if error:
                        raise ValueError(error)
                    record = adapt(raw, {"name": spec["name"], "adapter": kind}, path, key, root)
                    signature = normalize(record["question"]).casefold()
                    detail["duplicates_sample"] += signature in keys
                    keys.add(signature)
                except ValueError as exc:
                    issues[str(exc)] += 1
            detail.update(schema_sample=dict(schemas), topics_sample=dict(topics), issues_sample=dict(issues),
                          character_lengths_sample={k: {"min": min(v), "max": max(v), "mean": round(sum(v)/len(v), 1)}
                                                    for k, v in lengths.items()})
            if path.suffix == ".xml":
                detail["record_count"] = None
                detail["record_count_note"] = "XML document sampled; total QA count not scanned"
            summary["content"].append(detail)
        summary["provenance"] = {"configured_source": spec.get("source", "unverified"),
                                 "version": spec.get("version", "unverified")}
        inventory["datasets"].append(summary)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, inventory)
    return inventory
