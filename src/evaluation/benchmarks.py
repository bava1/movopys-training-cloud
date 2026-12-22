"""Fixed selections, strict response parsing, and paired regression analysis."""

import random
import re
import time
from collections import Counter, defaultdict

from src.datasets.quality import digest
from src.experiments.storage import atomic_json, read_json, safe_mkdir


def category(record):
    if "src" in record:
        return record.get("category", "editing")
    if record.get("adapter") == "pubmedqa":
        return "science"
    if record.get("source_split") == "retention":
        return "retention"
    return "domain" if record.get("matched_topics") else "other"


def objective(record):
    if "src" in record:
        return False
    return bool(record.get("options")) or record.get("adapter") == "pubmedqa"


def partition_groups(rows, fraction, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Keep one group in each partition when there is enough data.
    n = max(1, min(len(keys) - 1, round(len(keys) * fraction))) if len(keys) > 1 else 0
    return ([r for key in keys[n:] for r in groups[key]], [r for key in keys[:n] for r in groups[key]])


def build_plan(outputs, config, seed):
    rng = random.Random(seed)
    monitoring = []
    for label, count in config["validation_targets"].items():
        pool = sorted((r for r in outputs["validation"] if objective(r) and category(r) == label), key=lambda r: r["id"])
        rng.shuffle(pool)
        monitoring.extend(pool[:count])
    retention, final_retention = partition_groups(outputs["retention_test"], config["holdout_fraction"], rng)
    qualitative, final_qualitative = partition_groups(outputs["open_questions"], config["holdout_fraction"], rng)
    plan = {"monitoring": monitoring + retention, "qualitative": qualitative if config["qualitative"] else [],
            "final": outputs["final_test"] + final_retention,
            "final_qualitative": final_qualitative if config["qualitative"] else [],
            "selection_seed": seed, "final_version": config["final_version"],
            "policy": "Monitoring uses validation plus reserved monitoring retention; final holdouts are never used for selection."}
    plan["composition"] = {key: dict(Counter(category(r) for r in plan[key]))
                           for key in ("monitoring", "final", "qualitative", "final_qualitative")}
    plan["unavailable_monitoring_categories"] = [k for k in ("domain", "other", "science", "retention")
                                                if not plan["composition"]["monitoring"].get(k)]
    return plan


def prompt(record):
    if "src" in record:
        return record["src"]
    chunks = []
    context = record.get("context", [])
    if context:
        chunks.append("Context:\n" + (context if isinstance(context, str) else "\n\n".join(context)))
    chunks.append(record["question"])
    if record.get("options"):
        chunks.extend(f"{key}. {value}" for key, value in record["options"].items())
        chunks.append("Return only the letter of the correct option.")
    elif record.get("adapter") == "pubmedqa":
        chunks.append("Using the context, return only yes, no, or maybe.")
    else:
        chunks.append("Answer the medical question using the available information.")
    return "\n\n".join(chunks)


def reference(record):
    if "src" in record:
        return record["tgt"] if "tgt" in record else record["reference"]
    if record.get("options"):
        label = record.get("answer_idx")
        if not isinstance(label, str) or label not in record["options"]:
            raise ValueError("Objective record has no valid reference option label")
        return label
    return record["reference_answer"]


def parse_response(text, record):
    pattern = r"\s*(?:Answer:\s*)?([A-Z])[.)]?\s*" if record.get("options") else r"\s*(?:Answer:\s*)?(yes|no|maybe)[.]?\s*"
    match = re.fullmatch(pattern, text, re.IGNORECASE)
    if not match:
        return None
    value = match.group(1).upper() if record.get("options") else match.group(1).lower()
    return value if not record.get("options") or value in record["options"] else None


def summarize(predictions):
    categories = {}
    for label in sorted({p["category"] for p in predictions if p["objective"]}):
        rows = [p for p in predictions if p["objective"] and p["category"] == label]
        correct = sum(p["correct"] for p in rows)
        categories[label] = {"count": len(rows), "correct": correct, "incorrect": len(rows) - correct,
                             "unparseable": sum(p["parsed"] is None for p in rows),
                             "unavailable": sum(p["status"] != "generated" for p in rows),
                             "accuracy": correct / len(rows)}
    return {"categories": categories, "qualitative_count": sum(not p["objective"] for p in predictions),
            "unavailable_categories": [k for k in ("domain", "other", "science", "retention") if k not in categories],
            "qualitative_policy": "Saved for human review; no automatic task-quality score."}


def compare(baseline, candidate):
    original = {p["id"]: p for p in baseline if p["objective"]}
    improved, regressed, unchanged = [], [], []
    for row in candidate:
        if not row["objective"] or row["id"] not in original:
            continue
        old = original[row["id"]]
        (improved if row["correct"] and not old["correct"] else
         regressed if old["correct"] and not row["correct"] else unchanged).append(row["id"])
    return {"improved": improved, "regressed": regressed, "unchanged": unchanged,
            "paired_questions": len(improved) + len(regressed) + len(unchanged)}


def evaluate(rows, generate, directory, identity, progress=lambda **kw: None):
    """Atomic per-question cache allows interrupted evaluation to restart safely."""
    directory = safe_mkdir(directory)
    summary_path = directory / 'summary.json'
    if summary_path.exists():
        saved = read_json(summary_path)
        if saved.get('identity') != identity or [row['id'] for row in saved.get('predictions', [])] != [row['id'] for row in rows]:
            raise ValueError('Existing completed evaluation differs; preserve it and investigate')
        for record, prediction in zip(rows, saved['predictions'], strict=True):
            envelope = read_json(directory / 'records' / f"{digest(record['id'])}.json")
            if (envelope['identity'] != digest([identity, record])
                    or envelope['checksum'] != digest(prediction) or envelope['prediction'] != prediction):
                raise ValueError('Completed evaluation cache integrity failed')
        return saved
    predictions = []
    started = time.monotonic()
    for i, record in enumerate(rows):
        key = digest([identity, record])
        path = directory / "records" / f"{digest(record['id'])}.json"
        cached = None
        if path.exists():
            try:
                envelope = read_json(path)
                if envelope["identity"] == key and envelope["checksum"] == digest(envelope["prediction"]):
                    cached = envelope["prediction"]
            except (OSError, ValueError, KeyError):
                raise ValueError('Existing evaluation record is invalid; preserve it and investigate') from None
            if cached is None:
                raise ValueError('Existing evaluation record has mismatched identity or checksum')
        if cached is None:
            then = time.monotonic()
            text, status = generate(record)
            parsed = parse_response(text, record) if objective(record) else None
            cached = {"id": record["id"], "category": category(record), "objective": objective(record),
                      "question": prompt(record) if "src" in record else record["question"], "context": record.get("context"), "options": record.get("options"),
                      "source": record.get("source", "MOV-001 fixed tasks"), "response": text, "parsed": parsed,
                      "reference": reference(record), "correct": parsed is not None and parsed == reference(record),
                      "status": status, "seconds": time.monotonic() - then}
            atomic_json(path, {"identity": key, "checksum": digest(cached), "prediction": cached})
        predictions.append(cached)
        progress(evaluation_question=i + 1, total=len(rows), elapsed_seconds=round(time.monotonic() - started, 1))
    summary = summarize(predictions)
    summary["predictions"] = predictions
    summary["wall_seconds_this_attempt"] = time.monotonic() - started
    summary["generation_seconds"] = sum(p["seconds"] for p in predictions)
    summary["identity"] = identity
    atomic_json(directory / "summary.json", summary)
    return summary
