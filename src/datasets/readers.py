"""Adapters for observed local formats; originals remain in each prepared record."""

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes storage root: {relative}")
    if "models" in {part.lower() for part in path.relative_to(root).parts}:
        raise ValueError("Dataset tools must not access the models directory")
    return path


def source_files(root, source):
    pattern = source["path"]
    inside(root, pattern)  # Reject traversal before globbing.
    paths = sorted(p for p in Path(root).glob(pattern)
                   if p.is_file() and ".git" not in p.parts)
    for path in paths:
        inside(root, path.relative_to(root))
    return paths


def raw_records(path, kind):
    """Yield (source-local ID, raw object, parse error); malformed JSONL is auditable."""
    if kind in {"medquad_jsonl", "medqa", "generic_jsonl"}:
        with path.open(encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                try:
                    yield str(number), json.loads(line), None
                except ValueError as exc:
                    yield str(number), None, str(exc)
    elif kind == "pubmedqa":
        with path.open(encoding="utf-8-sig") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Expected PMID-keyed object: {path}")
        for key, value in data.items():
            yield str(key), value, None
    elif kind == "medquad_xml":
        try:
            raw = path.read_bytes()
            if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
                raise ValueError("XML entities/DOCTYPE are not supported")
            doc = ET.fromstring(raw)
            for i, pair in enumerate(doc.findall(".//QAPair"), 1):
                question = pair.find("Question")
                yield str(i), {
                    "id": question.get("qid", str(i)) if question is not None else str(i),
                    "question": "".join(question.itertext()) if question is not None else "",
                    "answer": "".join(pair.find("Answer").itertext())
                    if pair.find("Answer") is not None else "",
                    "focus": doc.findtext("Focus", ""),
                    "source": doc.get("source", ""),
                    "source_url": doc.get("url", ""),
                    "document_id": path.name,
                    "question_type": question.get("qtype", "") if question is not None else "",
                    "xml_document": raw.decode("utf-8-sig"),
                }, None
        except (ET.ParseError, ValueError, UnicodeError) as exc:
            yield "document", None, str(exc)
    elif kind == "mmlu_csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for i, row in enumerate(csv.reader(handle), 1):
                if len(row) != 6:
                    yield str(i), None, "Expected question, four options, and A-D reference"
                else:
                    yield str(i), {"question": row[0], "options": dict(zip("ABCD", row[1:5])),
                                   "answer_idx": row[5], "answer": dict(zip("ABCD", row[1:5])).get(row[5]),
                                   "subject": path.stem.removesuffix("_test")}, None
    else:
        raise ValueError(f"Unsupported adapter: {kind}")


def adapt(raw, source, path, key, root, test_ids=()):
    if not isinstance(raw, dict):
        raise ValueError("Record must be an object")
    kind = source["adapter"]
    pubmed = kind == "pubmedqa"
    question = raw.get("QUESTION" if pubmed else "question")
    answer = raw.get("final_decision" if pubmed else "answer")
    context = raw.get("CONTEXTS", []) if pubmed else raw.get("context", [])
    options = raw.get("options", {})
    answer_idx = raw.get("answer_idx")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Missing/empty question")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Missing/empty reference answer")
    if not isinstance(context, (str, list)) or (isinstance(context, list)
            and any(not isinstance(c, str) for c in context)):
        raise ValueError("Invalid context")
    if not isinstance(options, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                          or not v.strip() for k, v in options.items()):
        raise ValueError("Invalid answer options")
    if kind in {"medqa", "mmlu_csv"}:
        if (len(options) < 2 or not isinstance(answer_idx, str)
                or answer_idx not in options or options[answer_idx] != answer):
            raise ValueError("Reference label/options mismatch")
    if pubmed and (answer not in {"yes", "no", "maybe"} or not context
                   or not any(c.strip() for c in context)):
        raise ValueError("PubMedQA requires context and yes/no/maybe reference")
    split = "test" if key in test_ids else source.get("split", "unsplit")
    if split not in {"train", "validation", "test", "unsplit", "retention"}:
        raise ValueError(f"Unsupported split: {split}")
    relative = path.relative_to(Path(root)).as_posix()
    original_id = str(raw.get("id", key))
    return {
        "id": f"{source['name']}:{relative}:{original_id}", "source": source["name"],
        "source_file": relative, "source_id": original_id,
        "source_version": source.get("version", "unverified"),
        "source_split": split, "adapter": kind,
        "question": question, "options": options, "context": context,
        "reference_answer": answer, "answer_idx": answer_idx,
        "document_id": str(raw.get("document_id", key if pubmed else "")),
        "source_url": raw.get("source_url", ""),
        "topics": raw.get("MESHES", []) if pubmed else [raw.get("focus", raw.get("subject", ""))],
        "original": raw,
    }
