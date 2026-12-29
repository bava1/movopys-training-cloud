"""MOV-002 paired story generation and offline blind review."""
import csv
import hashlib
import html
import io
import json
import os
import random
import re
import tempfile
from pathlib import Path

VERSIONS = ("V0", "V1", "V2", "V3")
INSTRUCTION = ("Напиши завершене оповідання українською мовою обсягом 250–350 слів "
               "за наведеним сценарієм. Подай лише текст оповідання.\n\n")
WORD = re.compile(r"[^\W\d_]+(?:[’'ʼ‐‑-][^\W\d_]+)*", re.UNICODE)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def publish(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing output differs: {path}")
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".partial", delete=False) as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, path)


def sources(storage):
    donor = storage / "experiments/MOV-001"
    state = read(donor / "state.json")["state"]
    config = read(donor / "config.json")
    if state["experiment"] != "MOV-001" or state["status"] != "COMPLETED":
        raise ValueError("Completed MOV-001 required")
    model = (storage / config["model"]["path"]).resolve()
    if not model.is_relative_to((storage / "models").resolve()):
        raise ValueError("Invalid base model path")
    manifest = model.parent / f".{model.name}-source.json"
    provenance = config["provenance"]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != provenance["model_manifest_sha256"]:
        raise ValueError("Base model manifest differs from MOV-001")
    for item in read(manifest)["files"]:
        path = (model / item["path"]).resolve()
        if not path.is_relative_to(model) or path.stat().st_size != item["bytes"]:
            raise ValueError("Incomplete base model export")
    paths, hashes = {"V0": None}, {}
    for version in VERSIONS[1:]:
        stage = state["stages"][f"training_{version}"]
        path = (donor / stage["result"]["adapter"]).resolve()
        if stage["state"] != "COMPLETED" or path.parent != (donor / "adapters" / version).resolve():
            raise ValueError(f"Invalid adapter reference for {version}")
        files = read(path / "READY.json")["files"]
        hashes[version] = {}
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            with (path / name).open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != files[name]:
                raise ValueError(f"Changed adapter file: {version}/{name}")
            hashes[version][name] = checksum
        paths[version] = path
    return model, paths, hashes, config


def collect(directory, config, scenarios, open_version):
    """open_version supplies one generator per active version and releases it on exit."""
    if len(scenarios) != 10 or len(set(scenarios)) != 10:
        raise ValueError("Expected ten unique scenarios")
    run_id = fingerprint(config)
    publish(directory / "config.json", encode(config))
    stories = {}
    for version in VERSIONS:
        pending = []
        for number, scenario in enumerate(scenarios, 1):
            key = f"S{number:02d}"
            path = directory / "stories" / version / f"{key}.json"
            identity = fingerprint([run_id, version, key, scenario])
            if path.exists():
                row = read(path)
                if row["identity"] != identity or row["checksum"] != fingerprint(row["result"]):
                    raise ValueError(f"Story integrity failure: {path}")
                stories[key, version] = row["result"]
            else:
                pending.append((key, path, identity, scenario))
        if pending:
            with open_version(version) as generate:
                for key, path, identity, scenario in pending:
                    result = generate(INSTRUCTION + scenario)
                    if not result["text"].strip():
                        raise ValueError(f"Empty story: {key}/{version}")
                    publish(path, encode(dict(identity=identity, result=result, checksum=fingerprint(result))))
                    stories[key, version] = result
                    print(f"Saved {key}/{version} ({len(stories)}/40)", flush=True)
    return stories


def report(directory, scenarios, stories):
    reports = directory / "reports"
    key_path = reports / "reveal.json"
    mapping = {}
    if key_path.exists():
        mapping = read(key_path)
    else:
        rng = random.SystemRandom()
        for number in range(1, 11):
            mapping[f"S{number:02d}"] = rng.sample(VERSIONS, len(VERSIONS))
        publish(key_path, encode(mapping))
    page = ['<!doctype html><meta charset="utf-8"><html lang="uk"><title>MOV-002</title>',
            '<style>body{max-width:76ch;margin:3em auto;font:18px/1.6 Georgia}article{white-space:pre-wrap}'
            '@media print{h2,h3{break-after:avoid}}</style><h1>MOV-002 · Сліпе читання</h1>',
            '<p>Занесіть оцінки у blind-scores.csv. Лічіть мовні помилки в контексті персонажа. '
            'Оцініть природність мови та виконання сценарію окремо від 1 до 5 '
            '(1 — дуже слабко, 3 — частково, 5 — повністю). Відкрийте reveal.json після оцінювання. '
            'У ключі позиції відповідають літерам A, B, C, D.</p>']
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["scenario", "label", "words", "language_errors", "naturalness_1_5",
                     "scenario_1_5", "notes"])
    for number, scenario in enumerate(scenarios, 1):
        key = f"S{number:02d}"
        page.append(f"<h2>{key}</h2><p>{html.escape(scenario)}</p>")
        for label, version in zip("ABCD", mapping[key], strict=True):
            result = stories[key, version]
            words = len(WORD.findall(result["text"]))
            limit = " · досягнуто ліміту токенів" if result["at_limit"] else ""
            page.append(f"<h3>{label} · {words} слів{limit}</h3><article>{html.escape(result['text'])}</article>")
            writer.writerow([key, label, words, "", "", "", ""])
    publish(reports / "blind.html", "\n".join(page))
    # Keep a scored copy separate from the reproducible blank template.
    publish(reports / "blind-scores.csv", buffer.getvalue())
