"""Safe publication and validation of persistent artifacts, including Drive mounts."""

import json
import os
import shutil
import uuid
from pathlib import Path

from src.datasets.pipeline import file_hash
from src.datasets.quality import digest


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def contained(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Artifact path escapes experiment: {relative}")
    return path


def receipts(root, paths):
    result = {}
    for path in paths:
        path = Path(path).resolve()
        contained(root, path.relative_to(root))
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for file in files:
            if file.is_file():
                result[file.relative_to(root).as_posix()] = file_hash(file)
    if not result:
        raise ValueError("A completed stage must publish at least one artifact")
    return result


def verify_receipts(root, artifacts):
    if not artifacts:
        return False
    try:
        return all(contained(root, name).is_file() and file_hash(contained(root, name)) == checksum
                   for name, checksum in artifacts.items())
    except (ValueError, OSError):
        return False


def publish_tree(source, destination, identity, required=()):
    """Copy to a unique partial directory; checksummed marker is written last.

    A filesystem rename on mounted Drive is not a durability guarantee. Readers
    require and verify the marker and all files; previous publications are retained.
    """
    source, destination = Path(source), Path(destination)
    for name in required:
        if not (source / name).is_file() or (source / name).stat().st_size == 0:
            raise ValueError(f"Incomplete publication; missing {name}")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial-{uuid.uuid4().hex}")
    shutil.copytree(source, partial)
    files = {p.relative_to(partial).as_posix(): file_hash(p) for p in sorted(partial.rglob("*"))
             if p.is_file() and p.name != "READY.json"}
    if not files:
        raise ValueError("Cannot publish an empty directory")
    atomic_json(partial / "READY.json", {"identity": identity, "files": files})
    if not valid_tree(partial, identity):
        raise OSError("Publication checksum verification failed")
    os.replace(partial, destination)
    return destination


def valid_tree(path, identity=None):
    try:
        manifest = read_json(Path(path) / "READY.json")
        return (identity is None or manifest["identity"] == identity) and verify_receipts(path, manifest["files"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_state(path, state):
    path = Path(path)
    envelope = {"checksum": digest(state), "state": state}
    if path.exists():
        try:
            old = read_json(path)
            if old["checksum"] == digest(old["state"]):
                atomic_json(path.with_suffix(".backup.json"), old)
        except (OSError, ValueError, KeyError):
            pass
    atomic_json(path, envelope)


def load_state(path):
    path = Path(path)
    for candidate in (path, path.with_suffix(".backup.json")):
        try:
            data = read_json(candidate)
            if data["checksum"] == digest(data["state"]):
                return data["state"], candidate != path
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if path.exists() or path.with_suffix(".backup.json").exists():
        raise ValueError("State and backup are invalid; preserve them and investigate before continuing")
    return None, False
