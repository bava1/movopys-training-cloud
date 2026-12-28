"""Safe publication and validation of persistent artifacts, including Drive mounts."""

import json
import os
import shutil
import uuid
import sys
import tempfile
from pathlib import Path

from src.datasets.pipeline import file_hash
from src.datasets.quality import digest


class StorageSafetyError(RuntimeError):
    """Fatal storage violation: do not attempt further logging or cleanup."""


_POLICY = None
_AUDIT_INSTALLED = False
_DRIVE = Path('/content/drive')


def clean_path(path):
    if isinstance(path, int):
        path = os.readlink(f'/proc/self/fd/{path}')
    path = Path(os.fsdecode(path))
    if '..' in path.parts:
        fail_storage('Parent traversal is forbidden in storage paths')
    if not path.is_absolute():
        path = Path.cwd() / path
    for component in (path, *path.parents):
        if component.is_symlink():
            fail_storage(f'Symlink storage component: {component}')
    return path.resolve()


def fail_storage(message):
    if _POLICY is not None:
        _POLICY['failed'] = message
    raise StorageSafetyError(message)


def assert_storage_safe():
    if _POLICY is not None and _POLICY['failed']:
        raise StorageSafetyError(_POLICY['failed'])


def safety_failed():
    return _POLICY is not None and bool(_POLICY['failed'])


def configure_storage(project, experiment, runtime):
    """Enable one fail-closed Drive policy before instantiating any writers."""
    global _POLICY, _AUDIT_INSTALLED
    assert_storage_safe()
    project, experiment, runtime = map(clean_path, (project, experiment, runtime))
    mounted = project.is_relative_to(_DRIVE)
    if (project.name != 'MovopysTrainingCloud' or not project.is_dir() or not runtime.is_dir()
            or experiment not in (project / 'experiments/MOV-001', project / 'experiments/MOV-001-pilot',
                                  project / 'experiments/MOV-001-pilot-02')
            or runtime.is_relative_to(project) or project.is_relative_to(runtime)
            or runtime.is_relative_to(_DRIVE)
            or (mounted and (project != _DRIVE / 'MyDrive/MovopysTrainingCloud'
                             or not runtime.is_relative_to(Path('/content'))))):
        fail_storage('Invalid project, experiment, or dedicated runtime storage')
    if _POLICY is not None:
        if (_POLICY['project'], _POLICY['experiment'], _POLICY['runtime']) != (project, experiment, runtime):
            fail_storage('Storage policy changed in a live process; use a fresh runtime')
        return
    _POLICY = {'project': project, 'experiment': experiment, 'runtime': runtime,
               'failed': None, 'sealed': set(), 'append': set()}
    # Existing READY publications are read-only, including ones from a prior run.
    if experiment.exists():
        for marker in experiment.rglob('READY.json'):
            _POLICY['sealed'].add(clean_path(marker).parent)
    tempfile.tempdir = str(runtime)
    for name in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[name] = str(runtime)
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_storage_audit)
        _AUDIT_INSTALLED = True


def read_path(path):
    assert_storage_safe()
    result = clean_path(path)
    if result.is_relative_to(_DRIVE):
        if _POLICY is None or not result.is_relative_to(_POLICY['project']):
            fail_storage('Mounted storage access requires the configured Movopys project')
    return result


def write_path(path, *, append=False, directory=False, metadata=False):
    assert_storage_safe()
    result = clean_path(path)
    if _POLICY is None:
        if result.is_relative_to(_DRIVE):
            fail_storage('A Drive storage policy must be configured before any write')
        return result
    policy = _POLICY
    if result.is_relative_to(policy['runtime']):
        return result
    if not result.is_relative_to(policy['experiment']):
        if directory and result == policy['project'] / 'experiments':
            return result
        fail_storage(f'Write outside the designated experiment/runtime: {result}')
    if any(result == sealed or result.is_relative_to(sealed) for sealed in policy['sealed']):
        fail_storage(f'Completed publication is read-only: {result}')
    mutable = {policy['experiment'] / name for name in ('state.json', 'state.backup.json', 'status.txt')}
    # copy2/copystat may update metadata only inside a new partial publication.
    if metadata and not any('.partial-' in part for part in result.relative_to(policy['experiment']).parts):
        metadata = False
    if result.exists() and not directory and not metadata and result not in mutable:
        if not (append and result in policy['append']):
            fail_storage(f'Existing experiment output is read-only: {result}')
    return result


def runtime_path(path):
    result = write_path(path, directory=True)
    if _POLICY is not None and not result.is_relative_to(_POLICY['runtime']):
        fail_storage('Training work and temporary cleanup must stay in dedicated runtime storage')
    if result.is_relative_to(_DRIVE):
        fail_storage('Mounted Drive cannot contain temporary training work')
    return result


def safe_mkdir(path):
    path = write_path(path, directory=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_text(path, text):
    path = write_path(path, append=True)
    safe_mkdir(path.parent)
    if _POLICY is not None:
        _POLICY['append'].add(path)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def _audit_path(path, dir_fd=None):
    if dir_fd not in (None, -1) and not os.path.isabs(os.fsdecode(path)):
        return Path(os.readlink(f'/proc/self/fd/{dir_fd}')) / os.fsdecode(path)
    return path


def _persistent(path):
    return path.is_relative_to(_DRIVE) or (_POLICY and path.is_relative_to(_POLICY['project']))


def _storage_audit(event, args):
    # Catch inherited Python I/O too; native model serialization is restricted
    # to runtime_path(), then copied through guarded publication below.
    if event == 'open':
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            candidate = clean_path(path)
            if _persistent(candidate):
                write_path(candidate, append=bool(flags & os.O_APPEND))
    elif event in ('os.remove', 'os.rmdir', 'shutil.rmtree'):
        path = _audit_path(args[0], args[1] if event != 'shutil.rmtree' and len(args) > 1 else None)
        candidate = clean_path(path)
        if _persistent(candidate):
            fail_storage('Deleting files or directories on mounted Google Drive is forbidden')
        if _POLICY is not None and not candidate.is_relative_to(_POLICY['runtime']):
            fail_storage('Temporary cleanup outside the dedicated runtime directory is forbidden')
    elif event in ('os.rename', 'os.replace'):
        source = clean_path(_audit_path(args[0], args[2] if len(args) > 2 else None))
        target = clean_path(_audit_path(args[1], args[3] if len(args) > 3 else None))
        if _persistent(source) or _persistent(target):
            if not (source.name.endswith('.tmp') or '.partial-' in source.name):
                fail_storage('Only experiment-owned temporary publications may be renamed on Drive')
            # A temporary source is already inside the writable experiment; existing
            # completed files and sealed publications may never be moved.
            if not source.is_relative_to(_POLICY['experiment']):
                fail_storage('Rename source is outside the experiment')
            if any(source == sealed or source.is_relative_to(sealed) for sealed in _POLICY['sealed']):
                fail_storage('Completed publications cannot be moved')
            write_path(target)
    elif event == 'os.mkdir':
        candidate = clean_path(_audit_path(args[0], args[2] if len(args) > 2 else None))
        if _persistent(candidate):
            # mkdir(exist_ok=True) may probe existing parents without mutating them.
            if not candidate.is_dir():
                write_path(candidate, directory=True)
    elif event in ('os.symlink', 'os.link'):
        if any(_persistent(clean_path(value)) for value in args[:2]):
            fail_storage('Creating links on mounted storage is forbidden')
    elif event in ('os.chmod', 'os.utime', 'os.truncate'):
        candidate = clean_path(args[0])
        if _persistent(candidate):
            write_path(candidate, metadata=event in ('os.chmod', 'os.utime'))


def atomic_text(path, text):
    path = write_path(path)
    safe_mkdir(path.parent)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path):
    with read_path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def contained(root, relative):
    root = read_path(root)
    path = read_path(root / relative)
    if not path.is_relative_to(root):
        raise ValueError(f"Artifact path escapes experiment: {relative}")
    return path


def receipts(root, paths):
    result = {}
    for path in paths:
        path = read_path(path)
        contained(root, path.relative_to(root))
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for file in files:
            file = read_path(file)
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
    source, destination = read_path(source), write_path(destination)
    for member in source.rglob('*'):
        read_path(member)
    for name in required:
        if not (source / name).is_file() or (source / name).stat().st_size == 0:
            raise ValueError(f"Incomplete publication; missing {name}")
    if destination.exists():
        raise FileExistsError(destination)
    safe_mkdir(destination.parent)
    partial = destination.with_name(f".{destination.name}.partial-{uuid.uuid4().hex}")
    write_path(partial, directory=True)
    def guarded_copy(src, dst):
        read_path(src)
        write_path(dst)
        return shutil.copy2(src, dst)
    shutil.copytree(source, partial, copy_function=guarded_copy)
    files = {p.relative_to(partial).as_posix(): file_hash(p) for p in sorted(partial.rglob("*"))
             if p.is_file() and p.name != "READY.json"}
    if not files:
        raise ValueError("Cannot publish an empty directory")
    atomic_json(partial / "READY.json", {"identity": identity, "files": files})
    if not valid_tree(partial, identity):
        raise OSError("Publication checksum verification failed")
    write_path(destination)
    os.replace(partial, destination)
    if _POLICY is not None:
        _POLICY['sealed'].add(destination)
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
                atomic_json(path.parent / 'logs/state-history' / f'{uuid.uuid4().hex}.json', old)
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
