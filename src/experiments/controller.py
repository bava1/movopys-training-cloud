"""Small persistent stage controller; no GPU or model assumptions."""

import errno
import copy
import logging
import re
import traceback
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .storage import (atomic_json, atomic_text, load_state, receipts, save_state, verify_receipts,
                      safe_mkdir, assert_storage_safe, safety_failed, StorageSafetyError)
from src.datasets.quality import digest

STATES = {"PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED"}
log = logging.getLogger(__name__)


def safe_message(exc):
    # Keep static diagnostics only. Dynamic errors can contain samples or credentials.
    message = str(exc)
    if type(exc).__name__ == "OutOfMemoryError":
        size = re.search(r"Tried to allocate [0-9.]+ [KMGT]?i?B", message)
        return "Out of memory" + (f". {size.group()}" if size else "")
    tb = exc.__traceback__
    while tb and tb.tb_next:
        tb = tb.tb_next
    if (tb is None or message not in tb.tb_frame.f_code.co_consts
            or not re.fullmatch(r"[a-zA-Z0-9 .(),-]{1,180}", message)
            or re.search(r"secret|auth|password|bearer|credential|api.?key|private|[A-Za-z0-9]{28}", message, re.I)):
        return "Exception detail omitted. See the failing frame and phase log."
    return message


def formatted_traceback(exc):
    """All frames and chained exceptions, without source lines, full paths or locals."""
    lines, seen = [], set()

    def append(error):
        if error is None or id(error) in seen:
            return
        seen.add(id(error))
        append(error.__cause__ or (None if error.__suppress_context__ else error.__context__))
        lines.append("Traceback (most recent call last):")
        for frame, line in traceback.walk_tb(error.__traceback__):
            code = frame.f_code
            lines.append(f'  File "{Path(code.co_filename).name}", line {line}, in {code.co_name}')
        lines.append(f"{type(error).__name__}: {safe_message(error)}")
        if isinstance(error, BaseExceptionGroup):
            for child in error.exceptions:
                append(child)

    append(exc)
    return "\n".join(lines)


def utc():
    return datetime.now(timezone.utc).isoformat()


class RecoverableError(RuntimeError):
    pass


@dataclass
class Stage:
    name: str
    action: object


class Controller:
    def __init__(self, directory, config, stages, heartbeat_seconds=10800, retries=2):
        self.root = safe_mkdir(directory)
        self.config, self.stages = config, stages
        self.heartbeat_seconds, self.retries = heartbeat_seconds, retries
        if heartbeat_seconds <= 0 or retries < 0:
            raise ValueError("Invalid monitoring/retry settings")
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.monitor_error = None
        self.state, recovered = load_state(self.root / "state.json")
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError("Stage names must be unique")
        if self.state is None:
            self.state = {"experiment": config["experiment"], "config_hash": digest(config), "created": utc(),
                          "status": "PENDING", "elapsed_seconds": 0, "errors": 0, "hardware": {},
                          "last_checkpoint": None, "history": [], "progress": {},
                          "stages": {name: {"state": "PENDING", "attempts": 0} for name in names}}
        elif self.state["config_hash"] != digest(config) or list(self.state["stages"]) != names:
            raise ValueError("Configuration/stage plan changed; use a new experiment identifier")
        self.active_start = None
        for item in self.state["stages"].values():
            if item["state"] == "RUNNING":
                item["state"] = "INTERRUPTED"
        self.event("resumed" if self.state["history"] else "created", recovered_backup=recovered)

    def elapsed(self):
        return self.state["elapsed_seconds"] + (time.monotonic() - self.active_start if self.active_start else 0)

    def status(self):
        with self.lock:
            complete = sum(v["state"] == "COMPLETED" for v in self.state["stages"].values())
            lines = [f"Experiment: {self.state['experiment']}", f"Last update (UTC): {utc()}",
                     f"Elapsed active time: {int(self.elapsed())} seconds",
                     f"GPU: {self.state['hardware'].get('gpu', 'not checked')}", ""]
            lines += [f"{name}: {item['state']}" for name, item in self.state["stages"].items()]
            lines += ["", f"Current progress: {complete / len(self.stages):.0%} of stages completed",
                      f"Training progress: {self.state.get('progress', {})}",
                      f"Last checkpoint: {self.state['last_checkpoint'] or 'none'}",
                      f"Errors: {self.state['errors']}", f"Status: {self.state['status']}",
                      "A stale status file requires checking Colab; it does not identify a failure."]
            atomic_text(self.root / "status.txt", "\n".join(lines) + "\n")

    def event(self, kind, **details):
        assert_storage_safe()
        if self.monitor_error is not None:
            raise self.monitor_error
        with self.lock:
            entry = {"time": utc(), "event": kind, **details}
            self.state["history"].append(entry)
            atomic_json(self.root / "logs/events" / f"{time.time_ns()}-{uuid.uuid4().hex}.json", entry)
            snapshot = copy.deepcopy(self.state)
            snapshot["elapsed_seconds"] = self.elapsed()
            save_state(self.root / "state.json", snapshot)
            self.status()
            log.info("%s %s", kind, details)
            if kind == 'progress':
                print(f"step={details.get('training_step', '-')} "
                      f"loss={details.get('loss', '-')} elapsed={int(self.elapsed())}s "
                      f"checkpoint={self.state['last_checkpoint'] or 'pending'}", flush=True)

    def progress(self, **details):
        with self.lock:
            self.state["progress"] = details
            if details.get("checkpoint"):
                self.state["last_checkpoint"] = details["checkpoint"]
            self.event("progress", **details)

    def result(self, name):
        item = self.state["stages"][name]
        if item["state"] != "COMPLETED":
            raise ValueError(f"Required stage is not complete: {name}")
        return item["result"]

    def _heartbeat(self):
        while not self.stop_event.wait(self.heartbeat_seconds):
            try:
                self.status()
            except Exception as exc:
                self.monitor_error = exc
                self.stop_event.set()
                return

    def run(self, stop_after=None):
        if stop_after is not None and stop_after not in self.state["stages"]:
            raise ValueError(f"Unknown stop_after stage: {stop_after}")
        # Refuse damaged completed artifacts; do not silently retrain or overwrite evidence.
        for name, item in self.state["stages"].items():
            if item.get("integrity_failure"):
                if verify_receipts(self.root, item["artifacts"]):
                    item.update(state="COMPLETED", integrity_failure=False)
                    self.event("artifact_restored", stage=name)
                else:
                    raise ValueError(f"Completed artifacts remain damaged: {name}; restore them or use a new experiment")
            if item["state"] == "COMPLETED" and not verify_receipts(self.root, item["artifacts"]):
                item["state"] = "FAILED"
                item["integrity_failure"] = True
                self.state["status"] = "FAILED"
                self.event("artifact_validation_failed", stage=name)
                raise ValueError(f"Completed artifacts damaged: {name}; restore them or use a new experiment")
        self.active_start = time.monotonic()
        self.state["status"] = "RUNNING"
        self.stop_event.clear()
        monitor = threading.Thread(target=self._heartbeat, daemon=True)
        monitor.start()
        try:
            for stage in self.stages:
                item = self.state["stages"][stage.name]
                if item["state"] != "COMPLETED":
                    for retry in range(self.retries + 1):
                        item.update(state="RUNNING", attempts=item["attempts"] + 1, started=utc())
                        self.event("stage_started", stage=stage.name, retry=retry)
                        try:
                            result, artifacts = stage.action(self)
                            checked = receipts(self.root, artifacts)
                            if not verify_receipts(self.root, checked):
                                raise RecoverableError("Stage artifacts failed read-back verification")
                            item.update(state="COMPLETED", result=result, artifacts=checked, finished=utc())
                            self.event("stage_completed", stage=stage.name)
                            break
                        except (KeyboardInterrupt, SystemExit):
                            item["state"] = "INTERRUPTED"
                            self.state["status"] = "INTERRUPTED"
                            self.event("stage_interrupted", stage=stage.name)
                            raise
                        except StorageSafetyError:
                            raise
                        except Exception as exc:
                            item["state"] = "FAILED"
                            self.state["errors"] += 1
                            recoverable = isinstance(exc, RecoverableError) or (
                                isinstance(exc, OSError) and exc.errno in {errno.EIO, errno.ETIMEDOUT, errno.ECONNRESET})
                            self.event("stage_error", stage=stage.name, error_type=type(exc).__name__,
                                       message=safe_message(exc), traceback=formatted_traceback(exc),
                                       recoverable=recoverable)
                            if not recoverable or retry == self.retries:
                                self.state["status"] = "FAILED"
                                self.event("experiment_failed", stage=stage.name)
                                raise
                            time.sleep(min(2 ** retry, 10))
                if stop_after == stage.name:
                    self.state["status"] = "INTERRUPTED"
                    self.event("configured_stop", stage=stage.name)
                    return self.state
            self.state["status"] = "COMPLETED"
            self.event("experiment_finished")
            return self.state
        finally:
            self.stop_event.set()
            monitor.join(timeout=5)
            self.state["elapsed_seconds"] = self.elapsed()
            self.active_start = None
            if not safety_failed() and self.monitor_error is None:
                save_state(self.root / "state.json", self.state)
                self.status()
