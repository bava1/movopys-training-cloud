"""Explicit Colab dependency setup and CUDA/resource diagnostics."""

import importlib.metadata
import platform
import shutil
import subprocess
import sys
import tempfile
import re
import warnings
from pathlib import Path


PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "tokenizers", "sentencepiece", "jedi")


def versions():
    result = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "missing"
    return result


def dependency_health(requirements):
    """Validate the experiment's installed dependency closure, including markers."""
    from packaging.requirements import Requirement
    canonical = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    roots = [line.strip() for line in Path(requirements).read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    pending = [(Requirement(value), {""}) for value in [*roots, *PACKAGES]]
    checked, expanded, errors = {}, set(), []
    while pending:
        requirement, owner_extras = pending.pop()
        if requirement.marker and not any(requirement.marker.evaluate({"extra": extra}) for extra in owner_extras):
            continue
        name = canonical(requirement.name)
        try:
            installed = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"{requirement.name}: missing")
            continue
        if requirement.specifier and not requirement.specifier.contains(installed, prereleases=True):
            errors.append(f"{requirement.name}: installed {installed}, required {requirement.specifier}")
        expansion = (name, frozenset(requirement.extras))
        if expansion in expanded:
            continue
        expanded.add(expansion)
        checked[name] = installed
        pending.extend((Requirement(value), requirement.extras or {""})
                       for value in (importlib.metadata.requires(requirement.name) or []))
    return {"validated_packages": checked, "required_errors": sorted(set(errors))}


def check_dependencies(requirements, report_path=None):
    health = dependency_health(requirements)
    result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=False)
    health["unrelated_conflicts"], health["required_pip_conflicts"] = [], []
    if result.returncode == 1:
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("Global pip check failed without a dependency diagnostic")
        for line in lines:
            package = re.sub(r"[-_.]+", "-", line.split()[0]).lower()
            # Record package diagnostics, never authenticated URLs.
            clean = re.sub(r"https?://\S+", "[URL omitted]", line)
            key = "required_pip_conflicts" if package in health["validated_packages"] else "unrelated_conflicts"
            health[key].append(clean)
    elif result.returncode != 0:
        raise RuntimeError("Global pip check could not run; inspect the runtime's pip installation")
    health["core_versions"] = versions()
    if report_path:
        from src.experiments.storage import atomic_json
        atomic_json(report_path, health)
    if health["required_errors"] or health["required_pip_conflicts"]:
        raise RuntimeError("Experiment dependency validation failed: " + "; ".join(
            health["required_errors"] + health["required_pip_conflicts"]))
    if health["unrelated_conflicts"]:
        warnings.warn("Unrelated Colab dependency conflicts (experiment dependencies validated): "
                      + "; ".join(health["unrelated_conflicts"]), RuntimeWarning)
    return health


def setup_dependencies(requirements, install=True, locked=None, report_path=None):
    # Called by the notebook before importing torch/transformers/peft.
    if any(name in sys.modules for name in ("transformers", "peft", "bitsandbytes")):
        current = versions()
        if locked and current != locked:
            raise RuntimeError("Imported core dependencies differ from the saved lock; restart the runtime")
        for name in ("torch", "transformers", "peft", "bitsandbytes"):
            module = sys.modules.get(name)
            if module is not None and getattr(module, "__version__", current[name]) != current[name]:
                raise RuntimeError("Imported code differs from installed package metadata; restart the runtime")
        # A repair notebook may reuse a live runtime. Only the missing notebook
        # helper is safe to add here; do not reinstall already imported GPU code.
        if install and current["jedi"] == "missing":
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "jedi>=0.19,<1"], check=True)
        install = False
    if locked and any(versions()[k] != locked[k] for k in ("python", "torch")):
        raise RuntimeError("Colab Python/PyTorch differs from the recorded runtime; restore it or use a new experiment")
    if install:
        with tempfile.TemporaryDirectory() as temporary:
            constraint = Path(temporary) / "constraints.txt"
            constraints = locked or {"torch": versions()["torch"]}
            if constraints["torch"] == "missing":
                raise RuntimeError("CUDA-enabled PyTorch must be provided by the Colab runtime")
            constraint.write_text("\n".join(f"{name}=={version}" for name, version in constraints.items()
                                            if name != "python" and version != "missing"), encoding="utf-8")
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(requirements),
                            "-c", str(constraint)], check=True)
    check_dependencies(requirements, report_path)
    if any(value == "missing" for value in versions().values()):
        raise RuntimeError("Required core dependencies are missing; enable installation or prepare the runtime manually")
    if locked and versions() != locked:
        raise RuntimeError("Installed core dependencies differ from the saved lock")
    return versions()


def gpu_profile(cuda):
    """Select an execution profile from the assigned device, including local CUDA."""
    if not cuda.is_available() or cuda.device_count() != 1:
        raise RuntimeError("One CUDA GPU is required")
    major, minor = cuda.get_device_capability(0)
    if major >= 8 and cuda.is_bf16_supported():
        return {"compute_dtype": "bfloat16", "minimum_free_gpu_gib": 16}
    if (major, minor) >= (7, 5):
        return {"compute_dtype": "float16", "minimum_free_gpu_gib": 13}
    raise RuntimeError("Unsupported CUDA capability for Movopys QLoRA")


def check_resources(storage_root, config):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Select a Colab GPU runtime and rerun.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This runner supports one GPU per runtime; select a single-GPU runtime")
    properties = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    if free < config["minimum_free_gpu_gib"] * 1024**3:
        raise RuntimeError(f"Insufficient free GPU memory ({free / 1024**3:.1f} GiB); release other allocations or select a larger GPU")
    if shutil.disk_usage(storage_root).free < config["minimum_storage_gib"] * 1024**3:
        raise RuntimeError("Insufficient research-storage space for persistent adapters/checkpoints")
    if config["compute_dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured BF16 requires a supporting GPU (e.g. L4/A100). FP16 is an explicit experimental configuration change.")
    return {"gpu": properties.name, "gpu_total_gib": total / 1024**3, "gpu_free_gib": free / 1024**3,
            "cuda": torch.version.cuda, "bf16_supported": torch.cuda.is_bf16_supported(),
            "storage_free_gib": shutil.disk_usage(storage_root).free / 1024**3,
            "versions": versions(), "platform": platform.platform()}
