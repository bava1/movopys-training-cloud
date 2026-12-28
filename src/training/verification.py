"""Evidence collected at the optimizer boundary, after clipping and before zero_grad."""

import math


def require_loss(metrics, key):
    loss = metrics.get(key)
    if not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise RuntimeError(f"Missing or non-finite {key}")


def snapshot(parameters):
    return {name: p.detach().cpu().clone() for name, p in parameters.items()}


def _steps(optimizer, parameters):
    return [int(optimizer.state.get(p, {}).get("step", 0)) for p in parameters.values()]


class UpdateCheck:
    def __init__(self, probe):
        self.probe = probe
        self.finite_steps = 0
        self.updates = []
        self.before = None

    def begin(self, optimizer, parameters):
        import torch
        if not parameters or any(p.grad is None for p in parameters.values()):
            raise RuntimeError("Missing LoRA gradients")
        norms = torch.stack([torch.linalg.vector_norm(p.grad.detach().float()) for p in parameters.values()])
        self.norm = torch.linalg.vector_norm(norms).item()
        if not math.isfinite(self.norm):
            raise RuntimeError(f"Non-finite aggregate LoRA gradient norm after clipping ({self.norm})")
        if self.norm == 0:
            raise RuntimeError("Zero aggregate LoRA gradient norm after clipping")
        self.finite_steps += 1
        if self.probe:
            groups = [g for g in optimizer.param_groups if g["params"]]
            if {id(p) for g in groups for p in g["params"]} != {id(p) for p in parameters.values()}:
                raise RuntimeError("Optimizer parameter coverage differs from trainable LoRA matrices")
            rates = {float(g["lr"]) for g in groups}
            if len(rates) != 1 or not math.isfinite(min(rates)) or min(rates) < 0:
                raise RuntimeError("Expected one finite non-negative probe learning rate")
            self.rate = rates.pop()
            self.steps = _steps(optimizer, parameters)
            self.before = snapshot(parameters)

    def finish(self, optimizer, parameters):
        if not self.probe:
            return
        if self.before is None or getattr(optimizer, "step_was_skipped", False):
            raise RuntimeError("Missing or skipped optimizer step")
        steps = _steps(optimizer, parameters)
        if any(end != start + 1 for start, end in zip(self.steps, steps, strict=True)):
            raise RuntimeError("Adam state did not advance for every adapter matrix")
        maximum = 0.0
        for name, p in parameters.items():
            delta = (p.detach().cpu() - self.before[name]).abs().max().item()
            if not math.isfinite(delta):
                raise RuntimeError("Non-finite adapter update")
            maximum = max(maximum, delta)
        self.before = None
        if (self.rate > 0) != (maximum > 0):
            raise RuntimeError("Adapter change inconsistent with optimizer learning rate")
        self.updates.append({"lr": self.rate, "gradient_norm": self.norm, "adam_step_min": min(steps),
                             "adam_step_max": max(steps), "skipped": False, "max_abs_delta": maximum})

    def evidence(self, steps):
        if self.probe and (len(self.updates) != steps or not any(u["max_abs_delta"] > 0 for u in self.updates)):
            raise RuntimeError("Probe lacks a verified positive-rate adapter update")
        return {"finite_gradient_steps": self.finite_steps, "updates": self.updates,
                "weight_update_verified": True if self.probe else None}


def reload_probe(local, directory):
    """Detach without merging, reload into a clean wrapper, and compare every adapter tensor."""
    import torch
    from peft import PeftModel

    expected = snapshot({n: p for n, p in local.model.named_parameters() if p.requires_grad})
    local.model = local.model.unload()
    if not expected or any("lora_" in n for n, _ in local.model.named_parameters()):
        raise RuntimeError("Adapter isolation failed")
    local.model = PeftModel.from_pretrained(local.model, str(directory), local_files_only=True,
                                            is_trainable=False)
    actual = {n: p for n, p in local.model.named_parameters() if "lora_" in n}
    if expected.keys() != actual.keys() or any(
            p.requires_grad or p.dtype != expected[n].dtype or not torch.equal(expected[n], p.detach().cpu())
            for n, p in actual.items()):
        raise RuntimeError("Saved probe adapter failed isolated reload verification")
