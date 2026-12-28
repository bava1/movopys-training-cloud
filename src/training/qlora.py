"""Trainer-based supervised QLoRA with response masking and persistent checkpoints."""

import math
import tempfile
import time
import uuid
from pathlib import Path

from src.evaluation.benchmarks import prompt, reference
from src.experiments.storage import (atomic_json, publish_tree, read_json, runtime_path,
                                     assert_storage_safe, valid_tree, read_path)
from .verification import UpdateCheck, reload_probe, require_loss
from .checkpoints import latest_checkpoint, publish_checkpoint
from .recovery import Recovery, rng_fingerprint, training_state


def encode_record(tokenizer, record, max_length, template_kwargs):
    messages = [{"role": "user", "content": prompt(record)}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
    complete = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": str(reference(record))}],
                                             tokenize=False, add_generation_prompt=False, **template_kwargs)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    ids = tokenizer(complete, add_special_tokens=False)["input_ids"]
    if ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("Chat-template/tokenization prefix mismatch; cannot safely mask the prompt")
    if len(ids) > max_length:
        return None, "overlength; no context or reference truncation"
    if len(ids) <= len(prefix_ids):
        return None, "no supervised response tokens"
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prefix_ids) + ids[len(prefix_ids):]}, None


class TokenizedRecords:
    def __init__(self, records, tokenizer, max_length, template_kwargs):
        self.features, self.excluded = [], []
        for record in records:
            feature, reason = encode_record(tokenizer, record, max_length, template_kwargs)
            if feature is None:
                self.excluded.append({"id": record["id"], "reason": reason})
            else:
                self.features.append(feature)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index]


class ResponseCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        import torch
        batch = self.tokenizer.pad([{k: row[k] for k in ("input_ids", "attention_mask")} for row in features],
                                   padding=True, return_tensors="pt")
        labels = torch.full_like(batch["input_ids"], -100)
        for i, row in enumerate(features):
            labels[i, :len(row["labels"])] = torch.tensor(row["labels"], dtype=labels.dtype)
        batch["labels"] = labels
        return batch


def training_cycle(local_model, train_rows, validation_rows, config, work_root, checkpoint_root,
                   adapter_parent, identity, progress, previous_adapter=None, compatibility=False, recovery=None):
    from transformers import Trainer, TrainerCallback, TrainerState, TrainingArguments, set_seed

    work_root = runtime_path(work_root)
    started = time.monotonic()
    continuous = bool(config.get('continuous'))
    boundary = config.get('stop_at_step', config['max_steps'])
    if continuous and (compatibility or recovery or previous_adapter or config['max_steps'] not in (6, 150)
                       or boundary not in [config['version_steps'][v] for v in ('V1', 'V2', 'V3')] or boundary % config['checkpoint_steps']):
        raise ValueError('Invalid continuous MOV-001 schedule or adapter-only restart')
    fp16 = config["compute_dtype"] == "float16"
    # A two-step compatibility probe restarts cleanly so gradient/update evidence
    # is collected in the current attempt, even if an earlier probe was interrupted.
    if continuous:
        candidates = []
        from .checkpoints import checkpoint_complete
        for candidate in Path(checkpoint_root).glob('checkpoint-*'):
            candidate = read_path(candidate)
            if not valid_tree(candidate, identity):
                continue
            if not (candidate / 'continuity.json').is_file():
                continue
            try:
                saved_state = read_json(candidate / 'trainer_state.json')
                saved_continuity = read_json(candidate / 'continuity.json')
                saved_precision = saved_continuity.get('compute_dtype', 'bfloat16')
                if not checkpoint_complete(candidate, saved_precision == 'float16'):
                    raise ValueError('Incomplete source precision checkpoint')
                if (saved_state['max_steps'] == config['max_steps'] and saved_state['global_step'] == saved_continuity['step']
                        and saved_continuity['horizon'] == config['max_steps'] and saved_continuity.get('rng_sha256')
                        and saved_continuity.get('training')):
                    candidates.append((saved_state['global_step'], candidate.name, candidate))
            except (ValueError, KeyError, TypeError):
                continue
        resume = max(candidates)[2] if candidates else None
    else:
        resume = None if compatibility else latest_checkpoint(checkpoint_root, identity, fp16)
    resume_step = read_json(resume / 'trainer_state.json')['global_step'] if resume else 0
    restore = None
    if continuous and resume:
        state = read_json(resume / 'trainer_state.json')
        restore = read_json(resume / 'continuity.json')
        if state['max_steps'] != config['max_steps'] or resume_step > boundary or restore['step'] != resume_step:
            raise ValueError('Checkpoint horizon/step differs from the continuous schedule')
    if continuous and resume_step < boundary - config['cycle_optimizer_steps']:
        raise ValueError('Previous continuous segment checkpoint is missing; refusing a fresh restart')
    trial = Recovery(recovery, config, checkpoint_root, identity, resume) if recovery else None
    if trial and (previous_adapter or compatibility):
        raise ValueError("Recovery test requires a separate fresh training cycle")
    phase_a = trial is not None and trial.phase == "A"
    # A complete checkpoint takes precedence over an adapter-only cycle boundary.
    model, tokenizer = local_model.load(adapter=resume or previous_adapter, training=True,
                                        new_adapter=not (resume or previous_adapter))
    max_length = config["compatibility_max_length"] if compatibility else config["max_length"]
    if compatibility:
        train_rows, validation_rows = train_rows[:64], validation_rows[:64]
    training = TokenizedRecords(train_rows, tokenizer, max_length, config["template_kwargs"])
    validation = TokenizedRecords(validation_rows, tokenizer, max_length, config["template_kwargs"])
    if compatibility:
        training.features, validation.features = training.features[:2], validation.features[:2]
    if trial:
        validation.features = validation.features[:config["validation_records"]]
        # Keep a complete accumulation group even if a small dataset spans epochs.
        if len(training) < trial.horizon * trial.accumulation:
            training.features = training.features[:len(training) // trial.accumulation * trial.accumulation]
    if not len(training) or not len(validation):
        raise ValueError("No usable train/validation examples after response masking and length checks")
    check = UpdateCheck(compatibility or trial is not None)
    mark = local_model.mark

    continuity = {'saved_rng': None, 'rng_restored': not bool(resume),
                  'optimizer_restored': not bool(resume)}

    class MeasuredTrainer(Trainer):
        def _load_scaler(self, checkpoint):
            # BF16 has no loss scaler. On precision changes use the destination
            # precision's fresh scaler while restoring all other Trainer state.
            if restore and restore.get('compute_dtype', 'bfloat16') != config['compute_dtype']:
                return
            return super()._load_scaler(checkpoint)

        def _rotate_checkpoints(self, *args, **kwargs):
            # Keep every local checkpoint too; cleanup only when its dedicated
            # runtime TemporaryDirectory exits. Drive publications never rotate.
            return None

        def _save_rng_state(self, *args, **kwargs):
            super()._save_rng_state(*args, **kwargs)
            if continuous:
                continuity['saved_rng'] = rng_fingerprint()
            if trial:
                trial.saved_rng = rng_fingerprint()

        def _load_rng_state(self, *args, **kwargs):
            super()._load_rng_state(*args, **kwargs)
            if continuous and restore:
                if rng_fingerprint() != restore['rng_sha256']:
                    raise RuntimeError('Restored RNG state differs from the published checkpoint')
                continuity['rng_restored'] = True
            if trial and trial.phase == "B":
                trial.verify_rng()
                mark("rng_restored", step=trial.start)

        def compute_loss(self, model, inputs, *args, **kwargs):
            mark("before_forward", training=model.training, tokens=inputs["input_ids"].shape[-1])
            result = super().compute_loss(model, inputs, *args, **kwargs)
            loss = result[0] if isinstance(result, tuple) else result
            require_loss({"forward_loss": loss.detach().item()}, "forward_loss")
            mark("after_forward", training=model.training)
            return result

        def training_step(self, *args, **kwargs):
            if trial:
                inputs = args[1] if len(args) > 1 else kwargs["inputs"]
                trial.lengths.append(inputs["input_ids"].shape[-1])
            result = super().training_step(*args, **kwargs)
            mark("after_backward")
            return result

        def evaluate(self, *args, **kwargs):
            mark("before_validation")
            metrics = super().evaluate(*args, **kwargs)
            require_loss(metrics, "eval_loss")
            if trial:
                trial.validation = metrics
            mark("after_validation", loss=metrics["eval_loss"])
            return metrics

        def _save_checkpoint(self, *args, **kwargs):
            mark("before_checkpoint")
            return super()._save_checkpoint(*args, **kwargs)

    expected_names = {n for n, p in model.named_parameters() if p.requires_grad}

    def matrices(model):
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if parameters.keys() != expected_names:
            raise RuntimeError("Trainable adapter coverage changed after preparation")
        return parameters

    class Persistence(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= (boundary if continuous else args.max_steps):
                control.should_save = True
            return control

        def on_train_begin(self, args, state, control, model, optimizer, lr_scheduler, **kwargs):
            assert_storage_safe()
            parameters = matrices(model)
            if continuous and restore:
                if training_state(state.global_step, parameters, optimizer, lr_scheduler) != restore['training']:
                    raise RuntimeError('Restored optimizer/scheduler/adapter state differs from checkpoint')
                continuity['optimizer_restored'] = True
            if trial:
                trial.begin(state, parameters, optimizer, lr_scheduler)
            mark("trainer_placed", model=model)

        def on_step_begin(self, args, state, control, **kwargs):
            assert_storage_safe()
            if trial:
                trial.begin_step(state.global_step)

        def on_pre_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
            assert_storage_safe()
            if continuous and resume and not all(continuity[key] for key in ('rng_restored', 'optimizer_restored')):
                raise RuntimeError('Complete checkpoint restoration must precede the next optimizer update')
            try:
                check.begin(optimizer, matrices(model))
            except RuntimeError as exc:
                scaler = trainer.accelerator.scaler
                mark("gradient_check_failed", step=state.global_step + 1,
                     compute_dtype=config["compute_dtype"],
                     loss_scale=scaler.get_scale() if scaler is not None else None,
                     reason=str(exc))
                raise
            mark("before_optimizer", step=state.global_step + 1, gradient_norm=check.norm)

        def on_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
            check.finish(optimizer, matrices(model))
            mark("after_optimizer", step=state.global_step + 1,
                 update=check.updates[-1] if check.probe else None)
            if trial:
                trial.end_step(state.global_step + 1)

        def on_save(self, args, state, control, model, optimizer, lr_scheduler, **kwargs):
            source = runtime_path(Path(args.output_dir) / f"checkpoint-{state.global_step}")
            if continuous:
                if not continuity['saved_rng']:
                    raise RuntimeError('Checkpoint has no captured RNG state')
                atomic_json(source / 'continuity.json', {
                    'step': state.global_step, 'horizon': config['max_steps'], 'compute_dtype': config['compute_dtype'],
                    'rng_sha256': continuity['saved_rng'],
                    'training': training_state(state.global_step, matrices(model), optimizer, lr_scheduler)})
            saved = publish_checkpoint(source, checkpoint_root, identity, fp16)
            if trial and trial.saved(saved, state.global_step, matrices(model), optimizer, lr_scheduler):
                # Set the stop only after publication. The checkpoint retains max_steps=20.
                control.should_training_stop = True
            if continuous and state.global_step >= boundary:
                control.should_training_stop = True
            mark("after_checkpoint", step=state.global_step)
            progress(checkpoint=str(saved), training_step=state.global_step, max_steps=args.max_steps)
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            clean = {k: float(v) for k, v in (logs or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
            progress(training_step=state.global_step, max_steps=args.max_steps,
                     elapsed_seconds=round(time.monotonic() - started, 1), **clean)

    steps = config["compatibility_steps"] if compatibility else config["max_steps"]
    args = TrainingArguments(
        output_dir=str(work_root), max_steps=steps, learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if compatibility else config["gradient_accumulation_steps"],
        # The model policy already enabled non-reentrant checkpointing.
        logging_nan_inf_filter=False,
        bf16=config["compute_dtype"] == "bfloat16", fp16=fp16, tf32=False,
        eval_strategy="no" if trial or continuous else "steps", eval_on_start=phase_a,
        eval_steps=config["checkpoint_steps"], save_strategy="steps",
        save_steps=config["checkpoint_steps"], save_total_limit=None, save_only_model=False,
        logging_steps=1 if compatibility else config["logging_steps"],
        optim="adamw_torch", lr_scheduler_type="linear", warmup_steps=math.ceil(steps * config["warmup_ratio"]),
        seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
        report_to="none", remove_unused_columns=False, prediction_loss_only=True, disable_tqdm=continuous)
    set_seed(config["seed"])
    mark("before_trainer")
    callback = Persistence()
    trainer = MeasuredTrainer(model=model, args=args, train_dataset=training, eval_dataset=validation,
                              data_collator=ResponseCollator(tokenizer), processing_class=tokenizer,
                              callbacks=[callback])
    if fp16 and 'fp16_initial_scale' in config and (
            not restore or restore.get('compute_dtype') != 'float16'):
        scaler = trainer.accelerator.scaler
        if scaler is None:
            raise RuntimeError('FP16 pilot requires an active gradient scaler')
        scaler_state = scaler.state_dict()
        scaler_state['scale'] = config['fp16_initial_scale']
        scaler.load_state_dict(scaler_state)
        mark('fp16_scaler_initialized', scale=scaler.get_scale())
    try:
        mark("trainer_constructed", model=model)
        if resume and resume_step >= (boundary if continuous else steps):
            trainer.state = TrainerState.load_from_json(str(resume / "trainer_state.json"))
            train_metrics = {"train_loss": None, "note": "Checkpoint had already reached the cycle target"}
        else:
            train_metrics = trainer.train(resume_from_checkpoint=str(resume) if resume else None).metrics
            require_loss(train_metrics, "train_loss")
        evaluation = trial.validation if phase_a else trainer.evaluate()
        global_step, history = trainer.state.global_step, trainer.state.log_history
        if global_step != (trial.end if trial else boundary if continuous else steps):
            raise RuntimeError("Trainer ended before the configured optimizer step count")
        evidence = check.evidence(trial.end - trial.start if trial else steps)
    finally:
        check.before = None
        trainer.remove_callback(callback)
        trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
        trainer.accelerator.free_memory()
        del trainer
    model.zero_grad(set_to_none=True)
    technical = {}
    if trial:
        technical = {"recovery": trial.summary(evidence), "train": train_metrics, "validation": evaluation,
                     "validation_step": 0 if phase_a else steps, "memory_log": local_model.log.path.name,
                     "validation_lengths": [len(row["input_ids"]) for row in validation.features]}
        if phase_a:
            return trial.checkpoint, technical
    with tempfile.TemporaryDirectory() as temporary:
        runtime_path(temporary)
        mark("before_adapter_save")
        model.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(temporary)
        mark("after_adapter_save")
        if compatibility or trial:
            del model
            reload_probe(local_model, temporary)
            evidence["reload_verified"] = True
            mark("adapter_reloaded", model=local_model.model)
        if trial:
            record = {"question": "Which organ pumps blood?", "options": {"A": "Heart", "B": "Lung"}}
            mark("before_generation")
            text, status = generate_answer(local_model, record, recovery["generation"])
            if status != "generated" or not text.strip():
                raise RuntimeError("Reloaded adapter did not generate a nonempty response")
            mark("after_generation", characters=len(text.strip()))
            technical["generation_verified"] = True
        metrics = {"train": train_metrics, "validation": evaluation, "log_history": history,
                   "loaded_model": local_model.loaded,
                   "memory_log": local_model.log.path.name,
                   "training_seed": config["seed"], "adapter_initialization_seed": local_model.seed,
                   "training_configuration": config,
                   "global_step": global_step, "seconds": time.monotonic() - started,
                   "resume_mode": "full_checkpoint" if resume else "new_cycle_from_adapter" if previous_adapter else "fresh_adapter",
                   "resumed_checkpoint": str(resume) if resume else None,
                   "optimizer_policy": "Continuous Adam/scheduler/RNG restoration; fixed experiment horizon." if continuous else "Restored within a cycle; reset explicitly at each legacy cycle boundary.",
                   "encoded_train": len(training), "encoded_validation": len(validation),
                   "length_exclusions": {"train": training.excluded, "validation": validation.excluded},
                   "compatibility": evidence,
                   "peak_gpu_allocated_gib": local_model.log.peak / 1024**3}
        metrics.update(technical)
        atomic_json(Path(temporary) / "training_metrics.json", metrics)
        published = publish_tree(temporary, Path(adapter_parent) / f"attempt-{uuid.uuid4().hex}", identity,
                                 ("adapter_config.json", "adapter_model.safetensors", "training_metrics.json"))
    return published, metrics


def generate_answer(local_model, record, config):
    import torch
    model, tokenizer = local_model.model, local_model.tokenizer
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt(record)}],
                                          tokenize=False, add_generation_prompt=True, **config["template_kwargs"])
    tokens = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    if tokens["input_ids"].shape[1] > config["max_prompt_tokens"]:
        return "", "overlength; context preserved, generation skipped"
    tokens = {k: value.to("cuda:0") for k, value in tokens.items()}
    model.eval()
    with torch.inference_mode():
        output = model.generate(**tokens, max_new_tokens=config["max_new_tokens"], do_sample=False,
                                use_cache=True, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0, tokens["input_ids"].shape[1]:], skip_special_tokens=True), "generated"
