# Movopys Training Cloud — project concept

**Ukrainian Literary LLM Fine-Tuning Laboratory**. Repository: `movopys-training-cloud`. Parent project: Movopys.

## Purpose

An independent research environment for training and adapting language models with external compute, then preparing adapters for local use in Movopys. Objectives cover Ukrainian literary generation, editing and style, natural dialogue, correction of Russianisms and unnatural constructions, and literary translation into Ukrainian. Research methods include CPT, SFT, LoRA/QLoRA, dataset validation, and comparative evaluation.

BavaVita supplied the technical foundation. Its medical experiments remain historical assets, not the current research plan. No literary model, corpus, hyperparameters, or success thresholds are approved yet.

## Existing architecture

- `src/datasets/`: inspection, preparation, deduplication, split validation, and manifests. Selection policies still contain medical assumptions.
- `src/experiments/`: configuration, persistent stage controller, experiment state, dataset reuse, and recovery orchestration.
- `src/training/`: local model loading, QLoRA, checkpoints, and recovery. The backend contains Gemma/MedGemma-specific policies.
- `src/evaluation/`: fixed baseline/post-training benchmarks, scoring, and paired comparisons. Current tasks target medical QA, not literary quality.
- `src/reporting/`: JSON/HTML experiment and recovery reports; the workflow also persists logs.
- `src/runtime/` and `notebooks/`: Colab setup and launch entry points, separate from research logic.

Reuse this structure without redesign. CPT and general model support are objectives, not existing backend capabilities. See the [inherited inventory](INHERITED_COMPONENTS.md).

## Services and artifacts

GitHub stores source code, specifications, and reviewed configuration. Google Colab is the initial computing environment. Google Drive stores persistent artifacts under `/content/drive/MyDrive/MovopysTrainingCloud`; a local equivalent is `./MovopysTrainingCloud/`. Keep this root separate from `BavaVitaLab`, with new `MOV-*` experiment identifiers and no default medical dataset reuse.

Hugging Face is an intended source for models and datasets. Record exact revisions and licenses; acquisition requires separate authorization. The current loader uses local weights and the notebook does not download models or datasets. Preserve base weights unchanged and adapters separately. Local Movopys use requires a compatible runtime, the exact base model/tokenizer, adapter metadata, and independent validation. Automated deployment is not implemented.

## Experiment lifecycle

1. Define the task, hypothesis, model, method, resources, metrics, and regression thresholds in the [experiment record](EXPERIMENT_TEMPLATE.md).
2. Record data provenance and licenses. Separate training, validation, and final test sets; group related documents, works, excerpts, and translation pairs before splitting. Fit data-dependent processing on training data only.
3. Evaluate the unchanged base model. Freeze the evaluation protocol and retain outputs for comparison.
4. Train only with authorization. Record effective parameters, seeds, dependency versions, code/model/data revisions, resources, and nondeterminism.
5. Evaluate intermediate checkpoints on validation data. Check linguistic quality, task performance, and retained capabilities; lower training loss alone is insufficient.
6. Persist checkpoints and complete recovery state in Drive. Select the adapter using validation results, keeping final tests outside tuning decisions.
7. Evaluate the selected adapter on the held-out test set with the baseline protocol. Report improvements, regressions, possible catastrophic forgetting, and limitations; do not tune against final test outcomes.
8. Preserve reports, manifests, versions, and adapter references for reproducibility and subsequent local Movopys validation. Keep credentials, private data, and weights outside Git.

## Development plan

1. Specify the first Ukrainian literary experiment: one bounded task, a suitable base model, licensed data sources, split grouping, human review rubric, retention coverage, and measurable acceptance criteria.
2. In a separate agreed step, replace medical configurations, prompts, and selection policies; verify compatibility of the chosen model with the retained backend. Do not copy MedGemma architecture constants to another model.
3. After approval, prepare data, evaluate the baseline, and authorize a small Colab compatibility/recovery pilot before full training.
4. Compare the selected adapter and baseline, then document and validate local use in Movopys. Add CPT or other capabilities only under a separate specification when needed.

No additional platform integrations or infrastructure are planned for initialization. Cloud GPU sessions, paid services, heavy installations, downloads, training, and long-running tests remain subject to `AGENTS.md` authorization rules. Historical audit and experiment records are preserved without reinterpreting their results.
