# Project concept

## Research objectives

AI BavaVita supports practical, measurable LLM experiments in a personal AI research laboratory. Experiments should test explicit hypotheses, quantify model changes, preserve findings, and inform the next experiment. Favor useful experiments over infrastructure development.

The first planned experiment is BavaVita EXP-001 — Controlled Medical Fine-Tuning with Google MedGemma 2 E4B IT. Its detailed specification is pending. The project can later support other models, datasets, and training methods.

## Reproducibility and boundaries

Each experiment should be independently executable once implemented and should preserve its specification, configuration, exact dependency versions, seeds, data and model identifiers or revisions, execution environment, and results. Record commands and any manual steps. Document sources of nondeterminism and limitations rather than promising identical results across hardware.

Use configuration-driven experiments where practical. Keep reusable research logic in `src/`, experiment records in `experiments/`, and configuration files in `configs/`. Model-specific choices should remain explicit in each experiment. Platform operations belong in `src/runtime/`, separate from training and evaluation logic.

Google Colab is the initial execution platform, not a permanent architectural dependency. Kaggle, RunPod, cloud GPU servers, and compatible local environments are future portability objectives. Do not build adapters for them yet.

BavaForge AI is a separate project. Integration is outside the current scope.

## Intended experiment lifecycle

1. **Specification:** define the objective, hypothesis, model, resource constraints, success criteria, and regression thresholds before running the experiment.
2. **Dataset preparation:** record source, version, license or access restrictions, filtering, and transformations. Keep private data outside Git. Separate training, validation, and final test data; check duplicates and related samples to prevent leakage. Fit data-dependent preparation only on training data.
3. **Baseline evaluation:** evaluate the unchanged base model using the agreed protocol. Preserve the evaluation configuration and results for comparison.
4. **Fine-tuning:** use established libraries and the agreed method. Record effective parameters, seeds, dependency versions, and resource usage. Never overwrite original model weights.
5. **Intermediate evaluation:** evaluate checkpoints on validation data. Track task metrics and regression measures; decreasing training loss alone is insufficient evidence of improvement.
6. **Regression detection:** compare task performance and relevant retained capabilities against the baseline. Check for catastrophic forgetting and document tradeoffs. Select checkpoints using validation results, keeping the final test set out of tuning decisions.
7. **Checkpoint persistence:** save checkpoints or adapters to explicitly chosen persistent storage so ephemeral runtime loss does not erase progress. Record artifact locations and their associated configurations. Keep weights, adapters, and large artifacts outside Git; preserve prior results.
8. **Final evaluation:** evaluate the selected model with the same agreed protocol as the baseline on the held-out final test set. Report improvements and regressions, uncertainty where measurable, and evaluation limitations. Do not tune against final test outcomes.
9. **Reporting:** preserve baseline, intermediate, and final results, resource usage, conclusions, and recommendations in the experiment record. Reference external artifacts without exposing credentials or private data.

## Gradual automation

Automate repeated steps only after practical experiments demonstrate a need. Prefer simple modules and established libraries over new frameworks or unnecessary dependencies. Execution notebooks should eventually remain thin entry points to reusable logic.

Task 002 adds standard-library dataset inspection, preparation, validation, and benchmark construction; see [dataset tooling](DATASETS.md). Task 003 connects these to a Colab notebook, persistent stage controller, local-model QLoRA backend, versioned evaluation, recovery, and reports; see [launch/resume instructions](../notebooks/README.md). Local validation uses small CPU fixtures only. Real-corpus preparation and actual model loading, inference, and GPU training have not been executed. Other cloud integrations, graphical interfaces, and general autonomous agents remain unimplemented. Cloud GPU sessions and paid services require explicit authorization; dependency installation, large model downloads, training, and long-running tests require approval as described in `AGENTS.md`.
