# Movopys Training Cloud

**Ukrainian Literary LLM Fine-Tuning Laboratory** · Parent project: **Movopys**

Repository: [movopys-training-cloud](https://github.com/bava1/movopys-training-cloud). An independent research environment for adapting language models with external compute and preparing adapters for local use in Movopys. Its infrastructure originates from BavaVita, a medical LLM laboratory; historical experiment assets remain preserved.

## Research scope

- Ukrainian literary text generation, literary editing, and stylistic improvement.
- Natural Ukrainian dialogue, correction of Russianisms and unnatural constructions, and literary translation into Ukrainian.
- Continued Pretraining (CPT), Supervised Fine-Tuning (SFT), LoRA/QLoRA adapters, dataset preparation and validation, model evaluation, and comparative experiments.

These are research objectives. The inherited implementation provides a model-specific QLoRA workflow. Generic CPT, arbitrary model support, literary evaluation, and local Movopys integration are not implemented.

## Current status

Preserved infrastructure includes model loading, dataset inspection/preparation/validation, experiment management, baseline and post-training evaluation, checkpoints, recovery, logging, and JSON/HTML reports. Existing configurations target MedGemma and medical QA; they are not approved Movopys experiments. No literary model or corpus is selected, and no training was run during initialization.

The new [Colab notebook](notebooks/Movopys-Training-Cloud.ipynb) uses isolated Movopys defaults and stops until an experiment configuration is supplied. See [setup instructions](notebooks/README.md) and the [inherited component inventory](docs/INHERITED_COMPONENTS.md).

## Workflow

1. Keep source, reviewed configuration, and specifications in GitHub. The user performs commits, tags, and pushes.
2. Select models and datasets from Hugging Face or other approved sources; record revisions, provenance, licenses, and access restrictions. Acquisition is a separate authorized step.
3. Use Google Colab for initial compute and `MyDrive/MovopysTrainingCloud/` on Google Drive for persistent models, datasets, checkpoints, adapters, and results. Local storage uses `./MovopysTrainingCloud/`, excluded from Git.
4. Agree on a specification using the [experiment template](docs/EXPERIMENT_TEMPLATE.md), with independent training, validation, and final test splits. Group related works and excerpts to prevent leakage.
5. Evaluate the unchanged model, train only after authorization, compare validation results, detect regressions and forgetting, then evaluate the selected adapter on the held-out test set. Preserve versions, seeds, configuration, and results.
6. Preserve the adapter with its base-model revision, tokenizer, configuration, and evaluation record for later local use in Movopys. Validate local compatibility separately; automated export/deployment is not implemented. Never overwrite original weights.

## Structure

```text
AGENTS.md                  Agent instructions
configs/                   Future reviewed Movopys configurations
docs/PROJECT.md            Purpose, architecture, development plan
docs/DATASETS.md           Dataset tools and inherited limitations
docs/INHERITED_COMPONENTS.md  Components awaiting literary adaptation
notebooks/                 Movopys entry point and historical BavaVita notebook
src/datasets/              Inspection, preparation, validation
src/experiments/           Persistent controller and experiment workflow
src/training/              Model loading, QLoRA, checkpoints, recovery
src/evaluation/            Benchmarks, scoring, paired comparisons
src/reporting/             JSON and HTML reports
src/runtime/               Colab dependency/resource checks
experiments/EXP-001*/      Preserved BavaVita experiment assets
```

Keep credentials, private data, weights, and generated artifacts outside Git. Dependencies remain unchanged in `requirements-colab.txt`; actual compatibility must be established for the selected literary model. No cloud session, installation, download, or training is part of initialization.
