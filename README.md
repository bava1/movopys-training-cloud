# AI BavaVita

A lightweight research repository for reproducible LLM training and fine-tuning experiments in a personal AI laboratory. The goal is to measure model changes, preserve results, and gradually automate useful research steps.

## Current status

Implemented: dataset inspection/preparation/validation, reproducible benchmark construction, a persistent experiment controller, QLoRA training, objective/qualitative evaluation, checkpoint recovery, Drive status reporting, and a Colab entry notebook. See [dataset commands and limits](docs/DATASETS.md) and [Colab launch/resume instructions](notebooks/README.md).

Validation is limited to CPU fixtures, state/recovery simulations, syntax checks, and notebook structure. Real-corpus preparation, model loading/inference, GPU compatibility, and cloud training have not been executed. The candidate GPU dependencies are listed in `requirements-colab.txt`; they are installed only when the user runs the notebook.

The first experiment is **BavaVita EXP-001 — Controlled Medical Fine-Tuning**, using **Google MedGemma 2 E4B IT**. Its [dataset design](experiments/EXP-001/DATASET_DESIGN.md) covers type 2 diabetes and related endocrinology; [runner configuration](experiments/EXP-001/runner.json) supplies provisional pilot settings. Clinical success criteria and broad retention coverage remain unverified. Medical applications and MedGemma do not define the repository's long-term scope.

For the Task 006 memory probe, push the implementation yourself and open the updated [Colab notebook](notebooks/BavaVita-AutoTraining-001.ipynb) on a fresh L4. Follow the [restart and recovery guide](notebooks/README.md). Defaults create `EXP-001-runtime006`, check the original EXP-001 prepared data for read-only reuse and stop at `qlora_compatibility`. Full training requires separate validation and authorization.

## Structure

```text
AGENTS.md                     Permanent coding-agent instructions
README.md                     Project overview
.gitignore                    Local and generated artifact exclusions
docs/
    PROJECT.md                Research concept and architecture
    EXPERIMENT_TEMPLATE.md    Reusable experiment record
    DATASETS.md               Dataset tool usage and limits
configs/                      Future experiment configurations
notebooks/                    Colab entry notebook and launch/resume guide
src/
    datasets/                 Dataset inspection, preparation, and validation
    experiments/              Persistent stage controller and workflow
    training/                 Local model loading, QLoRA, and checkpoints
    evaluation/               Fixed benchmarks, scoring, paired comparisons
    reporting/                JSON and self-contained HTML reports
    runtime/                  Colab dependency/resource checks
experiments/
    EXP-001/                  Dataset configuration and inspection findings
```

Empty directories contain `.gitkeep` placeholders.

## Intended workflow

1. Agree on an experiment specification and copy the [experiment template](docs/EXPERIMENT_TEMPLATE.md) into its experiment directory.
2. Record data provenance and create isolated training, validation, and final test splits.
3. Evaluate the base model and define measurable success and regression criteria.
4. Fine-tune, evaluate intermediate checkpoints using validation data, and preserve checkpoints externally.
5. Evaluate the selected model on the held-out final test set; report improvements, regressions, limitations, and resource usage.
6. Preserve the experiment record, configuration, dependency versions, and seeds for reproducibility.

Google Colab is the initial execution environment. Future portability to Kaggle, RunPod, cloud GPU servers, and compatible local environments remains a design objective; no integrations for those platforms are implemented.

See [the project concept](docs/PROJECT.md) for details. Keep credentials, private datasets, weights, and large generated artifacts outside Git. Commits, tags, and pushes are performed by the user.
