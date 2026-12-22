# Movopys Training Cloud in Colab

The initial execution environment is Google Colab, with persistent Google Drive storage and source code from GitHub. Models and datasets may be acquired from Hugging Face after separate authorization; the notebook uses local files and does not download them.

## Initialization defaults

Open [Movopys-Training-Cloud.ipynb](Movopys-Training-Cloud.ipynb). It preserves the inherited bootstrap, pinned source/dependencies, persistent controller, checkpoint handling, recovery, and diagnostics.

- Repository: `bava1/movopys-training-cloud`, matching the configured Git origin.
- Revision: `main`; set the actual branch or commit before launch. The user publishes the source.
- Storage: `/content/drive/MyDrive/MovopysTrainingCloud`. Create this separate Drive directory after approving setup; do not point it at `BavaVitaLab`.
- Experiment: `MOV-001`; choose a new identifier for a changed specification. Never overwrite a prior run.
- Dataset reuse: `None`; inherited EXP-001 medical data are not selected.
- Configuration: `None`, intentionally pending an agreed literary experiment. No runnable literary runner configuration exists yet.
- Dependency installation: `False`; installation requires separate authorization.
- Stop stage: `qlora_compatibility`; full training requires separate authorization.

The settings cell stops before GPU checks, Drive mounting, GitHub access, dependency setup, or training until a configuration path is supplied. This is an initialization template, not an approved training experiment. Do not bypass the pending specification by selecting a medical config.

## Subsequent authorized launch and recovery

1. Specify the model, licensed Ukrainian data, split rules, evaluation protocol, and training settings. Create and review a new `experiments/MOV-001/runner.json` and its dataset configuration; these files do not exist yet. Verify the selected model against the inherited backend.
2. Publish source to GitHub yourself. Set repository, revision, config, and a fresh experiment identifier in the notebook. Supply authorized local model/data files in the separate Drive root.
3. After authorization, select suitable Colab hardware, grant notebook access to a read-only `GITHUB_TOKEN` Colab Secret if the repository is private, and mount Drive. Enable dependency installation only after approval. Use one writer per experiment.
4. Run the compatibility probe first. Inspect `experiments/<identifier>/status.txt`, diagnostics, metrics, and reports under the Movopys storage root. A configured stop is `INTERRUPTED`, not completion of full training.
5. For recovery, use a fresh runtime with the same experiment, storage, and settings. The existing workflow restores saved source/dependency versions and complete available checkpoints. A changed experiment specification requires a new identifier.
6. After baseline/post-training comparison and held-out evaluation, preserve adapters and metadata for separately validated local Movopys use. Automated export or deployment is not implemented.

## Historical material

[BavaVita-AutoTraining-001.ipynb](BavaVita-AutoTraining-001.ipynb) and the [original launch/recovery guide](BAVAVITA_LEGACY.md) remain for provenance and existing regression fixtures. Their medical defaults and old repository/storage paths apply only to BavaVita history. See the [adaptation inventory](../docs/INHERITED_COMPONENTS.md).
