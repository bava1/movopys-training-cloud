# Movopys Colab launch

Open the published Movopys-Training-Cloud notebook in a fresh single-GPU runtime. Select RUN_MODE in the settings cell, choose Run all, and grant Drive access. Publish the matching repository revision before launching. Use one writer per experiment.

| Mode | Work | Persistent output |
| --- | --- | --- |
| preflight (default) | Check Drive inputs, manifests, GPU, package versions, data selection and tokenizer. Stops before model loading or training. | No experiment output |
| pilot-start | Baseline, two optimizer steps, checkpoint, adapter reload and one monitoring response | experiments/MOV-001-pilot-02, stops after evaluation_V1 |
| pilot-resume | Continue the six-step pilot from the saved handoff and produce the comparison report | Same pilot directory |
| full | Baseline and 150 continuous steps, with monitoring at 50, 100 and 150 | experiments/MOV-001 |

Every mode reads the existing Gemma and Spivavtor exports under MyDrive/MovopysTrainingCloud, retrieves repository source from GitHub and by default installs required Colab packages. Set INSTALL_DEPENDENCIES to False for an already provisioned environment. Model and data acquisition are separate operations in Movopys-Model-Library and Movopys-Data-Library. Those notebooks contact Hugging Face and write exports to models/ and datasets/ respectively.

Prefer L4 in Colab. The shared selector chooses native BF16 on compatible devices including A100 and FP16 on T4. Free-memory admission thresholds are provisional. A successful preflight establishes input and environment readiness only.

For the hardware acceptance check, run pilot-start on L4. Confirm step 2 and evaluation_V1, then start a fresh T4 runtime and select pilot-resume. Inspect logs/events for both GPU profiles, verify step 3 continues from the full step-2 checkpoint, and inspect later checkpoints, generated responses, peak memory and reports/report.json. On a BF16 to FP16 handoff the destination initializes its loss scaler. Full optimizer, scheduler, adapter and RNG restoration checks remain active. Record measured results before treating a profile as GPU-validated. Recovery requires compatible saved package versions and the original source revision. To resume an older run use its original notebook and revision.

Run python -m unittest discover -s tests -p test_movopys_launch.py for CPU regression checks. Historical BavaVita instructions are in BAVAVITA_LEGACY.md.

Pilot 02 starts fresh with an initial FP16 loss scale of 128. FP16 checkpoint resumes restore the saved scaler. The earlier MOV-001-pilot directory remains associated with its original revision.
