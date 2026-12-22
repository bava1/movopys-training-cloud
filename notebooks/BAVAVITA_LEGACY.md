# Historical BavaVita launch guide

Preserved reference only. The settings below are not Movopys defaults or authorization to execute a medical experiment. See [current setup](README.md).

# Launch and resume EXP-001 in Colab

## Task 007 · L4 checkpoint recovery

Use the validated Task 006 notebook already in Colab. No re-upload is needed. Push the Task 007 code and new configuration to `main` first. Save these settings in the first code cell for **both** launches.

```python
EXPERIMENT = "EXP-001-runtime007"
CONFIG_PATH = "experiments/EXP-001-runtime007/runner.json"
REUSE_DATASETS_FROM = "EXP-001"
STOP_AFTER = None
ALLOCATOR_CONF = None
```

Keep the other Task 006 defaults. Use `STOP_AFTER = None` only with the [isolated configuration](../experiments/EXP-001-runtime007/runner.json). Its stage plan automatically pauses once and contains no five-cycle run or final-test evaluation. The original prepared data must pass read-only verification. If runtime006 prepared its own files instead of referencing EXP-001, select that direct donor before the first launch.

1. **Phase A.** Select a clean L4, grant access to the existing GitHub secret, run all cells and authorize Drive. The two-step compatibility check runs separately. The extended run starts a fresh adapter with seed 42. Wait for the explicit permission to terminate and check `MyDrive/BavaVitaLab/experiments/EXP-001-runtime007/status.txt` for `phase_A: COMPLETED`, `phase_B: PENDING` and `Status: INTERRUPTED`. Wait for the notebook to finish before deleting the runtime.
2. **Phase B.** Choose **Runtime → Disconnect and delete runtime**. Connect to a fresh L4 and run all cells with the same settings. The runner verifies the saved revision, environment, datasets and step-10 checkpoint. It checks adapter weights, Adam moments and counters, scheduler, next learning rate, Trainer progress and RNG state before step 11. Check for `Status: COMPLETED` and open `reports/report.html` and `reports/report.json`. Both files live under the runtime007 directory.

The 20-step schedule uses batch one, eight accumulated examples per update, a 1,024-token cap and checkpoints every five steps. The first eight usable validation examples at most are evaluated before and after the extended run. Only complete accumulation groups are used for small training splits. A short generation checks the reloaded adapter. Input lengths and timing are measured. The 500-step estimate excludes setup, evaluation, checkpoint publication and downtime. This run cannot establish medical improvement.

The handoff is strict. A missing, altered or unexpected latest checkpoint blocks continuation. For an unexpected interruption outside the handoff, preserve the directory and inspect `logs/diagnostics/` and `logs/memory/` before retrying. Do not edit saved state or reuse Task 006 adapters.

## Task 006 L4 restart

1. Commit and push the updated notebook, source, requirements and configuration yourself to `bava1/ai-bava-vita` on `main`. Open the **updated** [BavaVita-AutoTraining-001.ipynb](BavaVita-AutoTraining-001.ipynb) in Colab.
2. Save any unrelated temporary runtime files first. Choose **Runtime → Disconnect and delete runtime**, then **Runtime → Change runtime type → L4 GPU** and save. Start from a clean process after OOM. Restarting a cell can retain CUDA allocations.
3. For the private repository, enable notebook access to the read-only `GITHUB_TOKEN` Colab Secret. Confirm Drive has `MyDrive/BavaVitaLab/models/medgemma-2-E4B-it/` and the existing datasets. Run one writer only.
4. Keep `EXPERIMENT = "EXP-001-runtime006"`, `REUSE_DATASETS_FROM = "EXP-001"`, `STOP_AFTER = "qlora_compatibility"` and `ALLOCATOR_CONF = None`. Choose **Runtime → Run all** and authorize Drive. The notebook fetches source, sets up dependencies and runs the two-step, batch-one probe with a 512-token cap.
5. Check `BavaVitaLab/experiments/EXP-001-runtime006/status.txt`. A successful configured stop shows **qlora_compatibility COMPLETED**, **baseline_V0 PENDING** and overall **INTERRUPTED**. Inspect `adapters/compatibility/attempt-*/training_metrics.json` and `logs/memory/compatibility-*.jsonl` for the successful attempt. On failure check `logs/diagnostics/`, the last recorded phase and the partial report. Bootstrap failures are reported in `logs/bootstrap/`.
6. Leave the stop in place. Separately authorize and validate representative 1,024-token batches with eight-way accumulation, validation peaks and complete checkpoint recovery. Only change `STOP_AFTER` to `None` with explicit full-run authorization.

EXP-001 and EXP-001-runtime004 remain immutable. A new experiment resolves the current revision once. Reruns recover the saved commit and dependency lock. Use the same settings for recovery. Use a new experiment identifier for any changed policy, allocator or attention trial.

## Memory and update evidence

The [audit](../docs/audits/GPU_MEMORY_AUDIT_001.md) estimates that keeping both frozen embeddings BF16 can avoid 6.50 GiB of steady storage and the corresponding conversion transient. Actual L4 savings and training compatibility remain unmeasured.

- Initialization checks metadata only. The first real load records the actual class, packed NF4 coverage by component, nested quantization and compute dtype. The `gemma4-bf16-v1` policy freezes the base, preserves tied storage, promotes text RMSNorm scales to FP32, disables caches and enables non-reentrant checkpointing once. Both fresh and resumed adapters must match 258 text projections and 17,440,768 trainable FP32 parameters. Architecture or quantizer drift fails closed.
- The probe requires finite training and validation losses, connected gradients with a finite positive aggregate norm, advancing Adam counters, and a finite weight change on a positive-rate unskipped step. The first warmup step may have zero rate. Save and unload the probe adapter without merging, reload it into a fresh wrapper on the same base and compare every adapter tensor. Release the entire model before loading V0. V1 starts fresh.
- Each attempt writes phase records directly to Drive. GPU sizes are bytes. Peaks cover the interval since the last reset. Allocator retries and OOM counters are cumulative. Compare allocated versus reserved, inactive splits, driver free space and the post-cleanup live allocation. Parameter inventory counts logical elements by storage dtype, with shared storage counted once. CUDA totals also include quantization metadata and temporary buffers. Failure traces preserve frames and omit locals, source text and dynamic payloads.
- Eager attention stays enabled on text, audio and vision. Per-component attention mappings remain optional. For an independent allocator trial, use a fresh runtime and a new identifier with `ALLOCATOR_CONF = "expandable_segments:True"` before importing torch. The notebook records both allocator environment settings. No experimental option is enabled by default.

## Dataset reuse and bootstrap

Compatible completed preparation is reused through a **read-only reference**, without copying source datasets or prepared JSONL files. Reuse requires a valid donor state/config hash, matching effective dataset configuration, identical `src/datasets/` checksums, and valid prepared-file receipts/manifest. The runner reruns dataset validation and deterministic evaluation-plan construction, and starts all model-dependent stages anew. Referenced bytes are checked again on resume; keep the original directory immutable and available. Incompatible or damaged completed data stops with a diagnostic. If the original run has no completed preparation, a fresh preparation attempt is made only when the user runs the notebook. The local Drive mirror does not contain the live failed-run state, so actual reuse eligibility will be verified in Colab.

- Colab Secrets `TimeoutException` receives at most three attempts with a two-second delay by default, configurable in the first cell. Exhaustion instructs refreshing Colab and rerunning from its UI. Missing secrets may use public GitHub access; denied notebook access stops with instructions to enable it. GitHub 401, 403, and 404 failures receive distinct sanitized diagnostics. Credentials and raw authenticated URLs are never printed or persisted. Authorization is not bypassed. See [Colab's Secrets API](https://github.com/googlecolab/colabtools/blob/main/google/colab/userdata.py).
- The requirements now include `jedi` to repair the observed IPython omission. Setup installs missing requirements without a blanket upgrade and constrains existing CUDA PyTorch. It strictly checks the experiment's dependency closure, including versions, markers, and required extras. Global `pip check` conflicts from unrelated packages are reported separately as warnings. Required conflicts still stop execution. Each check and installed core/package versions are recorded; locks are not silently relaxed.

## Configuration

The first cell contains optional repository, revision, research-root, experiment-directory, donor, dependency-installation, secret-retry, and stop-after settings. No Python code needs to be copied between cells. The default `STOP_AFTER = "qlora_compatibility"` runs just through the technical probe. Set it to `None` only after authorization of the full sequence; rerunning then continues the saved experiment.

[runner.json](../experiments/EXP-001/runner.json) contains the experiment settings, with [datasets.json](../experiments/EXP-001/datasets.json) supplying Task 002 preparation rules. The effective configuration embeds the dataset rules and source-code checksums in Drive's `config.json`.

The initial values are a modest pilot configuration, not optimized or medically validated parameters: two compatibility optimizer steps, five cumulative adapter cycles of 100 optimizer steps each, batch size 1, gradient accumulation 8, sequence length 1,024, LoRA rank 8, and a 25-step checkpoint interval. Each cycle starts from the preceding adapter and explicitly resets its optimizer/scheduler; recovery *within* a cycle restores complete training state. Learning-rate warmup is converted to the current Trainer `warmup_steps` API.

Version count, checkpoint frequency, training/generation limits, qualitative evaluation, final evaluation, retry count, heartbeat interval, and matching-limit policy are configurable. The default final version, V5, is fixed before training rather than selected using holdout results. Disabling final evaluation is recorded as not measured. The compatibility stage is mandatory and must pass before V0/training.

To change persisted settings, choose a **new `EXPERIMENT` directory name** in the notebook and update the repository configuration before launching it. Existing experiment configurations are immutable. Never delete or overwrite old results just to change settings.

## Recovery

After runtime destruction, select/reconnect a GPU runtime and run all cells again. Use the same experiment directory. The notebook reads the saved source revision and fetches that exact GitHub commit. A saved core dependency lock constrains installation; Python/PyTorch changes stop recovery for review. The full installed package name/version list is also recorded, without environment variables or credential-bearing URLs. Colab's supplied CUDA PyTorch is constrained rather than silently replaced.

The controller restores a checksummed state file, using its previous valid backup if needed. RUNNING stages from a lost runtime become INTERRUPTED. It validates artifacts before skipping completed stages. Corrupt completed artifacts block continuation until the original bytes are restored or a new experiment is created; dependent stages are not silently reused after rebuilding their inputs.

Recovery modes are explicit:

- **Completed stage:** validate artifacts and skip it.
- **Interrupted training cycle:** select the latest checksummed, fully published checkpoint for the same configuration, version, and core library environment. Restore adapter, optimizer, scheduler, RNG, scaler where required, and Trainer state. Ignore incomplete/corrupt publications and try an earlier valid checkpoint.
- **No complete checkpoint:** restart that cycle from its preceding version's adapter, or initialize a fresh adapter for V1. An adapter alone is not exact mid-cycle recovery.
- **Interrupted compatibility probe:** restart its two-step test cleanly to collect fresh gradient/update evidence.
- **Interrupted evaluation:** reuse individually checksummed question responses for the same model/version/configuration; regenerate absent or damaged cache entries.
- **Interrupted inspection/preparation/reporting:** restart the stage. Incomplete attempts cannot count as completed stages, and original datasets remain untouched.

Checkpoints are saved locally by Trainer, then copied to unique partial Drive directories. A checksummed `READY.json` marker is written last and validated before publication. Older persistent checkpoints remain intact; only ephemeral local Trainer checkpoints are rotated. Partial directories and failed attempts are preserved for investigation. Drive rename/fsync semantics cannot guarantee durability during every remote-storage failure; read-back validation is required on recovery. Do not run two notebooks against the same experiment directory concurrently.

GPU changes are logged and can change numerical results or memory requirements. The runner does not promise bitwise identical recovery across hardware. Original model contents are not repeatedly hashed: configuration/tokenizer metadata and weight sizes/timestamps are recorded and rechecked, so keep the original Drive model immutable.

## Evaluation and reporting

V0 and V1–V5 use the same fixed objective validation selection. Task 002 final-test questions are reserved until all cycles finish. Retention and qualitative pools are further separated by group into monitoring and final holdout subsets when enough independent groups exist. Missing categories remain unavailable; counts are not fabricated.

The final stage loads the untouched V0 base and the preselected final adapter, evaluating both on the same independent holdout. Accuracy, correct/incorrect/unparseable responses, paired improvements/regressions, generation time, and GPU memory are recorded. Training and fixed-subset response-token validation losses are reported separately. Overlength examples are excluded with reasons; contexts and reference answers are never silently truncated for training or evaluation. Explanatory or ambiguous objective responses fail strict parsing rather than receiving guessed credit.

General retention changes can flag possible catastrophic forgetting. MMLU is currently absent, so broad capability preservation remains unverified. No benchmark download is implemented. Clinical correctness, historical answer currency, data licensing, and semantic/pretraining contamination require independent review. Open-ended answers are saved for human comparison without an automatic medical correctness score.

## Storage and implementation

```text
BavaVitaLab/experiments/EXP-001-runtime006/
    config.json
    dependency-lock.json
    state.json                 Checksummed envelope
    state.backup.json
    status.txt
    datasets/                  Prepared attempts and frozen evaluation plan
    checkpoints/               Full, versioned training checkpoints
    adapters/                  compatibility/, V1/, ..., V5/
    evaluation/                monitoring/ and final/ responses and summaries
    logs/                      Bootstrap/events, environments, diagnostics
    logs/memory/               Per-attempt JSONL phase records
    reports/report.html
    reports/report.json
```

All generated research artifacts remain beneath the ignored research root. Status updates after stages, checkpoints/progress, errors, resume, and completion, plus every three hours during execution. Percent completion counts stages rather than GPU work; Trainer's notebook progress bar supplies step progress and estimated remaining time. Stale status means inspect the Colab runtime; it does not explain the failure. There are no external notification services.

The controller in `src/experiments/` has no model dependency. `src/runtime/` handles setup, `src/training/` handles local Gemma 4/QLoRA and checkpoints, `src/datasets/` remains the Task 002 implementation, `src/evaluation/` handles selection/scoring, and `src/reporting/` builds escaped, self-contained HTML. The current backend is text-only; it does not fine-tune or evaluate image/audio capabilities.

The candidate stack follows the saved Gemma 4 architecture and [Transformers Gemma 4 support](https://huggingface.co/docs/transformers/model_doc/gemma4), [PEFT quantized training](https://huggingface.co/docs/peft/developer_guides/quantization), and [Trainer checkpoint behavior](https://huggingface.co/docs/transformers/main_classes/trainer). Compatibility of the complete stack, multimodal PEFT wrapper, quantized backward kernels, chat-template masking, and actual GPU memory remains unverified until the notebook probe runs. Unsupported APIs, OOM, missing weights, and non-finite updates stop with diagnostics; no base-model substitution is performed.

CPU-only development validation:

```powershell
python -m unittest discover -s tests -v
# Optional tensor and adapter checks with an existing PyTorch/PEFT environment
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_qlora.py
```
