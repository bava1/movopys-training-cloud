# Movopys Training Cloud dataset tools

For new Ukrainian literary experiments, use separate `./MovopysTrainingCloud` storage (Colab: `/content/drive/MyDrive/MovopysTrainingCloud`) and a reviewed `MOV-*` dataset configuration. No literary dataset configuration is supplied yet. Record provenance, revisions, licenses, and grouping of related works, excerpts, and translation pairs before preparation. Generic JSONL readers exist; literary/CPT preparation and evaluation policies still need adaptation.

The commands and medical source policies below document the **inherited BavaVita workflow**. They are historical examples, not current Movopys defaults or authorization to prepare medical data. Do not copy EXP-001 settings into the literary experiment. See [components requiring replacement](INHERITED_COMPONENTS.md).

Implemented with the Python standard library; tested on Python 3.11.9. No dependency installation, network access, model access, or notebook is required. Run commands from the repository root.

## Commands

Inspection reads file metadata, counts JSONL lines, loads small JSON objects, and samples content. It does not prepare a training corpus. Choose a new output name on each run:

```powershell
python -m src.datasets inspect --storage-root ./BavaVitaLab --config experiments/EXP-001/datasets.json --output results/task002/inventory-next.json
```

The following full preparation command is provided for manual execution **after separate approval**. It has not been run on the real datasets:

```powershell
python -m src.datasets prepare --storage-root ./BavaVitaLab --config experiments/EXP-001/datasets.json --output datasets/processed/EXP-001/run-001
python -m src.datasets validate --storage-root ./BavaVitaLab --output datasets/processed/EXP-001/run-001
```

For mounted Colab storage, replace `--storage-root ./BavaVitaLab` with `--storage-root /content/drive/MyDrive/BavaVitaLab`. Mounting Drive and starting a runtime are outside these tools. Paths in configurations are relative to the supplied storage root. Existing output files/directories are never overwritten; use new run names.

Lightweight fixture checks:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src/datasets
```

The public functions `inspect_datasets(storage_root, config, output)`, `prepare(storage_root, config, output)`, and `validate_outputs(storage_root, output)` can be imported from `src.datasets` in a future notebook. `config` is a loaded JSON dictionary; `output` is relative to research storage. Preparation is an explicit call, never an import-time operation.

## Inputs and configuration

Adapters support the observed MedQA JSONL, prior MedQuAD JSONL extraction, original MedQuAD XML, PMID-keyed PubMedQA JSON, headerless MMLU CSV, and generic JSONL with `question`, `answer`, optional `options`, `answer_idx`, `context`, `document_id`, and `source_url`.

`sources` selects inputs, adapters, source versions, and known split assignments. To rebuild from MedQuAD XML instead of the earlier extraction, replace its source entry with adapter `medquad_xml` and path `datasets/raw/MedQuAD/**/*.xml`. Do not enable both copies by accident. XML documents containing entities or a DOCTYPE are rejected; removed answers are never reconstructed.

PubMedQA's configured test-ID mapping reserves those PMIDs even though the input file contains both development and test records. Its contexts remain part of every prepared record; `LONG_ANSWER`, labels, MeSH metadata, and other original fields remain in `original`. The long answer is a reference rationale, not extra question context.

MMLU sources require an explicit subject allowlist and retention split. The default allowlist is a proposed non-medical subset. It must be reviewed for the intended capability coverage. Other retention-only datasets can use the generic adapter with `split: retention`.

`topics` contains experiment-specific regular expressions. Matching uses question text and topic metadata, excluding answers. These broad rules identify candidates; they do not prove medical relevance or correctness. Training topic filtering can be disabled or replaced for future domains.

## Separation and quality

1. Validate structure and reference labels. Record malformed or empty records as exclusions.
2. Preserve original content and add separate NFC/whitespace-normalized question and reference views. Do not repair medical wording or infer missing answers.
3. Group records by source document, source URL, identical normalized question, and practical near-duplicate question. Short questions under eight tokens receive exact matching only. Near matching uses token-trigram Jaccard similarity; its threshold and candidate-work limit are configurable. Truncation counts are reported. This bounded lexical method can miss paraphrases or other related samples.
4. Quarantine groups containing contradictory references for otherwise identical prompts. Remove exact content duplicates, recording their retained IDs. Similar wording alone groups records but does not collapse their distinct references or options.
5. Reserve groups in priority order: retention, official test, official validation, unsplit, official train. Exclude lower-priority official split conflicts; never move them to another official split. Keep official MedQA train and validation assignments. Discard unused official test records rather than reusing them for training.
6. Select objective tests primarily from MedQA, with a separate PubMedQA scientific category. Reserve MedQuAD qualitative records and exclude their document siblings from training. Split the remaining eligible unsplit groups into training/validation using the configured seed. Apply the training topic filter to derived training/validation groups.
7. Recompute leakage groups across the prepared outputs before writing. Independent validation rechecks content against originals, split rules, cross-split leakage, counts, and manifest checksums.

All members of a leakage group remain in one output role or are excluded. Target counts are ceilings for sampling, not promises: shortages are reported, and no records are fabricated. Structural validation does not establish medical correctness, full semantic independence, or independence from the model's original pretraining data. A `valid` result means the implemented checks passed within their documented limits.

Final test, retention test, and qualitative outputs must remain outside training and checkpoint selection. Use validation data for intermediate decisions. Changing data or selection configuration requires a new run directory; preserve the frozen evaluation set for the agreed experiment.

## Outputs and safety

Preparation writes `train.jsonl`, `validation.jsonl`, `final_test.jsonl`, `retention_test.jsonl`, `open_questions.jsonl`, `dataset_manifest.json`, and `dataset_report.json` under research storage. Every prepared record includes source identity, original split, file, version, original record, question, options, context, reference, topic matches, group identity, and output role.

The manifest records input sizes/counts/checksums, effective configuration and seed, Python/platform details, standard-library dependency status, implementation checksums, and output counts/checksums. The report records composition, topics, exclusions and reasons, missing data, quota shortages, leakage relations, matching truncations, and recommendations.

The inventory includes exact filesystem sizes and file lists excluding nested `.git` internals, JSONL line counts, JSON container counts, and schema/topic/length/quality samples. XML QA totals and full-corpus duplicate/invalid counts are deliberately unverified in bounded inspection. Sampling takes the first configured number of records and XML files per directory; it is not statistically representative.

If storage is inside a Git worktree, the tools require the whole storage directory to be ignored and reject any tracked/staged files there. They do not alter the Git index. Paths escaping storage and the `models` directory are rejected. Standalone mounted cloud storage does not require Git. Keep credentials and original research data untouched; Git commits, tags, and pushes remain the user's responsibility.
