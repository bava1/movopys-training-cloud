# EXP-001 dataset design and local inspection

Status: Task 002 tooling implemented; full preparation and medical validation not run. No training or inference has been executed. The broader experiment specification remains pending.

## Confirmed local findings

Inventory: `BavaVitaLab/results/task002/dataset_inventory.json` (ignored, machine-readable). Sizes below exclude nested `.git` internals and include dataset readmes, licenses, and other files. Original files were read only; model storage was not accessed by dataset inspection.

| Local directory | Files | Bytes | Records / observed format |
|---|---:|---:|---|
| `datasets/raw/MedQuAD` | 11,277 | 36,735,138 | 11,274 XML files, 2 text files, 1 ZIP; total raw QA count unverified |
| `datasets/raw/MedQA` | 3 | 20,311,453 | JSONL: train 10,178; validation 1,272; test 1,273 |
| `datasets/raw/PubMedQA` | 7 | 2,603,745 | PMID-keyed JSON: 1,000 PQA-L records; separate 500-test-ID label mapping |
| `datasets/processed` | 4 | 26,448,813 | Prior MedQuAD extraction 16,407; core candidates 12; related candidates 277; empty parse-error list |

The candidate subset counts agree with the previous processing report. They are not additional independent records and are not configured as extra training sources.

Bounded content inspection sampled 36 XML documents containing 227 QA entries: 64 had missing/empty answers, and 35 valid entries repeated a normalized question within the same sampled file. One inspected XML explicitly says answers were removed to comply with MedlinePlus copyright. The tooling excludes missing answers and does not restore them.

MedQA inspection sampled 200 records from each split (600 total) and PubMedQA inspection sampled 200 records. No schema errors or repeated normalized questions were found within those per-file samples. This does not certify the full datasets. The three prior JSONL samples contained 412 records in total, with 68 repeated normalized questions within files; these are candidate duplicate questions, not confirmed identical question-answer pairs.

Observed fields:

- MedQuAD extraction: `focus`, `question`, `answer`, `question_type`, `source`, `source_url`, `document_id`. XML additionally provides document annotations and question identifiers. Topic filtering can use focus metadata; documents/URLs support grouping.
- MedQA: `question`, `answer`, `options`, `answer_idx`, `meta_info`, `metamap_phrases`. Options are letter-keyed; `meta_info` includes `step1` and `step2&3`, not reliable specialty labels. Filenames supply the local split assignments; upstream revision is unverified.
- PubMedQA: `QUESTION`, `CONTEXTS`, `LABELS`, `MESHES`, `YEAR`, prediction fields, `final_decision`, and `LONG_ANSWER`. MeSH terms provide topic metadata. The test-ID mapping supplies reservation membership; it is not a second question corpus. Separate generated train/dev files are absent.

MedQuAD and PubMedQA local Git revisions were read and recorded in `datasets.json`. The previous MedQuAD extraction procedure and all medical-answer correctness remain unverified. Full XML parsing, corpus-wide deduplication, cross-source leakage checks, and final topic counts have not been executed.

## Proposed roles and selection

- **MedQuAD:** candidate domain training material and document-separated qualitative comparisons. Use the existing full extraction by default; do not merge its diabetes subsets as new examples. License restrictions and historical answer currency need review.
- **MedQA:** candidate domain training from its local train file, official validation retained for validation, primary objective medical tests from its test file. Question-based specialty classification requires review.
- **PubMedQA:** additional scientific comprehension material. Reserve the known 500 test PMIDs before selecting any training data; preserve context. Derive validation only from the remaining eligible non-test groups. No PQA-A/PQA-U data is present.
- **General capability retention:** no MMLU directory is present. Retention output will be empty with a reported shortfall until approved local data is supplied.

Configuration defaults are provisional engineering choices: seed 42, derived validation fraction 0.1, near-question Jaccard threshold 0.85, and a bounded candidate limit of 2,000. Targets follow the requested 50 domain / 50 other medical / 50 retention / 20 qualitative design, with an additional configurable target of 20 PubMedQA scientific questions. These are selection targets, not observed benchmark sizes or approved training hyperparameters. Review them before full preparation.

The domain rules cover type 2 diabetes, insulin resistance, glucose metabolism, endocrinology, complications, related pharmacology, and prevention. Broad diabetes rules also capture other diabetes types; matched records require human review. They remain outside reusable processing logic.

## Missing data and next requirements

Recommended retention source: the [official MMLU project](https://github.com/hendrycks/test), using an explicitly reviewed non-medical subject subset solely for capability retention. Its [evaluation code](https://github.com/hendrycks/test/blob/master/evaluate.py) reads headerless subject test CSVs with question, answer options, and final reference label. The adapter expects six columns: question, options A-D, and the A-D reference. Place authorized local files under `datasets/raw/MMLU/test/<subject>_test.csv` and record their version. Nothing was downloaded.

Before EXP-001 can use a prepared corpus:

1. Agree on the full experiment specification and approve full preparation separately.
2. Review data licensing/access, medical correctness and currency, topic filters, source provenance, and benchmark coverage. Candidate counts do not establish training suitability.
3. Supply the retention data or explicitly accept the missing benchmark; review its subject distribution and sample size.
4. Execute preparation into a new run directory, inspect exclusions/shortfalls/truncation warnings, and validate the outputs. Record actual training and evaluation composition then.
5. Freeze the final evaluation selections and approve baseline metrics, regression/forgetting criteria, resource limits, and later training design. No model evaluation runner is implemented in this task.

See [dataset tool usage and limits](../../docs/DATASETS.md) for commands, formats, and leakage safeguards. The checks cannot establish whether these public datasets occurred in model pretraining.
