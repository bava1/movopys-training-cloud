# <Experiment identifier> — <Title>

- **Project:** Movopys Training Cloud — Ukrainian Literary LLM Fine-Tuning Laboratory
- **Identifier:** <new MOV-* identifier; do not reuse inherited EXP-001 identifiers>
- **Status:** <planned / running / completed / paused>
- **Date:** <YYYY-MM-DD; include run dates as needed>

Use `Not run` for missing results and `Not applicable` where appropriate. Preserve earlier run records when adding new runs. Never include credentials or private samples.

## Research objective

<Question to answer and scope.>

Specify one Ukrainian literary task: generation, editing/style, dialogue, correction of Russianisms, or translation. State the method (CPT, SFT, LoRA/QLoRA) and verify backend support separately.

## Research hypothesis

<Testable prediction and expected measurable change.>

## Base model

<Model identifier, exact revision, access/license requirements, and original weight location.>

## Dataset sources

<Sources, versions/revisions, provenance, licenses, access restrictions, and external storage references.>

## Training and evaluation data

<Preparation steps, filtering, split sizes and identifiers, split seed, leakage checks, and any grouping rules. Keep training, validation, and final test sets separate. Explain how the final test set is held out from tuning.>

## Success criteria

<Predefined metrics, baseline comparisons, minimum improvements, regression limits, and checkpoint selection criteria.>

Include Ukrainian naturalness, literary/style quality, meaning preservation where applicable, a human review rubric, and retained-capability checks. Group related works, excerpts, and translation pairs across splits.

## Baseline results

<Evaluation protocol, metrics, evaluation configuration, and results for the unchanged base model. Mark unexecuted evaluations as Not run.>

## Training method and parameters

<Method, effective configuration path, parameters, seeds, exact dependency versions or environment manifest, code revision, and execution commands. Leave unspecified choices pending agreement.>

## Execution environment

<Platform, runtime, operating system, accelerator, memory, relevant software versions, and manual setup steps.>

## Resource usage

<Wall-clock duration, accelerator time, peak memory, storage, and cost if available.>

## Intermediate results

<Per-run/checkpoint validation metrics, observations, selection decisions, and persistent checkpoint/adapter references. Keep historical results.>

## Regression analysis

<Comparison against baseline, retained-capability checks, catastrophic forgetting assessment, tradeoffs, and threshold violations.>

## Final results

<Selected checkpoint, held-out test protocol and metrics, comparison with baseline, uncertainty where measurable, and external artifact/report references.>

## Limitations

<Data coverage, evaluation uncertainty, reproducibility constraints, and applicability limits.>

## Adapter handoff to Movopys

<Drive artifact location, base-model/tokenizer revisions, adapter configuration, dependency versions, evaluation record, intended local runtime, and local compatibility results. Mark unverified export or deployment as Not run.>

## Conclusions

<Whether the hypothesis and success criteria were met, supported by measured evidence.>

## Recommendations for the next experiment

<Evidence-based follow-up questions and proposed changes requiring a new specification.>
