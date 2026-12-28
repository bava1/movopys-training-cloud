# Agent instructions

- Current project: Movopys Training Cloud (`movopys-training-cloud`), the Ukrainian Literary LLM Fine-Tuning Laboratory within Movopys. Focus on Ukrainian literary language and AI-assisted creative writing.
- Preserve BavaVita medical experiments and audits as historical assets, not default Movopys specifications.
- Use separate `MovopysTrainingCloud` persistent storage and new `MOV-*` experiment identifiers. Never reuse BavaVita data or results implicitly.
- Write agent-facing technical documentation in English. Keep implementation and documentation concise; minimize unnecessary AI token consumption.
- Follow the agreed experiment specification. Do not expand scope without user approval or introduce unnecessary infrastructure.
- Keep reusable research logic separate from model-specific components and platform operations. Reuse established libraries where appropriate.
- Preserve existing user files, experiment history, and results. Never overwrite original model weights.
- Keep training, validation, and final test data separate. Prevent leakage, including duplicate or related samples crossing splits.
- Evaluate before and after training. Detect regressions and catastrophic forgetting; decreasing training loss alone does not prove improvement.
- Record dependency versions, configurations, seeds, and experiment results.
- Never commit credentials, private datasets, or model weights.
- Do not start cloud GPU sessions or paid services without explicit authorization.
- Do not install heavy dependencies, download large models, execute training, or perform long-running tests without approval. Lightweight targeted checks are allowed.
- Provide commands for manual execution when necessary.
- Git commits, tags, and pushes are performed by the user.

- End each completed work cycle with a suggested Git commit title. The user creates commits manually.
- Inspect local files and manifests first. Search external catalogs or request Hub metadata only within a requested research task. Treat downloads, installation, and execution as distinct actions within the authorized scope.
- Preserve Drive mounting before persistent input access, offline model/data loading, experiment settings, checkpoints, and recovery when editing Colab notebooks. Update the launch guide and run the local notebook regression checks.
- Select GPU precision from the assigned device through shared Python code. Record the effective profile per session. Validate fresh starts and checkpoint handoffs separately on real hardware before claiming support.
