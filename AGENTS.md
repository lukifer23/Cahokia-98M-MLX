# Cahokia operating contract

**Active lineage, December 13, 2026.** [Cahokia II](docs/cahokia-ii.md) uses run `cahokia-ii`. The original `broad-first` is frozen at 90,668. Keep its local freeze marker, rolling checkpoints, pins, corpus and ledger. Never resume it as routine recovery or substitute its weights or optimizer.

- Read `uv run --frozen cahokia status cahokia-ii`, `run-report cahokia-ii`, `campaign-report` and `storage --peak-gib 2` before any compute. Do not launch a second worker or run MLX checks alongside an active job.
- One integrated model and training history. No pilot networks, shadow models or extra branches. Use the real trajectory and actual checkpoints. Separate opening repetitions, natural targets, assistant targets and supervised program fields.
- Preserve the [attribution table](docs/research-report.md#cahokia-ii-methods-and-attribution). Credit source methods and describe local adaptations. Our contribution is their integration and measurement. Never present single-run differences as component effects.
- `launch-ii` is for the original initialization only. Use only an authorized managed II.1 window after a verified boundary. Compare state digest, next text and event cursors, stream, depth, first applied update and covering checkpoint. The worker binds source hashes. Avoid editing the active trainer, optimizer, data or model files during training.
- For this run power and thermal readings are telemetry at operator direction. Keep macOS protections intact. Enforce the compute ledger, exclusive lock, memory, disk and recovery limits.

- Use Apple Silicon Metal for the campaign. One substantive compute process at a time.
- Start from scratch with tied embeddings and a shared recurrent pair. Cahokia I requires exactly 97,536,768 distinct trainable parameters. The successor design selects the same count, with sizing flexibility for the target hardware.
- Keep corpus, checkpoints, private holdout, and logs under CAHOKIA_HOME outside Git. Review staged paths, actual blobs, and sizes before publishing.
- The operator raised the project cap to 25 GiB. Keep the 15 GiB system reserve and 2 GiB temporary checkpoint allowance. Preserve the Mac's normal settings and other projects. Use measured memory, swap trend, thermals, and disk to qualify work.
- The full-size opening curriculum and hybrid optimizer ran on the same trajectory. Exact state recovery was verified at update 17. Resume only from a validated update boundary and charge lost work to the original campaign ledger.
- Publish code and sanitized evidence. Keep credentials, corpus text, answers, and weights local.

**II.1 is the active refinement.** The old 48-hour plan was superseded at 71,502. Preserve `first-2m`, `broad-24h`, `ii-pre-refinement`, later II.1 milestones and two verified rolling generations. See [recovery](docs/checkpoints.md#ii1-boundary) and [the review record](docs/progress.md#cahokia-ii1-early-intervention). Keep 20-minute saves, 30-minute validation, the existing locks and all resource guards. Read-only reviewers should leave the worker, source files, ledger and all pins untouched. Use a separate checkout for proposed patches.

For II.1, the supervisor requires `resume cahokia-ii --refinement KEY`. Keys are sequential and charge cumulative time since ledger 211. The current authorization ends at the two-hour review unless the [frozen criteria](docs/evaluation.md#ii1-decision-rules-frozen-before-its-first-update) justify up to six hours total. No automatic extension. Do not repeat the one-time migration, replay a parent, launch a second model or interpret missing outgoing validation on an operator pause as timed parity.

The [mixed curriculum](docs/data.md#mixed-procedural-continuation) starts at fresh event cursor 51,680. Do not substitute a v1 index or edit a manifest. The reset fix and curriculum share one transition. The [one-time migration](docs/checkpoints.md#compatibility-and-stage-boundaries) authenticates the exact 24-hour parent. Later restores require the full new identity. Inspect `ii_curriculum` in the run report after the first mixed update.

Read `ii_health`, `ii_exposure`, `ii_runway` and `recent_by_stream` in the run report. A moving heartbeat alone cannot establish optimizer progress. Inspect a stale progress flag against validation and checkpoint activity. Verify a published save with the CPU-only [state inspector](docs/checkpoints.md#compatibility-and-stage-boundaries). At release follow the [paired review procedure](docs/evaluation.md#released-checkpoint-diagnostics), including outgoing parity. Keep the original development generator unchanged. Check the matched time and program transfer panels at every major review. Publish only allowlisted aggregates. Never publish a raw review file.

For the paired comparison, use one clean evaluator revision on the pre-refinement pin and the timed II.1 endpoint. Verify outgoing parity only where a timed receipt exists. The numeric code is checkpoint-specific. Private prompts, tapes, scores and answers stay local. Never infer paired statistics from marginal counts.

After both primary comparisons, run [clock, reader and gradient diagnostics](docs/evaluation.md#clock-and-return-identification) with exclusive access and ledger accounting. Gradient probes never step the optimizer. The [verified-return stream](docs/data.md#ii1-verified-returns) begins at global event cursor 57,184. Keep the offline availability candidate separate.

Use [the context procedure](docs/long-context.md) to transition only at a released, verified broad endpoint. The transition pins the broad endpoint, changes the stage of this run and preserves the rolling history. Do not enter the context stage for ordinary evaluation.

For a managed training run, use `uv run --frozen cahokia status RUN` to check the attempt and `uv run --frozen cahokia run-report RUN` to see the published update. `uv run --frozen cahokia pause RUN` requests a pause at an optimizer boundary. Wait for `worker_lock_held` to become false. If a resource guard paused a run, check that the condition cleared before resuming with the authorized window for that run. The worker verifies the model, optimizer, and recorded corpus prefix at startup. See [checkpoint recovery](docs/checkpoints.md) for retention and milestone pins.

For an operator or transport pause, establish that the Mac has been released for compute. Check the latest local attempt and verified generation even when the public snapshot shows an older pause. At a scheduled review, check the outgoing validation receipt and pin the milestone before rotation. After resume verify the restored generation, next cursor, scheduled depth, first applied update and next durable save.

Before appending, use `uv run --frozen cahokia extend-mixture --train-ids N --dry-run` with the actual requested count. Preserve the 2 GiB checkpoint allowance and account for a hard-linked pin retaining storage after rotation. Distinguish verified parts on disk from the prefix registered in the worker header. Use the run report to check the first applied update and first covering save as each part is reached. Keep raw receipts local.

Use `uv run --frozen cahokia campaign-report` to read the remaining active-time budget. The ledger includes successful, failed, and interrupted sessions, and its open row updates every 15 seconds. Time between sessions includes planning and machine downtime. Track any separately measured agent or API usage outside the compute ledger.
