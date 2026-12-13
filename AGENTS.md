# Cahokia operating contract

**Active lineage, December 12, 2026.** [Cahokia II](docs/cahokia-ii.md) uses run `cahokia-ii`. The original `broad-first` is frozen at 90,668. Keep its local freeze marker, rolling checkpoints, pins, corpus and ledger. Never resume it as routine recovery or substitute its weights or optimizer.

- Read `uv run --frozen cahokia status cahokia-ii`, `run-report cahokia-ii`, `campaign-report` and `storage --peak-gib 2` before any compute. Do not launch a second worker or run MLX checks alongside an active job.
- One integrated model and training history. No pilot networks, shadow models or extra branches. Use the real trajectory and actual checkpoints. Separate opening repetitions, natural targets, assistant targets and supervised program fields.
- Preserve the [attribution table](docs/research-report.md#cahokia-ii-methods-and-attribution). Credit source methods and describe local adaptations. Our contribution is their integration and measurement. Never present single-run differences as component effects.
- `launch-ii` is for the original initialization only. Use managed `resume cahokia-ii` after a verified boundary. Compare state digest, next text and event cursors, stream, depth, first applied update and covering checkpoint. The worker binds source hashes. Avoid editing the active trainer, optimizer, data or model files during training.
- For this run power and thermal readings are telemetry at operator direction. Keep macOS protections intact. Enforce the compute ledger, exclusive lock, memory, disk and recovery limits.

- Use Apple Silicon Metal for the campaign. One substantive compute process at a time.
- Start from scratch with tied embeddings and a shared recurrent pair. Cahokia I requires exactly 97,536,768 distinct trainable parameters. The successor design selects the same count, with sizing flexibility for the target hardware.
- Keep corpus, checkpoints, private holdout, and logs under CAHOKIA_HOME outside Git. Review staged paths, actual blobs, and sizes before publishing.
- The operator raised the project cap to 25 GiB. Keep the 15 GiB system reserve and 2 GiB temporary checkpoint allowance. Preserve the Mac's normal settings and other projects. Use measured memory, swap trend, thermals, and disk to qualify work.
- The full-size opening curriculum and hybrid optimizer ran on the same trajectory. Exact state recovery was verified at update 17. Resume only from a validated update boundary and charge lost work to the original campaign ledger.
- Publish code and sanitized evidence. Keep credentials, corpus text, answers, and weights local.

The early II review is complete at the retained `first-2m` pin (update 532). The next managed time boundary is 24 cumulative II broad hours. Let the 20-minute saves and 30-minute evaluations run within the same worker.

At the 24-hour exit, verify the actual final save and outgoing Standard record before pinning `broad-24h`. Check both language and per-family event counts with `--verify-outgoing --language --events 32`. Include the frozen [program transfer panel](docs/evaluation.md#matched-program-transfer) on both pins. Keep the same clean evaluator revision across the comparison. The training generator, objective and holdout remain unchanged.

Read `ii_health`, `ii_exposure`, `ii_runway` and `recent_by_stream` in the run report. A moving heartbeat alone cannot establish optimizer progress. Inspect a stale progress flag against validation and checkpoint activity. Verify a published save with the CPU-only [state inspector](docs/checkpoints.md#compatibility-and-stage-boundaries). At release follow the [paired review procedure](docs/evaluation.md#released-checkpoint-diagnostics), including outgoing parity. Keep the proposed curriculum and strict parser isolated until a versioned transition is qualified. Publish only allowlisted aggregates. Never publish a raw review file.

Use [the context procedure](docs/long-context.md) to transition only at a released, verified broad endpoint. The transition pins the broad endpoint, changes the stage of this run and preserves the rolling history. Do not enter the context stage for ordinary evaluation.

For a managed training run, use `uv run --frozen cahokia status RUN` to check the attempt and `uv run --frozen cahokia run-report RUN` to see the published update. `uv run --frozen cahokia pause RUN` requests a pause at an optimizer boundary. Wait for `worker_lock_held` to become false. If a resource guard paused a run, check that the condition cleared before using `uv run --frozen cahokia resume RUN`. The worker verifies the model, optimizer, and recorded corpus prefix at startup. See [checkpoint recovery](docs/checkpoints.md) for retention and milestone pins.

For an operator or transport pause, establish that the Mac has been released for compute. Check the latest local attempt and verified generation even when the public snapshot shows an older pause. At a scheduled review, check the outgoing validation receipt and pin the milestone before rotation. After resume verify the restored generation, next cursor, scheduled depth, first applied update and next durable save.

Before appending, use `uv run --frozen cahokia extend-mixture --train-ids N --dry-run` with the actual requested count. Preserve the 2 GiB checkpoint allowance and account for a hard-linked pin retaining storage after rotation. Distinguish verified parts on disk from the prefix registered in the worker header. Use the run report to check the first applied update and first covering save as each part is reached. Keep raw receipts local.

Use `uv run --frozen cahokia campaign-report` to read the remaining active-time budget. The ledger includes successful, failed, and interrupted sessions, and its open row updates every 15 seconds. Time between sessions includes planning and machine downtime. Track any separately measured agent or API usage outside the compute ledger.
