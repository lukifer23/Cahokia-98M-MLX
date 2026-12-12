# Cahokia operating contract

**December 11, 2026.** The operator froze `broad-first` at 90,668 and requested project shutdown. Preserve that lineage, its pins, data and ledger. Do not resume it as routine recovery. [Cahokia II](docs/cahokia-ii.md) is a design for one new model. No successor worker has been released. Keep its identity separate and use actual training checkpoints for evaluation.

- Use Apple Silicon Metal for the campaign. One substantive compute process at a time.
- Start from scratch with tied embeddings and a shared recurrent pair. Cahokia I requires exactly 97,536,768 distinct trainable parameters. The successor design selects the same count, with sizing flexibility for the target hardware.
- Keep corpus, checkpoints, private holdout, and logs under CAHOKIA_HOME outside Git. Review staged paths, actual blobs, and sizes before publishing.
- Preserve the Mac's normal settings and other projects. Use measured memory, swap trend, thermals, and disk to qualify work.
- Complete a real full-size overfit, hybrid optimizer qualification, and fresh-process exact resume before an unattended run. Resume only from a validated update boundary and charge lost work to the original campaign ledger.
- Publish code and sanitized evidence. Keep credentials, corpus text, answers, and weights local.

For a managed training run, use `uv run --frozen cahokia status RUN` to check the attempt and `uv run --frozen cahokia run-report RUN` to see the published update. `uv run --frozen cahokia pause RUN` requests a pause at an optimizer boundary. Wait for `worker_lock_held` to become false. If the run paused because of power, memory, thermals, or disk, check that the condition cleared before using `uv run --frozen cahokia resume RUN`. The worker verifies the model, optimizer, and recorded corpus prefix at startup. See [checkpoint recovery](docs/checkpoints.md) for retention and milestone pins.

For an operator or transport pause, establish that the Mac has been released for compute. Check the latest local attempt and verified generation even when the public snapshot shows an older pause. At a scheduled review, check the outgoing validation receipt and pin the milestone before rotation. After resume verify the restored generation, next cursor, scheduled depth, first applied update and next durable save.

Before appending, use `uv run --frozen cahokia extend-mixture --train-ids N --dry-run` with the actual requested count. Preserve the 2 GiB checkpoint allowance and account for a hard-linked pin retaining storage after rotation. Distinguish verified parts on disk from the prefix registered in the worker header. Use the run report to check the first applied update and first covering save as each part is reached. Keep raw receipts local.

Use `uv run --frozen cahokia campaign-report` to read the remaining active-time budget. The ledger includes successful, failed, and interrupted sessions, and its open row updates every 15 seconds. Time between sessions includes planning and machine downtime. Track any separately measured agent or API usage outside the compute ledger.
