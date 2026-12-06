# Cahokia operating contract

- Use Apple Silicon Metal for the campaign. One substantive compute process at a time.
- Start from scratch. All model experiments use exactly 97,536,768 distinct trainable parameters with tied embeddings and a shared recurrent pair.
- Keep corpus, checkpoints, private holdout, and logs under CAHOKIA_HOME outside Git. Review staged paths, actual blobs, and sizes before publishing.
- Preserve the Mac's normal settings and other projects. Use measured memory, swap trend, thermals, and disk to qualify work.
- Complete a real full-size overfit, hybrid optimizer qualification, and fresh-process exact resume before an unattended run. Resume only from a validated update boundary and charge lost work to the original campaign ledger.
- Publish code and sanitized evidence. Keep credentials, corpus text, answers, and weights local.

For a managed training run, use `uv run cahokia status RUN` to check the attempt and `uv run cahokia run-report RUN` to see the published update. `uv run cahokia pause RUN` requests a pause at an optimizer boundary. Wait for `worker_lock_held` to become false. If the run paused because of power, memory, thermals, or disk, check that the condition cleared before using `uv run cahokia resume RUN`. The worker verifies the model, optimizer, and recorded corpus prefix at startup. See [checkpoint recovery](docs/checkpoints.md) for retention and milestone pins.

Use `uv run cahokia campaign-report` to read the remaining active-time budget. The ledger includes successful, failed, and interrupted sessions, and its open row updates every 15 seconds. Time between sessions includes planning and machine downtime. Track any separately measured agent or API usage outside the compute ledger.
