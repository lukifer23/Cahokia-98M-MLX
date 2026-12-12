# Checkpoints and milestones

## Cahokia II

Run `cahokia-ii` has its own recovery root. Its receipts include the complete ordered corpus digest list, trainer source hashes, module digest, schema, schedule, optimizer rates, mastery count and two data cursors. The numeric event cursor counts new examples beyond the 16 opening records. Reconstruct the next stream using `stream_at(update - mastery_updates)`. Restore checks all tensor names, shapes, dtypes and a SHA-256 of materialized parameter and optimizer leaves. Save after mastery, first restored update, first new event update, periodic boundaries and orderly pauses. The archived run has a local `frozen.json` marker. Preserve its pins and rolling files.

The [first review](progress.md#cahokia-ii-first-review) used the hard-linked `first-2m` milestone at update 532. Keep it for comparison with the 24-hour review. The current broad supervisor skips the original lineage's 1- and 6-hour pauses. Verify the latest generation, lock release and outgoing score at the next pause before pinning it. `resume cahokia-ii` continues the current phase. Only `continue-ii` commits the [change to long documents](long-context.md#cahokia-ii-continuation-procedure). That stage records cumulative optimizer steps and exposure, per-length targets and a hash of the pinned broad manifest.

## Cahokia I and shared infrastructure

The managed worker writes a full recovery generation every 20 active minutes at a completed optimizer-update boundary. It also saves when a graceful pause or stop follows new updates, at a scheduled review boundary, and when the tranche or stage ends. The interval is elapsed time because updates at different depths and context lengths take different amounts of time.

A generation contains model and optimizer SafeTensors, the update and data cursor, schedule and provenance, and a checksum manifest. The writer validates and flushes a temporary generation before publishing it and updating the latest pointer. Recovery verifies the generation and accepts only an unchanged recorded data prefix. Published writes from the broad run have been about 792 MiB each.

## Rolling cleanup

Keep the newest two verified recovery generations per run. Publish the incoming generation before deleting an older verified generation, so disk admission budgets for the temporary third copy. Incomplete and corrupt snapshots stay outside the count of two and pruning leaves them on disk. Include their allocated bytes when investigating unexpected storage pressure. Keep checkpoint data and its source shards under the local campaign directory. The repository excludes weights, optimizer state, shards, private evaluations, and milestones. Git LFS is unnecessary.

## Named milestones

```sh
uv run cahokia run-report broad-first
uv run cahokia pin-checkpoint broad-first first-hour --update UPDATE
```

Pin creates a verified, immutable archive entry outside the rolling directory. It hardlinks the files on the same volume so a recent pin and its source generation share physical storage. Once the rolling entry expires, the milestone remains. Storage admission counts each inode once. Every milestone that remains after rotation uses its own roughly 792 MiB unless it shares an inode with another pin.

The initial broad recovery point at update 261 is already pinned as `first-broad-recovery`. Preserve the first sustained-hour comparison checkpoint, the pre-cooldown continuation point, the final base used for evaluations, and the common SFT point used for branching. Pin after the checkpoint has published and before it ages out. Keep named major milestones deliberately and use a weights-only export for inference handoffs.

## Resume after an interruption

```sh
uv run cahokia status broad-first
uv run cahokia run-report broad-first
uv run cahokia resume broad-first
```

Resume when the run lock has been released. The worker checksums the candidate model and optimizer, checks the parameter schema and the saved corpus prefix, and rebuilds the next data batch from the committed optimizer boundary. It considers earlier verified generations if the newest one fails validation. An appended corpus can extend the run. A removed or changed corpus prefix is rejected.

Graceful pause writes at the next completed update when there is new work. An abrupt process or power loss can require replay after the last successful publication. In the broad run, the first scheduled save moved the recovery boundary from update 261 to update 1,147 after 886 updates. A subsequent graceful pause for qualification published update 1,157. The local compute ledger charges attempted runtime, including work that would have to be replayed. A new CLI process can recover after interruption, and the worker lock prevents another substantive run from using the campaign concurrently.


At natural broad-run milestones, the outgoing worker records Standard loss on the just-published generation before releasing compute. The fresh worker restores that generation and scores it before the next update. The local receipts bind the checkpoint digest, evaluator revision, BF16 precision, context, opaque document IDs, and each window's token hash and target count. A difference greater than 0.000001 nats per target holds training at the saved boundary and records the first divergent document or window. Earlier scheduled pauses may lack an outgoing receipt. A fresh restored observation cannot supply that missing measurement.

The managed stop command records an operator stop and keeps it terminal. When the worker receives SIGINT or SIGTERM, it records the external signal and pauses at the next optimizer boundary. A signal alone does not identify its sender. For older workers the boundary reason `stop` covered both cases. Check the attempt-specific request and corroborate the time of termination against the operating system's shutdown records. An absent or stale request alone cannot establish the cause.

For a corroborated legacy OS shutdown, use `cahokia admit-os-stop RUN --attempt ATTEMPT --evidence 'system event and timestamp'`, then the usual managed resume. Admission records the original status, request and evidence beside the attempt log under the run lock. Resume checks the receipt against the same records. Keep an ambiguous stop terminal.

The tranche exposure report follows the surviving sequence of applied updates. It records the first applied update that touched a tranche and the first published generation on that sequence that covered the update. Checkpoint receipts retain the producing segment and generation name after rotation. In the research export, a restart validation's manifest digest identifies its weights directly. For older observations without a digest, attribution requires a single retained manifest and a single recorded write from the segment that produced the evaluated update, with matching checkpoint provenance. Ambiguous historical weights leave the digest blank.

New Standard restart receipts retain the checkout commit and dirty flag for attribution. At worker startup they also fingerprint the model, configuration, evaluator and training driver files, Python version and MLX version. These inputs must match across the boundary. Documentation and unrelated repository changes can differ. Legacy pairs still require identical evaluator metadata, and a mixed legacy and fingerprinted pair fails closed. Checkpoint, token, document, byte and window checks apply independently.
