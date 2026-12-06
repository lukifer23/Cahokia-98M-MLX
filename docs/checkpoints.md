# Checkpoints and milestones

The managed worker writes a full recovery generation every 20 active minutes at a completed optimizer-update boundary. It also saves when a graceful pause or stop follows new updates, at a scheduled review boundary, and when the tranche or stage ends. The interval is elapsed time because updates at different depths and context lengths take different amounts of time.

A generation contains model and optimizer SafeTensors, the update and data cursor, schedule and provenance, and a checksum manifest. The writer validates and flushes a temporary generation before publishing it and updating the latest pointer. Recovery verifies the generation and accepts only an unchanged recorded data prefix. Published writes from the broad run have been about 792 MiB each.

## Rolling cleanup

Keep the newest two verified recovery generations per run. Publish the incoming generation before deleting an older verified generation, so disk admission budgets for the temporary third copy. Leave incomplete and corrupt snapshots outside the count of two. Keep checkpoint data and its source shards under the local campaign directory. The repository excludes weights, optimizer state, shards, private evaluations, and milestones. Git LFS is unnecessary.

## Named milestones

```sh
uv run cahokia run-report broad-first
uv run cahokia pin-checkpoint broad-first first-hour --update UPDATE
```

Pin creates a verified, immutable archive entry outside the rolling directory. It hardlinks the files on the same volume so a recent pin and its source generation share physical storage. Once the rolling entry expires, the milestone remains. Storage admission counts each inode once. Every milestone that remains after rotation uses its own roughly 792 MiB unless it shares an inode with another pin.

The initial broad recovery point at update 261 is already pinned as `first-broad-recovery`. Preserve the first sustained-hour comparison checkpoint, the pre-cooldown continuation point, the final base used for evaluations, and the common SFT point used for branching. Pin after the checkpoint has published and before it ages out. Keep named major milestones deliberately and use a weights-only export for inference handoffs.
