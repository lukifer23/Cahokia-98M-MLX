# Checkpoints and milestones

## Cahokia IV

The [Assembly handoff](iv/BUILD.md#current-execution) records an operator pause. Preserve generations 109,545 and 109,494. Neither requires reconstruction. One atomic head names two generations. Recover from the latest valid committed cursor. The [store](../src/cahokia/iv/checkpoint.py) verifies the full model and optimizer and the [journal](../src/cahokia/iv/journal.py) retains any abandoned attempts and differences after re-execution. The [worker](../src/cahokia/iv/worker.py) checks next-work identity, continuation and clocks before stepping. Follow [recovery](iv/BUILD.md#recovery-with-one-durable-cursor) with one exclusive owner.

All earlier weight files and optimizers were [retired](iv/BUILD.md#retirement-and-fresh-inputs). The instructions below document prior custody and cannot restore those tensors.

## Cahokia III.3

The [final handoff](iii/COMPOSITIONAL.md) closes [III.3 operations](iii/OPERATIONS.md#iii3-operations). The [three identities at 49,161](iii/COMPOSITIONAL_TRAINING.md#three-identities-at-49161) distinguish the Binding checkpoint, migrated III.2 origin and independent III.3 fork. Never infer provenance from an update number. Treat prior endpoints and all historical releases as read-only. The ordinary legacy status and resume commands below do not select this lineage.

The [52,307 recovery](iii/OPERATIONS.md#reconstructing-the-52307-checkpoint-suffix) carries two journal identities. The original journal binds scheduled exposure and elapsed validation time. The separate numerical journal authenticates the actual optimizer path used for the recovered state. Both are required to reproduce the evidence. The physical tensor and next-work proofs remain exact at every saved boundary.

## Cahokia II

**Closed.** Preserve the broad [ii22-screen](#ii2-screen-boundary) endpoint, the separate [II.3 readout](#ii3-preservation) and [both II.3b adapters](#ii3b-isolation). No continuation is open.

Run `cahokia-ii` has its own recovery root. Its receipts include the complete ordered corpus digest list, trainer source hashes, module digest, schema, schedule, optimizer rates, mastery count and two data cursors. The numeric event cursor counts new examples beyond the 16 opening records. Reconstruct the next stream using `stream_at(update - mastery_updates)`. Restore checks all tensor names, shapes, dtypes and a SHA-256 of materialized parameter and optimizer leaves. Save after mastery, first restored update, first new event update, periodic boundaries and orderly pauses. The archived run has a local `frozen.json` marker. Preserve its pins and rolling files.

### II.3 preservation

The [read-only audit](qualification.md#ii3-read-only-qualification) ended at ledger 309. A separate decision then bound two identities. `ii-2h` at 76,804 supplies the frozen network and historical optimizer. `ii22-screen` at 77,604 remains the chronological predecessor and the broad latest pointer. All charges and high-water marks survive. No intervening text or events were replayed.

The [screen driver](../scripts/ii23-screen.py) at `2bc8266` authenticated the two complete pins, optimizer counters, tokenizer, corpus parts and model-specific cursors. The adapter uses two new FP32 matrices and its own Adam moments. Under `CAHOKIA_HOME/runs/ii23-screen`, preserve both rolls (480, 512), `pins/ii23-readout`, operator and qualification records, step logs and every review receipt. The final hard link has manifest `d41a56cb8b3db0d9c6ea21d1709c695731113868b427776c596a9f7b2dc88b76` and adapter plus optimizer digest `6298c09d2d5868f8514a3d29a8a92e8b30c63134cb0c7c3d3482870d223fc960`. It depends on the [exact base identity](figures/ii23-screen.json) in its policy. It cannot serve as a standalone model or a broad resume point.

Fresh-process restoration matched step 1 exactly. Step 2 covered the next batch and fresh review processes verified the step 512 endpoint. Both training admissions now reject reuse. Never change a pointer, resubmit a consumed approval, merge the two Adam clocks or infer a global next cursor from the adapter count. Preserve failure evidence and require a new explicit decision for any extension.

### II.1 boundary

Preserve `first-2m` (532), `broad-24h` (64,622) and `ii-pre-refinement` (71,502). The latter is an operator pause. Its private receipt ends with an applied step, a pause request and a complete save. There is no historical timed-exit score. Verify that exact receipt with [the comparator](../scripts/ii-compare.py) and score the pin independently. Retain the II.1 timed review pins as well as two rolling generations. Reserve space before retention and future rotation, including the 2 GiB transient allowance.

The [admission check](../src/cahokia/runtime/ii_refinement.py) accepts a single mixed parent, including its original policy digest, corpus, tokenizer, module, source and ledger identity. [Migration](../src/cahokia/runtime/ii_migration.py) requires three global optimizer steps of 71,502 and the original combined digest. The transformed state must match the authenticated full-size qualification on the same clean commit. Only reader columns 0–30 and matching Adam first and second moments change. A digest over all other bytes includes shapes, dtypes, counters, sign and metadata slices. Historical manifests are immutable. An ordinary II.1 restore requires the complete refined identity and takes no migration path.

Use `uv run --frozen python scripts/ii-state.py --pin ii-pre-refinement` to check both rolling states. Verify status, lock release, ledger, last save, disk, attempted and surviving exposures before any continuation. Match the next stream and depth, both cursors and digest in the worker receipt. A later error requires a managed pause, preservation of the evidence and inspection of the latest verified II.1 state. Never rewind to the parent to undo an unfavorable result. Preserve attempted exposure and all time charges.

The managed command `uv run --frozen cahokia resume cahokia-ii --refinement KEY` requires an authorized key. The [window policy](../src/cahokia/runtime/ii_window.py) subtracts all completed II broad charges after ledger 211, including failures, from cumulative limits of 180, 900, 1,800, 7,200 and 21,600 seconds for `verify`, `a`, `b`, `c` and `d`. It reserves 60 seconds for exit and checks progression. The last key requires a positive [two-hour decision](evaluation.md#ii1-decision-rules-frozen-before-its-first-update). Timing is enforced inside the managed process. A key is not scientific approval. Never run through the previous 48-hour target automatically. Only `continue-ii` changes to [long documents](long-context.md#cahokia-ii-continuation-procedure), outside this authorization.

**Current disposition.** Preserve `ii-2h` at update **76,804** and the [two verified generations](figures/ii-weights-76804.json) at 76,379 and 76,804. Manifest SHA-256 is `378c86c1e254b71ed9c41b82e2eed5a44f2d1b3102d6cb2d3264e1b349d94e08`. Full tensor digest is `ef51087259ba34267821676fc604427b18d64bcf3c77611445d9e5c170b8e038`. Next is Fast text at 298,795,008 with fresh event cursor 61,424. The worker recorded window `c`. Time and ordering alone would admit the next key. **Do not use it.** The [scientific decision](research-report.md#two-hour-decision) failed and no later stage is authorized. The [proposed receipt check](evaluation.md#supplementary-two-hour-audit) is a future source change.

### Compatibility and stage boundaries

At a save, `nice -n 18 uv run --frozen python scripts/ii-state.py` checks the first review and both rolling generations without importing MLX. It verifies file checksums, the tokenizer, corpus **manifests**, bound sources, step counters, cursors and the concatenated tensor digest. Recheck if the pointer changes during inspection. This complements the worker's full shard validation and fresh-process tensor restore. Never treat aggregate gate motion as evidence that another pass helped.

| Change | Recovery rule |
|---|---|
| Documentation, stand-alone CPU summaries or new external review modules | Keep the original receipt and source hashes. Record the evaluator revision separately. |
| Appended broad parts | Re-read and authenticate all parts. Require the original ordered digest prefix, original tokenizer, cursor inside the old registration, identical remaining identity and the normal dual-stream schedule. Record old and new tips in the worker output. Verify the first restored update and covering generation. |
| Modified bound file, even a log statement or evaluator change | Refuse ordinary restore. Use an independent observer where possible. A migration needs a reviewed old/new hash mapping, a diff limited to the declared change and exact before/after state and cursor evidence at a released boundary. The day-one transition below is the sole historical trainer and delta mapping. |
| Changed parser, objective, event schema or architecture | Preserve the original pin, version the protocol, document changed behavior and qualify the transition separately before promotion. Keep prior evidence immutable. |

The [curriculum migration](../src/cahokia/runtime/ii_transition.py) admits only the [specific complete manifest and tensor digest](figures/ii-weights-64622.json) at update 64,622, with 17 mastery steps, text cursor 251,392,000 and event cursor 51,680. It requires the original trainer and delta implementation digests, unchanged corpus registration, all other original bindings and the reviewed replacement hashes. Normal restore still verifies file bytes, schemas and optimizer state. Subsequent generations bind the mixed version, parent manifest and all four additional sources. Read-only inspection recognizes the two legacy pins and the former rolling predecessor by exact manifest. It confers no additional restore authority.

Save after the first restored update and again after the first mixed update. If a check fails, preserve the pin, logs and newest valid generation. Investigate the mismatch before any further resume. Never point a mixed run back at the parent to retry a successful update.

The old II equality check blocked even a valid append. Only the II broad restore permits this one difference. A verified, incompatible II generation now stops recovery before an older registration can be selected. Corrupt or incomplete generations are still skipped during verification. Context has a fixed window inventory and retains exact registration matching. No new data is needed for the current window.

The II worker scores Standard at a timed exit. Unlike the original lineage it does **not** automatically perform the same score on entry. At the review verify the outgoing result against a fresh review of the exact pin before resuming. Compare the 72 documents, 1,024 positions, Standard and pooled loss with the same tokenizer and evaluation files. Do not infer validation parity from a matching tensor digest alone.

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
uv run --frozen cahokia status cahokia-ii
uv run --frozen cahokia run-report cahokia-ii
uv run --frozen cahokia resume cahokia-ii
```

Resume when the run lock has been released. The worker checksums the candidate model and optimizer, checks the parameter schema and the saved corpus prefix, and rebuilds the next data batch from the committed optimizer boundary. It considers earlier verified generations if the newest one fails validation. An appended corpus can extend the run. A removed or changed corpus prefix is rejected.

Graceful pause writes at the next completed update when there is new work. An abrupt process or power loss can require replay after the last successful publication. In the broad run, the first scheduled save moved the recovery boundary from update 261 to update 1,147 after 886 updates. A subsequent graceful pause for qualification published update 1,157. The local compute ledger charges attempted runtime, including work that would have to be replayed. A new CLI process can recover after interruption, and the worker lock prevents another substantive run from using the campaign concurrently.


At natural broad-run milestones, the outgoing worker records Standard loss on the just-published generation before releasing compute. The fresh worker restores that generation and scores it before the next update. The local receipts bind the checkpoint digest, evaluator revision, BF16 precision, context, opaque document IDs, and each window's token hash and target count. A difference greater than 0.000001 nats per target holds training at the saved boundary and records the first divergent document or window. Earlier scheduled pauses may lack an outgoing receipt. A fresh restored observation cannot supply that missing measurement.

The managed stop command records an operator stop and keeps it terminal. When the worker receives SIGINT or SIGTERM, it records the external signal and pauses at the next optimizer boundary. A signal alone does not identify its sender. For older workers the boundary reason `stop` covered both cases. Check the attempt-specific request and corroborate the time of termination against the operating system's shutdown records. An absent or stale request alone cannot establish the cause.

For a corroborated legacy OS shutdown, use `cahokia admit-os-stop RUN --attempt ATTEMPT --evidence 'system event and timestamp'`, then the usual managed resume. Admission records the original status, request and evidence beside the attempt log under the run lock. Resume checks the receipt against the same records. Keep an ambiguous stop terminal.

The tranche exposure report follows the surviving sequence of applied updates. It records the first applied update that touched a tranche and the first published generation on that sequence that covered the update. Checkpoint receipts retain the producing segment and generation name after rotation. In the research export, a restart validation's manifest digest identifies its weights directly. For older observations without a digest, attribution requires a single retained manifest and a single recorded write from the segment that produced the evaluated update, with matching checkpoint provenance. Ambiguous historical weights leave the digest blank.

New Standard restart receipts retain the checkout commit and dirty flag for attribution. At worker startup they also fingerprint the model, configuration, evaluator and training driver files, Python version and MLX version. These inputs must match across the boundary. Documentation and unrelated repository changes can differ. Legacy pairs still require identical evaluator metadata, and a mixed legacy and fingerprinted pair fails closed. Checkpoint, token, document, byte and window checks apply independently.

## II.2 admission design

**Original design before the [completed admission](#ii2-screen-boundary).** The historical [window allowance](../src/cahokia/runtime/ii_window.py) enforces chronology, prior completion and charged seconds. It has no scientific promotion predicate. The historical `c` endpoint satisfies the time prerequisite for `d`. This confers no authority to use it. The supervisor now blocks window D.

Keep the immutable parent at update 76,804. Manifest SHA-256 is `378c86c1e254b71ed9c41b82e2eed5a44f2d1b3102d6cb2d3264e1b349d94e08`, tensor digest `ef51087259ba34267821676fc604427b18d64bcf3c77611445d9e5c170b8e038`. The [individual checksums](qualification.md#two-hour-restore-and-scoring) and token, corpus and source bindings remain authoritative. The proposed candidate requires **no tensor migration**. Preserve all 114 model and 150 optimizer leaves, three steps at 76,804, and all four exposure counts. A new schedule would require its own authenticated schema and cursor validator. Historical validation must stay available. Do not call the decimal migration again.

The proposed launcher required two local, create-once records. The admitted worker verified both under the compute lock.

1. Canonical JSON decision with run, parent manifest, model and optimizer file hashes, state digest, ledger origin, all cursors, ordered corpus and tokenizer digests, bound source and evaluator revisions, protocol and receipt hashes, [aggregate](figures/ii-readout-76804.json) SHA-256 `ba23bd9f02baccca61cdcb417aa6d6d4f5981ddfe690f6aceda40d51d2b3cf93`, failed II.1 and gain outcomes, cache repair qualification, allowed purpose, proposed source set, [schedule and stopping rules](training-plan.md#ii2-qualification-proposal), candidate prefix hash, maximum charged durations and expiry. Qualification of a new recipe is a distinct purpose from scientific promotion of the old one.
2. Explicit operator approval bound to that exact decision digest, duration, run and purpose. Require its independently supplied digest or an authenticated operator signature. A boolean inside the proposed config is insufficient. The later authorization covered only the serialization screen.

Before launch and every resume, verify canonical bytes, all identities and current physical admission. Reject missing, inconsistent, stale, replayed or unsigned approval, changed inputs, failed technical gates, or a request to continue an ineligible recipe. Persist the decision digest in the attempt and every successor. Bind first use to the exact pin and all later uses to the verified latest descendant. Debit all attempts including failures and enforce the smaller remaining time and count inside the worker. The receipt can never grant a fresh allowance on restart. Preserve existing atomic rotation and locks. If a successor has applied a step, pause, authenticate and diagnose it in place. Never overwrite or rewind a parent.

## II.2 screen boundary

**Paused, authorization spent.** Preserve `ii22-screen` at 77,604, `ii-2h` at 76,804, the three earlier II pins, both II rolling generations (76,810 and 77,604) and the frozen original lineage. Never replay the verified proof cycle or run II.1 window D. The screen has no later eligible state.

| Endpoint identity | SHA-256 |
|---|---|
| Complete manifest | `904df7cf64c23e5ae3486af6da3ba882054fb28b2b824b3490b1a680bb57e8e3` |
| Model file | `b6ff54cf96f22778919f1271ff9eb1416f89e4bc0def91fac6b6330466b07c1a` |
| Optimizer file | `2edc57b2705668ef8df735fbf973d43af91d1cb0409bb62a2024da0151b6893c` |
| State metadata | `f5792aaca3788d19734578147c859a74de78ac84f9cc0068c4d9fa62d3dbfb33` |
| Combined tensor digest | `0dcd52b26edbebf781ccf2c480c85cf08f02e8933fb95c434aa561d1759b5932` |

The [launcher](../src/cahokia/runtime/ii22.py) bound commit `4b27881`, the exact parent and file digests, the original decision rules, repair and baseline receipts, the generator prefix, the charged origin and the two caps. The private operator record attests to the conversation authorization and binds the decision digest and expiry. The CLI required its independently passed SHA-256 at each launch. This mechanism checks consistency and replay under the local operator trust model. It provides no independent proof of the operator's identity. The supervisor rechecked admission under exclusive accounting. Keep the original records under `CAHOKIA_HOME/runs/ii-reviews/serialization` and the intermediate inspection receipts under `runs/ii-reviews/ii22`. Historical source authentication requires Git object `1e87709` as well as the bound II.2 files.

Ledger 272 saved 76,805 and 76,809. After full CPU inspection and lock release, ledger 274 restored digest `34fdf5e7b47dddd63b4af835f438f570735f970bad0e4eb2bc3f25117b630234`, with natural cursor 298,811,392 and fresh event cursor 61,440. It continued with Deep text, saved 76,810 and ended at cycle 160, slot 0. The [aggregate](figures/ii-serialization.json) records all four saves and both restores. The independent endpoint loader checked 114 model and 150 optimizer leaves, all three optimizer counters and the tensor digest. There was no reader reinitialization or optimizer reset. The next natural cursor is 301,416,448 and the next fresh event cursor is 63,984. No further schedule is defined.

## II.3b isolation

The [matched run](qualification.md#ii3b-admission) is complete and [did not qualify](research-report.md#ii3b-results). Preserve the private `runs/ii23b` directory, including the operator and task receipts, ordered semantic file, logs, both arms' rolls at steps 480 and 512 and their `pins/readout` hard links. Disposable refers to the control's scientific role. Retain its artifacts. The two adapters were initialized independently from identical values. Each depends on the frozen `ii-2h` pin at 76,804, with calibrated 16-key execution. Neither inherits the earlier II.3 step-512 weights or supersedes the broad 77,604 pointer.

| Arm | Step 512 manifest SHA-256 | Adapter and optimizer digest |
|---|---|---|
| A | `0a2c04982c87dc5693805f167553842675977043601e99ecd12ce0fcd3479c15` | `9427304b2182df64c92faa07ad3330d6881a90c02698c366c55ddbc92c1f3607` |
| B | `2c91eddc04ddb618d7427395fb029014fd4e76b9228e8a59ca4317992ea9b538` | `978956e5d1538f465b0c192d71df934e84f26f6bce6c95d36c94ffe245182352` |

Each arm passed the following historical checks. The shared initial digest was `266970ea8083834c4fdca9b97b5e23fe98db8e874daa2214f1e2d40688d567f3`. Compare endpoint identities with `arms.A.endpoint` and `arms.B.endpoint` in the [authenticated aggregate](figures/ii23b-aggregate.json).

Save step one and record next-batch identity, loss and both clipped gradient norms. In a fresh process check the SHA-256 manifest, complete tensor digest, optimizer step, stored rate, label count, semantic digest, rendering, arm, depth, pointer, source policy, approval and ledger identity. Require exact next-probe parity before applying step two. Publish the covering save at two and save every 32 steps. Keep rolls 480 and 512 and pin 512 by hard link. Reopen and verify them for review. Check the trained state again after scoring.

Any missing or changed prior receipt, intervening ledger row, interruption, guard stop or failed proof closes further admission. Keep the log and last complete state. Do not replay a partial arm, borrow the other arm's budget, substitute a different dataset, or use a historical training command for recovery. Investigate with the ledger and seek a new decision. Neither measurement advances broad or procedural cursors. The older approvals, manifests and `docs/training-plan.md` remain immutable dependencies.
