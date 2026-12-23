# Cahokia III operating procedure

All procedures here are historical. [III.3 retired](COMPOSITIONAL.md) on row 484. No attempt, replay, reconstruction or assessment may restart. Refer to [IV Assembly](../iv/BUILD.md) for current operations. Public reports remain verifiable after the authorized removal of private tensors.

## III.3 operations

Use the [III.3 handoff](COMPOSITIONAL.md) for the new authority, current state, execution and verification. Keep the original campaign home and frozen environment. All earlier instructions below apply to archival reproduction of their own releases.

The command group is `python -m scripts.compositional`. Use the pinned detached checkout with `PYTHONPATH` set to that checkout and its `src`, the original frozen interpreter, and the original campaign home. Never start with an empty replacement home. Keep the reporting checkout separate. See [admission and interrupted work](COMPOSITIONAL.md#recovery) for the exact procedure.

### Portable operation

**Use [native Metal](../../src/cahokia/iii/device.py) for training on both AC and battery.** The [worker entry point](../../scripts/compositional/__main__.py) checks Apple Silicon and Metal availability and selects the GPU before loading the model. A power-source change alone causes no stop, backend switch or new approval. CPU-only public checks have no training authority.

After the AC stop on row 480 the operator explicitly permitted battery operation for the remaining III.3 jobs. The previous executable still requires AC. Preserve its [second numerical recovery](COMPOSITIONAL_TRAINING.md#recovery-of-the-53722-checkpoint-suffix), both rolls and the row 480 guard record. A separate one-use `portable-scope` and `authorize-portable --approve` bind the existing release, ledger prefix, inherited source and limited operational change. Check that the command's registration and source agree with the live handoff before proposing work. The comparison, optimizer, training data, cadence, qualification, deadlines, scientific gates and assessment reserve are unchanged.

The [amendment](../../scripts/compositional/portable.py) records AC and battery honestly. It keeps the existing low-battery stop at 25% off AC, 11 GiB MLX ceiling, repeated memory, swap and thermal checks and storage projection. Sustained training also asks for a managed boundary save at 27% or below off AC. Do not disable OS safeguards.

After any interruption, verify the owner has exited, both locks are free, all charges and intents are reconciled and both rolls verify. Inspect the signed journal beyond the durable head. A fresh normal training decision attempts exact replay first. For a closed guard stop followed by a signed numerical mismatch, use `propose train --seconds 1800` and inspect the separate decision. The interval must match the complete outstanding work from one original ticket. Verify restored tensors and the original next-work proof, original and replay failure identities, work order, counts, rates, depths and clipping. Reject other failures or incomplete records. Start and end must both equal the journal head. No new position is authorized by this decision.

Retain both numerical journals. Keep the original throughput and validation clocks. A linked health observation describes only the weights that actually produced it. Never select between replays by score. Recheck the covering save, rolling pair and independent reload before the next fresh decision. Resume from the verified head only. A signed guard stop during reconstruction preserves all partial records and permits a new decision for the same still-uncovered work after verification.

A command buffer failed during the reconstruction on row 482. The system recorded a GPU reset. The signed failure identifies the discarded buffer. All four completed entries matched their original work and numerical summaries. Neither an intent nor a checkpoint was published. The two verified generations remained 54,315 and 54,316.

The one-use `device-scope` and `authorize-device --approve` amendment recognizes the specific Metal hang and discarded-buffer errors as operational interruptions. It authenticates the previous registration, failure and source restrictions. Inspect the actual system report and signed failure, ensure the old owner is gone, verify the incomplete journal against the original and confirm no outstanding save. Restart in a fresh process with a new decision covering the same complete interval. Other runtime errors require separate diagnosis. Keep every reset and charge, even if a buffer produced no signed row.

### III.3 evidence

The reporting checkout can verify [public aggregates](../figures/README.md#iii3-compositional-generalization) without any model access. For the signed training material run `uv run --frozen python -m scripts.iii_compositional_report material`. Its sorted output should match `docs/figures/iii-compositional-material.json` byte for byte. Use `origin` to check the migrated model at 49,161 and its paired comparisons with Binding, the revised parent, the extension and Deliberation. Use `qualification` for the first 128 applications. Use `recovery` to compare the two journals, the five fixed-state gradient pairs and the early paired development observations. Use `power` to verify the second reconstruction after AC loss and its link to the first one. The independent pre-training check measures the no-gradient forward loss. The published first applied loss comes from the compiled gradient path. Compare each with its counterpart in the frozen history.

With compute idle, the original home and both locks available, add `--private` to reconstruct the aggregate from the signed work schedule, control journals and receipts. The closing verification separately regenerates the training material from source. Never use an aggregate to restore a checkpoint.

### Independent public review

Use a clean checkout at the commit being reviewed. Record `git rev-parse HEAD` and compare it with the [executable history](COMPOSITIONAL.md#recovery). The reporting checkout advances between worker revisions. Each closed report identifies its own source, release and ledger prefix.

Start at the [registered criteria](COMPOSITIONAL_PROTOCOL.md) and [decision implementation](../../scripts/compositional/judgement.py). Compare the [realized data](COMPOSITIONAL_DATA.md#realized-material) with the [supervised fields](../../scripts/compositional/teacher.py). For the interruptions, examine the [restricted scopes](../../scripts/compositional/reconstitution.py), [numerical journals](../../scripts/iii_compositional_recovery.py) and [two loss histories](COMPOSITIONAL_TRAINING.md#physical-reconstruction). The [progress observations](../figures/iii-compositional-progress.json) cover sampled times. The ledger includes unsuccessful tickets as well as successful ones.

The following commands require the frozen Python environment and public checkout only. They validate the registered aggregate digests, cross-check each report and reproduce every byte of the JSON. The tests exercise reporting, figure generation, custody, recovery and rejection of inconsistent evidence.

```sh
uv run --frozen python - <<'PY'
import json
from scripts import iii_compositional_report as report

for stage in report.PUBLISHED:
    record = report.public(stage)
    actual = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = report.FIGURES / f"iii-compositional-{stage}.json"
    if path.read_bytes() != actual.encode():
        raise SystemExit(f"Report differs from {path}")
    print(stage, record["identity"])
PY
uv run --frozen python -m unittest \
  tests.iii.test_compositional_report tests.iii.test_compositional_figures \
  tests.iii.test_compositional_progress tests.iii.test_compositional_storage \
  tests.iii.test_compositional_recovery tests.iii.test_compositional_paper
```

These checks establish internal consistency. Independent confirmation of the gradients, parameter states, work identities and original model outputs requires the private campaign on the training machine with both locks free. Keep it out of public review checkouts. The small development screens reuse linked questions. Only the prespecified endpoint tests can support a transfer claim.

### III.3 rolling generations and storage

To verify the [closed inventories](../figures/iii-compositional-storage.json) use `uv run --frozen python -m scripts.iii_compositional_report storage`. Each observation reconciles two complete rolling generations against the publication chain, the historical control, storage by unique inode and the original job's minimum measured free space. The incoming fork is linked to the original migrated tensor files. The review worker pins the final checkpoint before native assessment. A reading taken at training closure can therefore precede the endpoint link.

With both locks free the reporting checkout can record a new inventory using `python -m scripts.iii_compositional_storage --live`. This performs an independent hash check on the published tensors. Keep its output private. The measured allocated space can change with time, rotation and subsequent evidence. To reproduce the dated series use `python -m scripts.iii_compositional_storage --saved` followed by the original closed inventories in order. The private files must be aggregate inventory records, never checkpoint manifests or raw receipts.

### Dated III.3 observations

Use `uv run --frozen python -m scripts.iii_compositional_report progress` to verify the [observations](../figures/iii-compositional-progress.json) published during training. These are dated readings. The powered worker, published checkpoints, applied journal and ledger determine the live state.

For a private observation capture one JSON response from `python -m scripts.compositional status` in the registered checkout while the worker reports `training`. Retain the original file outside Git. From the reporting checkout use `python -m scripts.iii_compositional_progress --saved` followed by the chronological status file paths to reproduce the public series. The reader checks the worker signature, locks, ledger, exact schedule, remaining authority and the distinction between applied and durable work. It checks continuity of the decision and clock within each ticket, forward progress at rotations, the closed charge before the first resumed ticket and separation of successive processes. It reports the most recent completed block at that instant. A null rate means the first block was still incomplete.

After an operation closes, the private training replay requires a matching journal digest and the same recorded step for every observation through the selected milestone. The public check compares each new durable generation and timing block with the settled report. No observation is used to select a model or authorize another step.

### Recovering a guard stop

Read the [stop observations](COMPOSITIONAL_TRAINING.md#guard-stop-after-52688) alongside the private journal. An update may have reached the journal between the last status display and an exception. With both locks free inspect the ledger, failure record, process identity, available storage, both generations and outstanding serialization intents. Keep every charge and retained sample. Restore only after the fault has cleared, including a check for continuing swap growth or other machine pressure.

A failed ledger row with a signed failure has already closed. The next proposal for normal training uses `propose train` with a fresh decision. The `--recover` flag is for an abandoned open ledger row. A signed pending publication would require `repair` first. Never infer either state just from a stale heartbeat. During reconstruction the display can remain at `restored` until the next save. Never start a replacement while a process or either lock is still active.

For ordinary replay the worker restores the last complete state. It recomputes each recorded update with the same work, stream, depth and learning-rate fraction. It checks exposure, losses, gradient groups, norm and clipping exactly. The existing application times and periodic-review clock remain in force. A reconstructed save at the original journal head must carry its original digest. Only later applications extend the trajectory. A second interruption before that save preserves the same suffix.

During a job the reporting checkout can reproduce the observations from archived files with `--saved`. It retains the published stop records. With compute idle, add `--stopped 471 472 476 478` to reconstruct the stops from private failures, restorations, journals and publications. This also verifies the third health screen and its original controls. The signed end of each application journal must agree with the next decision and the subsequent reconstructed save. See the [progress checks](../../scripts/iii_compositional_progress.py) and [training replay](../../scripts/iii_compositional_report.py).

### Reconstructing the 52,307 checkpoint suffix

[The two strict replay failures](COMPOSITIONAL_TRAINING.md#exact-replay-investigation) require a separate decision. No later tensors exist from row 471. The first [operational amendment](../../scripts/compositional/reconstitution.py) authenticates all four failures, the closed 474 prefix and the old source. It permits one physical successor of the exact 52,307 state. All original decisions and failed outcomes remain in the ledger. No scientific source, data, evaluation, optimizer, reserve, ceiling or deadline changes.

1. From the clean recovery revision, with the worker absent and both locks free, use `recovery-scope` once at the 474 boundary. Check the original registration, amended source differences, scope, ledger, intact rolls and private schedule. Pass the inspected digest to `authorize-recovery --approve` under the existing delegation. Never change a prior registration.
2. Use `propose train --seconds 1800` only for this physical reconstruction. The plan must show 52,688 for both start and end, a separate work digest over 52,308–52,688 and no new positions. Inspect and approve this distinct decision as usual. Preserve 22,800 seconds for assessment. Both counters stay at their prior values during the operation until the new save verifies.
3. The [native worker](../../scripts/compositional/reexecute.py) uses the production stepper. On one text and four procedural inputs it also computes two gradients without updating, compares every entry and checks the entire model and optimizer digest. The physical journal must reproduce the work identity, exposure, loss counts, stream, depth and schedule exactly. Every loss and gradient difference is classified. Equality requires the original strict check. Keep clipping tied to the actual gradient, and preserve the original health clock and timing blocks.
4. The renewed checkpoint binds the original applied chain and a separate digest over the physical journal, all numerical discrepancies, the tensor identity and the next-work proof. Verify both generations and reload the new one. Retain the checkpoint metadata after rotation. A differing numerical path is an explicit deviation from exact replay. It cannot be described as a bitwise reproduction of the interrupted worker. Count every physical attempt in cost and each scheduled position once in exposure.
5. Only after inspecting this evidence may the next fresh process restore 52,688 and propose new applications through 62,761. Any later interruption uses the ordinary equality gate. During subsequent training the first sustained-pressure warning requests a managed save at a boundary. All original hard guards remain active, including during serialization.

### Power interruption at 54,315

**Spent procedure through row 480.** Row 476 [stopped on AC loss](COMPOSITIONAL_TRAINING.md#power-stop-after-54315). After power returned, row 477 verified both saved generations and the next loss at 53,722. It reproduced the recorded summaries through 53,806. On 53,807 both forward losses were 0.493455171585083. Gradient norm changed from 2.7592451572418213 to 2.7592551708221436. The clip multiplier changed from 0.36241795962763 to 0.362416644380897. The equality gate stopped that attempt after 118.742 seconds. No new application or save was recorded.

* Preserve the complete journal, the 52,689 and 53,722 rolls until normal rotation, the failed attempt and the prior recovery. Keep AC connected. Verify the 477 ledger prefix and both locks. The prior executable remains pinned for replay.
* Registration is complete. The `power-scope` inspection covered the exact revision, [bounded interval](../../scripts/compositional/reconstitution.py), predecessor and two failure digests. The `authorize-power --approve` decision is spent. All four changed source files concern operational admission, evidence and replay. The prior five fixed-state gradient comparisons are preserved and are not repeated.
* With native power and resource checks satisfied, inspect `propose train --seconds 1800`. The dedicated reconstruction must specify 54,315 as both start and end, no new scheduled applications and exactly 593 old work identities. Use a fresh job approval. Require the same work, depth, counts, schedule and clipping rule as on row 476. Preserve both sets of numerical observations. Require a covering save, a checked rolling pair and an independent reload before continuing at 54,316.
* If the AC guard interrupts reconstruction before any save, preserve the [failed numerical journal](COMPOSITIONAL_TRAINING.md#interrupted-reconstruction). Match it to the corresponding prefix of row 476 and verify both generations, the unchanged 593-position boundary and absence of any pending publication. When AC is stable, a fresh decision covers the same complete interval from the last durable weights. No partial journal is a restorable model. Never reuse a ticket or choose among reconstructions by loss.
* The guard on this executable stopped on loss of AC and captured its latest sample on failure. The later [portable amendment](#portable-operation) applies prospectively. No trajectory, horizon, material, model, optimizer, scientific test or compute reserve changed.

## Running III.2

**Deliberation closed on row 465 at 11:10:37 UTC on December 18, 2026.** [Final results](DELIBERATION_RESULTS.md) failed advancement. All twelve tickets are spent. No job is pending. Do not propose, register or resume. The commands below describe the completed procedure for custody and reproduction.

For status use a clean detached checkout of the registered source, the frozen Python environment and the original campaign home. Prevent imports from any other checkout. During compute use only `python -m scripts.deliberation status`. Its latest job, heartbeat, applied and durable updates are observational. Do not start a second process on a busy host.

The [registered source and schedule](DELIBERATION_DATA.md) are fixed to `298bbff278a5c3d46d45ad2fb93d0d6529102e16`. With both locks free, `python -m scripts.deliberation inspect` verifies the archived head. Check that the ledger ends at 465 with no uncovered journal suffix or incomplete publication. Each completed ticket used an individually inspected decision bound to its scope, source, exposure, prior evidence, budget and storage. The [protocol](DELIBERATION_PROTOCOL.md) records the original instructions.

The existing repair mechanisms distinguish a missing final receipt (`settle`), an abandoned open charge (`propose JOB --recover` after checking worker absence and locks) and an unfinished signed publication (`repair` first). A bounded close or managed pause needs no abandoned-row recovery. Keep every original generation and journal. Never roll back, replay spent approvals or issue a new window for the same trajectory.

### Reproducing Deliberation milestones

Use a separate reporting checkout. The public path uses only aggregate inputs. The private mode takes both locks, verifies the prior sources and complete ledger, checks the migration pin and journal, and reconstructs each selected report. Never run it during a live job.

```sh
set -e
set -o pipefail
for name in preparation baseline migration qualification segment training review result
do
  uv run --frozen python -m scripts.iii_deliberation_report "$name" | cmp - "docs/figures/iii-deliberation-$name.json"
done
for milestone in segment training
do
  for kind in storage telemetry
  do
    uv run --frozen python -m scripts.iii_deliberation_resources "$milestone" "$kind" | cmp - "docs/figures/iii-deliberation-$milestone-$kind.json"
  done
done
uv run --frozen python -m scripts.iii_deliberation_resources result storage | cmp - docs/figures/iii-deliberation-result-storage.json
uv run --frozen python -m unittest tests.iii.test_deliberation_report tests.iii.test_deliberation_training tests.iii.test_deliberation_review tests.iii.test_deliberation_result tests.iii.test_paper
```

Add `--private` after the report name for idle reconstruction. These commands have no admission or inference path. They use the original records without changing earlier scoring thresholds. The [read-only baseline](DELIBERATION_BASELINE.md), [input audit](DELIBERATION_DATA.md) and [native checks](PERFORMANCE.md#deliberation-migration-and-qualification) have separate scopes.

The [terminal replay](../../scripts/iii_deliberation_result.py) checks the budget, individual decisions, verified model and optimizer, historical grades, diagnostic comparisons and independent outcomes. It reconstructs the matched contrasts from the private observations when given `--private`. Public replay uses signed counts and compact distributions of paired changes. It cannot reconstruct private calls from aggregates.

Reconstruct telemetry with `--saved FILE` on the telemetry command, using the private sequence of worker objects archived from status. It joins every retained reading to the journal, exact save and last complete block. Storage is a point-in-time observation. `--live` on the storage command requires idle compute and a matching current head. It hashes large same-size peers. Later rotations and changes in volume free space cannot reproduce an earlier filesystem. Public replay checks the stored totals, reserves, source and origin pins and, at 30%, the milestone pin.

## Deliberation transition

**Binding closed early at 49,161 on row 453. Do not resume it.** The previous inspector still knows how to schedule a subsequent ticket. Its output cannot grant approval. Follow [Deliberation](DELIBERATION.md) for the separately authorized successor. Preserve all three historical sources and every charged attempt.

From the reporting checkout, reproduce the closed aggregates with the frozen interpreter.

```sh
set -eu -o pipefail
for kind in training telemetry storage
do
  uv run --frozen python -m "scripts.iii_binding_${kind}" | cmp - "docs/figures/iii-binding-${kind}.json"
done
uv run --frozen python -m scripts.iii_binding_performance
```

With compute idle, add `--private` to the training command for full journal and receipt verification. Use `--saved FILE` for the private archived worker observations. The storage command with `--private` measures the live campaign and may differ after the snapshot.

## Binding and State Correction

**Historical operating record only.** The operator delegated the remaining decisions for the existing [registration](BINDING.md) `78dfe819451a2ca2834821a19dd1e64673b2a1ba6855cf3c68be597ece330b08`. Qualification finished on row 452. Row 453 began training toward 52,783. The original deadline is December 18, 2026 at 20:38:08 UTC. Rows 450–452 spent 207.446 of 64,800 seconds. All three approvals are spent. Never draft, register or seal this run again.

Use the clean scientific checkout below with the original campaign home and frozen environment. Keep the historical extension checkout at `add5cad` and publish from a separate worktree. With the scientific checkout as the working directory, check custody before doing any work.

```sh
set -e -o pipefail
test "$(git rev-parse HEAD)" = 6301d70e3b98a71d5720a262a67c143e8572dc4e
test -z "$(git status --porcelain --untracked-files=all)"
export PYTHONPATH="$PWD:$PWD/src"
date -u
pmset -g batt
cahokia campaign-report
python -m scripts.binding status
```

Use only status during active computation. With no worker, both locks free and no open row, run `python -m scripts.binding inspect`. Reconcile applied and durable work with the closed ledger and the latest ticket. The 40,804 pause and 40,847 qualification are historical prefixes. Neither is a recovery target for newer work. The 40,847 checkpoint predicts text index 11,340 at depth two, fraction one, loss 3.02105712890625. Each new ticket must reproduce its own saved proof.

From the **reporting checkout**, check both historical aggregates. Private replay requires an idle machine. Use the reporting module path and the same frozen environment.

```sh
set -e -o pipefail
export PYTHONPATH="$PWD:$PWD/src"
for item in report:pause qualification:qualification
do
    uv run --frozen python -m "scripts.iii_binding_${item%:*}" | cmp - "docs/figures/iii-binding-${item#*:}.json"
    uv run --frozen python -m "scripts.iii_binding_${item%:*}" --private | cmp - "docs/figures/iii-binding-${item#*:}.json"
done
```

The remaining commands describe the original registration for recovery and reproduction. They do not authorize further Binding segments.

Use the job named by the verified inspection. Each proposal binds the current ledger, authorized window, material, exact applied and durable positions, expected segment, references, storage and preceding evidence. Inspect the stored plan and verify its digest before each approval. Recheck AC immediately before execution.

```sh
python -m scripts.binding propose "$JOB"
pmset -g batt
caffeinate -i python -m scripts.binding run --approve "$DECISION"
```

Seal restores the parent, exercises interrupted checkpoint publication on links to the real pair, verifies the complete material and creates the independent origin. Qualification covers the first 64 applications. Training ends each slice at 52,783, 64,783 or 76,369. An earlier bounded closure requires a fresh proposal. The native review fixes the endpoint. Both probe jobs use the same frozen contrasts, documents, roles and depths. Verify regenerates the material and independently replays the decision. See [release enforcement](../../scripts/binding/release.py) for caps and reserves. An optional smaller `--seconds` must still cover restoration and closure. No ticket can advance to composition.

For a real interruption, verify worker absence, both locks, heartbeat, available disk, power, ledger and journal. Use `--recover` on the fresh proposal only for an abandoned open row. Retain the witness and the extra heartbeat charge. A closed failure needs diagnosis and a new ordinary decision. If the signed checkpoint intent outlived its worker, propose `repair` first. The supervisor verifies the pending state against the original ticket and replays the journal in a temporary linked tree before changing the pointer. An uncovered suffix is replayed exactly against its original scientific fields before recording new work. If a completed ledger receipt lost only its final publication, `python -m scripts.binding settle` finishes that publication from the sealed measurement. Never change a journal, delete a roll or reuse a spent decision.

### Historical storage change

On December 17 the operator retired the early Cahokia I qualification files and separate qualification dataset, snapshots at 261, 4,767, 10,629, 85,513 and 86,267, and two exports at 1,157. Together these accounted for 9,010,814,976 bytes of project storage. The removed files are unavailable for local replay. Private inventories remain. Checksums verified for the 15 remaining I and II generation directories. The shared corpus and III histories were preserved.

## Extension closure and replay

The elementary continuation on lineage `67ff2e60c64606fe1f0e3e22b840c9ffdad4f2aad67224674dd0b0eefc8a1f4b` closed on review row 449. **All approvals are spent.** The original UTC start was 2026-12-17 01:12:16 (epoch 1797469936), with deadline 19:12:16. Window `9b8c33af3b0fe1be6763bd97978c8e36fb9afd68ab79aef68972d3df67973cc5` covered 57,600 charged seconds within those 18 elapsed hours. The [history](PROGRESS.md#extended-elementary-training) and [accounting](PERFORMANCE.md#elementary-extension-on-metal) record actual use. A positive residual clock after closure grants no work.

Keep the original scientific worktree clean and pinned. In **that checkout**, verify the source and idle state with the original campaign home. The registered prefix requires its own revision. Do not switch a live worker to the publication revision.

```sh
set -e -o pipefail
test "$(git rev-parse HEAD)" = add5cad92ab26a605c548daa92d916fbb2bb8220
test -z "$(git status --porcelain --untracked-files=all)"
uv run --frozen python -m scripts.retention.extension status
uv run --frozen cahokia campaign-report
```

With no open row and both locks free, run `uv run --frozen python -m scripts.retention.extension inspect` there. The closing report must show review 449, stage one, composition false, no incomplete or uncovered entries and applied equal to durable at 76,369. Both rolls and the hard-linked endpoint must verify. The pinned state includes the following identifiers.

| Object | Identity |
| --- | --- |
| Revised 40,783 parent | `8e11146d6f1d159a5c7eb3b69e0008fc468084b2467fb4045579d18ea5507d14` |
| Roll at 76,281 | `8afb77fa3eafd3d4545a5af849707ab25c6d76a1bd8181da16b6d335dc91b63a` |
| Endpoint at 76,369 | `9732218c5faacb46d799db8714581d724d1b36c92c7fd50ab549098ce0db1c95` |
| Model | `74632ba6234eecfaf4741237a22b3de0d33a0008aa5dcafa47885f20680352c4` |
| Optimizer | `4cddefdaad3a622d931ff58f7a9011c8a8ba0ac8ba6f05d0584a4c9b5cb6f43d` |
| Applied journal chain | `774cf21774483a8b9d0af2385dea3247586d902fe8aace2545d7c47358130ab2` |
| Next unapplied work | `08bf4d1b03a683e98dfd680e45ce7b0214245cb204769e950a940d46e82b2759` |
| Fresh restore proof | `404e739327559e451f1a142079f734369bbfb370dc3258d1c1a99906891590cd` |

The proof at the endpoint evaluates the next stage-one text batch at local index 43,310, depth three and fraction 1. Loss was 3.626315116882324. No 76,370 application was admitted. Preserve the full optimizer and the inherited validation and event clocks. The separate old elementary control remains at `d86e281ddfab4332655e39f3f555f8da8a1072d63625ab2ba32d3960d0a74177`.

Use the **reporting checkout** on published main for the [training replay](#extension-training-evidence) and the following commands. The first two require only the public aggregates. The private command requires the original local evidence and both locks free. It takes the locks, verifies the original prefix and extension through row 449, and recomputes the aggregate from the retained records. It performs no model inference.

```sh
set -e -o pipefail
uv run --frozen python -m scripts.iii_extension_result | cmp - docs/figures/iii-extension-result.json
uv run --frozen python -m scripts.iii_extension_tables
uv run --frozen python -m scripts.iii_extension_result --private | cmp - docs/figures/iii-extension-result.json
```

## Retention endpoint custody

**Closed on row 445.** The [decision](RETENTION_RESULTS.md) recommends the revised trajectory for further elementary training. Every job identity from rows 430–445 is spent. The old elementary model at 40,783 is a separate reference. Neither the original III worker nor the old elementary supervisor may resume this candidate.

With a clean checkout and the original campaign home, use the following read-only commands. Check AC power, the real wall clock, storage and that both locks and all rows are released before the private comparisons. The status clock continues to count down after closure. The spent verification takes precedence over any residual seconds.

```sh
set -e -o pipefail
git status --short --branch
git rev-parse HEAD
date -u
pmset -g batt
uv run --frozen python -m scripts.retention status
uv run --frozen cahokia campaign-report
uv run --frozen python -m scripts.retention storage
uv run --frozen python -m scripts.retention replay
uv run --frozen python -m scripts.retention archive | cmp - docs/figures/iii-confluence-elementary-result.json
uv run --frozen python -m scripts.retention.result --private | cmp - docs/figures/iii-retention-result.json
uv run --frozen python -m scripts.retention.continuation --private | cmp - docs/figures/iii-retention-handoff.json
```

The last two checks require the closed release ledger. The handoff reader verifies both pairs of rolls, the immutable candidate, its prior checkpoint, elapsed validation clock, journal chain, optimizer and model digests, private restoration receipt and every prospective slice. It does not step a model. On a different machine use Git-only replay without the private campaign.

```sh
set -e -o pipefail
uv run --frozen python -m scripts.retention.result | cmp - docs/figures/iii-retention-result.json
uv run --frozen python -m scripts.retention.continuation | cmp - docs/figures/iii-retention-handoff.json
uv run --frozen python -m scripts.retention.review_tables
uv run --frozen python -m scripts.retention.comparison
```

The [immutable endpoint](../figures/iii-retention-handoff.json) is `8e11146d6f1d159a5c7eb3b69e0008fc468084b2467fb4045579d18ea5507d14`, with preceding roll `12c19129b2d09027aff72f82576ccf3d8f69a4e713b19fde58e56e6e1d2999a9`. The original control is `d86e281ddfab4332655e39f3f555f8da8a1072d63625ab2ba32d3960d0a74177`. Keep the signed fork at 28,247 and its shared immutable tensor files. Preserve every historical pin. The [planned boundaries](MASTER_PLAN.md#elementary-work-after-40783) require separate authorization. No decision in this release authorizes another update.

## Extension training evidence

The [training report](EXTENSION_TRAINING.md) covers a fixed durable checkpoint. Its [aggregate](../figures/iii-extension-training.json) separates new applications, including cold calls, from the complete 400-update intervals used for the speed guard. The first such interval begins at 40,648 and includes 136 prior updates. Charges and device peaks refer to closed tickets only. The [reporter](../../scripts/iii_extension_report.py) checks the window and decision chain, aligns every work and procedural exposure digest to row 444, verifies each periodic observation and stops at a published chain digest. It never loads an MLX model or opens the rotating tensors.

Reproduce the page, chart and arithmetic with public files alone.

```sh
set -e -o pipefail
uv run --frozen python -m scripts.iii_extension_report | cmp - docs/figures/iii-extension-training.json
uv run --frozen python -m scripts.iii_extension_training
```

To reproduce from private evidence, run these read-only commands from the reporting revision. Use this fixed cutoff rather than the applied tail. During training keep reporting lightweight, off the pinned worker checkout and limited to completed publications. Reserve complete private replay and tensor inspection for released locks.

```sh
set -e -o pipefail
THROUGH=$(uv run --frozen python -c 'from scripts.iii_extension_report import dev,NAME; print(dev.publication(NAME)["update"])')
uv run --frozen python -m scripts.iii_extension_report --through "$THROUGH" | cmp - docs/figures/iii-extension-training.json
```

## Prepared continuation after row 445

**Archived procedure.** Registration, the three training jobs and the closing review have all been consumed. The original sequence below records this release. Do not issue another proposal. The operator granted the exact release below. Its fixed envelope runs from December 17, 2026 at 01:12:16 UTC to 19:12:16 UTC, with at most 16 cumulative hours drawn from the existing campaign after row 445. The [active progress record](PROGRESS.md#extended-elementary-training) identifies the pinned worker source. Skip drafting and registration for this release. Use only `status` on the extension supervisor while a worker owns the locks. The [separate reporting checkout](#extension-training-evidence) can publish lightweight aggregate observations from already committed records. The [extension supervisor](../../scripts/retention/extension.py) is separate from the closed retention release. Its initial inspection replays the original prefix through 445, all matched decisions, the two pairs of rolls, both immutable endpoints, the realized training order and the [prospective schedule](../figures/iii-retention-handoff.json). Use the same frozen environment and campaign home. Check power and ensure the machine is idle before inspection.

```sh
set -e -o pipefail
git status --short --branch
git rev-parse HEAD
date -u
pmset -g batt
uv run --frozen cahokia campaign-report
uv run --frozen python -m scripts.retention.extension status
uv run --frozen python -m scripts.retention.extension inspect
```

At the earlier handoff, the expected values were `registered=false`, `window=null`, stage one, update 40,783 both applied and durable, and no tail. The [training sequence](MASTER_PLAN.md#elementary-work-after-40783) has 35,586 identities with digest `c4c70c62282ba8475bdaaf5dd645eb412baec4760017660c929915e4eda9c8cb`. The new manager rejects unrelated ledger work after 445. Once registered, retain its exact clean checkout throughout the release. Use the new supervisor for subsequent inspection and status.

### Future authority and commands

The registration commands below are retained for provenance. They were used once under a fresh operator release. The approved envelope is 18 hours elapsed and at most 16 cumulative charged hours from existing campaign balances, with a total contingency of at most 6 GiB over the base if measured need warrants it. No old approval, unused seconds or prepared material authorizes execution. The new clock starts on receipt of that authority. Capture it once, before other work. Keep the resulting private directory and use its original timestamp across process restarts.

```sh
set -e -o pipefail
umask 077
START=$(date -u +%s)
DECISIONS=$(mktemp -d "$HOME/.cahokia-band.XXXXXXXX")
printf '%s\n' "$START" > "$DECISIONS/start"
printf '%s\n' "$DECISIONS"
uv run --frozen python -m scripts.retention.extension draft --start "$START" | tee "$DECISIONS/window.json"
```

Inspect the identity, start, deadline, source, handoff, storage limit, two jobs and stage. If the new authority approves that exact draft, register it once. Registration alone starts no compute.

```sh
approved_digest() {
    uv run --frozen python -c 'import json, sys
from cahokia.iii.artifacts import check
print(check(json.load(sys.stdin))["identity"])' < "$1"
}
WINDOW=$(approved_digest "$DECISIONS/window.json")
uv run --frozen python -m scripts.retention.extension register --start "$(cat "$DECISIONS/start")" --approve "$WINDOW"
```

Obtain one fresh proposal per attempt. Use `train` for the next incomplete slice. Use `review` only after the durable endpoint reaches 76,369. Each proposal derives its start from authenticated work, including any recorded tail. The first three ordinary slice ends are 52,783, 64,783 and 76,369. The default training cap is 18,000 seconds per ticket, with 2,760 seconds reserved. The review cap is 2,700 seconds. Use `--seconds` to lower a cap when warranted. The approval must cover the exact amount.

```sh
PLAN=$(mktemp "$DECISIONS/attempt.XXXXXXXX")
uv run --frozen python -m scripts.retention.extension propose train | tee "$PLAN"
```

Review the exact decision, ledger, checkpoint, next work, start, end, material, schedule hash, time and storage. Check AC again. Only apply the matching decision while it remains valid.

```sh
pmset -g batt
DECISION=$(approved_digest "$PLAN")
caffeinate -i uv run --frozen python -m scripts.retention.extension run --approve "$DECISION"
```

Use `uv run --frozen python -m scripts.retention.extension status` in a second shell for lightweight monitoring. Do not run assessments alongside a worker. At each normal closure inspect again, confirm the journal and head, then obtain the next separate decision. A released lock with one abandoned last row requires `propose train --recover` or `propose review --recover` for the pending operation. Inspect the open-row evidence and heartbeat reserve. The next metered session settles the old charge. Reconstruction must reproduce every recorded scientific field from the last durable generation. A closed failed row needs an ordinary fresh proposal after investigating the cause. Leave both history and any partial final line intact. Investigate a throughput stop or failed authentication before considering any further work.

At 76,369, with both locks released and no uncovered work, obtain a final review decision.

```sh
PLAN=$(mktemp "$DECISIONS/review.XXXXXXXX")
uv run --frozen python -m scripts.retention.extension propose review | tee "$PLAN"
```

Inspect and apply it with the same digest and `caffeinate` commands. Finish with `uv run --frozen python -m scripts.retention.extension inspect`. The review restores and pins the endpoint, evaluates native Standard and the companion criteria, repeats transfer, crossed arithmetic, historical-state, order and clock checks, and preserves the raw records privately. Read the actual gate outcomes and regressions independently. A completed review closes the extension. It cannot change the stage or grant composition eligibility.

## Retained elementary schedule

The [retention review](RETENTION.md) ends at 40,783. A separate read-only preparation job called `runway` is conditional on the complete prospective continuation decision. It requires fresh custody, the original exclusions, all four diagnostic receipts and the unaltered signed checkpoint. It restores the model before computing future identities, checks every generated event and indexes the planned natural batches without taking an optimizer step. The manager retains both prior source transitions. Preparing these batches grants no training authority. Any later release must check the surviving ledger prefix and replay this work from the saved cursor before use.

## Diagnostic receipt checks

Use the [panel reader](../../scripts/retention/panels.py) to validate the two independent [candidate diagnostics](EVALUATION.md#retention-diagnostics-at-40783). Omit `--ledger` to replay from Git alone. Private reconstruction checks the recorded transfer scope, ordered state layouts, derivative identities and restored endpoint. It never generates new model outputs.

```sh
uv run --frozen python -m scripts.retention.panels probe candidate --ledger 438 | cmp - docs/figures/iii-retention-probe-candidate.json
uv run --frozen python -m scripts.retention.panels transfer candidate --ledger 439 | cmp - docs/figures/iii-retention-transfer-candidate.json
uv run --frozen python -m scripts.retention.panels probe elementary --ledger 440 | cmp - docs/figures/iii-retention-probe-elementary.json
uv run --frozen python -m scripts.retention.panels transfer elementary --ledger 441 | cmp - docs/figures/iii-retention-transfer-elementary.json
```

Admission compares the exact disk projection again under the run lock. Saving the first control proposal raised the rounded active ceiling by 1 MiB. That stale proposal was refused before a compute session opened. The reserve for future rotations stayed at 45,951,866,368 bytes. A newly inspected decision with the recomputed storage bound admitted row 440. Keep the rejected plan and never force the earlier identity.

## Retention review replay

Rebuild the [development counts and predicates](RETENTION_REVIEW.md) using the frozen Python environment. The public route reads only Git files. The private command checks the signed review and its references without reopening tensors. The full private checkpoint replay requires both locks.

```sh
uv run --frozen python -m scripts.retention.development | cmp - docs/figures/iii-retention-development.json
uv run --frozen python -m scripts.retention.review_tables
uv run --frozen python -m scripts.retention.development --review 437 | cmp - docs/figures/iii-retention-development.json
```

## Retention training evidence

Run `uv run --frozen python -m scripts.retention.progress` to recompute public checks against the [sealed counts](../figures/iii-retention-material.json). The aggregate names the last **reported** durable update. Check `uv run --frozen python -m scripts.retention status` for the live applied cursor and owner.

Append `--through UPDATE` to the progress command for an exact metadata replay at a previously published save on the campaign Mac. The reader checks the immutable publication chain, matched opening evidence, previous signatures, journal continuity, input identities, event labels and exposure. A running attempt has no closing charge yet. Use `scripts.retention replay` for full tensor checks only after both owners release their locks. Never advance the executable worktree during a live admission.

## Exact reproduction of the first elementary update

The new run starts at the corrected 28,247 pin. Two attempts on rows 432 and 433 restored both incoming proofs and passed the first recorded gradient checks. Both stopped in memory at the stricter, reconstructed control hash. Neither appended an application. Keep their empty journals and failure evidence. The publication for 28,248 survived the control's normal rotation. Its old tensor files did not.

With the optimizer held fixed, [four backward passes](../../scripts/retention/reproducibility.py) on row 434 returned four different gradient digests. Compared with the first pass, 6, 7 and 5 values differed. Every difference involved the embedding, in two rows with within-microbatch token multiplicities of 9 and 30. Maximum absolute difference was 1.1642 × 10⁻¹⁰. All recorded losses, norms, clipping multipliers and group statistics agreed exactly. This is consistent with order-sensitive accumulation. The trace does not identify a specific Metal kernel.

Before observing any changed training batch, [the admission amendment](../../scripts/retention/amendment.py) binds the failure receipts, diagnosis, original code and replacement hashes. The [opening check](../../scripts/retention/opening.py) permits up to 128 native backward evaluations of only this first natural batch. For each complete unaltered gradient, project the native optimizer result on detached state. Accept only the first whose tensor digests reproduce the **exact** historical signed publication, including its original metadata. Recheck the live inputs before the single application and independently verify the actual resulting tensors and next loss against that same publication. No tolerance, per-entry mixing, endpoint selection or optimizer update during projection. All time counts, including mismatches. No change to training data, optimizer, model, later steps, gates or scope. The existing recovery checks on subsequent applications remain strict.

## Matched retention operations

The [registered comparison](RETENTION.md) owns an independent private tree named `elementary-retention-v1` under III runs. The old followup manager has closed. Its ledger history is authenticated with a boundary at row 429. Run status and storage on the original machine with the frozen environment. Replay requires exclusive access. The archive command reproduces the historical elementary report without applying later decisions to the historical manager. It holds the III run lock and checks the entire history under exclusive global access before replay. During the read-only pass the original reader requires the global lock to be idle and checks repeatedly. The wrapper reacquires global ownership and rejects a changed ledger before emitting the original compact JSON. This avoids treating the reader’s own wrapper as a competing worker. The original evaluator and receipts are unchanged.

```sh
git status --short --branch
git rev-parse HEAD
git worktree list
date -u
pmset -g batt
uv run --frozen python -m scripts.retention status
uv run --frozen python -m scripts.retention storage
uv run --frozen cahokia campaign-report
uv run --frozen python -m scripts.retention replay
uv run --frozen python -m scripts.retention archive | cmp - docs/figures/iii-confluence-elementary-result.json
```

The following procedure is retained for historical interpretation. The operation order was `seal`, `fork`, `qualify` with a separate first-cover diagnostic after failures, `train`, `review`, `probe-candidate`, `transfer-candidate`, `probe-control`, `transfer-control`, `contrast-candidate`, `contrast-control`, `runway`, `verify`. All of these are spent. After inspecting the signed proposal, use its full identity once. Keep the temporary decision file outside Git. The following shell function accepts an eligible job and optional supervisor arguments. The run command uses the inspected file from the same shell.

```sh
prepare_retention_decision() {
    umask 077
    plan_file=$(mktemp) || return
    uv run --frozen python -m scripts.retention propose "$@" > "$plan_file" || return
    cat "$plan_file"
}
apply_retention_decision() {
    decision=$(uv run --frozen python -c 'import json,sys
from cahokia.iii.artifacts import check
print(check(json.load(open(sys.argv[1])))["identity"])' "$plan_file") || return
    caffeinate -i uv run --frozen python -m scripts.retention run --approve "$decision"
}
```

Use process-scoped caffeinate on AC. Confirm the release balance and deadline, actual checkpoint, applied tail, schedule, campaign prefix and revision before applying. Recheck progress with status during a job. Do not change the executable checkout. A managed stop leaves closed charges. Request the same unfinished job with a fresh proposal bounded by `--seconds` if necessary. If an abandoned open row is present and both locks have released, inspect that attempt and include `--recover` with its job. The manager binds the heartbeat and evidence before campaign settlement and verifies each rebuilt application. A changed tensor, schedule, rehearsal or journal requires investigation. Keep the old files intact.

Retain the original corrected tensor links and separate signed fork state, the two latest local generations and the candidate endpoint pin. Successful verification closes this release. An interrupted worker never extends the original 02:18:20 UTC deadline.

## Verifying the overnight head

The [elementary assessment](ELEMENTARY_REVIEW.md) closes the original Confluence window. Ledger rows 405–429 are accounted for, including the failed diagnostic at 421. Training row 428 stopped at its time bound with the paused flag true. Its signed completion is preserved. The immutable overnight pin and completed review close this stage to further admissions under that release, regardless of the remaining budget.

Use the corrected lineage `f940ff32819340269d6bb8e8b1a5c22c894c127875eb0266d1e317400db90aa3`. The pinned overnight state at 40,783 is `d86e281ddfab4332655e39f3f555f8da8a1072d63625ab2ba32d3960d0a74177`. The previous generation at 39,770 is `daf9663b8c1746eff36f3f34f7e4271ee6b22e03f702fca69a18ea695e1b807c`. Keep both, the initial corrected foundation and its rolls, the immutable III rollback and all prior research evidence. The older `cahokia.iii` and `scripts.confluence` heads have separate identities.

From a clean checkout on the original machine, inspect ownership, power, accounting and disk first.

```sh
git status --short --branch
git rev-parse HEAD
git worktree list
date -u
pmset -g batt
uv run --frozen python -m scripts.confluence_analysis status
uv run --frozen cahokia campaign-report
uv run --frozen python -m scripts.confluence_analysis storage
```

After row 429 the project occupied 40,157,777,920 bytes. Including the 2 GiB temporary allowance gives 42,305,261,568 bytes. The base command therefore reports `fits: false` against 41,843,545,600 bytes. Preserve that guard. The [stage calculation](../../scripts/confluence_next/stage_storage.py) accounts separately for the active generation, evidence, production rotation and retention of the elementary milestone.

| Storage calculation in bytes | Active cap including temporary space | Ceiling with overlapping rotation |
| --- | ---: | ---: |
| Admitted training on row 428 | 42,420,262,400 | 44,501,685,760 |
| Admitted review on row 429 | 42,435,991,040 | 44,517,414,400 |
| Post-review forecast for another rotation | 43,134,342,656 | 44,521,608,704 |

The [training](../figures/iii-confluence-elementary-progress.json) and [review](../figures/iii-confluence-elementary-result.json) limits applied to those individual decisions. The final row is a projection only. The ceilings share the same one-time contingency of at most 4 GiB above the base. Never sum them or apply the contingency twice. Recompute from actual occupied inodes and check the 15 GiB physical reserve before any future admission.

With both locks released, no open row and the original private home available, compare the verified aggregate against its publication. This uses the original receipts, manifests, tensor and optimizer digests, journal, schedule, groups and decisions. It performs no model evaluation and spends no ticket.

```sh
uv run --frozen python -m scripts.confluence_analysis.elementary_result --private | cmp - docs/figures/iii-confluence-elementary-result.json
```

For public replay use `uv run --frozen python -m scripts.confluence_analysis.elementary_result` and `uv run --frozen python -m scripts.confluence_analysis.elementary_review`. These reconcile the counts, decision, paired effects and generated Markdown and SVG files. The [training record](ELEMENTARY_RESULTS.md) and [accounting](../figures/iii-confluence-accounting.json) can be checked independently.

### Boundary for a future authorization

A future release must authenticate the current ledger tail, training and review receipts, promotion, pins and the latest eligible generation before proposing work. Preserve the closed window. Bind new limits and a fresh single-use decision to the verified ancestry, actual source, remaining corpus, accepted event identities and stage-local work. For a continuation of this head, preserve all optimizer entries and clocks, the partial supervision period, the validation timer and stage one. Carry forward the unused sealed work without counting it as consumed. Extending past 44,247 requires committing the additional material identities.

For this head, the next optimizer application is 40,784. The text cursor is 37,162, the event cursor is 3,605, and the first natural offset is 152,215,552. Reproduce local text index 11,283 at depth three, fraction 1.0, work `5276b53819f9352c0835885f61fbb47f9f513b6877ab30c548e53e3259eb67b1` and loss 3.7927980422973633 in a fresh process before applying it. Require the first covering publication and follow the [interruption procedure](#elementary-admission-and-recovery) on a later interruption. That procedure derives the next proof from the actual latest state. The figures here describe this handoff alone. Never remove the overnight pin, recycle an approval or rewind the existing lineage.

## Reading the elementary record

Check [the most recent published aggregate](ELEMENTARY_RESULTS.md) against the live supervisor. A newer applied step may still be awaiting a save. A full 400-update block may end before the last durable application. Neither value changes the ledger charge. The signed worker status and training ledger are authoritative for live progress and elapsed compute.

Use `uv run --frozen python -m scripts.confluence_analysis.elementary_progress` for the public counts and `uv run --frozen python -m scripts.confluence_analysis.elementary_figure` for both figures and the generated table. With the private home available, append `--observed --through "$PUBLISHED_UPDATE"` to the first command for a read-only, metadata-only replay from a published boundary. Compare the result with the aggregate at the corresponding Git revision. This needs neither model evaluation nor live checkpoint file reads. The original publication receipts survive rotation. Reserve full model, optimizer and material verification for exclusive ownership.

## Transfer and promotion replay

Rows 423–426 completed the transfer comparison. Row 427 advanced the verified corrected lineage. These decisions are spent. Replay the public evidence without opening a campaign, including while a worker owns another checkout.

```sh
uv run --frozen python -m scripts.confluence_analysis.transfer_report
uv run --frozen python -m scripts.confluence_analysis.repair_figure --transfer
uv run --frozen python -m scripts.confluence_analysis.tables
uv run --frozen python -m scripts.confluence_analysis.promotion
```

With both locks released, the transfer and promotion report commands also accept `--private`. Compare their output byte for byte with `docs/figures/iii-confluence-transfer.json` and `docs/figures/iii-confluence-promotion.json` respectively. Use a revision with [accounting](../figures/iii-confluence-accounting.json) through the corresponding row. The transfer replay checks each measured snapshot, the four signed native reviews, the common source and every document contrast. The promotion replay checks both probes and the sealed upper bound. Neither replay admits more training.

## Elementary admission and recovery

Use the [elementary protocol](ELEMENTARY.md) and the [current handoff](PROGRESS.md). The following is the decision procedure for the original overnight window. A command being implemented does not grant more time. No historical decision is reusable.

1. Check UTC, AC, Git worktree ownership, exact clean revision and remote ancestry. Read `uv run --frozen python -m scripts.confluence_analysis status`, `uv run --frozen cahokia campaign-report`, `uv run --frozen python -m cahokia.iii storage` and `uv run --frozen python -m scripts.confluence_analysis storage`. Check the actual plan, its dependency digests, ledger tail, current applied and durable boundaries and the remaining seconds. Keep the worker checkout untouched throughout the job. Publish from a separate checkout.
2. Require released worker and compute locks. A lone open row requires the interruption procedure below. The original III and both matched heads are historical references. Only `elementary` in the followup status describes elementary training. Its `budget_only_seconds` is a planning maximum after reserving 1,140 seconds and providing an extra 90 seconds for admission if wall time controls. It checks the two campaign balances. Eligibility and the exact decision are checked separately.
3. For an unspent operation use `uv run --frozen python -m scripts.confluence_analysis propose promote-elementary` once to bind all passed gates, the immutable corrected parent, the same cursor and the published schedule rule. For training use `uv run --frozen python -m scripts.confluence_analysis propose train-elementary --seconds "$SECONDS_APPROVED"` with a positive whole number of seconds from 180 through the current authorized limit. Inspect each proposal, including its signed identity, in a new private file outside Git. Verify that the proposal is current at submission. Apply only the inspected decision, using the same check for each job.

```sh
DECISION=$(uv run --frozen python -c 'import sys, json
from cahokia.iii.artifacts import check
print(check(json.load(sys.stdin))["identity"])' < "$INSPECTED_PLAN")
caffeinate -i uv run --frozen python -m scripts.confluence_analysis run --approve "$DECISION"
```

4. Check the fresh-process proof, the first published application and subsequent progression. On the first entry verify the old and new depth-specific probes. On later entries use the actual head and saved next work. A normal bounded stop, including a managed SIGTERM at an application boundary, spends its approval. Wait for both locks and the closing receipt. Request a new exact training decision only when the verified applied cursor, remaining exposure and budgets permit. Keep the common scientific code and signed protocol unchanged.
5. To close the overnight training window, inspect a new `propose review-elementary` and apply its own digest. It verifies the published head, preceding roll, every step and all accepted material. Keep its immutable overnight pin, health and final review records. A completed elementary review ends this window. Future continuation requires a new operator release rooted at the authenticated stage head.

**Interrupted worker.** Verify the process is gone and both locks are released. Preserve the last published generation and pointer, its predecessor, every publication receipt, partial journal, tickets, heartbeat and progress. For a lone abandoned last heartbeat add `--recover` to a fresh proposal for that same operation. Inspect the historical and reconstructed prefix, partial-file hash, deterministic tail and 15-second ledger surcharge. A handled failure already has a closed, charged row and requires a fresh proposal without that flag. Reject a missing proof for any applied work, a changed source, a divergent next loss, an inconsistent chain or an unexplained extra generation. Never remove a generation to make recovery pass. Reconstruction checks every application’s identity, scientific quantities, gradients and exposure. Only the uncovered tail is rebuilt and its original charges and IDs remain. A verified throughput stop requires investigation before resuming.

**Storage interpretation.** The original `cahokia.iii storage` continues to calculate against 41,843,545,600 bytes. The elementary forecast includes the same whole-project allocation and independent temporary and physical reserves. Its `project_cap` adds only the measured durable shortfall for the current operation. Its `reserved_ceiling` also provides for rotation past a hard-linked milestone and simultaneous production rotation. Both share a single 4 GiB contingency. An older policy can report insufficient space after the new rolls have been written. Check the signed stage policy and its guards before interpreting that result. Do not reuse the contingency in any other release.

## Corrected results replay

The [immutable correction](CONFLUENCE.md#corrected-endpoint) and its review are complete. No ticket through 422 is reusable. Check actual status before any new admission. The [public release accounting](../figures/iii-confluence-accounting.json) preserves the original window and every metered row through the stated cutoff. The optional Git check requires a full clone. It compares the historical commit blobs with the hashes from the decisions and original lineage, including the 130 dependencies for row 408. Each original worker stayed at its approved revision until closure while publications used a separate worktree.

Run these public checks from the repository root.

```sh
uv run --frozen python -m scripts.confluence_analysis.ledger --git
uv run --frozen python -m scripts.confluence_analysis.repair_training
uv run --frozen python -m scripts.confluence_analysis.repair_result
uv run --frozen python -m scripts.confluence_analysis.repair_figure
uv run --frozen python -m scripts.confluence_analysis.tables
```

For private replay on the original machine with both locks free, use `--private` on the first three modules individually. Omit `--git` on private ledger replay because the blob check is automatic. Use `--through 420` to reproduce the verification boundary, or the last published row to reproduce the full accounting. Keep intermediate files outside the repository. Compare each export to its corresponding public JSON. Only the public renderer and tables commands support `--write` for regeneration from verified counts.

## Corrected fork admission and recovery

The [registered comparison](REPAIR.md) is separate from the spent v1 manager. Use the existing private home. First run `git status --short --branch`, `git rev-parse HEAD`, `date -u`, `pmset -g batt`, `uv run --frozen python -m scripts.confluence_analysis status`, `uv run --frozen python -m cahokia.iii storage` and `uv run --frozen cahokia campaign-report`. The top-level published and worker fields describe v1. Use `repair.published`, `repair.worker`, the two lock flags and the actual open rows for this fork. No second job while an owner is active. Keep the worker checkout at its exact admitted clean revision through receipt closure. Use an isolated worktree for publication.

| Job in order | Maximum active seconds | Remaining time reserved | Boundary |
|---|---:|---:|---|
| seal-repair | 600 | 8,700 | New material only |
| qualify-repair | 600 | 8,100 | Through 25,239 |
| train-repair | 5,100 | 3,000 | Through 28,247 |
| review-repair | 2,100 | 780 | Native Standard and companion |
| verify-repair | 660 | 90 | Fresh restore, applied material and paired audit |

Within the original December 16 release ending at 12:30:03 UTC, select the first incomplete job. Save the fresh decision outside Git. Compare its entire identity, ancestry, revision, panel scope where applicable, actual latest checkpoint, applied and durable cursors, material, optimizer, initialized tensors, budget and storage against the recorded status. Apply only that inspected digest on AC. For example, for the initial admission use the following commands in the clean worker checkout. Later jobs require their own new files and approvals.

```sh
JOB=seal-repair
PLAN="$(mktemp)"
uv run --frozen python -m scripts.confluence_analysis propose "$JOB" > "$PLAN"
uv run --frozen python -m json.tool "$PLAN"
# After inspecting the full proposal
DECISION="$(uv run --frozen python -c 'from cahokia.iii.artifacts import check,read_json; from pathlib import Path; import sys; print(check(read_json(Path(sys.argv[1])))["identity"])' "$PLAN")"
caffeinate -i uv run --frozen python -m scripts.confluence_analysis run --approve "$DECISION"
```

An orderly bounded stop spends the ticket and preserves the latest checkpoint. Request the same unfinished job with a new proposal. A handled failure stays charged and its witness remains in the chain. For a genuine abandoned last heartbeat, first establish both locks are free and no owner remains. Inspect the partial evidence and the open row. Add `--recover` to the new proposal for that same job. The supervisor binds the abandoned proof and the ledger settles the heartbeat with the original 15-second surcharge. Never edit a ledger row or a partial journal.

Each attempt binds all prior tickets and the physical head. The journal may extend beyond the verified checkpoint after an abrupt interruption. Only a proven interrupted or failed attempt can contribute such a tail. Reconstruct its exact scientific updates, comparing every loss, work ID, exposure, depth, learning fraction, gradient and multiplier before extending. Keep the original charges and row hashes. Authenticate a torn final line separately. Save the first new application, then at most 1,200 active seconds between ordinary saves, with two generations and a hard-linked endpoint. Fail closed on missing publications, mismatched rolls, changed tensors, resource failure or throughput stop. A fresh decision is required for every attempt.

Storage accounting keeps the 41,843,545,600-byte project cap for actual writes, including the 2 GiB transient allowance and 128 MiB evidence provision. The signed plan shows any additional headroom needed to forecast a simultaneous full rotation of the frozen parent. Only that shortfall, rounded up to a MiB, may use the previously delegated contingency of at most four GiB. It does not accumulate. Keep the 15 GiB physical reserve including the projection. No cleanup of protected evidence.

### Read-only evaluation after correction verification

The [additional review](TRANSFER.md) requires the signed result of `verify-repair`. Apply the same single-owner checks and fresh decision procedure above to each operation. These jobs never promote or train. They require the original release balance, at least 90 seconds of elapsed reserve beyond the job cap and a qualifying storage projection. Check the exact endpoint, tokenizer, material, source identity and both protocol digests.

| Job | Maximum seconds | Additional admission and verification |
|---|---:|---|
| `diagnose-corrected` | 1,500 | Same crossed arithmetic and routing panels, ordered role and depth groups, two signed six-batch gradient panels |
| `transfer-parent` | 1,200 | Original III, native transfer, document and cut identities, [training overlap](DATA.md#text-continuation-overlap) |
| `transfer-control` | 1,200 | Control A, matching source and panels |
| `transfer-confluence` | 1,200 | Original III.1, matching source and panels |
| `transfer-corrected` | 1,200 | Corrected endpoint, paired observations, completion overlap strata and intervals |

Use one clean executable revision throughout the four transfer evaluations. Their scope is 768 scenarios and 5,696 presentations. Development has 5,689. Do not exchange those panels. Depth-two document losses must agree exactly with each original review. Independently verify the six compared role and depth conditions over the same eight groups of twelve queries each. The paired calculations are charged to the applicable diagnostic or final transfer row. Keep generated text out of the records and retain private observation-level grades. A missing result never counts as a completed job.

**Post-reboot training is complete.** Row 409 used the original review approval. Never replay the approval or re-enter the 26,344 restart path. [Evidence](PERFORMANCE.md#post-reboot-recovery) · [Status and next operation](CONFLUENCE.md). The 407 restart procedure is spent. Preserve III at 25,175.

**Confluence.** Use `uv run --frozen python -m scripts.confluence status` for the successor. The original III status remains the rollback record. Use the exact detached source recorded with each ticket. The successor shares the original global compute and III run locks. Proposals bind the complete release source, historical parent, auxiliary archive, ledger tail, remaining allowance, checkpoint, data and operation. Each run recomputes its signed proposal before use. Preserve both rolls and do not replay a completed or uncovered application. See the [release](CONFLUENCE.md) for current scope.

## Matched review replay and followup admission

After the matched review closes, run `uv run --frozen python -m scripts.iii_confluence_report --through-review` with both locks released. This selects the explicitly authenticated prefix through the first Confluence review. Historical receipts, both projections of the scientific outcome and the matched control keep their respective identities. The original command without that flag continues to require an unextended journal.

The [followup supervisor](../../scripts/confluence_analysis/managed.py) uses the same release clock, original lock paths, charged pools, project cap and physical and working reserves. Inspect `uv run --frozen python -m scripts.confluence_analysis status`, check current AC and storage, then request a new `propose audit` under that module only after the original review is complete. Verify the actual source revision, all three reference identities, natural and tokenizer digests, remaining budget and phase. Use the freshly inspected identity with `caffeinate -i uv run --frozen python -m scripts.confluence_analysis run --approve "$DECISION"`. The audit charges at most 660 seconds to the original data and other pools. A handled failure remains charged with an immutable witness. A new proposal includes it in the ancestry. Never apply a previous decision again.

After a successful audit the same entry point accepts separate `inspect-parent`, `inspect-control` and `inspect-confluence` decisions. They bind the audit, exact challenge and all three endpoints. Use one fresh proposal and checked digest per job. The original operator window and ledger govern all of them. Their private observations include generated programs. Publish only aggregate counts and intervals. The read-only comparison exporter is `uv run --frozen python -m scripts.confluence_analysis.report --private`. It authenticates the completed audit and recomputes the public decision arithmetic before emitting an allowlisted aggregate. Keep both locks free for replay.

After the three separate inspections close, `propose inspect-retention` binds their identities, the earlier arithmetic challenge and the [frozen perturbation panel](EVALUATION.md#retention-diagnostic-protocol). Check 256 roots, 1,024 requests with six modes, a cap of 1,800 seconds, all three pins, the ledger tail and source. Use the fresh decision in the same supervisor. A single owner restores the three models sequentially. The diagnostic never writes a checkpoint or advances a cursor.

### Public test accounting

While the campaign was idle, the full repository test suite on `1ee749e` ran its untrained public GPU model tests. Their own manager wrote `model-correctness` row 414 for 1.754277458 seconds. The [custody check](../../scripts/confluence_analysis/custody.py) verifies the complete signed private test record, including the original process ID, SQL row, test file, output, prior receipt chain and exact ledger prefix. The release charges all seconds after 404. The campaign keeps this entry in its legacy pool. No approval is attributed to it. A changed or additional entry fails closed. Keep that private witness and all earlier receipts.

Use the III-specific suite for current development. For repository-wide public checks use a separate disposable test home on an idle machine. Preserve historical private checks on their own sources. The generic GPU suite must never run alongside the campaign.

Check the public supplementary aggregate with `uv run --frozen python -m scripts.confluence_analysis.supplement` and the chart with `uv run --frozen python -m scripts.confluence_analysis.probe_figure`. Private replay of the first command with `--private` requires both locks free.

### Abandoned diagnostic heartbeat

First check local ownership with `uv run --frozen python -m scripts.confluence_analysis status`. If a followup process was lost, both locks must be free. Inspect the sole unfinished ledger tail and corresponding ticket, then propose the same diagnostic again with `--recover`. The [recovery check](../../scripts/confluence_analysis/interruption.py) binds the open ledger row, original job and decision, any restore or progress witnesses, prior receipts and the cost of one unobserved heartbeat. Verify the new proposal and use only its new identity. The existing compute manager closes the lost attempt as interrupted on the new admission. Replay checks the exact 15-second charge and matching settlement timestamp. A cleanly failed attempt instead keeps its failure witness and requires a new ordinary proposal. Neither path alters a past receipt.

This procedure covers the separately admitted followup jobs. It cannot settle a missing ticket, an open historical experiment, an unexplained change in a durable generation or an orphan journal. It never relaunches a live worker. [The isolated test](../../tests/iii/test_confluence_interruption.py) terminates a child process with an open temporary SQLite ledger, reopens it through the real account manager, then verifies the ancestry and rejects an incorrect charge.

### Successor journal audit

The [separate recovery verifier](../../scripts/confluence_next/recovery.py) authenticates the actual start named by each approval, every preceding publication and every applied step from the original fork. Accept the single external-parent roll only immediately after the first update. Thereafter require both inspected rolls and check the pin when present. Require the exact sealed work, cursor, rates, elapsed validation clock, norm and clipping rule. Preserve a torn final line by hashing the entire interrupted journal. Reject changed files, an unexplained missing publication, a missing completed application or a mismatched durable head.

A managed stop has equal applied and durable counters. An abandoned process can have applied records after its last durable state. In that case the next decision must include their original ordered identities. Reconstituting the missing in-memory state must reproduce every complete row's work, losses, gradient groups, clipping and exposure exactly from the last verified tensors before new work. Keep all original rows and charge all reconstruction time. This audit is for new successor work. The original 407 recovery contract remains frozen.

### Confluence storage projections

The [projection](../../scripts/confluence_analysis/reserves.py) charges allocated inodes once. Every proposal reserves 128 MiB for evidence, the full 2 GiB working room, a 15 GiB physical floor and future production rotation. A read-only inspection has zero successor growth and no storage extension. A new training branch must also count its own two rolls, the effect of retaining another pin, and any existing links before reclaiming space. Never assume an attached milestone will free space at rotation.

If and only if another eligible training operation needs the delegated contingency, its proposal must show the shortfall for simultaneous future production rotation, rounded up to one MiB, capped at 4 GiB in total. Check the physical floor after both forecasts. Keep all actual writes, including temporary serialization, inside the original 41,843,545,600-byte cap. No change to a global constant, historical approval, or protected file is needed.

## Confluence throughput replay

Run `uv run --frozen python -m scripts.confluence_analysis.training` to check the [public block arithmetic](PERFORMANCE.md#first-resumed-throughput-block). With the private campaign present, add `--private` to verify ticket 408, the restore receipt and the fixed prefix from 26,345 through 26,728 against the chain anchor, seal and aggregate. This command reads no weights, never advances a cursor and does not certify the rest of the journal. Full replay still requires both locks released.

## Operand evidence replay

**Closed at ledger row 398.** Stage zero and the original optimizer, corpus, tokenizer and all production generations remain at the preceding handoff. Preserve the ten decisions, receipts and their read-only restores, along with the two small parameter archives. The final wording gate failed. There is no eligible eleventh job. Do not rerun `propose`, `run`, release jobs or optimizer steps with the spent studies.

Public replay checks the released hashes, rederives paired confidence intervals and validates the figures byte for byte. The second command also recomputes the wording decision. Neither requires campaign files.

```sh
uv run --frozen python -m scripts.iii-operand-figure
uv run --frozen python -m scripts.iii-operand-figure --roles
uv run --frozen python -m unittest tests.iii.test_probe tests.iii.test_select tests.iii.test_roles
```

On the original host, with both locks free and custody intact, compare against the private ticket and ledger chain. The first four jobs used `8d9100c`, the next four `5894bb7` and the final two `0698565`. Each stage pinned its own clean executable and verified the earlier sources. The figure replay selects the historical ledger prefixes. The combined results command expects the study to be the ledger tail.

```sh
uv run --frozen python -m cahokia.iii status
uv run --frozen python -m cahokia.iii inspect
uv run --frozen python -m cahokia.iii run-report
uv run --frozen python -m cahokia.iii storage
uv run --frozen python -m scripts.iii_roles results
uv run --frozen python -m scripts.iii-operand-figure --verify-private
uv run --frozen python -m scripts.iii-operand-figure --roles --verify-private
```

Both fitted artifacts live under the private `iii-operand-probe-v1` study in `parameters/<decision>`. Each manifest binds the exact production parent, tensor inventory, decision, schedule and scope. The archives are local research parameters, with no independent production checkpoint or optimizer. The following read-only audit checks hashes, compact parameter custody, production exposure, all archived endpoints and the failed conditional gate. It does not open an MLX session.

```sh
uv run --frozen python - <<'PY'
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sha
from cahokia.iii.config import Config
from cahokia.iii.manager import verify_chain
from cahokia.campaign import artifact_home
from scripts.iii_probe import study
from scripts import iii_roles
from scripts.iii_route.study import routing, triple, parent_and_control, credentials, window

with exclusive(run_path() / "run.lock"):
    if locked(artifact_home() / "compute.lock"):
        raise RuntimeError("compute is busy")
    cfg = Config.load()
    prod, parent, control = parent_and_control(cfg)
    verify_chain(run_path(), parent, prod)
    print("parent", parent["identity"], "A", control[1]["identity"])
    print("paired", credentials("paired", cfg, prod, parent, window.trial())[1]["identity"])
    for exp in (routing, triple):
        frozen = exp.evidence("prepare-" + exp.arm)
        plan = exp.decision(exp.outcome(exp.arm)["ledger"])
        run = exp.successor(prod, frozen, plan["scripts"])
        print(exp.arm, exp.endpoint(cfg, prod, parent, run, frozen)["identity"])
    chain = study.history([r for r in entries() if r["id"] <= 398], iii_roles.JOBS)
    if len(chain) != 10:
        raise ValueError("missing completed jobs")
    for i in (5, 9):
        obj, plan, body = chain[i]
        m = check(body["parameters"])
        folder = study.home() / "parameters" / plan["identity"]
        check(read_json(folder / "manifest.json"), m["identity"])
        if (m["binding"] != body["binding"] or m["binding"]["checkpoint"] != parent["identity"]
                or sha(folder / "readouts.safetensors") != m["sha"]):
            raise ValueError("wrong parent or changed readout")
        print(obj["ledger"], m["identity"], m["sha"])
    try:
        iii_roles.release(chain, study.sources(), plan["scope"], plan["revision"], "fit-role-check")
    except PermissionError as exc:
        if str(exc) != "no transferable grammatical advantage":
            raise
        print("Conditional review ineligible")
    else:
        raise ValueError("unexpected eligibility")
PY
```

[Research record](OPERAND.md) · [Measured costs](PERFORMANCE.md#operand-study-cost) · [Current handoff](PROGRESS.md#frozen-and-targeted-operand-investigation).

## Three-record replay

**Closed after row 388.** All seven single-use decisions are spent. The production checkpoint and all four experimental endpoints stay separate. The experimental pin and the 27,193 and 28,247 rolls are local under the `iii-three-record-v1` study. Never resume or promote this endpoint. With compute idle and the original private receipts, use these read-only commands.

```sh
uv run --frozen python -m scripts.iii_route --triple status
uv run --frozen python -m scripts.iii_route --triple results
uv run --frozen python -m cahokia.iii inspect
uv run --frozen python -m cahokia.iii run-report
```

The signed report is `15feedf2c8e4ec5026f15a55dc04e3b222b88674cc7d221af7a6bab2a31d8368`. Results check the ordered tickets and charges through row 388. The training row includes periodic validation. The review ceiling also covers those seconds. Use the ledger total for campaign accounting. The status command shows the live budget while the report stops at its own boundary.

Regenerate the [public figure](../figures/iii-three-record.svg) with `python3 scripts/iii-display-figure.py`. It verifies the public aggregate checksum and requires no private data. On the original host, `uv run --frozen python -m scripts.iii-display-figure --verify-private` additionally checks every plotted value against the signed report.

### Supplementary display audit

The following CPU replay checks the saved programs, display scores, output digests and familiar address margins. It uses the original registered tokenizer, deterministic panel generator and Wasmtime. It opens no model tensors. The generator places previously probed arithmetic pairs last. Only aggregate counts and median logits are printed. This replay is specific to these observed one-instruction subtraction programs.

```sh
uv run --frozen python - <<'PY'
import json
from collections import Counter
from statistics import median
from cahokia.iii.artifacts import check, read_json, root
from cahokia.iii.admission import run_path, item
from cahokia.iii.batch import operands
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import Corpus
from cahokia.iii.limits import Limits
from cahokia.compute.decimal import DecimalEngine
from scripts.iii_route.study import triple, window
from scripts.iii_route.display import panel, score
from scripts.iii_foundation.diagnostic import terminated
from scripts.iii_pair.reviews import verify_margins
from time import monotonic

cfg = Config.load()
prod = check(read_json(run_path() / "lineage.json"))
tok = Corpus(root("data", prod["data_name"]), prod["data"]).tokenizer
engine = DecimalEngine()
groups, digest, shared = panel(cfg, tok, engine, Limits(monotonic() + 45).check)
report = triple.evidence("report-triple")
audit = {}
for arm in ("control", "triple"):
    ref = triple.evidence("display-" + arm)
    assert ref["scope"]["panel"] == digest
    observed = Counter()
    by_set = [Counter(), Counter()]
    for i, (g, r) in enumerate(zip(groups, ref["records"], strict=True)):
        observed.update(score(r, g))
        c = by_set[int(i >= 64 - shared)]
        for j in range(12):
            get, auto, marker = r["scores"][3 * j : 3 * j + 3]
            e = g[2 * j + 1]
            tape = tuple(map(tuple, marker["program"]))
            assert auto["program"] == marker["program"]
            op, x, y = tape[0]
            assert len(tape) == 1 and op == 3 and x in range(3) and y in range(3)
            args = operands(e)
            v = engine.run(tape, args)
            assert v.status == "ok" and v.value == args[x] - args[y]
            assert marker["robust"] == auto["robust"] == (tape == e.program)
            assert (str(v.value) == e.answer) == auto["computed"]
            emitted = terminated(tok, v.value) == auto["output"]
            c.update(
                n=1,
                emitted=int(emitted),
                wrong=int(not auto["computed"]),
                echoed_wrong=int(emitted and not auto["computed"]),
                pairs=int(get["clean"] and tape == e.program and auto["exact"]),
                supported=int(auto["robust"]),
                duplicate=int(x == y),
            )
            if j % 2:
                c["same_tape_on_query_reversal"] += (
                    r["scores"][3 * j - 1]["tape"] == marker["tape"]
                )
    assert observed == report["choices"][arm]
    if arm == "control":
        key = window.outcome("binding-control")["result"]
        data = check(read_json(item(window.directory() / "evidence", key)), key)
    else:
        data = triple.evidence("binding-triple")
    verify_margins(data["report"], data["margins"])
    signed = {
        d + side: median(r[side] for r in data["margins"] if r["forward"] == f)
        for d, f in (("forward_", True), ("reverse_", False))
        for side in ("left", "right")
    }
    audit[arm] = dict(fresh=by_set[0], prior=by_set[1], medians=signed)
print(json.dumps(audit))
PY
```

## Choice fit replay

**Closed after row 381.** All three single-use tickets are spent. Both experimental inventories are read-only. With compute idle and the original private evidence available, use `uv run --frozen python -m scripts.iii_route.fit results`. This verifies receipts, signed inputs, restore witnesses and the ledger through row 381, then reproduces the paired summary without model inference. Compare the panel and result identities with [the measurements](PERFORMANCE.md#choice-fit-receipts). The diagnostic release is `b8acb28`. Production status still describes only the stopped production model.

For the separate [address and answer audit](PERFORMANCE.md#program-and-answer-audit), replay the signed records below on the original host. The tuple keys contain the condition and one-based displayed operand positions. The check requires a unique literal-only tape match for every supplied-marker response. It compares digests offline and prints only counts.

```sh
uv run --frozen python - <<'PY'
from collections import Counter
from scripts.iii_route.fit import receipt
from scripts.iii_route.fit_scores import unpack
from cahokia.iii.batch import operands
from cahokia.iii.config import DIGITS, MINUS, TURN, fingerprint
from cahokia.iii.events import reference

panel = receipt("prepare-fit")[2]["panel"]
for arm in ("control", "routing"):
    positions, seen, wrong = Counter(), Counter(), Counter()
    for r in receipt("fit-" + arm)[2]["rows"]:
        k = r["group"]
        group = panel[k][seen[k]]
        assert fingerprint(group) == r["inputs"]
        seen[k] += 1
        xs = operands(unpack(group[0]))
        for j in (2, 5):
            m = r["scores"][j]
            op = m["writer"][0]["chosen"]
            assert 2 <= op <= 7
            slots = range(len(xs))
            (a, b), = [(a, b) for a in slots for b in slots
                       if fingerprint([[op, a, b]]) == m["tape"]]
            assert m["writer"][0]["left"] == (a == r["lhs"])
            assert m["writer"][0]["right"] == (b == 1-r["lhs"])
            positions[k, a+1, b+1] += 1
            value = reference(op, xs[a], xs[b])
            assert m["computed"] == (str(value) == group[1]["answer"])
            ids = ([MINUS] if value < 0 else []) + [DIGITS[int(d)] for d in str(abs(value))]
            assert m["output"] == fingerprint([ids, "turn", TURN])
            wrong[k] += not m["computed"]
    print(arm, positions, wrong)
PY
```

## Routing receipt replay

**Closed on row 378, no-go.** All seven decisions for `iii-routing-contrast-v1` are spent. Preserve the [routing endpoint, model and optimizer, recovery pair, journals and evaluation receipts](PERFORMANCE.md#routing-cost-and-custody) separately from both earlier arms and production. Only `foundation-band` at 25,175 remains the production head. Run these read-only commands on the original idle host with private evidence available. Keep raw output private.

```sh
uv run --frozen python -m scripts.iii_route status
uv run --frozen python -m scripts.iii_route results
```

Confirm seven completed jobs. Compare `report.identity` and the failed gate set with the [record](PERFORMANCE.md#routing-cost-and-custody). The table lists each result hash, distinct from its enclosing receipt identity. The results command authenticates the ledger prefix, tickets and signed aggregate through row 378. It reads the comparison produced by the managed job. It does not repeat inference or reissue a proposal. The production and earlier comparison commands below remain valid.

For the exploratory [margin analysis](PERFORMANCE.md#held-out-choice), replay the two signed choice receipts. The first line per arm counts roots with correct margin ordering in both clause orders, roots separated in both, separated pairs with a supported joint hit, pairs solving both tasks, and supported marker programs missed autonomously. The next lines give clause offset, median margins for retrieval and computation and count ranked correctly.

```sh
uv run --frozen python - <<'PY'
from statistics import median
from scripts.iii_route.study import evidence
for arm in ("control", "routing"):
    rows = [r["scores"] for r in evidence("choice-" + arm)["records"]]
    assert len(rows) == 120 and all(len(r) == 8 for r in rows)
    ranked = separated = together = solved = missed = 0
    for r in rows:
        pairs = [(r[i], r[i+1], r[i+2]) for i in (0, 4)]
        ranked += all(b["margin"] > a["margin"] for a, b, m in pairs)
        separated += all(b["called"] and not a["called"] for a, b, m in pairs)
        for a, b, m in pairs:
            if b["called"]:
                assert all(b[k] == m[k] for k in ("tape", "output", "robust", "exact"))
            joint = b["joint"] and b["robust"]
            together += joint and not a["called"]
            solved += joint and a["clean"]
            missed += m["robust"] and not b["called"]
    print(arm, ranked, separated, together, solved, missed)
    for i in (0, 4):
        x, y = zip(*[(r[i]["margin"], r[i+1]["margin"]) for r in rows])
        print(i, median(x), median(y), sum(v > u for u, v in zip(x, y)))
PY
```

## Matched foundation window

**Closed after row 371.** All sixteen operations completed. No authorization remains to retry, extend, promote or train. Retain the [experimental endpoints and results](PERFORMANCE.md#study-receipts), the signed window and all journals separately from the unmodified production head.

Read-only verification on the original machine with the private artifacts present and compute idle follows. Run from the repository root. Keep the output local.

```sh
uv run --frozen python -m cahokia.iii status
uv run --frozen python -m cahokia.iii run-report
uv run --frozen python -m cahokia.iii inspect
uv run --frozen python -m cahokia.iii storage
uv run --frozen python -m scripts.iii_analysis
```

The last command checks the ledger prefix through the last outcome, the parent, arm ancestry, schedule, journals, both recovery pairs, immutable pins, next-work witnesses and review identities. It reapplies the registered predicates, joins actual required presentations, and reads aggregate results from authenticated records. Compare the printed `receipts` digest to the report. This requires the production head still to be at the parent. It does not repeat inference, update weights, or authorize recomputation. The first-step auxiliary observations were captured before rotation. Preserve those private receipts.

**Implementation note.** The original experimental preflight passed an already prefixed phase to a helper that adds `iii-`. That redundant check consulted the other-work pool for training. Both pools had ample room. The explicit broad balance check, actual locked ledger admission and charging used the correct category. Broad availability fell from 377,745.996 to 374,208.093 to 370,671.648 seconds. Fixed the redundant check in `09aa6e3` after both arms and their common reviews. No ledger edits or change to the pinned training implementation.

**Original exception, now spent.** The operator authorized exactly two isolated, sequential successors from the same immutable foundation pin. The private signed window begins on December 15 at 03:32:08 UTC (December 14 at 21:32:08 Central), ledger boundary 355. Stop computation at 11:02:08 UTC and finish verification, publication and handoff by 11:32:08 UTC. No reset on recovery. Preserve the exact [paired criteria](EVALUATION.md#matched-comparison-decision-rules). Each arm has 3,072 updates and 5,400 charged seconds including at most one verified resumption. Assessment time is capped at 5,400 seconds in total. All operations together have at most 28,800 charged seconds.

The isolated foreground entry is `uv run --frozen python -m scripts.iii_pair`. Use `status` for read-only monitoring. Every operation requires a new `propose` decision, inspection of the full digest-bound plan, and `run --approve` with that exact digest. The operator delegated approval within these limits. The experimental records live under the existing private III home in `matched-foundation`. No production supervisor changes. Training uses the recognized broad phase `iii-train`. Its time contributes to ledger-wide broad totals and the legacy throughput denominator while the production journal still counts only production updates. Use the arm journals and their own ledger rows to measure experimental rates.

Keep a clean pinned checkout. Bind the original source inventory, all experimental scripts, the schedule, complete work order and admission row. Require the production pin as the external parent of each first experimental publication, followed by ordinary verified rotation. Refuse uncovered applied work. No outcome can promote an arm or resume production.

**Previous scope.** The [foundation continuation](MASTER_PLAN.md#foundation-continuation) closed on row 353. The verified `foundation-band` pin is at 25,175. The [science review](PROGRESS.md#foundation-science-review) passed and its ticket was spent on row 354. One separately authorized [binding diagnostic](EVALUATION.md#binding-receipt-replay) closed on row 355. It has its own outcome outside the science supervisor. Both locks released. The model remains at stage zero. Do not restart training or launch a review without its own decision.

**Production scope.** Follow the [operator authorization](MASTER_PLAN.md#production-authorization). Verify every digest, immutable input and remaining allowance on the actual Mac before consumption. Keep the same private home, ledger and locks. No reuse of historical approvals.

## Read-only commands

```sh
uv run --frozen python -m cahokia.iii inventory
uv run --frozen python -m scripts.iii_foundation.diagnostic results
uv run --frozen python -m cahokia.iii status
uv run --frozen python -m cahokia.iii run-report
uv run --frozen cahokia campaign-report
uv run --frozen python -m cahokia.iii storage
```

Status shows run and global lock ownership, progress age, heartbeat age when available, last published update, upcoming cursor and time left. A free worker lock with stale active status means interruption. The ledger records attempts, including startup failures. An open row with released ownership requires investigation. The inherited lock spans the qualification restart. The campaign lock covers each charged attempt. Do not start another workload in the gap.

The report traces the durable chain through the per-attempt applied journals, including separate opening rehearsals. An uncovered tail can include work that will be replayed on explicit recovery. Count every attempt against elapsed budget. Use `uv run --frozen python -m cahokia.iii inspect` with released compute. It reports an empty inventory before initialization. After publication it checks generation files, optimizer counters, tensor identities, corpus and receipts on CPU. Missing registration with existing artifacts or missing rolls after an applied journal entry requires investigation. `--recover` cannot initialize over that evidence. Do not run heavy inspections alongside a worker.

## Before qualification

### Production release

Review [data admission](DATA.md), source licenses, the actual ordered files and the prospective target count. The corpus needs ≥24 independent development groups per domain and ≤10% pooled token inflation. Choose the whole immutable natural exposure plan near one billion targets, in multiples of 4,096. Use remaining acquisition and preparation time, including all prior attempts, for the build deadline. First use the [pinned download](DATA.md#production-acquisition) and [one-way intake](DATA.md#intake-and-private-split) commands. On this run all exact decisions within scope are delegated. The same approved revision and ledger boundary must still reproduce each digest.

```sh
uv run --frozen python -m cahokia.iii data-plan "$NAME" --seconds "$BUILD_SECONDS"
uv run --frozen python -m cahokia.iii build-data "$NAME" --seconds "$BUILD_SECONDS" --approve "$APPROVED_DATA_DIGEST"
uv run --frozen python -m cahokia.iii inspect-data "$NAME"
uv run --frozen python -m cahokia.iii audit-events "$NAME"
uv run --frozen python -m cahokia.iii propose-qualify --data "$NAME" --targets "$TARGETS" --seconds 600 --updates 64
```

Proposals check the exact source, environment, data, configuration, current head, prior attempt, ledger and storage. A proposal alone neither initializes weights nor opens a ledger row. Review its `approval_required` digest, limits and parent before deciding. Any changed input or another ledger attempt invalidates it. An operation consumes that exact authorization once.

```sh
uv run --frozen python -m cahokia.iii start --approve "$APPROVED_DIGEST"
uv run --frozen python -m cahokia.iii status
```

The optional `--foreground` on start waits for the managed worker. Logs are private. Only for an intended stop, use `uv run --frozen python -m cahokia.iii pause`. Wait for both locks to clear. SIGTERM, SIGINT or SIGHUP request a boundary stop. Never edit status, admission, receipts, ledger or tensors. An operator pause spends the authorization. Subsequent windows always require a fresh digest. After failure or interruption, inspect the latest generation and uncovered tail and acknowledge with `--recover` on a new proposal. Omit `--data` and `--targets` once the run is registered. The worker refuses a silent rollback. Preserve a damaged or orphaned generation for investigation.

## Hardware proof

Qualification is a bounded opening on the **one real trajectory**. It charges both campaign and shared broad time. It tests initialized inventory and optimizer, causal and cached forward paths, irregular resets and local-window rollover, all-depth natural and event differentiation, finite gradients and active specialized pathways. The 16 fixed verified opening rows repeat separately from fresh events. Neither broad cursor moves. Initialization and the first applied update each get a durable checkpoint. A fresh interpreter under the same run lock verifies exact model and optimizer state, rates, next batch, learning-rate fraction, depth and loss. A first continuation save covers the next update. The two ledger rows share one absolute deadline and one update ceiling.

After at least four steps require loss on those same rows at most 1.0 and at most 20% of the pre-update value. Verify both rolls and retain the opening pin. No further opening steps beyond 64. The predicate is only an engineering check for trainability. Failure or exhaustion grants no continuation. Each decision stops at the earliest update, stage, resource, pause or time limit. Time checks reserve an exit margin between bounded operations. A synchronous Apple kernel or filesystem operation cannot be preempted mid-call. Charge actual elapsed time, including failures and any overrun.

Restore replaces the MLX optimizer dictionaries. The worker resolves the complete initialized state before capturing any update kernel. A stale binding fails before gradient calculation. Each passing opening checkpoint binds its earlier restore identity, proof leg and measured loss. The opening pin and closed ledger outcome must agree before `qualified.json` can appear. Status separates `opening_passed`, `confirmation_pending` and `qualified`.

If publication stops after a verified passing roll but before completion, preserve both rolls, inspect the attempt and release both locks. A new operator decision on `propose-confirm --recover --seconds N` allows **zero** updates. It verifies the original proof and earlier fresh restore, independently restores the same head, reproduces its next batch and loss as well as the fixed opening loss, checks both rolls and creates or verifies the same pin. It cannot rescue a failed opening criterion or extend the 64-step ceiling. This read-only action consumes campaign time. Broad training still requires a separate decision.

## Later decisions

The first broad and development review proposals have separate delegated limits. Only use the unspent portion. The subsequent decision covers only `propose-train --seconds 23400 --updates 18932` from the original two-hour endpoint. Use no promotion or recovery flag. Continue the existing 20-minute saves and 30-minute training-time health checks. Further work requires another decision.

- `propose-train --seconds N --updates U` needs verified opening evidence and a healthy parent. `--promotion REPORT` additionally requires the current Standard development report and the applicable stage predicates and natural exposure band. Without that evidence training stops at its stage ceiling. Rolling publication occurs at the first continuation step, then at least every 20 active minutes and at a normal exit. Periodic Standard health checks include routing and writer retention after 30 minutes of accumulated optimizer work. They cannot qualify a stage.
- `propose-review --seconds N --tier science --depth 2 --split development --message native` uses [the registered review](EVALUATION.md). Use `results REPORT` and `compare BEFORE AFTER` after completion. Use `--tier health`, `--tier early` or `--tier intermediate` for fixed smaller tiers. Smaller panels, transfer, support, other depths and message controls are diagnostic. Reports contain private information and remain outside Git.
- `propose-export --seconds N --export NAME` requires successful opening evidence and an unused name. The export contains independently copied FP32 weights, tokenizer, configuration, program source and an identity manifest. The exact runtime implementation is also required. The optimizer stays in recovery storage.
- After a further operator decision, `demo NAME --approve-bundle SHA256 --seconds N --depth 2 --limit 64` reads one local request on stdin. Optional `--elapsed`, `--utc` and `--event` supply causal clock inputs. Missing time stays missing. Uses the exclusive ledger and native Metal with unrestricted generation. The verification status, generated text and program are private. A sealed bundle does not establish learned capability.

Power and thermal telemetry never change machine settings. The 11 GiB MLX allocation guard, sustained memory and swap gates, 41,843,545,600-byte III project cap, 2 GiB temporary room and 15 GiB system reserve still apply. III uses its independent 168 total and 113 broad hours. Historical I and II charges stay in the shared database. No command resets either ceiling.

## Interrupted publication and milestone retention

With both locks released, `repair` produces a digest-bound plan. A lost or stale pointer can be advanced to a fully verified roll. Only a physical file checksum error with an independent publication receipt can select the preceding roll. That roll must be the exact parent and its full journal prefix and tensor state must verify. The plan reports uncovered attempted rows. A corrupt milestone, an untraceable parent, incompatible source, duplicate steps or malformed pointer requires independent investigation. Do not edit files. On explicit approval, `repair --approve DIGEST` publishes the verified pointer and moves any damaged child to private quarantine without deleting it. The quarantine still counts against storage. Keep all attempt charges. Repair grants no training window.

`pin NAME` plans one immutable research pin for the latest authenticated generation. Check the storage projection after both recovery rolls rotate. Only after approval use `pin NAME --approve DIGEST`. The reserved `opening` pin is managed inside qualification. Both maintenance commands exclude competing compute and write an immutable record before applying a change.

The [protected final tier](EVALUATION.md#protected-final-tier) has no ordinary review switch. It requires a precommitted catalog, a separately held release and its own final-stage authorization. Its one-use receipt also covers failed startup.

## Before staging inputs

On December 14 the operator approved an increase of 15 GB (15,000,000,000 bytes) over the historical 25 GiB. III enforces the resulting 38.96984 GiB ceiling across the entire campaign home. The archival CLI keeps its original 25 GiB default. No automatic space allocation occurs. Use `storage --additional-mib N` for live dry runs with a nonzero exit on insufficient space. The independent temporary reserve is always included.

For the [capacity estimate](#production-release), supply only growth **above current allocation**. Use zero for already staged input. This read-only estimate for the first release charges the entire build peak as if it persisted, three complete tensor inventories with 1 MiB each for headers and receipts, and 64 × 8 KiB for opening steps. It keeps the independent 2 GiB temporary allowance and 15 GiB physical floor. The evidence figure is a scenario for subsequent journals and reviews. A later full export or additional retained milestone needs its own measured space. Recheck immediately before any decision.

A new, empty run reserves two rolling generations plus the opening pin. Later decisions count actual tensor hard links. An unlinked live roll is replaceable. A roll still sharing a milestone inode is not reclaimable when it rotates. Already separate retained files are in the physical project total. The oldest roll survives through logical verification of its replacement.

## Initial calibration identity

The worker hashes the initialized model and complete optimizer before and after the read-only preflight. Production requires compiled BF16 Metal observations from both streams, registered microbatch shapes and all three depths. The initial decision, ledger row, geometry, pre-update opening loss, checks and tensor digests are bound in a private calibration receipt. Its digest travels through every managed boundary. Recheck it before continuing, inspecting or certifying. An interrupted preflight cannot qualify an opening. A CPU rehearsal has no authority over this path.


## Diagnostic observation recovery

Row 421 spent 570.205 seconds on the corrected checkpoint. Restoration succeeded. Pairing raised `changed role request` after the last derivative calculation. Both locks released. The signed failure, restoration and progress are retained. No candidate or optimizer changed. The in-memory observations had no durable copy, so the failed attempt provides no new scores.

Reconstruction of all 2,144 request keys against each of the three historical arms gave identical canonical bytes. In every request, order and operand roles were tuples before serialization and arrays in the receipts. All group identifiers matched directly. The evaluator now writes an immutable signed private measurement before pairing, verifies it and reads it back. The existing comparison still rejects any change to the group, display or roles. This also protects completed measurements if later aggregation fails. Row 422 completed under a fresh exact decision on `e9f005b`. Its signed intermediate measurements were checked against the final receipt. Retain both charges. Verify the public evidence and both graphs with `uv run --frozen python -m scripts.confluence_analysis.diagnostic_report`. Use `--private` only with both locks released to compare the private export to the published JSON.
