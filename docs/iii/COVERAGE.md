# Cahokia III verification matrix

**III.1.** See [Confluence](CONFLUENCE.md). Public cases in `tests/iii/test_confluence.py` cover the signed release clock, exposure, model inventory, untrained full-size gradient path, causal suffix independence and cached scores. Run with `CAHOKIA_III_MLX_CPU=1 uv run --frozen python -m unittest tests.iii.test_confluence`. The private `scripts/confluence` entry uses the existing SQLite ledger and III checkpoints. Row 405 tested production materials, row 406 migration and 64 real optimizer steps. Row 407 independently verified restoration and applied the next update. [Row 408 after reboot](PERFORMANCE.md#post-reboot-recovery) checked the two rolls, receipt chain and restored tensors, then reproduced the no-gradient loss exactly and published its first covering save. The endpoint inspection covered both rolling generations, the immutable pin and the full sealed journal. Row 409 repeated the tensor and next-work checks in a fresh process. The [prefix tests](../../tests/iii/test_confluence_window.py) compare the two released aggregates and reject substituted receipts and rates.

[Supplementary report checks](../../tests/iii/test_confluence_analysis.py) cover paired units, malformed outputs, carry chains, real public Wasmtime events, operation/sign tables, gradient normalization and the [first resumed block](PERFORMANCE.md#first-resumed-throughput-block). Run `uv run --frozen python -m unittest tests.iii.test_confluence_analysis tests.iii.test_confluence_figure`. The full private analysis uses separately admitted evidence.

[Followup tests](../../tests/iii/test_confluence_followup.py) build real public packed data, reconcile each shifted training window against the independent corpus reader and exercise a separate temporary campaign ledger with one-use signed files. Changed row, finish time and charges fail. The supplementary source files leave all 66 original script digests unchanged.

Paths below are relative to `src/cahokia/iii` unless specified. Commands use `P=uv run --frozen python` as shorthand. In shell use `uv run --frozen python` directly. The production authorization in [the master plan](MASTER_PLAN.md#production-authorization) supersedes the approval column for data, qualification, two active hours of broad training and one hour of development assessment. Results below describe prior engineering checks unless explicitly dated. This matrix tracks implementation separately from empirical capability.

## Operand investigation

All operations in [the research record](OPERAND.md) closed December 15, 2026. No base updates or protected evaluation. Standalone CPU checks use only public fixtures and released aggregates.

| Requirement | Source and command | Actual verification | Remaining dependency |
|---|---|---|---|
| Arithmetic partition, counterfactual labels, causal states and cache | `scripts/iii_probe/`, `P -m unittest tests.iii.test_probe` | CPU checks, 28,366 real prompts and three restored Metal states. Name transfer failed. | Private receipts and weights for model reproduction |
| Matched readout learning and integrated inference | `scripts/iii_select/`, `P -m unittest tests.iii.test_select` | CPU gradients, slot preservation and zero-gain parity. Rows 393–396 completed, broader retention failed. | Separate decision for any new fit |
| Wording control | `scripts/iii_roles.py`, `P -m unittest tests.iii.test_roles` | 28,608 verified inputs and two real fits. Failure on whole groups and renamed retention excluded generation. | Conditional inference ineligible |
| Figures and paired uncertainty | `P -m scripts.iii-operand-figure` with and without `--roles` | Aggregate checks, changed-order and denominator rejection, 2,000-draw intervals and both SVG files reproduced. Both matched private evidence. | Public replay needs no checkpoint |
| Custody and campaign charges | [Read-only commands](OPERATIONS.md#operand-evidence-replay) | Ten ledger rows, five unchanged production generations, four separate research endpoints and both auxiliary hashes verified. | Local ledger and retained artifacts |

The III suite ran with `P -m unittest discover -s tests/iii` (78 passed, 23 opt-in skips) and `CAHOKIA_III_MLX_CPU=1` (94 passed, 7 skips). The separate clean-checkout admission test also passed with `CAHOKIA_III_ADMISSION_CPU=1`. The optional full training-boundary, calibration, optimizer, profile and storage exercises were outside this readout check.

### Three-record verification · December 15, 2026

| Check | Implementation and command | Evidence | Limits |
| --- | --- | --- | --- |
| Intervention and holdout | `scripts/iii_route/three.py`, `display.py`, `P -m unittest tests.iii.test_triple` | Three tests passed. Real tokenizer audit on row 382 matched all text batches and active labels. | Same short templates and arithmetic range. |
| Controlled continuation | `scripts/iii_route/study.py`, `scripts/iii_pair/worker.py`, `P -m scripts.iii_route --triple status` | 3,072 applied. First model and optimizer identical to A. Both rolls and endpoint verified. | One seed. No adoption. |
| Evaluation and comparison | `scripts/iii_route/report.py`, `P -m scripts.iii_route --triple results` | The new endpoint completed 5,689 science and 5,120 binding presentations. Both endpoints completed 2,304 presentations each on the new display panel. Fresh-process restores and [independent replay](OPERATIONS.md#supplementary-display-audit) verified. | [Decision failed](PERFORMANCE.md#three-record-binding-result). |
| Regression and preservation | `P -m unittest discover -s tests/iii`, also with `CAHOKIA_III_MLX_CPU=1` | 92 collected per run, 71 passed and 21 skipped by default, 85 passed and 7 skipped with MLX CPU. Matched, routing and fit receipts replayed. All five production generations unchanged. | Private checks depend on the local artifacts. |

### Fit and transfer verification · December 15, 2026

| Check | Implementation and command | Actual evidence | Limits |
| --- | --- | --- | --- |
| Inputs, masks and joins | `scripts/iii_route/transfer.py`, `fit_scores.py`, `CAHOKIA_III_MLX_CPU=1 uv run --frozen python -m unittest tests.iii.test_fit` | Deterministic crossed roots, execution, alignment, changed-address rejection, reading order and real public CPU decoding passed. | Public untrained model used only for correctness. |
| Managed comparison | `scripts/iii_route/fit.py`, `P -m scripts.iii_route.fit results` | 4,608 Metal presentations. Both endpoint rolls, journals, model and optimizer digests and next-work checks verified. [Aggregate replay](OPERATIONS.md#choice-fit-replay) matched. | 128 practiced and 64 fresh roots. No fitting or promotion. |
| III regression at `b8acb28` | `P -m unittest discover -s tests/iii`, repeat with `CAHOKIA_III_MLX_CPU=1` | 89 discovered. Default 68 passed, 21 skipped. Expanded 82 passed, 7 skipped. Both earlier comparisons replayed unchanged. | The separate opt-in jobs listed below were excluded. |

### Semantic routing verification · December 15, 2026

| Check | Implementation and command | Actual evidence | Limits |
|---|---|---|---|
| Deterministic treatment and isolation | `scripts/iii_route/practice.py`, `P -m unittest tests.iii.test_routing` | Both tests passed. Real admission matched the 16 periods, 128 replacements, widths, clocks, label counts and all natural hashes. | Half the action roots changed. No production change. |
| Metal, journal and recovery | `scripts/iii_pair/worker.py`, `scripts/iii_route/study.py`, `P -m scripts.iii_route status` | 3,072 applications. First tensors matched A. Both rolls and endpoint verified. Three fresh scoring processes restored identical tensors and next work. | No interruption recovery invoked. Production inventory unchanged. |
| Matched inference and decision | `scripts/iii_route/report.py`, `P -m scripts.iii_route results` | New endpoint scored on 5,689 science and 5,120 binding presentations. Each endpoint scored on 960 choice presentations. [Decision failed](PERFORMANCE.md#semantic-routing-result). Original comparison replay also verified. | Private local evidence. All seven tickets spent. |
| III regression at `6e23eb3` | `P -m unittest discover -s tests/iii`, repeat with `CAHOKIA_III_MLX_CPU=1` | 86 discovered. Default 66 passed and 20 skipped. Expanded 79 passed and 7 skipped. | Opt-in jobs excluded as in the prior study. |

### Matched study verification · December 15, 2026

| Check | Implementation and command | Actual evidence | Limits |
|---|---|---|---|
| Exposure, work identities, budget categories, isolation | `scripts/iii_pair`, `P -m unittest tests.iii.test_matched` | Both real Metal arms completed. Frozen natural order and all 6,144 journal entries reconciled. | Both tickets spent. No crash recovery needed. |
| Restore, decision and same-example join | `scripts/iii_analysis`, `P -m scripts.iii_analysis` | Verified all 16 receipts, parent and both pin/roll inventories. Reproduced the failed decision and 247 identical supported joint cases. Additional checks rejected reversed roots and a missing presentation. | Read-only with private artifacts, idle machine and unchanged head. |
| Prefix confidence, matched data, literal pointer, causal controls | `CAHOKIA_III_MLX_CPU=1 uv run --frozen python -m unittest tests.iii.test_overnight tests.iii.test_repair tests.iii.test_matched` | 24 passed. Actual receipts include corrected confidence, the prospective development prefix and cross-fact transfer. | No trained pointer, production data change or new branch. |
| III regression | `P -m unittest discover -s tests/iii`, repeat with `CAHOKIA_III_MLX_CPU=1` | 84 discovered. Default 64 passed and 20 opt-in checks skipped. Expanded 77 passed and 7 skipped. | Separate calibration, storage, admission, full review, step, boundary and profile opt-ins were outside this regression run. |

The [measurements](PERFORMANCE.md#matched-foundation-result) and [data audit](DATA.md#foundation-corpus-audit) distinguish registered gates from additional observations. All decisions closed.

### Production evidence · December 14, 2026

- [Source verification and packing](DATA.md#production-corpus--december-14-2026) passed on rows 332–344. Both tokenizers, all seven training domains, 168 development groups and 4,096 prospective procedural rows were checked on the Mac. The protected tier remains sealed.
- [Native BF16 qualification](PERFORMANCE.md#production-metal-opening--december-14-2026) passed on rows 345–346. This supersedes pending entries below for full-size construction, calibration, cache checks, compiled training, opening learning, fresh-process restore, rotation and the managed worker. The first broad window is row 347. Longer contexts and integrated capability remain separate questions.
- [First broad window](PERFORMANCE.md#first-broad-endpoint--december-14-2026) passed operational checks on row 347. `P -m cahokia.iii run-report` showed no uncovered or repeated work. `P -m cahokia.iii inspect` authenticated the opening and endpoint pins, both rolls and their tensor inventories.
- [Development review](PERFORMANCE.md#two-hour-development-assessment) completed on rows 348–352. The five `results` reports and four paired `compare` checks use the same endpoint, 192 roots and 84 documents. This tier cannot advance the curriculum. The protected and transfer evaluations remain unused. The [subsequent approval](MASTER_PLAN.md#foundation-continuation) covers one foundation training window.

- [Foundation boundary](PERFORMANCE.md#first-foundation-review-boundary) verified at 25,175 on row 353. The released `inspect` checked both rolls, three pins, model and optimizer digests, counters and rates. All 12 continuation health records matched their journal positions. The pin and the head match. The subsequent review verified fresh-process restoration.
- [Full Standard science review](PERFORMANCE.md#foundation-science-review-at-25175) completed on row 354 at update 25,175. All ten registered predicates passed across 768 roots and 168 documents. After review, both rolls, all pins, optimizer, cursor and ledger verified. Stage zero remained in force.
- [Binding diagnostic](PERFORMANCE.md#operand-binding-at-25175) completed on row 355 at the same pin. Full CPU replay verified all 2,560 selected programs and 5,120 answer flags. The III suite discovered 72 tests, with 54 passing and 18 explicit opt-ins skipped. Both rolls, all pins and the next-work witness remained unchanged.

### Engineering matrix at intake

| Requirement | Source | Implementation | Verification command | Result | Hardware remaining | Approval remaining |
|---|---|---|---|---|---|---|
| Full-size construction | config.py, model.py, configs/cahokia-iii.toml | Exact tied inventory, group partition, shared DG execution | `P -m cahokia.iii inventory` and `P -m cahokia.iii check-model` | CPU FP32 pass, 79,946,240 | Metal BF16 | Device qualification |
| Hybrid, recurrence, caches | model.py, ../model/delta.py, checks.py | Causal conv, local and global gated attention, delta, scaled messages, clock, distinct invocation state | `P -m cahokia.iii check-model` | CPU pass at 1, 2, 3 | BF16 comparison and sustained context | Device qualification |
| Position-aware interface | reader.py, model.py | Causal progress, occupied roles, unrestricted output, valid status, program projection | `CAHOKIA_III_MLX_CPU=1 P -m unittest discover -s tests/iii -p test_foundation.py` | 7 passed including gradients, attention grouping and BF16 wrap checks | Full backward and learning | Device qualification, then training |
| Digit policy and reference | tokenizer.py | Byte BPE fits, controls, minus, digit isolation, round trips, inflation | `P -m unittest tests.iii.test_tokenizer` | 2 passed | Full corpus memory and inflation | Private preparation |
| Reviewed production inputs | acquire.py, intake.py, eligibility.py, sources.py | Revision and SHA checks, row-level license policies, separate terminal commitment, protected exclusions | `P -m unittest tests.iii.test_acquire tests.iii.test_intake tests.iii.test_data` | 10 passed. See [production record](PROGRESS.md) for private acquisition and packing | Local build | Within eight pooled preparation hours |
| Natural data and replay | sources.py, corpus.py, artifacts.py, limits.py | Audited JSONL and Parquet, grouped split, deduplication, signed catalog use, two token streams and provenance | `P -m unittest tests.iii.test_data` | 5 passed | Real source yield, memory and disk | Rights review and bounded build |
| Verified procedural training and clocks | events.py, execution.py, batch.py, schedule.py | Four-member contrasts, strict WASM, curriculum bags, exclusion and shifted targets | `P -m unittest tests.iii.test_events` | 7 passed, 65,536 public rows audited separately | Real tokenizer and realized training prefix | Private data and training |
| Training | objectives.py, training.py, schedule.py | Whole-update normalization, field/address masks, clipping, rates, exact partition, recomputation and finite checks | `CAHOKIA_III_MLX_CPU=1 CAHOKIA_III_STEP_CPU=1 P -m unittest tests.iii.test_objectives` | 4 passed including one ephemeral FP32 optimizer application. Full CPU JIT attempt stopped. | BF16 compiled accumulation, convergence and sustained resource tests | Device qualification |
| Generation and evaluations | inference.py, scoring.py, protocol.py, evaluation.py | Full-vocabulary cached decoding, WASM, supplied and swapped conditions, language BPB, joint and root scores, paired comparisons | `CAHOKIA_III_MLX_CPU=1 CAHOKIA_III_REVIEW_CPU=1 P -m unittest tests.iii.test_evaluation` | 4 passed separately. 768 roots constructed, one per family executed. | Full trained reviews, paired depth utility | Future review |
| State continuity and archival safety | state.py, snapshots.py, provenance.py | Tree and file checksums, counters, cursor validation, next-input parity, strict restoration | `CAHOKIA_III_IO_CPU=1 P -m unittest tests.iii.test_state` | 3 passed, including fresh-process untrained I/O and corruption rejection. Requires 1,200 MiB of temporary growth in addition to the reserve. | Metal update, rotation and trained moment restore | Device qualification |
| Launch, accounting and control | accounting.py, admission.py, manager.py, limits.py, report.py | Bound digest, short windows, interruption and journal checks, attempt tracking | `P -m unittest tests.iii.test_admission` | 7 checks including proposal, stale ticket, process lock, pause, SIGTERM and lost history refusal with `CAHOKIA_III_ADMISSION_CPU=1`. | Real managed worker | Qualification |
| Device qualification | device.py, worker.py, qualification.py | Full-size calibration, 64-step cap, two-leg proof, review and promotion | [Operator commands](OPERATIONS.md) | Full event geometry on CPU, 128 natural labels, device checks still pending | Compiled training and restore on Metal | Qualification |
| Portable inference | portable.py, inference.py | Separate sealed export, verified engine, stdin demo | `CAHOKIA_III_IO_CPU=1 P -m unittest tests.iii.test_state` | Fresh CPU export load, decode and corruption rejection passed | Campaign export and demo | Separate windows |
| Applied recovery and damaged child | snapshots.py, recovery.py, manager.py, tests/iii/test_boundary.py | Full opening, journal chain, changed optimizer state, fresh interpreter, fail-closed fallback and quarantine | `CAHOKIA_III_BOUNDARY_CPU=1 P -m unittest tests.iii.test_boundary` | Passed in disposable CPU storage including stale-state refusal and one fresh-process application after restore. Requires 2,100 MiB temporary growth. | Managed proof over two charged legs, roll rotation | Qualification |
| Foundation, cross-family exclusion, transfer balance | events.py, batch.py, schedule.py, protocol.py, tests/iii/study.py | Counterbalanced call exposure, gate checks on per-period receipts, register-value partition, independent cell replacement | `P -m unittest tests.iii.test_panels`, `P -m tests.iii.study --stage 1 --batches 1024` | Six tests passed, audited all stages in [data record](DATA.md) | Training retention | Later training |
| Tiers and progression | protocol.py, scoring.py, transfer.py, admission.py, worker.py | Counted scope and language budgets, acquisition and substitution floors, stage-local retention and durable support requirement | `CAHOKIA_III_MLX_CPU=1 CAHOKIA_III_REVIEW_CPU=1 P -m unittest tests.iii.test_panels tests.iii.test_evaluation` | Checked registered tiers, all 64 support roots and a small live untrained CPU review. | Training and charged review costs | Future assessment |
| Protected final | custody.py, admission.py, manager.py, worker.py | Separate committed split, public transfer exclusions, terminal review and spent ticket | `P -m unittest tests.iii.test_custody` | Four public tests passed on exclusion, refusal and one-use logic. No private input opened. | Final execution | Separate final authorization only |
| Performance, graph shape and cache | profile.py, model.py, qualification.py, training.py, report.py | Synchronized isolated transformations, finite checks, cache alternatives, grouped-query output and gradient parity, actual host and executor | `P -m tests.iii.test_profile` and repeat with `--bf16`, see [measurements](PERFORMANCE.md) | Three CPU profiles per precision, matching digests. BF16 short-cache and reset verification at each depth. | Actual compiled device measurements | Qualification |
| Recurrent measurement | model.py, dynamics.py, protocol.py, qualification.py | Per-invocation activations, message ablations and loss gradients on identified inputs | `CAHOKIA_III_MLX_CPU=1 P -m unittest tests.iii.test_dynamics` | Two passed. Exact FP32 forward and gradient identity, BF16 all depths and both controls, unchanged tensor digest | Metal parity and learned utility | Qualification then released reviews |
| Return following and program evidence | execution.py, evaluation.py, protocol.py, scoring.py | Overflow-sensitive tape comparison, edit strata, full-vocabulary rank and conditional likelihood checks | `P -m unittest tests.iii.test_events` and `CAHOKIA_III_REVIEW_CPU=1 P -m unittest tests.iii.test_evaluation.LiveReview` | Real Wasmtime counterexample and matched eager CPU review passed | Learned outcomes | Released evaluation |
| Review economics | report.py, accounting.py | Protocol-specific charge, uncommitted attempts and remaining-campaign projections | `P -m unittest tests.iii.test_admission.Bounds.test_accounting` | Real disposable ledger, abrupt exit, unrelated-tier refusal and arithmetic passed | Actual III timing unavailable | Approved training and matching completed review |
| Rotation and storage | snapshots.py, admission.py, recovery.py, report.py | Pin-aware capacity before and after rotation and quarantine | `P -m cahokia.iii capacity`, `CAHOKIA_III_BOUNDARY_CPU=1 P -m unittest tests.iii.test_boundary` | Three full-size public publications, hard-linked pin, surviving verified parent and quarantined damaged child passed | Volume and memory at launch | Preflight only until approved |
| Bounded source processing | artifacts.py, sources.py, corpus.py, tokenizer.py | Incremental guard checks, file and column validation, oversized lines, duplicate keys, failed staging | `P -m unittest tests.iii.test_data tests.iii.test_tokenizer tests.iii.test_custody` | 11 passed on public inputs | Production yield and native BPE peaks | Approved data release |
| III storage authorization | artifacts.py, __main__.py | Measure the full project under the approved +15 GB extension. Enforce the original floors. | `P -m cahokia.iii storage` and `P -m unittest tests.iii.test_admission.Bounds.test_project_allowance` | Exact cap, 2 GiB transient, 15 GiB reserve and over-cap refusal passed | Recheck at admission | Extension approved. No acquisition authorized |
| Qualification evidence binding | admission.py, worker.py, state.py, qualification.py, snapshots.py | Full pre/post digests, device and shape checks, recovery binding | `CAHOKIA_III_CALIBRATION_CPU=1 P -m unittest tests.iii.test_calibration` | Eager BF16, full event batches, shortened 128-target natural, all depths passed. CPU proof rejected for admission. | Full-sized natural batches, JIT and calibrated Metal state | Later qualification only |

## Reproduce the release checks

Run serially on a clean Apple Silicon checkout with the frozen MLX environment and both campaign locks free. The opt-in flags select the CPU. The full-size storage tests create and remove their own temporary data. A future device run needs separate approval.

```sh
uv run --frozen python -m cahokia.iii check-model
CAHOKIA_III_MLX_CPU=1 CAHOKIA_III_STEP_CPU=1 CAHOKIA_III_PROFILE_CPU=1 uv run --frozen python -m unittest tests.iii.test_foundation tests.iii.test_dynamics tests.iii.test_objectives tests.iii.test_profile
CAHOKIA_III_MLX_CPU=1 CAHOKIA_III_REVIEW_CPU=1 uv run --frozen python -m unittest tests.iii.test_evaluation tests.iii.test_panels tests.iii.test_events
CAHOKIA_III_IO_CPU=1 CAHOKIA_III_ADMISSION_CPU=1 uv run --frozen python -m unittest tests.iii.test_data tests.iii.test_tokenizer tests.iii.test_custody tests.iii.test_admission tests.iii.test_state
CAHOKIA_III_BOUNDARY_CPU=1 uv run --frozen python -m unittest tests.iii.test_boundary
CAHOKIA_III_CALIBRATION_CPU=1 uv run --frozen python -m unittest tests.iii.test_calibration
```

At `0c3c83e` the groups passed 14, 17, 21, 1 and 1 checks respectively with zero skips. Default discovery runs 36 and skips 18 opt-in tests. [Actual timings](PERFORMANCE.md) use the CPU unless explicitly identified otherwise.

## Isolated foundation repair preparation

| Work | Implementation | Verification | Boundary |
| --- | --- | --- | --- |
| Matched subtraction and retrieval | `scripts/iii_foundation/binding.py`, `scoring.py` and `diagnostic.py` | [Metal measurement and CPU replay](EVALUATION.md#binding-receipt-replay) completed across 64 roots, 320 scenarios and 5,120 generations | One parent only. No matched training comparison or stage advancement |
| Echo continuation | `scripts/iii_foundation/readout.py` | Verified the 64 registered pairs, including the 40 short genuine targets, role alignment and terminal labels | Selector and vocabulary ranks require separate inference authority |
| Action pairing | `scripts/iii_foundation/curriculum.py` | Replayed 2,096 consumed batches, independently checked 8,384 action rows and audited the next 256 event batches per variant with overlap rejection | Offline only. No changes to registered source, optimizer or worker |
