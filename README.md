# Cahokia · Recurrent language modeling on Apple Silicon

**[Cahokia IV — Assembly](docs/iv/BUILD.md#current-execution) is paused at update 109,545.** At Luke’s request the supervisor stopped on December 27, 2026. All 379,949,056 natural targets (34.55% of plan) and 268,544 procedural presentations are saved. Both rolling checkpoints passed verification. No worker remains active.

IV started with a fresh corpus, byte BPE, model and optimizer. The [architecture](docs/iv/ASSEMBLY.md) combines a recurrent language model, learned occurrence memory and a causal program decoder with the bounded numerical executor. Native MLX uses Metal on AC or battery. No earlier weights or tokenizer are imported.

[Verified material](docs/iv/DATA.md#verified-material) supplies up to 1,199,964,160 balanced natural targets and 6,623,156 separate answer targets. [IV passed native qualification](docs/iv/BUILD.md#native-qualification) on M3 Pro Metal at 512 updates. Mixed pretraining continued from that checkpoint toward 1,099,694,080 natural targets. The [main review](docs/iv/REVIEW.md#main-decision) supported continuing this trajectory. Luke directed a [targeted treatment change](docs/iv/REVIEW.md#treatment-change-at-100356) at 348,835,840 natural targets. It preserves learned state and the original schedule. The blind evaluation remains sealed.

**[III.3 retired](docs/iii/COMPOSITIONAL.md) at update 55,494.** Row 484 closed at operator request with all applied updates saved. The registered 76,369 comparison was never scored. [Training evidence](docs/iii/COMPOSITIONAL_TRAINING.md) · [Interim paper through row 478](docs/Cahokia-III-Compositional-Generalization.pdf) · [Public closure record](docs/figures/iii-compositional-retirement.json)

**Historical availability.** The operator [retired all private I–III weights](docs/iv/BUILD.md#retirement-and-fresh-inputs), including the fallback. Prior results, reproduction from public aggregates and source definitions remain available. Historical operating instructions below are archival. For live status use `uv run --frozen python -m cahokia.iv.campaign`.

### Review Assembly

**[Main review at 81,068 updates](docs/figures/iv-main.json).** After 283,000,832 natural labels, the model solved **88/554 calculations (15.9%)** with proof on 320 development worlds. It gave 355/554 clean numerical lookups, made 8/606 unnecessary calls and read 674/674 verified returns correctly. Counterexamples disproved 34 programs that produced the right number.

**Where it improved.** On the same requests used at [opening](docs/figures/iv-opening.json), strict success rose from 10/111 to 17/111. The paired change was +6.31 points, 95% interval +0.90 to +11.61. Four of seven net gains came from commerce. Python and pooled prediction cost also fell on identical bytes.

**Where it still fails.** Only 7/136 calculations with revisions succeeded. No clock contrast was solved on both sides. Every unfamiliar subtraction began with a load. Six of the 70 requests succeeded by subtracting from that register. The [investigation](docs/iv/REVIEW.md#investigation-of-remaining-failures) found strong wording associations in the training data and continuing problems selecting operands. This assessment predates the repair.

**[Repair and restart](docs/figures/iv-repair.json).** All eight heads in the first occurrence layer focused almost entirely on one token. Even the best found the name attached to a number only 11 times in 745. We bounded that attention, added direct supervision for the name and reworked the unconsumed event batches. Training continued on Metal with the same weights and optimizer. A fresh process verified update 100,612 and the next scheduled batch. Across the first and last 2,048 updates after the repair, the model’s [direct pointer accuracy](docs/iv/REVIEW.md#learning-after-the-repair) rose from 28.3% to 46.1%. First-instruction accuracy moved from 37.8% to 38.8%. Across all 1,593 revised event batches, both first instructions were correct on 3/460 argument reversals and 0/599 clock contrasts. The examples and curriculum mix changed. Transfer after the repair remains unmeasured.

[Illustrated interim study (PDF)](docs/Cahokia-IV-Assembly.pdf) · [Measurements and reproduction](docs/figures/README.md#iv-assembly) · [Operating guide](docs/iv/BUILD.md#current-execution) · [Export and CLI](docs/export.md#cahokia-iv)

![Language prediction on fixed held-out bytes and operation versus full write accuracy in consecutive training windows](docs/figures/iv-learning.svg)

To verify the public IV evidence without private data, use Python 3.12 and the locked dependencies. Run these checks in an independent checkout.

```sh
uv run --frozen python -m scripts.iv_budget
uv run --frozen python -m scripts.iv_material_report
uv run --frozen python -m scripts.iv_progress --check docs/figures/iv-progress.json
uv run --frozen python -m scripts.iv_health
uv run --frozen python -m scripts.iv_forecast
uv run --frozen python -m scripts.iv_review opening --check
uv run --frozen python -m scripts.iv_review main --check
uv run --frozen python -m unittest discover -s tests/iv -p 'test_*.py'
```

The procedures below describe earlier releases. Use [IV recovery](docs/iv/BUILD.md#recovery-with-one-durable-cursor) for the paused trajectory.

## Previous results

**[Cahokia III.2 Deliberation](docs/iii/DELIBERATION_RESULTS.md) reached 30% of its text goal. III.1 at 40,783 was the last qualified fallback.** Both 76,369 models solved 896/896 arithmetic questions. III.2 made fewer unnecessary calls, down from 24 to 2 on Standard and 11 to 4 on transfer. Clean Standard number lookups fell from 553 to 523 out of 896. It solved 54/128 current calculations and no complete Standard time transitions.

[**Read the illustrated research draft (PDF, 35 pages)**](docs/Cahokia-III-Deliberation.pdf) · [Native results](docs/iii/DELIBERATION_REVIEW.md) · [Matched diagnostics](docs/iii/DELIBERATION_DIAGNOSTICS.md) · [Figures and reproduction](docs/figures/README.md#deliberation-research-draft)

The **[independent state test](docs/iii/DELIBERATION_RESULTS.md#independent-evaluation)** required each calculation to survive two display orders and two sets of names. III.2 solved **33/192** against **52/192** for the control, a decline of 9.90 percentage points (paired 95% interval −18.75 to −1.56). On independent multi-step calculations it improved from **0 to 147/512** with verified programs and exact answers. The historical scoring method credited another 89 programs that failed when the inputs changed. Verification closed the release on row 465. The model did not advance to composition.

![III.1 and III.2 compared at 76,369 updates, with minimums for recovery and preservation](docs/figures/iii-deliberation-result.svg)

**Training on a single M3 Pro.** The [last training row](docs/iii/DELIBERATION_TRAINING.md) closed on December 18, 2026 at 09:58:58 UTC with **76,369 updates applied and saved**. The model trained at 3,168 text targets per charged second. All 68 complete timing blocks cleared the investigation threshold.

| Progress at the milestone | Completed | Goal | Share |
| --- | ---: | ---: | ---: |
| Full text plan | 283,398,144 | 944,656,384 | 30.00% |
| Text exposure for this assessment | 283,398,144 | 283,398,144 | 100% |
| Updates since migration | 27,208 | 27,208 | 100% |

The text counts include earlier training. The update count covers the successor only. The [assessment](docs/iii/DELIBERATION_PROTOCOL.md#decision) compares two checkpoints that saw the same amount of text. The new architecture and new practice tasks changed together. The tests measure the combined effect. The protected final evaluation stays sealed.

**Qualified at 49,289.** The 82,051,792-parameter successor carries forward the model and optimizer from 49,161. Its [incoming measurement](docs/iii/DELIBERATION_BASELINE.md) found 686/896 Standard numerical answers, 68/128 correct current computations and 164 unnecessary transfer calls. The first 128 successor updates preserved 24/24 verified numerical answers on a small health screen. [Evidence](docs/iii/DELIBERATION_DATA.md) · [Handoff](docs/iii/PROGRESS.md) · [Operations](docs/iii/OPERATIONS.md)

**Historical transition.** The last [III.1 training ticket](docs/iii/BINDING_TRAINING.md) closed early at **49,161 applied and saved**. The trajectory added 30,883,840 natural targets at 3,069.89 per charged second. The operator ended the Binding comparison before its planned endpoint. It has no scientific verdict. That checkpoint is now the immutable migration source.

The [paper](docs/Cahokia-III-Deliberation.pdf) opens with a one-page guide to the findings. Pages 12–19 explain migration, architecture and training. Pages 20–31 trace errors from the initial decision to call the calculator through to the final answer. Pages 32–35 give costs, recommendations and links to the underlying records.

## Completed elementary control

**[III.1 at 76,369](docs/iii/EXTENSION_RESULTS.md) completed the 30% review.** After [35,586 additional updates](docs/iii/EXTENSION_TRAINING.md), the model answered all 896 crossed arithmetic questions with supported exact computations. It solved all 256 register and 256 edit requests. Standard supported exact computation nevertheless fell from 900 to **843/1,408**. Unnecessary calls rose from zero to **24/1,216**, failing the companion requirement. Composition remains closed.

The total clean direct score rose from 747 to 759. Time and missing-clock answers account for that increase. On numerical retrieval alone, performance fell from 651 to **553/896**. The model recognized missing time on 64/64 direct scenarios and solved **0/64** complete threshold transitions. Pooled and Python bits per byte improved. The [paired results](docs/iii/EXTENSION_REVIEW.md#change-since-the-revised-40783-checkpoint) separate changes in individual tasks from uncertainty over independent scenarios.

**Decision.** Keep the revised 40,783 checkpoint as the qualified starting point. Preserve 76,369 as the control for a [registered curriculum correction](docs/iii/BINDING.md). The release closed on ledger row 449. [Full results](docs/iii/EXTENSION_REVIEW.md) · [Closure and replay](docs/iii/OPERATIONS.md#extension-closure-and-replay)

![Changes from the revised elementary checkpoint](docs/figures/iii-extension-effects.svg)

## Earlier matched comparison

**[III.1 at 40,783](docs/iii/RETENTION_RESULTS.md) qualified for continued elementary training.** The revised curriculum recovered both retention failures on Standard development. Clean direct responses rose from 524 to **747/1,216** and current record computations from 3 to **90/128**, with zero unnecessary calls. Overall supported exact autonomous answers rose from 545 to **900/1,408**. Both arms started from the corrected foundation and used the same 11,283 natural batches. Starting weights, optimizer moments, architecture and optimization settings matched.

![Corrected foundation and both matched elementary endpoints](docs/figures/iii-retention-standard.svg)

The [full Standard review](docs/iii/RETENTION_REVIEW.md) passed every historical requirement. Two limitations are particularly clear. Current sums always used the first and third values, failing in one [display order](docs/iii/RETENTION_REVIEW.md#display-order-and-obsolete-values). No complete clock transition succeeded. This is one matched trajectory per curriculum at 16.11% of planned natural exposure.

On [independent transfer](docs/iii/RETENTION_PANELS.md#independent-procedural-transfer) the revised model gave 708 clean responses against the control’s 511 and 937 supported exact answers against 576. Direct transfer remains below the corrected foundation’s 760. It read 396/400 long crossed results versus the control’s 26. When the two initial records traded places, no current sum was correct in [both orders](docs/iii/RETENTION_PANELS.md#holding-the-query-fixed). The comparison closed on ledger row 445. No stage change was made.

[Results and limitations](docs/iii/RETENTION_RESULTS.md) · [Checkpoint handoff](docs/iii/OPERATIONS.md#retention-endpoint-custody) · [Prospective protocol](docs/iii/RETENTION.md) · [Material and shortcut checks](docs/iii/DATA.md#matched-retention-material) · [Losses, speed and health](docs/iii/RETENTION_TRAINING.md) · [Paired effects](docs/iii/RETENTION_REVIEW.md#standard-development-paired-effects) · [Execution record](docs/iii/PROGRESS.md)

## Historical control

**The original III.1 elementary control reached update 40,783.** The [closing review](docs/iii/ELEMENTARY_REVIEW.md) passed all 14 native elementary checks. Two retention checks failed. Clean direct answers fell from 739 to 524 of 1,216 and supported exact record updates fell from 66 to 3 of 128. Program edits improved from 208 to 256 of 256. No false calls occurred. The model remains at stage one after 152,215,552 natural targets, 16.11% of its schedule.

![Five checkpoints on identical development requests](docs/figures/iii-confluence-elementary-standard.svg)

[Training record and graphs](docs/iii/ELEMENTARY_RESULTS.md) · [Paired changes](docs/iii/ELEMENTARY_REVIEW.md#standard-development-paired-effects) · [Record failures](docs/iii/ELEMENTARY_REVIEW.md#updating-a-record) · [Verified checkpoint and next step](docs/iii/PROGRESS.md)

## Matched foundation results

The single correction remains the strongest checkpoint across the registered criteria. On [768 separate transfer scenarios](docs/iii/EVALUATION.md#transfer-after-correction) at 28,247 it gave 577/1,408 supported exact computations, 760/1,216 clean direct replies and zero false calls. It failed every complete clock transition and register contrast. [Natural text and Python](docs/iii/EVALUATION.md#natural-continuation-and-recurrent-depth) · [Four-way transfer comparison](docs/iii/COMPARISON.md#transfer) · [Stage transition](docs/iii/CONFLUENCE.md#elementary-transition)

**[Cahokia III.1 Confluence](docs/iii/CONFLUENCE.md) qualified for elementary training.** The 79,968,063-parameter correction passed all ten foundation conditions and all 13 [release checks](docs/iii/CONFLUENCE.md#correction-decision) at 28,247. It produced 610 supported exact answers on 1,408 computational requests and 739 clean replies on 1,216 direct requests, with zero false calls. Pooled and Python bits per byte improved by 5.60% and 5.95% over the original III foundation. [Paired results](docs/iii/COMPARISON.md) · [Training measurements](docs/iii/PERFORMANCE.md#corrective-metal-window) · [Current handoff](docs/iii/PROGRESS.md)

![Original III, matched control A, first Confluence and corrected Confluence](docs/figures/iii-confluence-repair-standard.svg)

The [first III.1](docs/iii/CONFLUENCE.md#registered-decision--december-16) failed retrieval, false calls and Python retention. The [single correction](docs/iii/REPAIR.md) started again from the same authenticated foundation and optimizer, preserved the natural training order, balanced signed arithmetic and paired requests, varied identifiers and halved the three learning rates. Each trajectory saw 11,534,336 new natural targets. The design tests the package as a whole.

**Limitations.** Reversed wording regressed to 0 and 2 complete pairs on two sets of 384 requests. The correction solved no complete clock transitions or register pairs. Even among valid calls, 501 returned a wrong value. The protected final panel remains sealed. [Failure analysis](docs/iii/EVALUATION.md#corrective-comparison) · [Earlier health observations](docs/iii/PERFORMANCE.md#correction-health-at-26913)

**Cahokia III passed all 10 [foundation science checks](docs/iii/PERFORMANCE.md#foundation-science-review-at-25175).** The M3 Pro run remains stopped at update 25,175 after 94,466,048 natural targets and 33,536 fresh procedural examples. Standard copied 63/64 numbers and answered both the genuine and substituted result exactly on 40/64 roots. On the same 84 documents used at two hours, bits per byte improved from 1.72288 to 1.47347.

**Original III at 25,175.** Only 208/1,408 required presentations combined a supported program, correct execution and exact terminated answer. In 64 subtraction questions the writer [always chose the same operand order](docs/iii/PERFORMANCE.md#subtraction-order-reversed), succeeding on 22 and failing on 42. A [separate diagnostic on familiar inputs](docs/iii/PERFORMANCE.md#operand-binding-at-25175) found the reader faithfully reported all 142 wrong program results. No root passed both subtraction directions in both display orders. Changing the wording flipped every routing decision. The [handoff](docs/iii/PROGRESS.md#frozen-and-targeted-operand-investigation) records that investigation and its limits.

**[Operand investigation](docs/iii/OPERAND.md) · December 15 · Focused gain, failed retention.** A small learned prefix selector chose both requested literals on 2,304/2,304 fresh three-record subtractions and 2,184/2,304 with unseen names. Reversing the grammatical order gave **0/2,304**. Each condition contains 64 independent groups. In [cached autonomous generation](docs/iii/OPERAND.md#autonomous-execution), complete retrieval and computation pairs rose from 335 to **2,016/2,304** on the familiar format. The router made no calls under either changed wording. On [full development](docs/iii/OPERAND.md#development-retention-veto) the selector lost all 28 record-update successes and reduced supported exact answers from 208 to 204 of 1,408.

**[Wording control](docs/iii/OPERAND.md#wording-transfer-result) · Closed at row 398.** Practice in both word orders raised ordered address accuracy from 0 to 2,304/2,304 on a taught reversed form with new facts. On a different reverse construction it got the left address right every time and the right only 565 times. No group passed both new constructions. Keep the production checkpoint unchanged. [Reproduce both comparisons](docs/iii/OPERATIONS.md#operand-evidence-replay).

![The right operand failed disproportionately on new reversed wording.](docs/figures/iii-roles.svg)

**[Three-record experiment](docs/iii/PERFORMANCE.md#three-record-binding-result) · December 15 · No-go.** The fourth isolated successor completed 3,072 updates. Adding an irrelevant record to half the action roots reduced complete retrieval and calculation pairs from 129/768 to 75/768. Neither endpoint handled both subtraction directions on any of 384 displays. On familiar two-record subtractions the candidate selected the first record twice in all 256 cases. Supplying the correct numerical return yielded 256/256 exact replies. The experiment failed retention and remains separate from production.

![Three-record address choices shifted from mainly second minus third to third minus first or itself. Neither writer supported both directions on any display.](docs/figures/iii-three-record.svg)

**[What transferred](docs/iii/PERFORMANCE.md#choice-fit-and-transfer-result) · December 15.** On fresh two-record questions, the routing experiment solved both retrieval and calculation on 29/128 pairs versus 2/128 for the control. Rephrasing only the directive verbs reduced this to 5/128. Adding one irrelevant record reduced it to zero. Both models chose that record as the right operand every time. This motivated the [operand selection test](docs/iii/PROGRESS.md#next-experiment-after-fit). Production remains stopped.

**[Semantic routing result](docs/iii/PERFORMANCE.md#semantic-routing-result) · December 15.** A third isolated successor distinguished some requests containing the same words. It separated 29/240 held-out retrieval and calculation pairs, up from zero. It also called unnecessarily on 199/240 retrievals. Neither model correctly performed both tasks on a single pair. Supplying verified values gave both models 240/240 exact replies. We rejected the change and preserved the production checkpoint.

**[Matched training result](docs/iii/PERFORMANCE.md#matched-foundation-result) · December 15.** Two isolated successors completed 3,072 updates each. Paired practice eliminated repeated operands on familiar subtractions but selected reverse display order every time. Neither arm solved both directions under both displays on any of 64 roots. The same 247/1,408 cases succeeded end to end in both arms. The candidate failed copying and Python retention. Production remains unchanged. The [subsequent study](docs/iii/DATA.md#routing-practice-at-28247) tested different practice for choosing whether to call.

**[What changed at 22,181](docs/iii/PERFORMANCE.md#writer-and-reader-diverge)** · On the same small health panel, exact answers given verified results rose from 4/24 to 19/24 while correct autonomous computations fell from 6/23 to 1/23. On one problem repeated under four clock settings, the writer selected the first operand twice. At 23,771 the model recovered five supported joint answers across just two problems. The [full training-data audit](docs/iii/PERFORMANCE.md#reconstructing-supervision) found correct action labels but scarce same-operation reversals and a perfect wording cue for calls. These observations precede the endpoint.

In the [first two-hour review](docs/iii/PERFORMANCE.md#two-hour-development-assessment), Standard copied 14/16 numbers and chose the right action on 11/16 matched pairs. Only 12/352 required presentations combined the right call, value and terminated answer. Eleven of those had supporting programs. No neutral result pair followed both the genuine and substituted values exactly. See the [90-minute observation](docs/iii/PERFORMANCE.md#90-minute-health-update), [training costs](docs/iii/PERFORMANCE.md#first-broad-endpoint--december-14-2026) and [handoff](docs/iii/PROGRESS.md).

[III design](docs/iii/MASTER_PLAN.md#implemented-design) · [Progress](docs/iii/PROGRESS.md) · [Verification matrix](docs/iii/COVERAGE.md) · [Historical evidence](docs/research-report.md)

### Review the III implementation

The [configuration](configs/cahokia-iii.toml) specifies **79,946,240 trainable parameters**, including 101,120 in the [learned numerical selector](src/cahokia/iii/reader.py). The [model](src/cahokia/iii/model.py) shares a delta-memory and global-attention pair across one, two or three invocations. A program comes from the first invocation. Verified results reach the recurrent computation and a learned decimal-place selector. The ordinary tied decoder generates the answer.

[Data contract](docs/iii/DATA.md) · [Training kernels](src/cahokia/iii/training.py) · [Evaluation protocol](docs/iii/EVALUATION.md) · [Cached inference](src/cahokia/iii/inference.py) · [Qualification and recovery](docs/iii/OPERATIONS.md)

```sh
uv run --frozen python -m cahokia.iii inventory
uv run --frozen python -m cahokia.iii storage
uv run --frozen python -m unittest discover -s tests/iii
# Apple Silicon with MLX, CPU only, no checkpoint or training required
uv run --frozen python -m cahokia.iii check-model
```

The public tests include real tokenization, packing and verified Wasmtime execution. See the matrix for the optional full-size CPU checks. The [worker](src/cahokia/iii/worker.py) implements bounded admission, fresh-process recovery, gated stage transitions and read-only assessment and export. Disposable CPU checks applied two full-size opening updates across a fresh interpreter, verified optimizer continuity and roll rotation, tested a separate export and rejected damaged state. The [production corpus](docs/iii/DATA.md#production-corpus--december-14-2026) provided 944,656,384 shifted targets. The [Metal proof](docs/iii/PERFORMANCE.md#production-metal-opening--december-14-2026) passed after 16 updates, including fresh-process restore and two verified recovery generations. The repeated opening tests learning on a fixed batch. See the [run record](docs/iii/PROGRESS.md) for actual consumption and development evidence.

The operator expanded the **III storage allowance** by 15 GB. III measures the entire project against 41,843,545,600 bytes, keeps 2 GiB for temporary checkpoints and preserves 15 GiB of free system space. The archival CLI still reports the historical ceiling.

## Cahokia II · Closed research lineage

Cahokia II is a **97,536,768-parameter** decoder trained from scratch on an 18 GiB Apple M3 Pro. Can a small model select a program, use its verified result between passes and answer a time-dependent question correctly? We study one backbone with a recorded training history and separately measured readouts. Our contribution is the integration and measurement. [Prior work and attribution](docs/research-report.md#cahokia-ii-methods-and-attribution) · [Source review](docs/research-sources.md)

## II.3b · Better digit selection, weak transfer

**Closed. Neither reader qualified.** We compared two fresh 102,912-parameter readouts trained sequentially on the same frozen backbone and the same 8,192 examples. Spelling numerical targets one digit at a time raised exact answers with verified results supplied from **0/96 to 4/96**. Correct lengths fell from 62 to 38. Neither arm solved any of 64 fresh transfer cases.

With autonomous tool use the digit candidate completed **1/16** required computations with the right result, exact reply and end-turn. The language scores were unchanged. The broad worker remains paused at 77,604.

A [follow-up analysis of the saved responses](docs/research-report.md#ii3b-prefix-and-position-study) found that the digit-trained reader chose end-turn after **92/96** correct answers supplied as individual digits and **25/96** supplied as BPE tokens. Even with the correct sign and first digit supplied, it completed only 7/96 answers. The [proposed position test](docs/progress.md#bounded-position-test) is deferred.

[Paired results](docs/research-report.md#ii3b-results) · [Aggregate](docs/figures/ii23b-aggregate.json) · [Reproduction](docs/figures/README.md#ii3b-aggregates) · [Handoff](docs/progress.md#ii3b-handoff) · [III feasibility](docs/cahokia-ii.md#clean-start-after-ii3)

![Standard results for BPE and individual-digit supervision on supplied, transfer and autonomous trials](docs/figures/ii23b-aggregate.svg)

## II.3 · A learned sign and an unresolved magnitude

**Paused after a failed qualification.** We trained a 102,912-parameter readout for 512 updates on the frozen II.1 backbone, retaining II.2 and all its compute charges. With verified results supplied, signs improved from 47 to **96/96**, and changing the value changed 60 replies. **Zero of 96** were exact. On the original 16 required tasks the ordinary decoder produced one correct program, result and terminated answer together. All 72 language documents and 64 independent Python repositories retained identical loss. No training window is open.

[Results and limitations](docs/research-report.md#ii3-readout-screen) · [Aggregate](docs/figures/ii23-screen.json) · [Handoff](docs/progress.md#ii3-handoff) · [Earlier causal audit](docs/research-report.md#ii3-causal-audit) · [Clean-start assessment](docs/training-plan.md#cahokia-iii-feasibility)

![Cahokia II.3 paired numerical and autonomous outcomes](docs/figures/ii23-screen.svg)

## Cahokia II.2 · Paused at 77,604

**No further training is authorized.** The [serialization screen](docs/research-report.md#ii2-serialization-screen) used 17 min 51 s of charged training and stopped at its update cap. The retained `ii22-screen` generation has 301,416,448 natural targets and 63,984 fresh events. We kept the II.1 backbone, decimal reader and optimizer, qualified a smaller delta solve and tested more frequent verified serialization.

At Standard depth, 27/28 register pairs produced two correct values, yet **0/84 transfer scenarios** had both values and both exact answers. Supplying a verified result gave 1/96 exact answers and zero replies changed on the same-sign swaps. The only joint success among the 16 original required calls failed a program perturbation check. False calls rose from 3 to 9 of 16. Relative Python BPB deteriorated 2.19%.

![Verified numerical return and autonomous performance](docs/figures/ii-serialization.png)

[State and restart proof](docs/checkpoints.md#ii2-screen-boundary) · [Paired evaluation](docs/evaluation.md#ii2-screen-evaluation) · [Reproduce the figure](docs/figures/README.md#ii2-serialization) · [Handoff](docs/progress.md#ii2-screen-handoff)

## Cahokia II.1 · Earlier two-hour review

The [controlled refinement](docs/research-report.md#cahokia-ii1) continues the same model. The operator superseded the 48-hour plan at **71,502** after 26.55 II broad hours. The early pin had reached 1.42924 BPB yet solved **0/128** crossed additions given verified returns. II.1 changes the numerical input, the examples and the supervision together. All 97,536,768 parameters remain accounted for. The trained language backbone and global optimizer steps carried over.

**Decision, December 13.** Keep the [two-hour checkpoint](docs/checkpoints.md#ii1-boundary) at **76,804**. Standard improved from 0 to **24/28** register scenarios with both computations correct. On the original panel, **0/16** required computations produced both a correct value and a correct final answer. Even supplied verified returns yielded **0/128** exact additions. Language held at 1.42270 BPB. The [frozen numerical criteria](docs/evaluation.md#ii1-decision-rules-frozen-before-its-first-update) failed. No six-hour run.

![Paired computation and end-to-end outcomes at Standard depth](docs/figures/ii-results-76804.png)

**Pre-screen II.2 investigation.** Increasing the numerical contribution fourfold changed no correct target places (25/290) and recovered no exact replies (0/96). On the same 32 novel numbers the model copied 13 visible values and read zero verified hidden returns correctly. The [diagnostic study](docs/research-report.md#ii2-investigation-at-the-frozen-two-hour-pin) identifies a sign bias and a [separate cache failure](docs/qualification.md#ii2-read-only-checks). The [serialization candidate](docs/data.md#ii2-serialization-candidate) was subsequently admitted for the [single bounded test](docs/training-plan.md#ii2-qualification-proposal).

**II.1 references** · [Training source at c9da113](https://github.com/lukifer23/Cahokia-98M-MLX/tree/c9da113f767a3dc5f8ce2172e7f360181c190ca5) · [Migration](docs/checkpoints.md#ii1-boundary) · [Curriculum](docs/data.md#ii1-verified-returns) · [Results and risks](docs/research-report.md#two-hour-decision) · [Reproducible evidence](docs/figures/README.md#ii1-refinement) · [Live status procedure](AGENTS.md)

## Cahokia II

```text
input → convolution / local / global stem → [delta memory → global attention] × depth → suffix → tied scores
                                                ↑
                               event clock, learned message, checked WASM return
```

The same pair runs one, two or three times. A generated call marker can activate a learned writer with eight instruction slots. A fixed local WebAssembly module executes bounded integer operations, with independent checking of every result. A later pass receives a verified 48-feature return, with binary value bits in II and decimal place features in II.1. Fast receives it before the suffix. UTC and elapsed time come from an explicit event record. See the [architecture and parameter inventory](docs/cahokia-ii.md), [actual configuration](configs/cahokia-ii.toml) and [model card](MODEL_CARD.md).

**First review · December 11, 2026.** At update 532 the model had seen **2,002,944 natural-text targets**. Standard scored **2.45572 bits per byte** on 72 documents. All three depths answered **1/32** development cases exactly and made **zero tool calls**. The worker restored the same model and optimizer, saved update 533 and resumed toward its first 24 charged hours. [Review and limits](docs/research-report.md#cahokia-ii-at-two-million-text-targets) · [Progress](docs/progress.md#cahokia-ii-first-review) · [Checkpoint evidence and figures](docs/figures/README.md#cahokia-ii-opening)

**24-hour review · December 13, 2026.** Update **64,622** is pinned with 251,392,000 natural targets and 51,680 fresh procedural examples. Standard reached **1.43644 BPB** and perplexity 48.80. Moving from Standard to Deep helped 53 of 72 documents but saved only 0.00013 BPB. [Results and uncertainty](docs/research-report.md#cahokia-ii-at-24-broad-hours) · [Comparison with Cahokia I](docs/research-report.md#language-through-230-million-text-targets)

**The writer struggles when the operation changes.** Standard called on 13/16 required and 12/16 unnecessary prompts. Four calls returned the right value and 2/32 answers were exact. On a separate matched panel it got 28/28 familiar register values and 0/28 after an operation edit. No family had a single pair with both values correct. The [post-24-hour curriculum](docs/data.md#mixed-procedural-continuation) kept half the familiar examples and varied operations, retrieval, timed updates and program structure on the same trajectory. [Recovery record](docs/progress.md#cahokia-ii-at-24-hours) · [Reset correction](docs/qualification.md#day-one-qualification) · [Early decision](docs/research-report.md#why-we-intervened-early)

**What reached the writer?** The first 47 mixed updates through 65,551 included 373 reference programs with 98 distinct instruction and address sequences. Day one contained just 16 distinct programs. The [exposure audit](docs/research-report.md#which-instructions-received-supervision) shows where the old data allowed shortcuts. The [paired review](docs/evaluation.md#paired-48-hour-review) was adapted for the early comparison.

**First periodic check after the switch.** At update 65,988 Standard scored 1.43164 BPB. All 28 calls executed, zero produced the requested value and 5/32 responses were exact. The [breakdown](docs/research-report.md#first-periodic-observation-after-the-switch) explains why exact responses alone can mislead.

**Can it read the number?** The [reader audit](docs/research-report.md#what-the-numerical-channel-can-distinguish) found all 80 exploratory return vectors in day-one supervision. But the probes omitted clock readings, and the reader strongly separates negative from nonnegative values. Nine of ten historical result substitutions also changed sign. The [controlled tests](docs/evaluation.md#clock-and-return-identification) isolate exact numerical value, clock availability and program choice.

![Language, autonomous calls, objectives and message gates](docs/figures/ii-monitor.png)

Broad training uses 1,024-token sequences. A [read-only forward and backward measurement](docs/long-context.md#measured-backward-cost) on the full checkpoint reached 16,384 positions at 5.68 GiB peak MLX allocation. Long-context training, reliable instruction following and packed deployment remain open.

Read the current local state without starting a job.

```sh
uv run --frozen cahokia status cahokia-ii
uv run --frozen cahokia run-report cahokia-ii
uv run --frozen cahokia campaign-report
uv run --frozen cahokia storage --peak-gib 2
```

The training corpus, checkpoints, prompts, answers and raw logs remain local. A fresh checkout contains the code and sanitized measurements. See [operations](AGENTS.md) before launching anything.

## Cahokia I · frozen historical results

The first model stopped at update **90,668** with **371,376,128 durable targets** and **33.28 charged broad hours**. Its checkpoint, optimizer and measurements are separate from Cahokia II. Both use the verified 24-part corpus and tokenizer. The second initialization starts its own exposure count.

**Prediction improved unevenly.** On 72 fixed documents, Standard scored **1.42620 bits per byte**, a 0.38% gain over day one that missed the interim threshold. Educational text and Wikipedia improved. Python worsened on 60 of 64 independent repositories. Recent training exposure differed sharply between the two checkpoints.

The second pass improved 70 of 72 documents. The third improved eight. Standard benefited from correct history beyond 64 tokens, but no depth generated a valid answer on the structured factual-edit challenge. The current base model is unsuitable for instruction following.

**Checkpoint averaging improved language loss, with mixed task results.** The [four-pin mean](docs/research-report.md#sensitivity-to-checkpoint-choice) reached **1.30833 BPB** in a read-only experiment. It improved longer lookups but worsened variable binding. All three weight averages scored zero valid answers on the 96-prompt structured edit challenge. The original checkpoints are intact.

[Living manuscript](docs/research-report.md#interim-review-at-update-90668) · [Checkpoint evidence](docs/progress.md#interim-review-at-update-90668) · [Research figures](docs/figures/README.md)

## Environment and local tools

**Historical commands for Cahokia I.** Use the [Assembly guide](docs/iv/BUILD.md#current-execution) for the current interpreter, locks, limits and restart path.

Cahokia uses Python 3.12.12, native MLX 0.32.5 on Metal, and `uv` for its locked environment. Hugging Face Hub and PyArrow provide bounded Parquet reads. Hugging Face Tokenizers trains the byte-level BPE locally. Recovery writes SafeTensors and JSON, with SQLite for campaign compute accounting.

```sh
uv sync --locked --python 3.12.12
uv run --frozen cahokia storage --peak-gib 2
```

The default artifact directory is `~/.local/share/cahokia`. Set `CAHOKIA_HOME` to another dedicated local path outside the checkout if needed. The storage dry run uses a 25 GiB project cap and a 15 GiB free-space reserve by default. Large artifacts, corpus text, credentials, private evaluation records, and weights stay local.

The following demo is for **Cahokia I** bundles. To compare a local export, run `uv run cahokia demo PATH_TO_BUNDLE` and open the printed loopback address. Select one or more depths, type a prompt or load a local text document, and optionally enable exact computation. The page shows each answer, tool transcript, token counts, latency, and peak MLX allocation. A comparison needs the campaign compute slot, so the page can open during training and inference becomes available when the slot is free. The examples include expected answers for inspection. The bundled terminal runner is also available. [Export guide](docs/export.md)

## Documentation

| Document | Contents |
| --- | --- |
| [Assembly](docs/iv/ASSEMBLY.md) | Current architecture, evidence and sources |
| [IV operations](docs/iv/BUILD.md) | Pinned execution, training, recovery, evaluation and delivery |
| [Fresh material](docs/iv/DATA.md) | Rights, tokenization, splits and procedural coverage |
| [IV research paper](docs/Cahokia-IV-Assembly.pdf) | Illustrated methods, measured progress and limits |
| [Cahokia II](docs/cahokia-ii.md) | Historical implementation, data and deployment plans |
| [Source map](docs/research-sources.md) | Prior art, research scope and transfer limits |
| [Experiment requirements](docs/requirements.md) | Research question, scope, constraints, and acceptance criteria |
| [I–II training plan](docs/training-plan.md) | Historical protocol preserved byte for byte |
| [Campaign plan](docs/campaign.md) | Phase budgets, stop conditions, and primary-source decisions |
| [Architecture](docs/architecture.md) | Parameter accounting, initialization, recurrent attention, and cache behavior |
| [Model card](MODEL_CARD.md) | Checkpoint measurements, intended use, and current limitations |
| [I–II evaluation](docs/evaluation.md) | Historical development and final generator families, paired contexts and scoring |
| [Checkpoints and milestones](docs/checkpoints.md) | Save cadence, rolling cleanup, and compare-ready pins |
| [Exact computation](docs/exact-computation.md) | WebAssembly arithmetic, transcript masking, and experiment boundaries |
| [Long-context continuation](docs/long-context.md) | Coherent windows, progressive context schedule, and cooldown |
| [Campaign progress](docs/progress.md) | Verified training, checkpoint, machine and forecast evidence |
| [I–II research manuscript](docs/research-report.md) | Same-weight depth results, measured costs, and remaining questions |
| [Research figures](docs/figures/README.md) | Validation and depth-cost charts, plotted data, and rebuild command |
| [Local export](docs/export.md) | IV bundle integrity, interactive mode, traces and temporal inputs |
| [Reward probe and supervised control](docs/reward.md) | Signal gate, matched branch, and recovery |
| [Data](docs/data.md) | Source provenance, tokenizer, local shard format, and current coverage |
| [Qualification](docs/qualification.md) | Production restart, measurements and historical checks |
| [Operating contract](AGENTS.md) | Repository and machine limits |
