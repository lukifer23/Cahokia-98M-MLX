# Cahokia model card

## IV Assembly

**Research checkpoint paused at [109,545 updates](docs/iv/BUILD.md#current-execution).** The operator stopped mixed pretraining at 379,949,056 natural targets and 268,544 procedural presentations. No trained export is available. Instruction tuning, practical evaluation and blind evaluation have not taken place.

[Assembly](docs/iv/ASSEMBLY.md) entered mixed pretraining from a fresh initialization. [Training status](docs/iv/BUILD.md). The implemented model has 98,939,487 trainable scalars. Its [fresh public-source corpus](docs/iv/DATA.md) and 16,384-entry byte vocabulary have been checked. The instruction set skews toward technical and community Q&A. No earlier model, tokenizer, optimizer state or corpus cursor is a dependency. [Engineering qualification](docs/iv/BUILD.md#native-qualification) at 512 updates confirmed optimization and restart. The [interim study](docs/Cahokia-IV-Assembly.pdf) reports improving language prediction on a fixed small sample. Over updates 4,097–6,144 the writer selected the operation correctly on 84.2% of supervised writes. Requiring the right arguments reduced accuracy to 26.9%. Only 2/20 eighth writes were correct with the preceding instructions supplied. These are training measurements.

**First development review, 10% of planned natural exposure.** [At update 30,683](docs/iv/REVIEW.md#opening-results), the model solved 10/111 calculations autonomously with proof. It gave 60/111 exact numerical lookups without calling and made 4/121 unnecessary calls. It read 135/135 verified returns correctly. It also repeated all 87 incorrect results from its own selected programs. No versioned calculation or complete clock transition succeeded in the eligible subsets. The study has yet to establish instruction following, useful context length or generalization beyond development. These weights are unsuitable for decisions that depend on a correct answer.

**[Main development review](docs/iv/REVIEW.md#main-decision), 283,000,832 natural labels.** Strict computation improved from 10/111 to 17/111 on the shared requests. Across 320 development worlds it reached 88/554 (15.9%). Clean numerical lookup reached 355/554 (64.1%) and false calls 8/606 (1.3%). The model read all 674 verified returns and all 674 altered valid returns accurately. It also repeated all 399 wrong results on required calls. Only 17/674 missing and 18/674 invalid returns produced a terminated answer. The reader offers no assurance that an executed program was appropriate.

**Record matching remains unreliable.** The model retrieved both versions on 10/26 records where an original and current answer differed, yet all version flags were simultaneously correct on 0/280 revised requests. It solved 7/136 revised calculations, 0/80 held-out register tasks and no complete answer-changing temporal contrasts. Held-out Python prediction cost fell 2.90% from opening. Test practical outputs separately at both endpoints before selecting the private model.

**Treatment boundary.** Training continued from the verified model and optimizer at update 100,356 with changes to occurrence-memory scaling, assignment supervision, wording, clock contrasts and failed-return examples. The scale correction applies in training and inference. On identical inputs it restored some predecessor links and produced false ones. Use the [corrected executable](docs/iv/BUILD.md#current-execution) with subsequent checkpoints. The results above precede the change. Over the [last 2,048 updates](docs/iv/REVIEW.md#learning-after-the-repair) the writer selected the correct first operation on 2,816/2,882 teacher examples and the entire first instruction on 1,119/2,882. Correct version flags for revised facts improved while accuracy on unchanged facts fell. No autonomous review has measured transfer after the change.

The [inference CLI](docs/export.md#cahokia-iv) handles one request at a time with explicit optional clocks. Numerical inputs are limited to unambiguous signed 32-bit integers. Unsupported quantities or more than 32 mentions make the numeric list unavailable. A successful execution can still use a wrong value or operation. The CLI documentation describes the intended bundle format.

## III.3 operator retirement

[III.3](docs/iii/COMPOSITIONAL.md) closed at 55,494 before its registered endpoint. Its [observations](docs/iii/COMPOSITIONAL_TRAINING.md) cannot establish a scientific pass or failure. All earlier models below are historical. [Authorized cleanup](docs/iv/BUILD.md#retirement-and-fresh-inputs) permanently removed the private weight files and optimizer states.

## III.2 Deliberation at 30% exposure

**The qualified 40,783 checkpoint was the fallback before retirement.** The [native evaluation](docs/iii/DELIBERATION_REVIEW.md) measured 523/896 clean Standard lookups and 54/128 correct current computations. Both missed the recovery targets. Against the equal-exposure control III.2 made fewer unnecessary calls and kept 896/896 crossed arithmetic results. On Standard it read 1,471/1,472 supplied numbers, yet solved no autonomous reduction with proven support and no complete clock transition. It can repeat the latest number in place of a second operand. These failures limit use for records, time-sensitive decisions and multi-step arithmetic.

[Deliberation](docs/iii/DELIBERATION.md) combines a change to recurrent program commitment and learned addressing with new procedural supervision. It has 82,051,792 parameters. The [migration](docs/iii/DELIBERATION.md) copied 79,968,063 learned parameters exactly and initialized 2,083,729 more. The [incoming III.1 model](docs/iii/DELIBERATION_BASELINE.md) at 49,161 scored 686/896 for clean Standard numerical retrieval and 68/128 for current computation. Its 164 unnecessary transfer calls are a major practical weakness. The old model's measurements do not score the new architecture. The operator has directed early closure of the old comparison, so the partial Binding trajectory cannot establish its originally registered endpoint outcome.

On a [separate test of revised records](docs/iii/DELIBERATION_RESULTS.md#independent-evaluation), III.2 solved 33 of 192 calculations under every naming and display change. The older control solved 52. The independent routing test elicited **95 unnecessary calls on 128 direct requests**, even though the native Standard panel saw just two in 1,216. These populations use different instructions and facts. The Standard false-call count alone is an unreliable guide to real use. On independent list calculations it improved from 0 to 147/512 proven answers, with no complete four-operation sets. One of 128 independent time sets succeeded, with a tie between answer scores at equality.

The [illustrated paper](docs/Cahokia-III-Deliberation.pdf) distinguishes preserving weights at migration from retaining useful skills after training. All 27,208 updates, including qualification, count toward the 30% text milestone. The matched models saw the same text. Architecture and procedural practice changed together. Neither a single training trajectory nor a timing change on frozen weights identifies a separate training effect.

In [matched diagnostics](docs/iii/DELIBERATION_DIAGNOSTICS.md) III.2 solved 383/384 ordinary subtractions but 0/384 when the wording changed and operand roles appeared in reverse order. It faithfully reported every wrong Standard calculator result. Independent verification of the operands and operation is essential for consequential uses. Average Python text prediction stayed inside the registered tolerance, while the matching prefix in generated Python snippets shortened. No generated code was executed. See the [decision and limitations](docs/iii/DELIBERATION_RESULTS.md).

## Binding and State Correction concluded early

The [registered fork](docs/iii/PROGRESS.md#binding-and-state-correction) passed engineering qualification at 40,847 after 57 natural and seven procedural batches. Its architecture, optimizer state at the fork and natural sequence match the control. The intervention changes procedural supervision. The operator ended it after 8,378 updates. There was no fixed-endpoint evaluation. The results below describe earlier models.

## Extended III.1 elementary checkpoint at 76,369

**Research reference.** The [30% review](docs/iii/EXTENSION_RESULTS.md) covers the revised lineage after 283,398,144 cumulative natural targets. The 79,968,063-parameter model retains the original hybrid recurrent architecture, learned routing, program selection and numerical readout, and bounded WASM execution. The [checkpoint and optimizer](docs/iii/OPERATIONS.md#extension-closure-and-replay) are pinned at stage one.

**Measured strengths.** It achieved 256/256 supported exact register computations, 256/256 edits, 896/896 crossed arithmetic responses and 1,472/1,472 verified numerical returns. Pooled and Python BPB reached 1.380893 and 1.233629. These are task-specific development and prediction measurements. No free-generation or functional programming evaluation was run at this endpoint.

**Limits.** Standard supported exact answers fell from 900 to 843/1,408, and independent transfer fell from 937 to 897/1,408. Unnecessary calls rose to 24 and 11 respectively. No current sum survived both display orders. Direct missing-time responses reached 64/64 while complete clock transitions remained 0/64. The model solved no full conditional roots or supported autonomous reductions, and all missing numerical payloads failed termination. Native foundation and elementary criteria passed. The false-call companion requirement failed.

**Intended use.** Preserve this model for [matched research](docs/iii/MASTER_PLAN.md#next-decision-after-row-449). The evidence does not support composition, deployment, autonomous software execution or reliable handling of changing state. The protected evaluation tier remains sealed.

## Matched III.1 retention checkpoint at 40,783

This independent stage-one endpoint uses the same 79,968,063 parameters, learned program writer and numerical reader, bounded WASM sandbox, clock features, tokenizer and optimizer recipe as the corrected foundation. The two elementary trajectories consumed the same 46,215,168 additional natural targets. A revised mix of 20,048 procedural presentations preserved broader supervision. The [preregistered comparison](docs/iii/RETENTION.md) estimates the effect of this whole intervention in a single trajectory per recipe.

In [Standard development](docs/iii/RETENTION_REVIEW.md), the model made 1,157 calls on 1,408 required requests. Every program ran, 901 executions were supported and 900 produced exact terminated answers. There were 239 wrong values and 17 accidental agreements. The model gave 747/1,216 clean direct answers and made no false calls. It achieved 256/256 edits, 252/256 register computations and 90/128 current record computations. It retained all 264 three-digit verified recoveries. It passed all 10 foundation checks, 14 elementary checks and 13 companion requirements.

**Limits.** Only 31/64 record scenarios had both direct answers correct. The model chose identical positions on all current sums and scored 0/32 in one orientation. It completed no clock transitions, made no required calls on integrated time questions and failed to stop normally on 22 direct and 12 required requests. With a verified result supplied it produced 1,471/1,472 exact answers. Without the payload it failed to terminate on all 64 attempts. Pooled and Python losses were 1.394702 and 1.255907 bits per byte. These are likelihood measures. The protected final panel remains sealed. No deployment claim follows from development performance.

**Intended use.** This is the [last qualified research checkpoint](docs/iii/RETENTION_RESULTS.md). Its [signed handoff](docs/figures/iii-retention-handoff.json) identified the candidate used in the completed extension. Independent transfer yielded 708/1,216 clean direct responses, 937/1,408 supported exact computations and zero false calls. Transfer retrieval is 52 answers below the corrected foundation. Across 896 crossed calculations it made four errors, all on negative six-digit sums. It answered only 28/384 of one held reversed construction correctly with supported execution. With the display order exchanged, 0/64 current sums were correct in both arrangements. See [diagnostic tables](docs/iii/RETENTION_PANELS.md) for language, repetition, clock and numerical controls. No model-generated code was run.

## Old elementary control at 40,783

The corrected model trained on 46,215,168 additional natural targets and 20,048 elementary presentations. The [development comparison](docs/iii/ELEMENTARY_REVIEW.md) passed 14/14 elementary criteria and 11/13 companion requirements. Keep the qualified foundation for comparison. **Hold the elementary checkpoint at stage one.** It missed both the clean direct and record update requirements. It has seen 16.11% of the planned natural targets. This is an experimental model with no deployment or final evaluation claim.

On 1,408 required requests the model made 1,003 valid calls. Only 545 had a supported result and exact terminated answer. Another 435 yielded wrong values and 23 matched accidentally. Clean direct answers fell to 524 of 1,216 with zero false calls. Edited programs reached 256/256, while current record computations fell to 3/128. The model gave the newly displayed value on both direct record questions in 48/64 scenarios, including when the other key changed. Direct time accuracy fell from 96/256 to zero and no complete temporal transition was correct. With a verified value supplied it answered 1,452/1,472 correctly. With the payload missing it hit the generation limit on all 64 trials.

The full language review measured 1.394477 pooled and 1.254954 Python bits per byte. Relative to the preceding correction, pooled loss fell 0.536% and Python loss rose 0.013%. Python is a text likelihood measurement. No code execution score is implied. The later checkpoint has extra training and no equal-duration control. [Paired estimates](docs/iii/ELEMENTARY_REVIEW.md#natural-text-at-depth-two) · [Recovery](docs/iii/OPERATIONS.md#verifying-the-overnight-head)

## Corrected foundation and transfer at 28,247

**Stage-one training started from the qualified correction.** The [transfer review](docs/iii/EVALUATION.md#transfer-after-correction) of the 28,247 foundation found 577 supported exact responses on 1,408 required computations, 760 clean responses on 1,216 direct requests, and no false calls. All 1,150 invoked programs ran, but 527 returned a wrong value. Forcing dispatch exposed a decline in matching both operands of the first instruction. Clock transitions and complete register contrasts remained unsolved.

The [greedy continuation study](docs/iii/EVALUATION.md#natural-continuation-and-recurrent-depth) reused the development documents. The correction matched all 16 target tokens on only one of 659 cuts. Python source was scored as text. The protected final evaluation remains sealed. These figures describe the checkpoint **before** elementary updates.

**Qualified for elementary training at 28,247.** The [corrected Confluence checkpoint](docs/iii/CONFLUENCE.md#corrected-endpoint) retains all 79,968,063 parameters, hybrid optimization, recurrent depth, clock inputs, native learned dispatch, bounded WASM and unrestricted answer generation. It is a stage-zero research checkpoint. Its [development pass](docs/iii/CONFLUENCE.md#correction-decision) confers no claim about later curriculum gates, functional Python correctness or deployment readiness.

Of 1,408 required development requests, the correction attempted 1,149 programs. All ran successfully, 611 had supporting evidence and 610 also ended with the exact target. The other executions produced 501 wrong values and 37 accidental numerical matches. The model gave 739/1,216 clean direct replies without a false call. It read 1,470/1,472 supplied values correctly. That intervention bypasses program generation.

Pooled and Python BPB measured 1.401998 and 1.254794. Both improved over all three references. Strong ordinary and renamed arithmetic coexists with **0/384** complete pairs on one reversed construction and **2/384** on the other. Exact responses can be insensitive to elapsed time or a conditional choice. [Four-way comparisons and paired uncertainty](docs/iii/COMPARISON.md) · [Intervention](docs/iii/REPAIR.md) · [Training cost](docs/iii/PERFORMANCE.md#corrective-metal-window)

[Matched diagnostics](docs/iii/EVALUATION.md#crossed-arithmetic-and-operand-roles) · On 896 crossed arithmetic requests, III.1 executed all programs correctly and gave 496 exact answers. Every five- and six-digit result failed. [Reading and role comparison](docs/figures/iii-confluence-probes.svg)

## Cahokia III.1 · Confluence candidate

The [integrated successor](docs/iii/CONFLUENCE.md) adds a learned operand selector with a signed residual gate and a learned remaining-width projection to the original foundation. Its 79,968,063 parameters include 21,823 additional trainable values. The original III checkpoint and optimizer remain available for rollback.

Following the system update, [row 408](docs/iii/PERFORMANCE.md#post-reboot-recovery) reproduced the next loss exactly and saved the first resumed update at 26,345. At 25,351 a small [health sample](docs/iii/PERFORMANCE.md#confluence-at-the-system-update-pause) showed four false calls in 18 direct requests, all on one scenario. The [second check](docs/iii/PERFORMANCE.md#health-at-26881) on the same inputs at 26,881 had zero false calls and ten supported exact computations of 23. The [matched training window](docs/iii/PERFORMANCE.md#matched-metal-window) completed at 28,247. The [registered review](docs/iii/CONFLUENCE.md#registered-decision--december-16) passed the native foundation gate and failed the release requirements. Supported exact computations rose to 412/1,408 and ordinary complete pairs reached 2,188/2,304. Clean direct answers fell from 626 to 492/1,216, false calls rose from zero to 94 and Python BPB regressed 2.47%. The candidate remains at stage zero. These results describe development material reused for diagnosis. They do not establish general arithmetic or programming ability.

## Cahokia III · Production experiment

[III](docs/iii/MASTER_PLAN.md) is a 79,946,240-parameter model initialized from scratch on an M3 Pro. It has a tied 16,384-entry digit-isolating vocabulary, shared recurrent blocks, explicit time, a learned program writer, verified Wasmtime execution and a position-aware numerical reader. The normal decoder generates the answer. The [source register](docs/iii/DATA.md#production-corpus--december-14-2026) covers the seven-domain corpus, compression and limitations.

The [opening checkpoint](docs/iii/PERFORMANCE.md#production-metal-opening--december-14-2026) qualified for a bounded pretraining experiment. Its repeated-batch result demonstrates trainability and recovery. It cannot establish held-out quality, reliable tool use or numerical generalization. The [first broad review](docs/iii/PERFORMANCE.md#two-hour-development-assessment) at update 6,243 measured 1.72288 bits per byte on 84 development documents, including 1.79187 on 12 Python groups. Standard produced 12 joint successes in 352 presentations requiring computation, including one accidental value match. With verified results supplied, it gave no exact answers on 131 presentations requiring three or more digits. This is an early research checkpoint retained as the parent of the [foundation continuation](docs/iii/PROGRESS.md#foundation-continuation). The [verified continuation](docs/iii/PERFORMANCE.md#first-foundation-review-boundary) stopped at update 25,175.

**[Foundation review at 25,175](docs/iii/PERFORMANCE.md#foundation-science-review-at-25175).** Standard passed all foundation predicates. BPB was 1.48521 over 168 development documents and 1.33423 on 24 Python groups. The model answered both genuine and changed numerical results on 40/64 neutral roots. Across all verified-return contexts it answered 952/952 one- or two-digit targets but only 1/144 with four or more digits. With autonomous routing it made 704/1,408 required calls and 0/1,216 unnecessary calls. Only 208/1,408 required cases had a supported computation and exact terminated answer. Matched editing, register composition, temporal transitions and integrated tasks each scored 0/64. These are development findings.

**[Experimental operand selectors](docs/iii/OPERAND.md#auxiliary-learning-under-identical-exposure).** The 20,991-parameter prefix attention module solved the ordered address task on every permutation and query for 64/64 fresh groups, 54/64 after renaming and 0/64 after paraphrase. In isolated [autonomous inference](docs/iii/OPERAND.md#autonomous-execution) it raised complete retrieval and computation pairs from 335 to 2,016/2,304 within the familiar format. It also reduced broader supported exact answers from 208 to 204/1,408 and record-update successes from 28 to zero. The unchanged router missed both paraphrase panels. [Changing practice](docs/iii/OPERAND.md#wording-transfer-result) taught a reversed construction but gave 0/64 groups correct on both unseen constructions. This last fit failed before autonomous evaluation. Neither selector is part of the production model. General semantic binding remains unproved.

**[Operand binding](docs/iii/PERFORMANCE.md#operand-binding-at-25175).** At the same pin, Standard answered 254/256 direct retrievals cleanly with familiar names and small operands. It produced 114/256 supported computation-and-answer successes. All 142 wrong arithmetic outputs exactly repeated incorrect program values. Across both display orders and both subtraction directions it supported all four on 0/64 roots. With the operation paraphrased, it skipped 256/256 required calls. An irrelevant operation word elicited 256/256 false calls. These controlled contrasts expose strong sensitivity to phrasing. Correct readout of short integers does not establish reliable calculation. The protected evaluation remains sealed.

**[Matched study](docs/iii/PERFORMANCE.md#matched-foundation-result), December 15.** Both experimental checkpoints at 28,247 are excluded from production. The paired variant reached 128/128 reverse and 0/128 forward subtractions on familiar inputs. Both arms scored 0/64 on all four orderings. The candidate made unnecessary calls on all 256 direct temporal questions. The control made none. The candidate fell from the control's 64/64 to 42/64 on number copying and exceeded the Python regression limit relative to the parent. The production parent separately decoded 79/79 short neutral returns through three digits, but only 2/49 longer returns. On unfamiliar matched directives it routed neither action pair correctly on any of 120 roots. Deeper recurrence improved some replies on repeated clock variants of a single problem. General binding and reliable tool use remain unestablished.

**[Semantic routing follow-up](docs/iii/PERFORMANCE.md#semantic-routing-result), December 15.** The third experimental endpoint at 28,247 failed qualification and remains excluded from production. It made 1,400/1,408 required calls but also 1,104/1,216 false calls on the Standard development review. Supported joint successes rose from 247 to 279, all additional successes on record tasks. On 120 held-out choice roots it correctly separated 29/240 pairs, yet none of those pairs produced a supported computation and exact reply. Supplied verified values were read correctly on 240/240. The model still failed all familiar forward subtractions and exceeded the Python regression limit against the parent. These results concern one diagnostic trajectory and an archived control. The sealed final panel has never been scored.

**[Fit and transfer diagnostic](docs/iii/PERFORMANCE.md#choice-fit-and-transfer-result), December 15.** The routing checkpoint solved both requests on 50/256 practiced pairs and 29/128 fresh pairs with familiar forms. On the same fresh problems it solved 26/128 after renaming, 5/128 with different directives and 0/128 with an appended third record. It selected operands in a fixed positional order and reliably reported even wrong results. These findings concern short signed values on two research endpoints. The earlier mixed-operation no-go and production model are unchanged. The diagnostic closed on row 381.

**[Three-record insertion](docs/iii/PERFORMANCE.md#three-record-binding-result), December 15.** The fourth research endpoint at 28,247 passed the original foundation checks but failed the separate binding study. Its writer repeated a literal in 315/768 three-record cases and all 256 familiar two-record subtractions. On Standard science it lost all 247 of A’s supported exact autonomous successes. Its 14 correct computed values out of 1,408 required cases were accidental agreements, including 11 followed by exact answers. Python BPB rose 2.31% versus production. Do not adopt this endpoint. All decisions through row 388 are spent.

Follow [the production record](docs/iii/PROGRESS.md) for active decisions. No public weights or deployment. The evidence below describes the closed I and II lineages.

## II.3b · Matched numerical readouts

**Closed, research only. Neither arm qualified for use.** Two separately initialized readouts with identical starting values received the same 512 batches, sequentially on the frozen 76,804 backbone. Each tested configuration had 97,639,680 parameters, of which only the 102,912 adapter weights received updates. A used canonical BPE supervision and B used single-digit labels. The vocabulary and unrestricted inference policy stayed fixed.

| Standard evaluation | A | B |
|---|---:|---:|
| Supplied correct value, exact terminated answer | 0/96 | 4/96 |
| Fresh numerical transfer | 0/64 | 0/64 |
| Autonomous correct computation and exact reply | 0/16 | 1/16 |
| Complete base/edit scenarios | 0/84 | 0/84 |
| Correct temporal transitions | 0/96 | 0/96 |

B produced 13 malformed numerical replies on the primary supplied panel despite terminating all 96. It can emit a minus sign inside a magnitude. Neither system is reliable for calculation, action selection or time-sensitive decisions. The [comparison](docs/research-report.md#ii3b-results) used repeated development roots and one seed. The frozen language scores were unchanged. No weights or deployment artifact are released. [Evidence](docs/figures/ii23b-aggregate.json) · [Preserved lineage](docs/checkpoints.md#ii3b-isolation)

## II.3 · Experimental readout at step 512

A frozen 97,536,768-parameter II.1 backbone at 76,804 plus 102,912 learned numerical parameters makes **97,639,680** total. Only the latter received updates. A successful execution can influence the ordinary tied decoder at the marker and during its answer. The additional weights and their optimizer remain private and depend on that exact base. The last broad worker checkpoint at 77,604 is a separate, preserved historical endpoint.

**Failed qualification.** The [screen](docs/research-report.md#ii3-readout-screen) achieved 96/96 signs but 0/96 exact supplied replies, 1/16 joint successes on the original tasks and 0/84 fully correct base/edit pairs. It can give a plausible, correctly signed wrong answer even after correct execution. Do not rely on it for arithmetic, routing or deadlines. The [earlier copy study](docs/research-report.md#ii3-causal-audit) describes the two older checkpoints. No release or further training is authorized.

## Cahokia II.2 · Development checkpoint

**Paused at 77,604.** The [paired screen](docs/research-report.md#ii2-serialization-screen) failed. This checkpoint preserves the 97,536,768 learned parameters by name and shape. It uses 16-key delta solves, decimal returns and the existing tokenizer. The supervised mix changed for 800 steps. The [new pin](docs/checkpoints.md#ii2-screen-boundary) is for research only. There is no deployment or automatic continuation.

Standard pooled BPB was 1.45077 and Python BPB was 1.31693. Correct execution on 27/28 paired register scenarios did not yield any paired exact answers. All 96 primary replies under supplied verified returns were negative. The model incorrectly called the tool in 9/16 no-call cases and missed all 96 temporal transitions. Do not rely on it to calculate, select records, compare deadlines or decide when to call a tool.

## Cahokia II · II.1 refinement

**Historical evidence.** Training stopped at `ii-2h` (76,804) with 298,795,008 natural targets and 61,424 fresh events. Against [the parent at 71,502](docs/research-report.md#why-we-intervened-early), Standard moved from 1.42924 to 1.42270 BPB and from 6 to 8 exact answers out of 32. Of 16 required calls, 11 were made and three produced the correct value. None combined that value with an exact terminated answer. Supplied addition stayed at 0/128. The [two-hour decision](docs/research-report.md#two-hour-decision) closed further training. This development model is unreliable for calculations, timing decisions and tool selection.

**II.2 diagnostics on II.1 weights.** In the [paired gain study](docs/research-report.md#ii2-investigation-at-the-frozen-two-hour-pin), native, removed and amplified magnitude each yielded 0/96 exact primary replies. Greedy replies on 32 neutral prompt pairs did not change when only the verified sign changed. Copying a visible integer succeeded on 13/32, all negative. None of those were autonomous computations. [New full-row cache checks](docs/qualification.md#ii2-read-only-checks) exposed instability on repeated padding. An isolated mitigation passed the local reproduction. The retained II.1 pin uses the original 32-key execution. The [qualified change](docs/qualification.md#ii2-solver-and-restart) was limited to the subsequent screen.

**Interface compatibility.** The 48 features are versioned. II.1 uses [decimal places](docs/cahokia-ii.md#ii1-numerical-interface) with explicit sign and zero, and the [verified-return curriculum](docs/data.md#ii1-verified-returns). The teacher supplies checked results during training. In autonomous evaluation only a generated marker activates computation. No replacement weights or optimizer states for the backbone were introduced. [Full migration record](docs/qualification.md#ii1-qualification)

### Historical II specifications and day-one evidence

**Intended use.** Research on small recurrent language models, local execution and program supervision. An experimental base model. Do not rely on it for factual answers, trustworthy timekeeping, decisions or general code execution. No successor weights have been published.

| Property | Implemented behavior |
| --- | --- |
| Training identity | `cahokia-ii`, schema `cahokia-ii-v1`, seed 20261211, [configuration](configs/cahokia-ii.toml), new initialization |
| Parameters | 97,536,768 trainable, 16,384 tied vocabulary, width 768, shared pair with 2,304-channel SwiGLU, 2,432 elsewhere |
| Sequence operators | Four gated short convolutions, three 256-token sliding attention blocks, four global blocks, one grouped delta memory. The middle delta and global blocks repeat together. |
| Time | Twelve external event features plus three computed pass features. Missing values have explicit availability flags. Time is constant within an event. |
| Program interface | Generated marker, eight instruction slots, at most 32 signed inputs, eight registers. No arbitrary bytecode, filesystem, network or imports. Execution errors and operand selection remain separate concerns. |
| Data | Same verified educational, Wikipedia and filtered Python stream as Cahokia I plus a deterministic eight-family stream through 24 hours, then a [mixed procedural stream](docs/data.md#mixed-procedural-continuation). Training content may contain errors, repetition and bias. |
| Optimization | BF16 compute, FP32 master parameters and delta state, Muon on internal matrices, AdamW on tied embedding and auxiliary tensors. One initialization and one optimizer history. II.1 resets only the moments for 31 recoded reader columns. |
| Context | 1,024 natural-text positions during broad training, 128-position padded procedural rows. 8,192 is the broad decoder limit. Single-document continuation can set a limit of 12,288 or 16,384. Long-distance performance is unestablished. |
| Reviewed checkpoint | `broad-24h` at update 64,622. 251,392,000 natural targets, 163,109 assistant targets, 193,588 program fields. [Verified rolling save](docs/figures/ii-weights-64622.json) |
| Language | On 72 documents Fast / Standard / Deep scored 1.436996 / 1.436437 / 1.436305 BPB. Standard perplexity was 48.80. [Paired review](docs/research-report.md#cahokia-ii-at-24-broad-hours) |
| Development at the pin | All depths ended 32/32 turns with 2/32 exact. Standard made 13/16 required and 12/16 unnecessary calls, with 4 correct values. At the opening pin the model made zero calls and answered 1/32 exactly. |
| Program transfer | Standard returned 28/28 familiar register values, 0/28 after subtraction replaced addition. No complete pair was correct across 84 matched scenarios. [Design](docs/evaluation.md#matched-program-transfer) |
| Clock | No matched temporal pairs correct at any depth. The original four clock questions admit a perfect time-blind shortcut. |
| Program coverage | The first 51,696 training indices including the opening batch used 16 distinct programs. A separate [audit](docs/figures/ii-curriculum.json) verifies 2,017 across the first 65,536 prospective examples of the continuation. Their effect on learning is unknown. |
| First mixed observation | At 65,988 Standard reached 1.43164 BPB and 5/32 exact answers, with zero correct values in 28 calls. This [periodic measurement](docs/research-report.md#first-periodic-observation-after-the-switch) is separate from checkpoint reviews. |
| Numerical limits | Through update 69,205, every fresh training event missing either time input targeted unknown. Existing signed probes omit both readings. The [matrix audit](docs/research-report.md#what-the-numerical-channel-can-distinguish) found strong sign separation. Exact numerical decoding and invariance to irrelevant time remain unverified. |
| Shortcut risk | On day-one fresh events, a wording lookup trained on the first half predicted all second-half call labels and first non-LOAD operations. [Measured coverage](docs/research-report.md#which-instructions-received-supervision) through 65,551 includes 98 distinct programs across 373 mixed calls. Generalization to changed instructions remains unestablished. |
| Known limitations | Fractional and Unicode inputs can be misread by the original parser. Mixed training requires agreement with the [strict grammar](docs/exact-computation.md#cahokia-ii). Keep the legacy interface restricted to validated inputs. |
| Hardware evidence | Standard forward and backward reached 16K on one training document at 5.68 GiB peak MLX allocation. No optimizer step, retrieval test or end-user context guarantee at this length. [Measurements](docs/long-context.md#measured-backward-cost) |

The [method attribution table](docs/research-report.md#cahokia-ii-methods-and-attribution) credits the component research. The local work is combining and measuring it. The proposed low-bit format has no quality or throughput result for this model. The first model's export, losses, limitations and task counts below apply only to that earlier lineage.

## Cahokia I · historical model card

**Lineage I · frozen December 11, 2026.** The final retained training boundary is update 90,668. These weights predate the Cahokia II event clock, program writer and delta memory.

Cahokia-98M is a 97,536,768-parameter research language model trained from scratch on an Apple M3 Pro with 18 GiB of unified memory. The experiment measures whether extra passes through the same two learned blocks improve predictions and answers enough to justify their compute cost. The latest [matched review](docs/research-report.md#interim-review-at-update-90668) covers update 90,668 after 33.28 charged broad hours. This is a base model with no demonstrated instruction-following or factual-edit competence. The locally exported base weights come from update 1,157.

## Model and training

| Property | Configuration |
| --- | --- |
| Decoder | 12 distinct blocks, model width 768, tied input/output embeddings, RMSNorm, and SwiGLU |
| Attention | 12 query heads and 3 KV heads, head width 64, causal grouped attention with a learned output gate |
| Depth | Fast, Standard, and Deep execute 12, 14, and 16 blocks. The same middle block pair is invoked 1, 2, or 3 times. Each invocation keeps its own KV state. |
| Position policy | RoPE base 100,000 at scale 1.0 |
| Vocabulary | 16,384-entry reversible byte-level BPE trained only on the campaign training split |
| Broad recipe | Native MLX 0.32.5, BF16 compute, FP32 parameters and optimizer state, hybrid Muon and AdamW |
| Broad inputs | 1,024-token sequences and 4,096 useful targets per update, with 250 warmup updates and a repeating 3 Fast / 3 Deep / 14 Standard schedule |

Pinned sources are educational web text, English Wikipedia, and license-filtered Python code. The 24 verified parts contain 1,000,007,423 training IDs in approximately 70/20/10 proportions. At update 90,668, 371,376,128 of the 1,000,005,632 usable targets had been applied. The independent audit found no shared repositories across training and the two Python evaluation panels. Source-document and repository assignments separate the language holdout before tokenizer fitting. [Architecture](docs/architecture.md) · [Training plan](docs/training-plan.md) · [Data provenance and source licensing](docs/data.md)

## Measured results

| Measurement | Evidence |
| --- | --- |
| Fixed language holdout | 72 documents, 24 per source, with 260,659 scored next-token targets. Routine points use Standard depth and 1,024-token context. |
| Standard loss | Fell from 3.759 bits/byte at initialization to 1.629 at update 4,767 and 1.569 at update 6,085. Update 64,420 measured 1.407 bits/byte pooled, 45.05 perplexity, and 1.243 bits/byte on Python. The day-one pin scored 1.432 bits/byte pooled and 1.255 on the original Python holdout. On the independent Python panel, loss fell from 1.361 to 1.254 bits/byte between the six-hour and day-one pins. |
| [Paired depth at update 65,292](docs/research-report.md#day-one-review-at-update-65292) | Fast 1.44419, Standard 1.43160 and Deep 1.43296 bits/byte. The second pass helped 71 of 72 documents. The third helped 17 of 72. |
| [Interim depth comparison](docs/figures/paired-language-full.csv) | Fast 1.43540, Standard 1.42620 and Deep 1.42910 bits/byte. Standard improved 70/72 documents over Fast. Deep improved 8/72 over Standard. |
| Independent Python confirmation | At Standard depth, update 65,292 improved 63 of 64 repositories relative to 15,939. [Byte-weighted loss](docs/figures/python-checkpoint-comparison.csv) fell from 1.36106 to 1.25362 bits/byte, then [rose to 1.36166](docs/figures/checkpoint-comparison.json) at 90,668. The later regression spanned 60 repositories. |
| Early instruction following | At update 65,292, none of three informal prompts received a correct answer at any depth. Each of the nine generations reached the 64-token limit and was repetitive. |
| [Factual edits](docs/figures/edits-90668.csv) | Zero valid greedy answers in 96 v2 development prompts per depth per checkpoint. No bare decision preference changed correctly after a relevant edit at either pin. |
| [Earlier history](docs/figures/history-90668.json) | At Standard, the correct 480-token prefix improved prediction over 64 tokens on 49/60 documents at update 90,668. The comparison used the same 32 target IDs per document. |
| [In-memory averaging](docs/figures/averaging-controls-90668.json) | Four raw checkpoints averaged in FP32 and evaluated in BF16 reached 1.30833 BPB at Standard. The [paired task results](docs/figures/averaged-completions-90668.json) were mixed. All three averages failed the v2 structured test. These are diagnostic models without saved optimizer state. |
| Training cost | Across [updates 88,731–89,330](docs/figures/dynamics.csv), Fast, Standard and Deep sustained 3,484, 3,137 and 2,855 targets per synchronized second. This excludes validation and checkpoint writes. |
| Long context | A separate 40-update qualification completed four full 8,192-token hybrid updates, with 7.09 GiB peak MLX allocation across the run. Useful 8K task performance remains unmeasured. |
| Local export | Update 1,157 reloaded in a fresh process at all three depths. The 4-bit derivative used 52.4 MiB of weight storage versus 186.0 MiB for BF16. Packed-vs-BF16 quality remains unmeasured on a capable checkpoint. |

![Standard-depth held-out loss fell across all three data sources during broad training](docs/figures/standard-validation.png)

![Paired depth differences and document-bootstrap intervals on the same 12 held-out passages](docs/figures/paired-effects-subset-1024.png)

[Figures and reproducible series](docs/figures/README.md) · [Campaign progress](docs/progress.md) · [Local export results](docs/export.md)

## Evaluation scope and limitations

The language validation score measures next-token prediction. The paired depth experiment uses identical weights, unseen passages, target IDs, context boundaries, and precision for all three depths. Its four-per-source subset is exploratory, with paired uncertainty over documents from one training run. The full language panel and the separate capability panels answer different questions. The latter have distinct development and final cases across synthetic auction and inventory tasks, with evidence, decision, arithmetic, and output-format scoring. The final panel remains procedurally reserved.

The implementation accepts up to 16,384 tokens. Full training updates have been qualified through 8,192 tokens. Whether the model can reliably retrieve and use evidence at 8,192 tokens remains open. This campaign tests depth within the same weights. A separately trained single-pass control would be needed to test training efficiency against a model without recurrence.

The optional WebAssembly runtime performs bounded integer operations and verifies their results independently. The current hidden-result experiment leaves result tokens visible and adds an embedding signal. Learned call selection, interpretation of tool responses, factual reliability, and safe instruction following remain unverified. The early base checkpoint is suitable for controlled research and comparison. Reliability for high-stakes or production decisions has not been established. [Evaluation protocol](docs/evaluation.md) · [Exact computation](docs/exact-computation.md)

## Reproduction and availability

Use `uv sync --locked --python 3.12.12`, then follow the [campaign configuration and qualification commands](docs/training-plan.md). To compare a local export, run `uv run cahokia demo PATH_TO_BUNDLE`. The [export guide](docs/export.md) includes the terminal runner and both bundle formats. Public artifacts contain source code, figures, and sanitized measurement tables. Checkpoint weights, raw training logs, source text, and private evaluation artifacts stay local.
