# Elementary retention at 40,783

**Continue III.1 with the revised curriculum in a future bounded elementary release.** Two trajectories started from the same corrected checkpoint. With every natural batch held fixed, changing the procedural curriculum recovered clean retrieval and current-record computations. Both gains transferred. The new endpoint also preserved long-number reading and improved register use. Significant gaps remain in held-out retrieval, record direction, conditional selection and clock use. This decision grants neither composition nor deployment eligibility.

[Prospective protocol](RETENTION.md) · [Accepted material](DATA.md) · [Training](RETENTION_TRAINING.md) · [Standard](RETENTION_REVIEW.md) · [Transfer and crossed diagnostics](RETENTION_PANELS.md) · [Checked result](../figures/iii-retention-result.json) · [Handoff](../figures/iii-retention-handoff.json)

## The matched comparison

The original elementary schedule omitted the separate record, time and register families. Its 9,964 numerical returns included 42 five-digit results and no six-digit results. The revised mixture overlapped these families with the elementary skills, used both relevant and irrelevant revisions, and rehearsed operations, signs and widths throughout the window. Instruction forms, lengths and effective label counts also changed. This comparison measures the combined intervention. There was one trajectory per recipe.

Both trajectories used the corrected foundation at 28,247, the same 79,968,063 parameters, tokenizer, optimizer moments and clocks, 0.0075 Muon and 0.0005 AdamW base rates, clipping at 1.0, the same microbatches and recurrent depths, and unrestricted depth-two evaluation. The candidate trained on the M3 Pro with native MLX 0.32.5 and bounded WASM. All 11,283 natural batches matched the control in order. All 1,253 event batches differed. The endpoint includes 12,536 updates, 46,215,168 additional natural targets and 20,048 procedural presentations. The first 64 updates were qualification. The [quarter checks](RETENTION_TRAINING.md#fixed-quarter-checks) were diagnostic only.

![Outcomes on identical Standard inputs](../figures/iii-retention-standard.svg)

| Measure | Corrected foundation | Original elementary | Revised elementary | Required for retention |
| --- | ---: | ---: | ---: | ---: |
| Clean direct / 1,216 | 739 | 524 | **747** | ≥700 |
| False calls / 1,216 | 0 | 0 | **0** | 0 |
| Supported exact / 1,408 | 610 | 545 | **900** | ≥600 |
| Current records / 128 | 66 | 3 | **90** | ≥60 |
| Program edits / 256 | 208 | 256 | **256** | ≥230 |
| Previous three-digit failures recovered / 264 | 264 | 264 | **264** | 264 |
| Crossed five and six digits / 400 | 328 | 26 | **396** | ≥300 |
| Pooled bits per byte | 1.401998 | 1.394477 | **1.394702** | ≤102% of foundation |
| Python bits per byte | 1.254794 | 1.254954 | **1.255907** | ≤102% of foundation |
| Register computations / 256 | 38 | 20 | **252** | ≥32 |
| Both direct record answers / 64 | 25 | 0 | **31** | ≥24 |
| Complete action pairs / 128 | 101 | 81 | **111** | Longitudinal review |
| Both action pairs / 64 | 41 | 27 | **52** | Longitudinal review |

All 10 original foundation, 14 elementary and 13 companion checks passed with their original references. All nine additional targets, both positive paired lower bounds and all 15 extended-training safeguards passed. Of the four separate challenge targets, only the held “taken away” construction cleared its threshold. The [decision code](../../scripts/retention/judgment.py) and the [independent count-based replay](../../scripts/retention/result.py) agree. The protected final tier remained sealed.

### How much changed

Changes are percentage points for the revised model relative to the original elementary model. Intervals use 2,000 paired resamples of whole matched roots, stratified by family where applicable. Gain, loss and tie count roots by the net number of successful requests. The intervals describe variability across these inputs, with no estimate of variability between training seeds.

| Outcome | Roots | Change [95% interval] | Gain / loss / tie |
| --- | ---: | ---: | ---: |
| Standard clean direct | 464 | +18.34 [15.68, 20.98] | 179 / 23 / 262 |
| Standard current computations | 64 | +67.97 [59.38, 75.78] | 58 / 0 / 6 |
| Standard supported exact | 432 | +25.21 [23.38, 27.32] | 152 / 16 / 264 |
| Crossed long results | 42 | +92.50 [85.79, 98.33] | 41 / 0 / 1 |
| Transfer clean direct | 464 | +16.20 [13.20, 19.09] | 172 / 42 / 250 |
| Transfer supported exact | 432 | +25.64 [24.02, 27.29] | 155 / 11 / 266 |

At the individual request level, 338 new direct successes outweighed 115 losses. For computation there were 372 new successes and 17 losses. Of the gains, 332 replaced unsupported programs and 40 replaced declined calls. All 17 losses became unsupported. Registers contributed 232 of the net 355 additional computations. At the same time, correct ordered operand pairs on the forced-dispatch panel fell from 1,022 to 858 of 1,408. Whole-program matches rose from 510 to 852. Neither marginal operand accuracy nor call rate adequately describes the outcome.

### Where the model still fails

**Records.** Repeating the newest value on both questions fell from 48 to 12 of 64 scenarios. Changed-key accuracy was 47/64 versus 48. Unchanged-key accuracy rose from 8 to 44. On separate development and transfer questions about the original state, the model got 76/128 and 83/128 correct, yet only 8/64 and 3/64 roots had all four current and historical responses correct. On conditional retrieval the correct and incorrect branch each appeared 126 times in 256 requests. The remaining four answers were outside the displayed values.

![Matched display reversals](../figures/iii-retention-order.svg)

**Current sums.** The original elementary model dispatched once in 64 requests and selected multiplication on 61 under forced dispatch. The revised model called and chose addition on all 64. It still used positions 1 and 3 every time. In a [post hoc display reversal](RETENTION_PANELS.md#holding-the-query-fixed), the 32 successes changed to failures and the 32 failures changed to successes. The same model solved 54/64 signed differences in both orders. The delivered unnamed two-record sums had 138 teacher programs using 1 and 3 and 162 using 3 and 2. The fixed selection on this panel is established. Its cause inside the model remains uncertain.

**Language and transfer.** On the independent procedural namespace the model produced 708 clean direct answers, 937 supported exact computations, 94 current-record successes and zero false calls. Relative to the corrected foundation, clean transfer fell from 760 to 708, a loss of 4.28 points [1.71, 6.99]. On Standard the corresponding change was +0.66 [−1.45, 2.94]. Matching the old control’s exposure improved both panels without fully retaining the foundation’s direct transfer. Names remain consequential. Replacing evaluation names with training names improved the revised model’s direct accuracy by 9.38 points on the 768-request intervention.

**Program construction and reading.** All 1,157 autonomous Standard calls executed, with 901 supported results, 17 accidental agreements and 239 wrong results. One supported result was read incorrectly. Supplying the marker gave 914 supported exact answers. Verified returns yielded 1,471/1,472 exact replies. All 64 same-sign swaps and 57 opposite-sign returns were exact. With no payload all 64 responses failed to terminate. In ordinary autonomous use, 22 direct and 12 required answers failed to terminate. There were 24 malformed numerical direct answers and 136 malformed required answers, compared with 0 and 6 for the old endpoint. The model also solved only 16/256 reductions.

**Magnitude.** Both elementary models executed all 896 crossed problems correctly. The original elementary reader selected an incorrect decimal place at the first wrong token on all 374 failures. The revised model produced 892 exact answers. The four errors, on three independent magnitude pairs, all occurred at the second digit of negative six-digit sums despite the right place selection, sign, width and termination. The revised model also gave exact replies on 828/832 sign-inverted nonzero returns. This isolates a residual output error on this set. It provides little support for increasing general model width.

**Roles and wording.** Complete ordinary and renamed pairs reached 2,290 and 1,988 of 2,304. All 192 repeated-reference computations and the 128 distinct equal-value cases were supported and exact. The two held reversed constructions yielded 28/384 and 111/384 supported exact answers against a target of 39 each. On “deducted” there were just 75 calls. Supplying dispatch increased support to 119. On “taken away” the model made 377 calls but got only 126 right operands correct. Both routing and semantic order need attention.

**Time.** Irrelevant-clock computations reached 172/192, with stable responses on 63/64 roots. On causal thresholds the model produced the same response across the four clocks for every root. The 96 correct individual answers in 256 requests yielded 0/64 successful present-clock transitions and 0/64 missing-time answers. No required integrated time computation was dispatched. All before/equal input vectors and learned clock projections remained distinguishable at both passes. The median shift in the first-token preference across the threshold was zero, and no preference crossed in the required direction. The signal survived the projection. We have no evidence of reliable downstream use.

**General modeling.** Compared with the old endpoint, pooled and Python BPB increased by 0.016% and 0.076%. Compared with the corrected parent the changes were −0.520% and +0.089%. The paired mean changes against the matched control include zero for both measures. Depth two improved mean pooled loss over one by 0.00517 BPB. Depth three yielded a further 0.00061 BPB reduction. These are small likelihood changes. In the [practical continuation check](RETENTION_PANELS.md#natural-text-and-python) only 2/659 continuations matched the next 16 tokens exactly, including 1/96 Python continuations. Four of 24 first Python cuts contained a repeated two-token span at least three times. No generated code was executed. Functional programming ability remains unestablished.

## Training and custody

The [training analysis](PERFORMANCE.md) reports 3,254.79 synchronized and 3,146.64 charged natural targets/s. Text clipped on 11,274 of 11,283 steps and events on 1,062 of 1,253. The median event gradient norm rose from 1.261 to 2.716. On six paired batches at each endpoint the old weights showed large program-field gradients on the revised inputs. The revised weights reduced them. Median event and nearby natural gradients were close to orthogonal. There is no intervention on the clip threshold here, so the data cannot establish whether changing it would help.

Two opening attempts failed the historical first-publication check after an in-memory step and before any journaled work. Both were charged and retained. A fixed-state diagnostic localized minute differences to repeated-token embedding gradients. The [opening procedure](PERFORMANCE.md#retention-qualification-on-metal) reproduced the entire historical first checkpoint digest. All nine initial natural receipts agreed on their recorded scientific fields. There is no ninth-step control tensor image. The first intentional input change was at 28,257.

The source for successful qualification and training was `7ebb0e7b03b349916c9520f06cc34409449ac271`. Row 445 independently replayed the journal, material, reviews and decision from `ecffb77f22a3a2c7364eaa7cec327c8f1cace7b3`. All 16 attempts after row 429 cost 17,820.452 seconds, including failures. The original eight-hour deadline was December 17 at 02:18:20 UTC. The remaining 3,779.548 seconds confer no new training authority. The campaign retains 327,026.615 broad and 179,451.390 other seconds.

## Next elementary boundary

Recover the revised 40,783 pin using the [private preflight](OPERATIONS.md#retention-endpoint-custody). Keep the original elementary control, corrected foundation, their rolls and every earlier reference. No architecture expansion is justified by this comparison. Carry the revised mixture and its partial supervision period into the next bounded release. Before any stage change require a fresh review, including the display swaps, direct transfer, missing payloads and threshold transitions. Paired display permutations within the same training problem would be the smallest targeted curriculum change worth testing if fixed-position sums persist. That would require a different material identity.

The [prepared schedule](../figures/iii-retention-handoff.json) contains 32,027 natural and 3,559 event updates through 76,369, the first whole batch inside 30% of planned natural exposure. Its 131,182,592 natural targets would take about 11.58 training hours at the observed charged rate, excluding separate reviews. None were applied. The [separate future procedure](OPERATIONS.md#prepared-continuation-after-row-445) binds this sequence and the same model and optimizer to a new ledger prefix. The signed handoff keeps stage one and grants no active release.
