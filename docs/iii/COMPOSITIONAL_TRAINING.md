# III.3 · Initial conditions and training

[Status and custody](COMPOSITIONAL.md) · [Sealed material](COMPOSITIONAL_DATA.md) · [Protocol](COMPOSITIONAL_PROTOCOL.md) · [Reproduction](OPERATIONS.md#iii3-evidence)

## Three identities at 49,161

The last Binding state, the migrated Deliberation state and the III.3 fork have the same application count. The first has a different parameter inventory. The last two have identical weights, optimizer state, learning rates, cursor, next batch and loss. They have distinct provenance. The fork uses the original tensor inodes. No optimizer application was used to create it.

| State | Parameters | Checkpoint |
| --- | ---: | --- |
| Binding | 79,968,063 | `65e14774a1ab1053bb1b5f008d6b0cf15d283a39007796e0b8843d077535943f` |
| Migrated III.2 | 82,051,792 | `a0c8e6d44ce74cb34ecae304a453dce55f525791c9cb27d6a92ca8d540d569c2` |
| III.3 fork | 82,051,792 | `17764255832ebb57bbe5694a1d73199b7111e2f8d751e4a847e39c83431f4b48` |

### Native verification

Row 468 checked the original 136 model tensors and 194 optimizer leaves on Metal. Text index 18,823 at recurrent depth one reproduced a next loss of 3.5240988731384277. Cached and complete prompts agreed within the registered tolerances. Depths one, two and three wrote at passes one, two and two.

A real batch containing a full program produced eighth-slot gradient norms of 0.375355 for the opcode, 0.744840 for the left address and 0.697548 for the right address. The original model selected one write on the supplied-marker check for the eight-write example. These gradients establish that supervision reaches the final slot. They give no accuracy guarantee.

## Origin assessment

Row 469 evaluated the [migrated model](../figures/iii-compositional-origin.json) before any successor application. The [earlier measurement](../figures/iii-deliberation-baseline.json) used the Binding model. Both models saw the same 768 Standard scenarios and the same 768 separate transfer scenarios. Each column retains the original definitions for its panel.

| Panel and checkpoint | Clean numerical /896 | Current /128 | Unneeded calls /1,216 | Supported /1,408 | Verified /1,472 | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard · Binding | 686 | 68 | 2 | 871 | 1,472 | 1.402536 | 1.264767 |
| Standard · Migrated | 685 | 68 | 2 | 876 | 1,472 | 1.402536 | 1.264767 |
| Transfer · Binding | 567 | 71 | 164 | 914 | 1,472 | 1.402536 | 1.264767 |
| Transfer · Migrated | 567 | 69 | 164 | 911 | 1,472 | 1.402536 | 1.264767 |

### What counts as a correct calculation

The native evaluator records three distinct outcomes for each of the 1,408 required requests. **Supported** means the invoked program returned the right value and passed the original support test. **Joint** also requires the exact answer and a correct stop. The registered native gates use joint success. **Proven** requires that same terminated answer and a reference or structurally equivalent program. Finite agreement alone earns no strict credit. Every column uses autonomous calls. A separate supplied marker tests the writer without the routing decision.

| Panel and checkpoint | Supported | Joint | Proven | Exact reference tape | Structural alternative | Probed and disproved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard · Binding | 871 | 871 | 859 | 856 | 3 | 12 |
| Standard · Migrated | 876 | 876 | 863 | 861 | 2 | 13 |
| Standard · III.2 | 848 | 847 | 846 | 832 | 15 | 1 |
| Transfer · Binding | 914 | 914 | 903 | 903 | 0 | 11 |
| Transfer · Migrated | 911 | 911 | 901 | 901 | 0 | 10 |
| Transfer · III.2 | 896 | 896 | 886 | 881 | 5 | 10 |

The last three columns concern programs alone. One [III.2 Standard](../figures/iii-deliberation-review.json) response failed to convey a proven return correctly, so the 832 reference tapes and 15 structural alternatives give 846 completed, proven computations. The separate [semantic audit](PROGRAM_AUDIT.md) disproved another program that passed the original probes. The [independent panel](DELIBERATION_RESULTS.md) has a different task distribution and its own counterexample counts. Never subtract those cases from this table.

### Paired change at migration

A gain is a request that first succeeds after migration. A loss is the reverse. The changes and intervals are in percentage points. Intervals use 2,000 resamples of whole scenarios in the registered strata. Each retrieval contrast covers 336 roots and each calculation contrast covers 64.

| Panel and request | Gains | Losses | Ties | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard · Retrieval | 0 | 1 | 895 | -0.11 | [-0.33, +0.00] |
| Standard · Current calculation | 1 | 1 | 126 | +0.00 | [-2.34, +2.34] |
| Transfer · Retrieval | 0 | 0 | 896 | +0.00 | [+0.00, +0.00] |
| Transfer · Current calculation | 1 | 3 | 124 | -1.56 | [-4.69, +1.56] |

This measurement combines every change present at the III.2 migration, including the writer commitment point. Comparing III.3 with [frozen III.2](DELIBERATION_RESULTS.md) at 76,369 holds that migration fixed. The two origin models have similar scores here. The much larger Standard retrieval deficit observed at the III.2 endpoint developed over the subsequent trajectory. These data cannot isolate its cause.

## Qualification at 49,289

[Row 470](../figures/iii-compositional-qualification.json) applied the first 128 updates once. Its 115 text batches added 471,040 targets. Its 13 procedural batches supplied 208 presentations at all three depths, with 188 routing decisions, 95 required calls and 20 supplied returns. That brought cumulative text exposure to 183,570,432. The health screen correctly read 24 of 24 verified returns, terminated all 41 autonomous responses and produced finite language losses on 14 documents. All eight qualification checks passed.

The first five text updates agree exactly with the III.2 journal in work identity, depth, loss, gradient norm, clipping multiplier and rate fraction. The first different work is the scheduled procedural update at 49,167. On the first text batch both trajectories report 3.5244956016540527 from the compiled value-and-gradient path. The no-gradient parity check above uses a separate forward call. Its value is identical across restores. Comparing the two different calls would introduce a spurious discrepancy of about 0.000397.

The counters below show mean negative log likelihood in nats per label. The three field rows sum to the combined field count. Routing and termination are views of the answer objective. Do not add them as separate losses.

| Measurement | Labels | Mean loss |
| --- | ---: | ---: |
| Natural text | 471,040 | 3.464712 |
| Assistant | 954 | 0.164091 |
| Routing | 188 | 0.727833 |
| Opcode including halt | 190 | 0.505114 |
| Left address | 95 | 0.277615 |
| Right address | 95 | 0.423806 |
| All program fields | 380 | 0.427912 |
| Reader positions | 527 | 0.000026 |
| Termination | 208 | 0.000302 |

All 128 gradient norms exceeded the unchanged clipping threshold. The median multiplier was 0.4901 on text and 0.1615 on procedures. All 13 procedures activated the writer, selector, refiner, clock, bridge, reader and shared core. These early batches contained only one-write targets. The full-width gradient test on row 468 used an actual later batch without applying it. Neither measurement establishes that the model can produce longer programs independently.

### Restore and clocks

The two independent rolling generations after qualification were 49,162 (`0f56dcd3befc292188493314cbc2dc7da3d28f2b44dce170d6a3e0a83eb90c6f`) and 49,289 (`ce08308aaeb7001e4377908e21b1bcd4506e7f9debc9527531fdf2a95c2b045b`). The second generation points to the first. The checkpoint, serialization pointer and journal agreed. The restored proof for the next batch was text index 18,938 at depth two with loss 3.9197301864624023. Subsequent rotations retain the newest two generations. These identifiers describe the observed boundary.

The native worker used 183.928 charged seconds including restoration, saves and qualification. Synchronized steps took 146.224 seconds, yielding 3,221.4 natural targets/s. The charged rate was 2,561.0 targets/s. Saves took 7.759 seconds total and MLX peak allocation was 2,622,545,499 bytes. All 18 hardware samples showed AC power, full CPU speed and no thermal warning. This short segment contributes to the first complete 400-application block. Its standalone rate has no stopping authority.

### Measured storage at qualification

The [physical inventory](../figures/iii-compositional-storage.json) counts distinct device and inode pairs. After row 470 the home contained 2,567 file paths and 2,485 inodes. The apparent file sizes across paths totaled 52,809,614,126 bytes. The campaign occupied 39,155,458,048 allocated bytes. The difference includes repeated links and filesystem allocation effects. The 52,580,963,840-byte ceiling applies to allocation.

III.3 occupied 1,455,812,608 additional bytes including 1,436,114,944 for two separate pairs of model and optimizer files. The fork also referenced 718,057,472 bytes of immutable migrated tensors through existing inodes. The inventory confirmed the historical III.2 generations at 75,349 and 76,369 against the [prior archive](../figures/iii-deliberation-result-storage.json). No space credit is taken for deleting historical evidence.

The following are simultaneous reserves at this observation. The original production rollback, a future pinned head, rotation and serialization each have space in addition to the 2 GiB working allowance. The forecast rounds additional capacity up to a whole MiB. It retains a separate 15 GiB physical floor. The minimum physical free space during the ticket was 143,396,507,648 bytes.

| Forecast item | Bytes |
| --- | ---: |
| Original production rollback | 1,387,606,088 |
| Successor rotation | 719,069,668 |
| Serialization | 719,069,668 |
| Future pin | 719,069,668 |
| Evidence | 134,217,728 |
| Temporary work | 2,147,483,648 |
| Total projected ceiling including current use | 44,982,982,144 |

## Sustained training observations

The fresh process on row 471 restored the qualification head and published a covering save for 49,290. The [first two archived readings](../figures/iii-compositional-progress.json) show a procedural update at 49,297 and the first complete timing block by 49,577. The block covers 49,162 through 49,561. It combines 128 qualification applications with 272 subsequent applications. Its 360 natural and 40 procedural batches yielded 3,224.78 synchronized natural targets/s against the incoming warm median of 3,166.89. This was 1.83% above the reference. The 95% investigation rule did not trigger.

At the second observation, 184,631,296 targets had been applied and 183,574,528 were covered by the save at 49,290. These are readings from an open row. The settled ledger determines the charged rate. See [timing definitions](PERFORMANCE.md#compositional-generalization) and [observation verification](OPERATIONS.md#dated-iii3-observations).

### First sustained rotation

On December 22 at 22:54:16 UTC the worker reported 50,368 applied and 50,319 durable. The corresponding cumulative text counts were 187,547,648 and 187,367,424. The 49 applications between the two counters included 44 text batches and five procedural batches. The latest save covered the first two complete timing blocks. No inference was run for this report.

| Applications in the block | Complete blocks since fork | Synchronized targets/s |
| --- | ---: | ---: |
| 49,162–49,561 | 1 | 3,224.78 |
| 49,562–49,961 | 2 | 3,220.60 |
| 49,962–50,361 | 3 | 3,209.75 |

At this reading the worker remained on AC, with no thermal warning and 133.38 GiB physically free. Device peak was 2,622,669,057 bytes. These are observations at a particular time. The final training report uses the complete telemetry for each operation.

### Guard stop after 52,688

The first sustained ticket closed on December 22 at 23:41:21 UTC on a resource guard. Its last displayed update was 52,687. The authenticated step journal included one more application. The last two complete checkpoints were 51,344 and 52,307. The latter was `923335c0b0a3601eec9e54e1c0ae81df615128fd87c81cec7215ff726bf2327a`. No publication intent was outstanding.

| Ledger row | Charged seconds | Applied through | Saved through | Swap at start, MiB | Peak observed swap, MiB | Retained samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 471 | 4,120.539 | 52,688 | 52,307 | 1,712.25 | 3,016.94 | 391 |
| 472 | 50.658 | 52,688 | 52,307 | 2,377.81 | 3,564.75 | 4 |

Both rows retain their failed outcome, charge and signed [stop observations](../figures/iii-compositional-progress.json). The last two retained swap readings of each exceeded the ticket baseline by more than 1,024 MiB. Power, thermal, MLX allocation and memory-free readings stayed within limits in these observations. A guard exception occurs before the stopping sample can be appended. The values in the table are measured maxima over the retained samples. A concurrent build was observed during the investigations. There was no controlled isolation of external workloads.

The cursor at 52,688 represents 3,174 new text batches and 353 procedures, reaching 196,100,096 natural targets. The 381 recorded updates beyond the last save consist of 343 text and 38 procedural applications. The incomplete recovery on row 472 created no new journal or save. Its terminal journal digest and checkpoint agree with row 471. [Recovery checks](OPERATIONS.md#recovering-a-guard-stop) bind the whole suffix to its original decision and work. Compute spent rebuilding state is charged separately from unique exposure.

### What the first two screens measured

Both screens preceded the last durable checkpoint. The same 12 scenarios produced 18 direct questions, 23 required computations and 24 verified returns. The closest III.2 observation by update is the reference for each [paired comparison](../../scripts/iii_compositional_health.py). These repeated development prompts are too few for a transfer decision. The historical computation measure here requires a robust result and correct answer together. The endpoint has a separate structural audit.

| Model and update | Clean direct /18 | Unnecessary calls | Required calls /23 | Joint successes /23 | Verified /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| III.2 at 50,356 | 11 | 1 | 23 | 16 | 24 |
| III.3 at 50,365 | 9 | 0 | 18 | 14 | 22 |
| III.2 at 51,903 | 9 | 0 | 18 | 14 | 24 |
| III.3 at 51,922 | 9 | 4 | 20 | 14 | 24 |

At the second pair, III.3 gained one reduction and one revised sum and lost two of four register questions. The four extra calls all came from one time scenario. Its mean marker probability increased from 0.094 at the first III.3 screen to 0.453 at the second. Three of the four direct responses in this scenario had also failed clean retrieval on III.2. Treat these four calls as one linked failure.

Across the 13,000,704 matching natural targets first processed through 52,688, mean training loss was 3.37397 for III.3 and 3.37384 for III.2. In successive windows of 1,600 updates, III.3 opcode loss declined from 0.87362 to 0.46344 and routing loss from 0.54953 to 0.51264. Label counts and task mix changed between windows. These measurements describe optimization. They establish neither improved transfer nor futility. Keep the original curriculum and decision rules.

#### Learning within the first two windows

These are the first recorded losses on updates 49,162–50,761 and 50,762–52,361. The second interval includes the first 54 updates of the [reconstructed suffix](#physical-reconstruction). Each mean divides summed negative log likelihood by the actual number of labels in that window. The change is relative to the first window. A negative change means lower loss.

| III.3 signal | Labels, first | Labels, second | Mean, first | Mean, second | Change | III.2 change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opcode and halt | 3,074 | 3,153 | 0.87362 | 0.46344 | -47.0% | -91.6% |
| Left address | 1,912 | 1,999 | 0.72198 | 0.41858 | -42.0% | -59.6% |
| Right address | 1,912 | 1,999 | 0.80883 | 0.50093 | -38.1% | -47.1% |
| Routing | 2,252 | 2,240 | 0.54953 | 0.51264 | -6.7% | -34.3% |
| Direct tokens | 4,057 | 3,985 | 0.37699 | 0.34076 | -9.6% | +4.0% |
| Returned tokens | 7,183 | 7,266 | 0.09422 | 0.03260 | -65.4% | -81.0% |
| Termination | 2,560 | 2,560 | 0.03810 | 0.00104 | -97.3% | -42.7% |

Opcode and address losses fell faster than routing loss. III.2 had different procedural inputs and labels. Its larger opcode decline could reflect learning easier cues, but the loss curves cannot identify the cause. The [paired checks](#what-the-first-two-screens-measured) show why register errors and unnecessary time calls merit attention. They have too few situations to assess transfer. Returned tokens include the sign when present, digits and the stop. Termination counts the stop on every answer. These measures overlap.

The two histories used the same natural text. Substituting the 343 recomputed text batches for the lost numerical state gives a mean training loss of 3.37399 on III.3 versus 3.37384 on III.2 through 52,688. This small difference measures training on the same text. Language retention uses fixed, held-out documents.

### Exact replay investigation

After swap stabilized the ordinary reconstruction check failed on rows 473 and 474. On the instrumented second attempt all checked quantities matched for 29 steps. At update 52,337 the procedural objective was 0.20327407121658325 both times. The original gradient norm was 0.9804465770721436 and the replay norm was 0.9804611802101135. Both clipping multipliers were one. Six component norms changed. The strict comparison rejected that replay. Neither attempt added a scheduled application or published weights. The old process had never written its final tensors. Preserve both outcomes and the original journal.

### Physical reconstruction

On row 475 a separate, [bounded operation](OPERATIONS.md#reconstructing-the-52307-checkpoint-suffix) restored 52,307, executed the 381 sealed updates once on that state, saved 52,688 and verified both rolls. It cost 472.306 seconds and added zero new positions. The original weights at 52,688 were lost when the first worker stopped. The new checkpoint is `5dc044da19d0a5ae7215dbfc84b9b08f2a44e90d194ca32c7340d8883c5b6993`. Its next text batch is stage-local 21,997 at depth two. The exact no-gradient next loss was 2.1307663917541504.

![Fixed-state gradient differences and the subsequent changes in loss](../figures/iii-compositional-recovery.svg)

On each of five batches the worker differentiated twice with fixed weights and optimizer. Both forward losses and both state digests agreed within each pair. All five norms matched within pair. Across the pairs, 1,480 gradient entries differed in the embedding, 12 in the selector and six in the refiner. The largest difference was 1.86 × 10⁻⁹. These are before-update comparisons. The differences between two evolving states can be much larger.

The [two numerical records](../figures/iii-compositional-recovery.json) agree on every work identity, label count, recurrent depth, learning-rate fraction and clipping decision. Only 29 of 381 records match on all numerical summaries. Gradient norms first differed at 52,337. Losses first differed at 52,338. Clipping multipliers differed on 349 steps. Later training summaries use the numerical record that led to the saved state. The comparison cannot estimate the performance of the uninterrupted run.

| Stream | Batches | Original mean loss | Re-executed mean loss | Mean absolute change | Largest absolute change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text | 343 | 3.383972 | 3.384142 | 0.001419 | 0.060493 |
| Procedural | 38 | 0.512640 | 0.488454 | 0.040595 | 0.431185 |

The small change in mean text loss does not establish trajectory equivalence. The reduction in procedural training loss says little about transfer. No model was selected by these values. [Timing and recovery](PERFORMANCE.md#timing-and-numerical-recovery) explains the cost convention and the limits of kernel attribution.

### Power stop after 54,315

Row 476 ended on December 23 at 01:22:13 UTC when the AC guard detected a disconnect. Both locks released. The guard throws before the monitor records a failing sample, so the preceding 183 completed observations all showed AC. The [stop record](../figures/iii-compositional-progress.json) identifies the exception separately. The row cost 1,915.388 seconds.

At 01:12:00 UTC the worker reported 53,784 applied, past the first 200 million cumulative targets at 53,746. Its save at 53,722 covered 199,913,472 targets. The last status before the stop showed 54,312. The signed journal closed at 54,315 with 202,100,736 targets. The two verified generations were 52,689 and 53,722. There was no outstanding write. The missing numerical state covers 534 text and 59 procedural updates, with no health evaluation in that interval. Neither the 200 million crossing nor the last 593 journal positions had a covering save when the worker exited.

| Model and update | Clean direct /18 | Unnecessary calls | Required calls /23 | Joint successes /23 | Verified /24 | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| III.2 at 53,456 | 10 | 0 | 19 | 15 | 24 | 1.373276 | 1.231579 |
| III.3 at 53,399 | 10 | 0 | 18 | 14 | 24 | 1.365280 | 1.253967 |

The third check preceded the save. The four unnecessary calls disappeared and register calculations recovered to four out of four. The earlier gains on list and record calculations also disappeared. Both models answered constantly across the three present times. The small Python sample was 1.82% worse than the nearby control, while pooled BPB improved by 0.58%. The registered language tests use the full development documents at a fixed endpoint.

### What the matching totals hide

A gain means III.3 succeeded on the same autonomous request that III.2 missed. A tie includes both successes and both failures. Direct success requires a correct terminated answer without a call. Joint success requires historical program support and a correct terminated answer. These are [matched observations](../../scripts/iii_compositional_health.py) on repeated questions.

| III.2 | III.3 | Direct gains | Losses | Ties | Joint gains | Losses | Ties |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50,356 | 50,365 | 3 | 5 | 10 | 0 | 2 | 21 |
| 51,903 | 51,922 | 3 | 3 | 12 | 2 | 2 | 19 |
| 53,456 | 53,399 | 5 | 5 | 8 | 0 | 1 | 22 |

Both models had ten clean direct answers at the third comparison. Only five were correct on both, and three were wrong on both. The five gains came from action, conditional and time questions. The five losses came from binding, conditional, record and time questions. The one lost joint success was on records. These twelve situations recur at each check, so pooling all three checks as independent samples would understate uncertainty.

### Interrupted reconstruction

The AC guard stopped row 478 at 01:46:31 UTC on December 23. Its 46 completed samples all showed AC. The new failure sample separately recorded battery operation. Both compute locks released. The [signed stop summary](../figures/iii-compositional-progress.json) distinguishes the original application journal from this interrupted rebuild.

Of 593 positions requiring reconstruction, 405 had been re-executed through 54,127. All 364 text and 41 procedural entries matched the original work, label counts, learning rates and depth. The first 84 numerical summaries matched. The first difference was at 53,807, the same position as on the earlier strict replay. The charge was 483.554 seconds, including 459.707 synchronized seconds. Cumulative III.3 compute through row 478 was 8,571.423 seconds.

The worker published no replacement weights, added no scheduled applications and ran no new development screen. Both roll identities and the original 593 work identities verified after closure. A future reconstruction can start only from the 53,722 checkpoint. The 405 entries remain evidence of charged work. They cannot advance a cursor.

### Recovery of the 53,722 checkpoint suffix

The [ordinary replay](OPERATIONS.md#power-interruption-at-54315) stopped at 53,807 on row 477. The [dedicated recovery](../figures/iii-compositional-power.json) on row 479 cost 733.596 seconds. It restored 53,722 and re-executed the same 593 scheduled positions. It added no new position or health observation. This time the first numerical difference appeared at 53,797. Across the interval, 83 application records matched all recorded numerical summaries. The model cannot be compared with the original unsaved tensors.

| Stream | Applications | Original mean loss | Re-executed mean loss | Mean absolute change | Largest change | Changes in clipping status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | 534 | 3.423202 | 3.423054 | 0.002812 | 0.030844 | 0 |
| Procedural | 59 | 0.473397 | 0.436813 | 0.136728 | 0.887564 | 4 |

The replacement checkpoint at 54,315 is `22ce1443d517108141609e465b9464b05cca8251ec93c833c6aa4a664389d9a3`. Both rolling generations verified independently. The next work item was text batch 23,462 at depth 2. Its no-gradient loss was 3.467935085296631. The checkpoint covers 202,100,736 cumulative natural targets. Each unique position counts once. The two reconstruction tickets together covered 974 positions and cost 1,205.902 seconds in addition to failed attempts. These include row 478, which preserved its own 405 application records and no new state. The total for reconstruction attempts after the two original training stops was 1,968.034 seconds.

Reconstruction affects how closely this experiment can reproduce an uninterrupted run. For timing, the original synchronized applications remain in their 400-update blocks. For losses, gradients, clipping and displacement, the reconstructed intervals replace the lost numerical states. The closing replay checks both histories.

### What training preceded each screen

The [signed applications](../figures/iii-compositional-power.json) give cumulative presentations and instruction fields starting after 49,161. Each development screen runs before the following application. The last two rows give the two sides of the second interrupted interval. Re-execution contributes no extra exposures.

| Through | Presented | Calls taught | Fields | Focused routing | Records | Reductions | Integrated time | Eight writes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 49,289 | 208 | 95 | 380 | 0 | 32 | 0 | 0 | 0 |
| 50,365 | 1,920 | 886 | 5,104 | 112 | 252 | 112 | 112 | 12 |
| 51,922 | 4,416 | 2,032 | 12,000 | 268 | 556 | 272 | 268 | 40 |
| 53,399 | 6,784 | 3,120 | 18,436 | 416 | 860 | 416 | 416 | 68 |
| 53,722 | 7,296 | 3,350 | 19,828 | 448 | 924 | 448 | 448 | 70 |
| 54,315 | 8,240 | 3,789 | 22,492 | 504 | 1,032 | 512 | 504 | 80 |

Qualification used no full-length programs in optimizer steps. The eighth-slot gradient test on row 468 was a separate check with fixed weights. By the third screen the model had received 68 of the 430 planned eight-write targets, including 16 at depth one, 34 at depth two and 18 at depth three. The small screen measures none of the fresh ordered-difference scenarios. Its totals give limited evidence on program length and transfer.

### Learning through the 53,722 checkpoint

This view follows the weights saved before the first AC disconnect. It uses the reconstructed numerical records after the swap stop. The [first two windows](#learning-within-the-first-two-windows) above retain the original observations. For example, the second opcode mean moves from 0.46344 to 0.46347. Loss is negative log likelihood per relevant target. The first three windows contain four, four and three complete 400-update blocks. The fourth is the remaining 161 updates. The last row summarizes the entire period using the actual number of labels.

| III.3 updates | Text | Opcode | Left | Right | Route | Direct | Return | Stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 49,162–50,761 | 3.38587 | 0.87362 | 0.72198 | 0.80883 | 0.54953 | 0.37699 | 0.09422 | 0.03810 |
| 50,762–52,361 | 3.35927 | 0.46347 | 0.41858 | 0.50093 | 0.51264 | 0.34076 | 0.03260 | 0.00104 |
| 52,362–53,561 | 3.45760 | 0.38674 | 0.48465 | 0.48040 | 0.49681 | 0.35885 | 0.00922 | 0.00072 |
| 53,562–53,722 | 3.66407 | 0.33298 | 0.23824 | 0.20275 | 0.59793 | 0.29791 | 0.09982 | 0.10774 |
| 49,162–53,722 | 3.40524 | 0.58269 | 0.53560 | 0.59338 | 0.52451 | 0.35662 | 0.05022 | 0.01770 |

The same 16,814,080 natural targets gave 3.40519 on III.2. The larger procedural changes are harder to interpret. In the third window opcode, right-address and routing losses fell while left-address and direct-answer losses rose. The examples and number of labels per application changed. None of these movements estimates transfer by itself.

### Return to training at 54,472

Row 480 saved 54,316 and applied through 54,472 before the last AC-only guard stop. The [portable amendment](OPERATIONS.md#portable-operation) took effect before row 481. Ordinary replay on battery restored the exact stored state and rejected a changed gradient norm. On row 482 a Metal command buffer was discarded during a GPU reset. Its four completed numerical records agreed with the original journal. No checkpoint was published. The cause of the device reset is unresolved.

Row 483 began on battery and completed on AC. All 156 work identities matched, spanning 140 natural batches and 16 event batches. Only 29 matched every recorded numerical summary. The first difference was in the gradient groups at 54,337. No clipping decision changed. Preserve both histories. No unsaved tensors can be checked for bitwise equality. Reconstruction cost 208.990 seconds and added zero exposure. The release had used 9,784.204 charged seconds through row 483.

The two independently verified generations were 54,316 and 54,472. The latter was `2ff7bfc1e485f3decda90a9f819bd7f513d53849d4fa0c5a8c97838aad5091a9`. Row 484 resumed at text index 23,603, depth three, then saved 54,473. The [signed observation](../figures/iii-compositional-progress.json) at 03:02:32 UTC recorded 54,544 applications and 202,944,512 natural targets. The thirteenth complete block delivered 3,235.11 synchronized targets/s. The comparison still requires the held-out endpoint evaluations.

## Operator retirement

Luke requested a managed boundary stop on December 23. Row 484 saved **55,494** and ended at 03:21:17 UTC with 55,494 applied, no unsaved tail, no outstanding publication and both locks released. The last [verified generations](../figures/iii-compositional-storage.json) were 54,473 and 55,494. The latter had identity `b6b227431fceba43094763019748e084eef4b7bf0e4b7e96b3ea8e73d3961090`. All three numerical reconstructions are recorded separately and add no positions.

The [ledger and training aggregates](../figures/iii-compositional-retirement.json) cover 6,333 additional updates, 23,347,200 natural targets and 10,128 procedural presentations including 100 eight-write programs. Cumulative text exposure reached 206,446,592 targets. Synchronized throughput was 3,171.02 targets/s. Charging failed and repeated work reduced training throughput to 2,358.43/s. The release cost 11,016.599 active seconds in 22,737.491 elapsed seconds.

The repeated engineering screen at 54,964 scored 13/18 clean direct answers, no unnecessary calls, 14/23 supported calculations with correct answers and 24/24 verified readings. All four screens had the same 14/23 calculation count. The operator retired the experiment before the endpoint. The matched scientific comparison and fresh generalization claim remain unscored. Subsequent removal of the retired weights precludes fresh inference. Reproduce the recorded aggregates from Git with `uv run --frozen python -m scripts.iii_compositional_report retirement`.
