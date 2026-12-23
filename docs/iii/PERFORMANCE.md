# Cahokia III engineering measurements

## Compositional Generalization

[Qualification](COMPOSITIONAL_TRAINING.md#qualification-at-49289) covered 128 optimizer applications in 183.928 charged seconds. The first five text losses and gradient norms exactly reproduced III.2. The first procedural update then changed. The two saves cost 7.759 seconds. Each subsequent ticket restores the latest published generation in a new process.

For [sustained timing](../figures/iii-compositional-progress.json) use the incoming median of 3,166.89 natural targets/s across 20 warm blocks ending before the fork. A full block counts 360 natural and 40 procedural applications. Divide 1,474,560 natural targets by all 400 synchronized durations. Include the 128 qualification steps in the first block, then form successive nonoverlapping blocks without regard to ticket boundaries. At the final boundary eight more applications count toward exposure and overall throughput. They have no standalone block rate.

The registered investigation level is 95% of the incoming median. The safety stop is two consecutive complete blocks at or below 90%. The [observations](OPERATIONS.md#dated-iii3-observations) are snapshots between applications. The charged rate at a closed boundary includes reload, health, serialization and closing work.

### First timing investigation

Block eight covered 51,962 through 52,361 at 2,884.64 natural targets/s (91.09% of reference). This crossed the investigation threshold. It stayed above the 90% stop threshold. There were no cold calls in this block. The mean synchronized times on text and procedural applications were 1.3315 s and 0.7961 s, compared with 1.1974 s and 0.7355 s across the preceding seven blocks' warm calls. Both streams slowed. The [resource stop](COMPOSITIONAL_TRAINING.md#guard-stop-after-52688) happened later in block nine. That block must include its original recorded steps across the restart. Recovery work increases charged time and earns no extra targets.

### Speed after recovery

The first complete block after reopening cleared the incoming reference. Blocks eight and nine crossed the 95% investigation level. Both remained above the 90% stop level. The table assigns the original durations to each position, including the 327 positions in block nine recorded before interruption.

| Block | Updates | Before stop | After recovery | Natural targets/s | Share of reference |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | 51,962–52,361 | 400 | 0 | 2,884.64 | 91.09% |
| 9 | 52,362–52,761 | 327 | 73 | 2,963.61 | 93.58% |
| 10 | 52,762–53,161 | 0 | 400 | 3,204.77 | 101.20% |

The new process published a covering checkpoint at 52,689. At 53,192, the [worker observation](../figures/iii-compositional-progress.json) showed AC, no thermal warning, 58% free memory and 2,111.69 MiB swap. The device peak in that process was 2,622,608,821 bytes. A complete block measures synchronized training speed. The wall time of the interruption and the ledger charges for re-execution are separate costs.

### Investigation of III.3 blocks 8 and 9

Two of the [first twelve synchronized blocks](../figures/iii-compositional-power.json) reached the 95% investigation threshold. Compare the same application positions at the same depths. The time columns show total synchronized seconds on positions marked warm for both models. The last column counts positions cold on either model, excluded from those time columns and included in the official block rates.

| Block | Text batches | III.2 text | III.3 text | Procedures | III.2 procedure | III.3 procedure | Cold pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 360 | 432.56 | 479.33 | 40 | 29.43 | 31.84 | 0 |
| 9 | 357 | 429.42 | 462.57 | 37 | 27.22 | 29.06 | 6 |

Every position in block 8 was warm. Text was 46.77 seconds slower on III.3 at identical text inputs, much larger than the 2.41-second difference on changed procedural batches. The slowdown remained on warm text in block 9. Compilation at restart cannot explain the whole effect. Swap growth and other workloads coincided with the slowdown, which leaves its cause uncertain. Blocks 10 through 12 reached 3,204.77, 3,270.82, 3,208.10 targets per synchronized second respectively, all above the incoming reference. None of the twelve blocks crossed the 90% threshold.

### Timing and numerical recovery

The original block clock counts each registered position once. Timing includes the original 381 applications after 52,307. Recovery, including every failed attempt, increases charged time. Its synchronized time is shown separately. For training losses and gradients use the complete optimizer path that produced the saved weights. The earlier observations and the two original 1,600-step windows remain available for comparison. No original record is overwritten.

A [prior fixed-state check](OPERATIONS.md#exact-reproduction-of-the-first-elementary-update) found a handful of changed embedding gradients in the earlier architecture even when the recorded component norms agreed. A [report to the MLX project](https://github.com/ml-explore/mlx/issues/5180) describes GPU scatter accumulation at repeated indices. These findings motivate a direct test of all gradient entries on the current model. They do not establish which operation caused a discrepancy here.

## Deliberation at 30%

Training speed and response speed give different answers. In the [matched depth comparison](DELIBERATION_DIAGNOSTICS.md#depth-and-practical-language), the median depth-two response across 288 requests took 30.90 ms on III.2 and 23.75 ms on the control. The two models chose different routes. The median includes both the extra work per call and how often each model called. At depth three the new model improved text prediction, lost two direct answers relative to depth two and made no net gain in supported calculations. The separate [research assessment](DELIBERATION_RESULTS.md#independent-evaluation) at depth three measured 34.90 ms for the control and 43.22 ms for III.2 over 4,672 autonomous questions per checkpoint. The 23.8% increase exceeded the registered 10% limit.

The [completed training record](DELIBERATION_TRAINING.md) covers 27,208 updates and 100,298,752 new natural targets. The 68 complete blocks ranged from 3,150.61 to 3,288.19 targets/s, with median 3,260.07. None required investigation. Including the final eight updates, the model averaged 3,246.36 synchronized and 3,167.77 charged targets/s. Matched warm positions took 0.75% longer than in the historical control. The 31 saves accounted for 0.48% of the training charge. The final receipts reproduced both earlier observations below.

## Deliberation at one quarter

The [06:04 UTC observation on December 18](../figures/iii-deliberation-quarter.json) combines the 34 closed timing blocks below with three more signed readings. Blocks 35, 36 and 37 measured 3,258.27, 3,255.12 and 3,234.98 synchronized text targets/s. The median across all 37 was 3,204.97. The minimum was 3,150.61. None reached the 95% diagnostic threshold. The last complete block ended at 63,961, leaving 151 more updates outside this series.

Since 62,761 the worker had completed 1,216 text batches and 135 practice batches, including 2,160 practice presentations. The 4,980,736 new text targets took 1,587.70 worker seconds, approximately 3,137/s. The last ledger heartbeat recorded 1,590.98 seconds on row 459. Those readings have different sampling times. Final charged throughput requires closure. MLX reported a 2.443 GiB peak. The Mac was on AC with 57% free memory, 775.19 MiB swap, 145.09 GiB physically free and no thermal warning.

## Deliberation through update 62,761

The [closed training record](DELIBERATION_TRAINING.md) reconciles all 34 speed blocks, paired timings at each depth, 17 saves, eight health checks, gradient concentration and allocation. Speed averaged 3,215.33 targets per synchronized second and 3,134.40 per charged second. All blocks cleared the reference guard. The successor took 1.82% longer than the historical III.1 control on matched warm positions. Forward and backward work on text contributed the largest measured difference. The first 11 rates below matched exactly.

## Deliberation at 200 million text targets

At 02:38:01 UTC on December 18, the worker reported 53,767 applied updates and 53,374 saved, with 200,077,312 cumulative text targets. This is 21.18% of the full plan. The [status archive summary](../figures/iii-deliberation-observation.json) captures the latest signed speed reading in each of the first 11 complete blocks, through 53,561. Another 206 updates were outside those blocks.

| Synchronized natural targets/s | Rate |
| --- | ---: |
| Registered reference | 3,166.89 |
| First block, including 128 qualification updates | 3,208.36 |
| Minimum | 3,150.61 |
| Median | 3,191.70 |
| Latest complete | 3,201.07 |
| Investigate at or below | 3,008.55 |
| Slow block at or below | 2,850.20 |

Each block includes 360 text and 40 procedural updates. Ten blocks fell entirely within row 458. No block reached either threshold. The readings give no evidence of a sustained slowdown over this interval. Cold execution, validation and checkpoint costs require the closed receipts.

Row 458 alone added 16,506,880 natural targets over 5,310.56 worker seconds, approximately 3,108 targets/s including overhead. The open ledger had sampled 5,297.35 seconds. Its clock updates separately, so final charged throughput must wait for closure. The snapshot showed AC, 2.443 GiB peak MLX allocation, 54% free memory, 791.06 MiB swap, 144.53 GiB physically free and no thermal warning. These are training observations. Capability comparisons require the fixed assessment.

## Deliberation migration and qualification

The [registered comparison](DELIBERATION_PROTOCOL.md) uses a 3,166.8931 targets/s reference. It rephases the last 8,000 incoming applications to the actual migration cut. The first 128 applications form part of the first performance block. None of the 400-update blocks is complete at this early snapshot.

| Ledger | Work | Charged seconds | Peak MLX GiB |
| ---: | --- | ---: | ---: |
| 454 | [Prepare](DELIBERATION_DATA.md) | 73.980 | 1.201 |
| 455 | [Transition review](DELIBERATION_BASELINE.md) | 973.342 | 1.262 |
| 456 | [Migrate](../figures/iii-deliberation-migration.json) | 29.440 | 1.892 |
| 457 | [Qualify](../figures/iii-deliberation-qualification.json) | 181.987 | 2.442 |

The model and optimizer gained 8,334,916 and 16,669,832 raw bytes respectively, for a combined 718,021,092 bytes. The original weights and moments reproduced exactly. In the causal test on a real state request, one invocation occurred after pass one at depth one and pass two at the longer depths. The largest full versus cached writer difference was 0.07774 across two prefill partitions at all three depths. Relative marker and next-token differences were at most 0.00434. Changing the supplied result left pre-call states and writer scores unchanged. Every new tensor received a finite nonzero gradient on an actual procedural batch without stepping the optimizer.

Across 97 elapsed-time situations, the old and new projected bfloat16 signals had **zero** identical adjacent pairs at the boundary. Median vector distances were 0.49790 and 0.51073. The maximum error reconstructing elapsed seconds from the normalized FP32 signal was 0.04297 seconds. These measurements establish available information. They cannot show a correct decision or establish that input precision caused earlier failures.

The worker applied 115 text batches (471,040 targets) and 13 procedural batches (208 presentations). It spent 146.258 synchronized seconds, yielding 3,220.60 targets/s. The 181.987 charged seconds include 1.401 seconds for restoration, 7.753 for covering and closing saves, a fresh reload, the health screen, resource checks and closure. Charged throughput was 2,588.31 targets/s. All 115 text and 11/13 procedural gradients clipped. Refiner gradients were nonzero on all 13 procedural updates. The closing reading showed AC, no thermal warning, 799.06 MiB swap and 145.12 GiB free on the volume.

| Depth | Text batches | Warm median ms | Procedural batches | Warm median ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 30 | 1,022.16 | 3 | 669.88 |
| 2 | 56 | 1,177.21 | 6 | 740.74 |
| 3 | 29 | 1,331.90 | 4 | 789.07 |

A warm median excludes the first use of that stream and depth in the process. The full timing and clipped gradient records are in the linked qualification aggregate. This small check read all 24 verified payloads and terminated on all 41 autonomous requests. It tests for gross regression. Use the fixed assessment for any capability claim.

## Binding closure on row 453

[All complete intervals](BINDING_TRAINING.md) ran below their matching historical blocks. Median warm speed was 96.08% of control. The second half recovered to 96.58% from 95.53% in the first half. This is a persistent modest slowdown with no evidence of a progressive collapse. Forward and backward work on identical warm text accounted for 276.05 of 359.51 extra synchronized text seconds. Optimizer work added 65.38 seconds. All 17 cold stream and depth starts fell in the first block. No sampled thermal warning or AC loss was observed. The data cannot attribute the difference to the operating system, swap or a specific kernel.

### Storage inventory

| Point | Campaign allocation | Whole-volume free |
| --- | ---: | ---: |
| Before row 453 | 35,425,984,512 bytes | 132.29 GiB at qualification close |
| After closure | 35,437,592,576 bytes | 149.48 GiB at inventory |

[The campaign audit](../figures/iii-binding-storage.json) counted 2,207 inodes across 2,275 paths. Independent filesystem accounting agreed. Naively summing hardlinked paths would add 10,813,722,624 bytes. Allocated blocks cannot identify all sharing between APFS clones. The campaign grew by 11,608,064 bytes. Whole-volume free space fell as low as 117.67 GiB in the sampled statuses before rebounding. The project’s retained growth cannot explain that excursion. No process-level evidence identifies the other activity.

Hashing 74 distinct large files found one matching pair of 42,232,839-byte historical II logs on separate inodes. Both are archival records. The two live Binding rolls are required, the serialization area had no staged checkpoint and its pointer matched the last publication. No material safe retirement was found. No files were retired and no storage savings are claimed. A separate survey of 21 worktrees, environments, Git and project-local caches measured 802,213,888 allocated bytes outside the campaign at this point.

## Binding qualification

**All 64 updates completed.** The [two training tickets](../figures/iii-binding-qualification.json) used 76.760 synchronized and 134.524 charged seconds for 233,472 natural targets, or 3,041.58 and 1,735.54 targets/s respectively. Row 452 contributed 83.278 charged seconds including 10.018 seconds for both saves. Peak MLX allocation reached 2,588,228,299 bytes. At close the Mac was on AC with 58% free memory, 352.5 MiB swap, 132.29 GiB free disk and no thermal warning. Qualification alone is too short for the full 400-update speed test. Its registered reference is 3,330.123 targets/s, the higher of the earlier guard and the measured extension rate.

The native [restore proof](../../scripts/retention/extended_worker.py) reproduced the saved no-gradient loss of **3.3443942070007324** for 40,805 and both tensor digests exactly. The [compiled gradient path](../../src/cahokia/iii/training.py) on that same work recorded 3.3446598052978516. These paths also differed on the first shared batch before maintenance, with 3.8006043434143066 for the proof and 3.800816059112549 for the application in both arms. Restore parity compares identical paths. The journal retains each measured application loss.

### First ticket

Row 451 paused on request after **21 Metal updates** on the M3 Pro with MLX 0.32.5. Its 77,824 natural targets took 24.340 synchronized seconds (3,197 targets/s) and 51.246 charged seconds (1,519 targets/s). The short ticket includes restoration and two saves lasting 3.061 and 4.272 seconds. It cannot establish sustained throughput. Peak MLX allocation was 2.410 GiB. The closing reading showed AC, 0.25 MiB swap, 131.51 GiB physical free and no thermal warning.

| Stream | Batches clipped | Mean loss | Median norm before clipping | Median clip multiplier |
| --- | ---: | ---: | ---: | ---: |
| Natural | 19/19 | 3.4849 | 1.752 | 0.571 |
| Event | 2/2 | 0.3923 | 3.399 | 0.302 |

Both event updates produced nonzero selector, blend, writer, reader, clock and shared gradients. The objectives differ by stream. [Aggregate evidence](../figures/iii-binding-pause.json) covers this short interval only. Through row 451 the III pools retained 286,013.486 broad and 178,473.776 other seconds. The projected rotation fit under the original 41,843,545,600-byte ceiling at pause.

## Elementary extension on Metal

The 79,968,063-parameter model completed the [entire extension](EXTENSION_TRAINING.md) in **40,961.883 charged seconds** on one M3 Pro with MLX 0.32.5. The rates include real event work and use only additional natural targets as the numerator.

| Through | Ledger | Synchronized targets/s | Charged targets/s | Project bytes before ticket | Reserved ceiling |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 52,783 | 446 | 3,290.83 | 3,219.95 | 41,601,232,896 | 48,046,921,216 |
| 64,783 | 447 | 3,269.01 | 3,195.38 | 43,004,329,984 | 48,062,649,856 |
| 76,369 | 448 | 3,267.28 | 3,192.11 | 43,021,115,392 | 48,079,427,072 |
| All | 446–448 | 3,275.77 | 3,202.55 | | |

All 89 complete speed blocks cleared 95% of the registered control rate. The slowest sustained 3,257.72 targets/s. Compared with 3,147 charged targets/s in the matched retention window, the full extension ran about 1.8% faster. Data positions and supervision varied. This is a throughput comparison on the same hardware.

Forward and backward work occupied 30,048.55 synchronized seconds and optimization 9,495.15. These two costs dominate. Batch preparation used 49.54 seconds for text and 24.59 for events. First invocations across depths and streams totaled 17.63 seconds including actual execution. The worker did not time compilation separately. The 39 saves took 158.66 seconds, 0.39% of charged training time. The remaining 519.87 seconds outside applications and saves include validation, startup, restore and supervision.

Training peaked at **2,589,301,883 bytes** of MLX allocation. At 45 live observations across the three training rows, power was AC, swap was 0.25 MiB, the free measure reported by macOS memory pressure was 52–77%, free disk was at least 126.54 GiB and no thermal warning appeared. These are sampled readings. Inode allocation before review was 43,038,056,448 bytes. The 48,096,204,288-byte review projection reserves rollback, pin retention, concurrent serialization, evidence and 2 GiB working space inside the single 6 GiB contingency. Physical free space has a separate 15 GiB floor.

Global clipping affected **32,010/32,027** text batches and **2,788/3,559** event batches. Median preclip norms were 2.0366 and 2.2509. The largest 444 event norms accounted for 93.12% of squared norm before clipping and 14.70% afterward. Their mean writer-field loss contribution was 0.41030 versus 0.08721 in the other events. The [first 6,331 applications](https://github.com/lukifer23/Cahokia-98M-MLX/blob/d504af5da23c9a1e1cc3f27df561dfaef4198bdf/docs/iii/EXTENSION_TRAINING.md) already showed concentration. Each event jointly trains several objectives. Loss composition cannot identify the source of a gradient or the effect of a different clipping threshold.

[Gradient and movement measurements](EXTENSION_TRAINING.md#clipping-and-objective-concentration) show nonzero clock, bridge, shared, reader and writer gradients at every event. The selector was active on 3,523 and the blend on 3,535. Each of nine sampled tensors moved on all 111 sampled applications. Median warm text time increased from 1,018 ms at depth one to 1,166 ms at depth two and 1,320 ms at depth three. Each depth received different batches, so their training losses cannot establish an inference benefit.

### Variation across segments

Each row below uses only complete 400-update blocks wholly inside one ticket for loss and norm summaries. The three boundary-spanning blocks and the final partial block are excluded from these summaries. Each norm is the median of the block medians. The BPB columns are medians over all timed checks for that segment. They repeatedly sample the same 14 groups, including only two Python groups.

| Row | Blocks | Mean text loss | Mean event loss | Text norm | Event norm | Checks | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 29 | 3.38962 | 0.27087 | 1.9198 | 2.2933 | 8 | 1.36788 | 1.24142 |
| 447 | 29 | 3.39067 | 0.24366 | 2.0561 | 2.1886 | 7 | 1.35670 | 1.22660 |
| 448 | 28 | 3.34515 | 0.25238 | 2.1509 | 2.3885 | 8 | 1.35362 | 1.23058 |

The last segment clipped all 10,427 natural gradients. The median text norm rose across segments while the sampled loss fell in the third. Event norms and the Python health median changed direction. Different documents and task groups enter each segment. The repeated subset cannot identify a learning plateau or justify an optimizer adjustment. The [168-group comparison](EXTENSION_REVIEW.md#natural-text-at-depth-two) gives the full language evidence.

### Closure and capacity

Row 449 charged 904.692 seconds with peak MLX allocation 1,354,921,993 bytes. From the original authorization to review closure, 42,249.426 seconds elapsed and 41,866.575 seconds were charged. There were no failed or interrupted attempts. The unused 15,733.425 active seconds closed with the release. The III campaign retains 464,611.431 seconds in total, with 286,064.732 broad and 178,546.698 other seconds, rounded separately. Use the `iii` section of `campaign-report`. The top-level remainder covers I and II. No campaign time was added.

Post-review inspection found 43,047,854,080 bytes allocated by inode, 136,073,646,080 bytes physically free and a projected ceiling of 48,105,641,472 bytes for safe rotation. The endpoint shares inodes with the latest roll. Both checkpoint tensors and both metadata files had two links. Retaining the immutable pin prevents reclamation of that roll’s bytes on rotation.

For a **future independent comparison**, the same policy on an empty candidate directory would add 1,388,129,840 bytes for two new rolls, 1,387,606,088 for production rollback, 694,064,920 each for a future pin and concurrent serialization, 134,217,728 for evidence and 2,147,483,648 for temporary space. Combined with the measured allocation this requires 49,493,421,224 bytes, or 49,493,956,096 after rounding the contingency to MiB. This exceeds the current ceiling by 1,207,959,552 bytes (1.125 GiB). The [existing projection](../../scripts/retention/extended_storage.py) correctly refused that independent fork estimate. No new directory, storage authority or compute release was created. Remeasure before any future admission. Protected evidence must remain intact.

## Retention release accounting

The [closed decision](../figures/iii-retention-result.json) accounts for every attempt during the 18:18:20–02:18:20 UTC authorization. The ledger reached 445 at 00:03:04 UTC on December 17. It records 17,820.452 active seconds of 21,600. The stage-one training portion cost 14,687.141 seconds including both failed qualifications. The remaining 3,133.310 seconds covered preparation, diagnostics and assessments. The unspent time adds no authority after verification.

| Rows | Work | Active seconds |
| --- | --- | ---: |
| 430–431 | Accepted material and fork with full preceding review | 267.084 |
| 432–433 | Both failed opening checks | 35.812 |
| 434 | Repeatability investigation | 22.384 |
| 435–436 | Qualification and continuation | 14,651.329 |
| 437–441 | Standard, companion and both paired probe and transfer panels | 2,629.041 |
| 442–443 | Additional display, time and first error checks | 123.735 |
| 444–445 | Prospective schedule preparation and terminal verification | 91.066 |

Times are rounded after accumulation. The largest reported device allocation on a completed row was 2.858 GiB during the first-cover investigation. Both comparative probes peaked at 2.709 GiB. Failed attempts have no completed memory receipt. The [training figures](RETENTION_TRAINING.md) report actual rates per block.

After closure, inode use was 41,601,232,896 bytes. The 15 GiB physical floor and separate 2 GiB working allowance both fit. The base cap alone fails the temporary-room test. The stage projection reserved 45,965,497,856 bytes including 694,064,920 bytes for the next retained rotation, 1,387,606,088 for production, a 134,217,728 evidence allowance and the independent temporary room. The rounded projection is 4,121,952,256 bytes above base, inside the single prior 4 GiB contingency. No additional contingency or campaign hours were used.

The prospective [elementary extension](OPERATIONS.md#prepared-continuation-after-row-445) would keep all four matched recovery generations and write two further rolls in an independent directory. At the measured allocation, the [extension forecast](../../scripts/retention/extended_storage.py) adds 1,388,129,840 bytes for those rolls, 694,064,920 for a future retained pin, another 694,064,920 for concurrent serialization, 1,387,606,088 for production rotation and 134,217,728 for evidence. The separate 2 GiB allowance brings the unrounded requirement to 48,046,800,040 bytes. Rounding the contingency upward to whole MiB yields 48,046,921,216 bytes, 1,908,408,320 above the old total ceiling and 239,075,328 below the proposed maximum. This is a projection only. Recount allocated inodes and check the independent 15 GiB floor before any future approval.

## Comparing gradients on the two elementary recipes

The [old control](../figures/iii-retention-probe-elementary.json) and [candidate](../figures/iii-retention-probe-candidate.json) probes replayed both recipes at both endpoints without applying an update. At each recurrent depth they used the first and last event and the closest natural update at the same depth. The matching training identities were checked against the applied histories. Values below are medians across six event batches per cell. The field projection is the dot product of the program-field gradient with the full gradient divided by the full squared norm.

| Weights at 40,783 | Event inputs | Norm before clipping | Text norm | Event–text cosine | Field projection | Reply projection |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Old | Old | 0.597 | 1.614 | +0.00481 | 0.00012 | 0.99790 |
| Old | Revised | 18.156 | 1.614 | −0.00518 | 0.87306 | 0.05863 |
| Revised | Old | 0.660 | 1.589 | −0.00446 | 0.01900 | 0.96492 |
| Revised | Revised | 1.394 | 1.589 | +0.00014 | 0.04984 | 0.92636 |

The field objective contributed most of the projected gradient when the old model encountered the revised inputs. After training on those inputs the revised model had far smaller field projections. Natural and event gradients were nearly orthogonal at the median. This small endpoint sample cannot establish the direction of interference over training or the counterfactual effect of a different clip threshold. The [complete training counts](RETENTION_TRAINING.md#matched-blocks) show the higher field loss and more frequent event clipping with the revised recipe. The result gives no clear reason to change the optimizer.

The residual blend moved by 0.645 times its incoming norm in the candidate versus 3.070 in the old control. The corresponding remaining-width changes were 2.805 versus 2.114. Both models moved roughly 0.744 times the initial shared-block norm. These are endpoint displacements from the corrected foundation. Net movement alone does not determine whether the representation improved.

## Matched retention training through 40,783

The [final application journal](RETENTION_TRAINING.md) covers 46,215,168 natural targets. Both trajectories started with the same optimizer state and ran 12,536 applications. All 31 complete 400-step blocks cleared the warning threshold. The remaining 136 steps count toward every full-run total. The M3 Pro ran MLX 0.32.5. Peak MLX allocation was 2.618 GiB in qualification and 2.412 GiB in continuation.

| Measure | Old elementary | Retention |
| --- | ---: | ---: |
| Synchronized targets/s | 3,274.56 | 3,254.79 |
| Charged training seconds | 14,421.160 | 14,687.141 |
| Charged targets/s | 3,204.68 | 3,146.64 |
| Text clipped / 11,283 | 11,276 | 11,274 |
| Median text norm | 1.5206 | 1.5206 |
| Event clipped / 1,253 | 682 | 1,062 |
| Median event norm | 1.2609 | 2.7160 |

The new training charge includes two failed qualification attempts (35.812 seconds), successful qualification (106.765) and row 436 (14,544.564). It includes 64.379 seconds for saves, 45.753 for eight timed observations and 99.151 for the three fixed checks. Synchronized application time was 14,199.135 seconds. The first uses of each stream and depth after loading totalled 19.83 seconds including computation, compilation and opening projection. Work preparation took 27.195 seconds including 9.661 for event batches. Timing categories overlap. Preparation of the full material, the initial foundation verification, the diagnostic on row 434 and endpoint assessments are separate charges.

Across both arms nearly all text gradients were clipped. The largest difference is in the event stream. Training rates include all supervised labels and unchanged clipping. A difference in clipping frequency by itself cannot show whether the update direction helped the task.

## Gradient comparison through the first 4,000 matched steps

The first ten full [retention blocks](../figures/iii-retention-progress.json) and [elementary control blocks](../figures/iii-confluence-elementary-progress.json) have identical natural positions, 3,600 text updates and 400 event updates each. Natural clipping is nearly ubiquitous in both arms, at 3,594 versus 3,593 steps. Event clipping is more frequent under retention, at 363 versus 217. The revised mix delivered 9,872 writer fields against 7,840.

Mean normalized field loss rose from 0.00501 to 0.20908. The difference accounts for roughly 65% of the rise in the summed mean event loss. The writer's mean share of the squared norm rose from 1.01% to 7.05%. These are different measurements. One averages the cross entropy of program fields within each step. The other measures gradients on specific parameters under the combined objective. Both curricula use the same unit clipping threshold. Attribution of interference requires the paired objective gradients at the two endpoints.

[Rolling matched comparison](RETENTION_TRAINING.md#matched-blocks) · [Exact objective calculation](../../scripts/confluence_analysis/concentration.py)

## Retention qualification on Metal

The candidate restored both tensor digests and the original depth-three probe of 2.790708303451538. The depth-two stage-one probe was 2.790921926498413. These are forward checks. The first training loss from the compiled gradient path was 2.7907874584198 in both trajectories.

The [opening investigation](OPERATIONS.md#exact-reproduction-of-the-first-elementary-update) located the difference between row 433 and the exact historical hash in the optimizer. Their model tensors, next-work proof and all other reconstructed fields agreed. On row 435 the fifth complete native projection reproduced the control's signed 28,248 state. The live step then independently reproduced it. This fixes the first application exactly. All nine opening steps agreed on recorded work, exposure, losses, gradient norms, group norms, multipliers and rate fraction. The control did not retain individual tensor digests at step nine.

| Cost or observation | Measured value |
| --- | ---: |
| Material admission, row 430 | 30.044 s |
| Fork and fresh Standard reference, row 431 | 237.041 s |
| Failed attempts, rows 432 and 433 | 35.812 s |
| Fixed-state gradient check, row 434 | 22.384 s |
| Successful 64 updates, row 435 | 106.765 s |
| Projection time within row 435 | 8.907 s |
| Peak MLX in row 435 | 2.618 GiB |
| Synchronized natural targets/s including projection | 2,961.34 |
| Natural targets/s across all three qualification attempts | 1,666.23 |

The first 58 text and six event updates consumed 237,568 natural targets and 96 procedural presentations. The unit-norm clip activated on 56/58 and 6/6 respectively. Median preclip norms were 1.228 and 4.468. All seven monitored computational, temporal and shared parameter groups had nonzero event gradients. This short interval includes compilation, two saves and the one-time reproduction check. The registered performance decision uses disjoint blocks of 400 updates. [Public training aggregate](../figures/iii-retention-progress.json)

## Closing assessment and compute

The [full elementary journal](ELEMENTARY_REVIEW.md#optimization-on-the-consumed-prefix) gives 3,274.56 synchronized and 3,204.68 charged natural targets/s across all 12,536 applications. The largest 156 of 1,253 event updates by pre-clip gradient norm accounted for 89.76% of squared norm before clipping and 20.78% after. Natural updates clipped 11,276/11,283 times. The writer was active on all 1,145 program-supervised batches. Of those, 77 reported zero selector norm and zero loss for both operand fields. The relative change in each sampled parameter is compared with its preceding norm in the [movement table](ELEMENTARY_REVIEW.md#relative-movement-on-sampled-event-updates). Global norms and sampled movement alone cannot identify interference between training objectives.

The fresh-process assessment charged 568.141 seconds on row 429 with 1.262 GiB peak MLX allocation. The [ledger](../figures/iii-confluence-accounting.json) includes 28,159.404 charged seconds after row 404. The original campaign has 524,298.457 seconds remaining. Its broad and other balances are separate from the closed overnight allowance. The original 168-hour allocation is unchanged.

## Completed elementary training window

Row 428 on `c1850afe9275ba1501b1f600ca2123f5be5ff56e` took 14,421.160 seconds including all saves and health checks. It completed 11,283 text and 1,253 procedural steps. Throughput was **3,204.68 natural targets/s charged**. The [31 full blocks](ELEMENTARY_RESULTS.md#disjoint-training-blocks) averaged 3,274.42 synchronized targets/s including cold paths. None reached the 95% warning threshold. The final 136 applications contribute to the charged rate. Peak MLX allocation was 2,589,356,764 bytes (2.412 GiB). The final live status recorded AC power, no thermal warning and 0.25 MiB swap used.

Thirteen save operations took 49.967 seconds in the training loop. Eight health evaluations took 46.589 seconds. These times are included in the ledger charge. The final state is `d86e281ddfab4332655e39f3f555f8da8a1072d63625ab2ba32d3960d0a74177`. It links to `daf9663b8c1746eff36f3f34f7e4271ee6b22e03f702fca69a18ea695e1b807c` at 39,770. Row 429 reproduced the final tensor identities, local text index 11,283, depth three and loss 3.7927980422973633 before assessing it. The cumulative text count is 37,162 and the event count is 3,605. [Recovery and ownership](OPERATIONS.md#elementary-admission-and-recovery)

## Elementary losses by training depth through 39,770

The 39,770 save covered 1,152 elementary event updates. The [eighth health observation](ELEMENTARY_RESULTS.md#fixed-health-requests) at 39,608 scored 1.41139 pooled and 1.35627 Python BPB. Both exceed the corresponding values of 1.36603 and 1.24577 at the correction. These are 14 and two repeated document groups respectively. Use the full development comparison to judge language retention.

| Recurrent depth | Event batches | With programs | Opcode targets | Opcode NLL | Left NLL | Right NLL | Place NLL | Routing NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 288 | 264 | 2,888 | 0.094404 | 0.003308 | 0.003071 | 0.022458 | 0.267455 |
| 2 | 576 | 528 | 5,672 | 0.019401 | 0.002603 | 0.002715 | 0.016370 | 0.266016 |
| 3 | 288 | 265 | 2,848 | 0.009336 | 0.002507 | 0.002293 | 0.014658 | 0.250366 |

Each loss is the summed negative log likelihood in nats divided by the corresponding label count at that depth. Opcode labels include a supervised halt. Two depth-one updates, 35,907 and 39,097, contributed 192.117 of the 272.637 opcode nats there. The second contributed 55.55% of the event loss in block 28. The largest depth-three batch accounted for 87.33% of the opcode nats at depth three. Each depth sees different examples during optimization. These concentrated errors call for checking the actual opcode decisions on common inputs before attributing differences to depth.

## Gradient concentration through 36,247

Across [20 complete elementary blocks](ELEMENTARY_RESULTS.md#disjoint-training-blocks), 7,193 of 7,200 text updates and 436 of 800 event updates were clipped. Ranking each stream by norm as in the [matched analysis](../../scripts/confluence_analysis/concentration.py) identifies how much squared gradient norm the largest eighth contributed before and after global clipping.

| Stream | Largest eighth | Before clipping | After clipping | Mean loss in that eighth | Mean loss elsewhere |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural | 900 | 32.58% | 12.50% | 3.15391 | 3.43604 |
| Event | 100 | 87.76% | 20.73% | 0.37620 | 0.07422 |

The numerical reader accounted for 59.0% of the squared gradient norm in the top 100 events before clipping. It was the largest component on 29 of them. The outer blocks led on 44, embeddings on 26 and the writer on one. The maximum event norm was 48.896 at 32,857. Its multiplier was 0.0205 and the reader contributed 85.35% of the squared norm. Its loss was only 0.1134. The highest text norm was 25.805 at 30,511. The outer blocks accounted for 90.81% there. These measurements describe global clipping before optimization. Muon and AdamW then transform the updates.

Block 20 had the highest mean event loss so far, 0.19273, with a median of 0.01809. One event batch at 35,907 contributed 53.16% of the summed event loss and 97.76% of the summed program field loss. Opcode labels contributed 98.318 of 98.331 nats across its 24 field targets, including the supervised stop codes. Its norm was 13.736 and its multiplier 0.0728. The journal does not identify which of the twelve opcode targets drove this batch. Program construction errors and reader gradient spikes require separate interpretation.

This is a descriptive prefix, fixed at 8,000 updates after the transition. It ends 379 applications before the save at 36,626. No update was removed from the rate, gradient or loss summaries.

## Selector activity through 32,247

The [first ten elementary blocks](ELEMENTARY_RESULTS.md#gradient-activity) cover 400 event batches. Among 354 batches with call supervision the writer and blend had nonzero recorded gradients on all 354 and the selector on 351. All 388 batches containing a return had a nonzero reader norm. The other 12 had no return supervision and zero recorded reader norm.

Three batches with calls had a zero recorded selector norm, at 31,657, 31,667 and 32,237. Each contained four supervised calls, with zero recorded left and right address losses. The blend norms were between 1.17 × 10⁻¹⁸ and 3.21 × 10⁻¹⁸. Writer norms were between 5.42 × 10⁻⁵ and 5.77 × 10⁻⁴. Very small derivatives can round away in a norm reduction. This observation alone cannot distinguish numerical underflow from an exactly zero gradient. The writer retained opcode supervision. No threshold or optimizer setting changed.

The third [scheduled check](ELEMENTARY_RESULTS.md#changes-on-identical-requests) at 31,656 and the second at 30,065 both had eight clean replies and 12 supported exact computations. Pairing the requests reveals five direct gains and five losses, plus one gain and one loss on required requests. All 17 calls executed, down from 20, with five incorrect values, down from eight. The fourth rolling publication at 32,433 covered the next 186 applications beyond block ten.

## First seven elementary blocks

The rolling save at 31,385 covered 3,138 new applications, including 2,825 text steps and 313 event steps. The first seven complete blocks ended at 31,047. On those 2,520 text and 280 event steps the [synchronized rate](ELEMENTARY_RESULTS.md#disjoint-training-blocks) was 3,265.9 natural targets/s. No block crossed the investigation threshold.

| Journal interval | Text clipped | Event clipped | Text embedding share | Event embedding share |
| --- | ---: | ---: | ---: | ---: |
| III up to 25,175 | 2,548 / 2,816 | 189 / 256 | 74.1% | 7.8% |
| Control A | 2,554 / 2,816 | 197 / 256 | 73.0% | 10.4% |
| First III.1 | 2,552 / 2,816 | 235 / 256 | 73.2% | 21.6% |
| Corrected foundation | 2,604 / 2,816 | 247 / 256 | 73.4% | 24.8% |
| Elementary blocks 1–7 | 2,513 / 2,520 | 155 / 280 | 71.5% | 45.5% |

Each share averages the fraction of squared gradient norm from the tied embedding on individual updates. The sources are the [III and matched histories](../figures/iii-confluence-matched.json), [correction](../figures/iii-confluence-repair-training.json) and the first seven equally sized blocks of the [elementary record](../figures/iii-confluence-elementary-progress.json). Only A and the two III.1 foundation windows share the same natural examples. Elementary uses a later corpus interval and a different mixture of events.

Text clipping became almost universal. The median norm per block ranged from 1.296 to 1.369. This continues a rise already visible during the corrected foundation, whose first and last block medians were 1.078 and 1.251. Event norms changed in the other direction. Their block medians ranged from 0.483 to 2.002. Routing contributed 0.05742 to the mean event objective, reply prediction 0.04220, program fields 0.00671 and numerical places 0.00797. These additive loss terms do not measure gradient interference. The writer, selector and blend were active on all 246 batches with call supervision. The observations do not justify raising the global clipping threshold.

## Second elementary observation

At 30,065, 20/23 required calls produced 12 supported exact answers. All 24 supplied returns were exact. There were zero false calls and eight clean replies among the 18 direct requests. [Pairing the same requests](ELEMENTARY_RESULTS.md#changes-on-identical-requests) shows that of the six earlier false calls, two became clean responses while four remained incorrect. Four other direct misses became clean and two clean responses became misses. Among the 23 computations there were two gains and three losses in supported exact answers. These small changes concern repeated inputs.

Across five full blocks through 30,247 the model sustained 3,261.2 synchronized natural targets/s. The writer, selector and blend showed nonzero gradients on all 178 program-supervised batches out of 200 event batches. The unit guard clipped 1,794/1,800 natural and 117/200 event updates. [Training and health record](ELEMENTARY_RESULTS.md)

## First elementary observation

At 28,479, the native health check called on all 23 required requests, up from 19 on the same requests at 28,247. Supported exact answers rose from 11 to 13. **Clean direct replies fell from 11/18 to 4/18 and false calls rose from zero to six.** Three false calls came from a single binding scenario, one from action, one from records and one from the integrated scenario. None came from the clock-only questions. Verified-return exact fell from 24/24 to 22/24. These inputs represent one scenario per family, so reserve the scientific judgment for the full review.

At the first rolling publication the [first two measured blocks](ELEMENTARY_RESULTS.md#disjoint-training-blocks) covered 2,949,120 of 3,829,760 additional natural targets. Their pooled synchronized rate was 3,234.7 targets/s, 97.1% of the control reference. First-block preparation averaged 2.41 ms per application. The mean optimizer time was 273.81 ms. The six cold paths took 5.99 seconds together.

**Clipping and routing.** Text gradients clipped on 715/720 first-block and second-block updates. In the first block, the median norm before clipping was 1.296 compared with 1.196 over the complete corrected foundation window. The embedding accounted for 72.8% of the mean squared-norm share, close to the earlier 73.4%. The median multiplier was 0.772. Event clipping was lower at 52/80, with median norms of 2.002 and 1.420 across the two blocks. Both the blend and selector received nonzero gradients on all 69 batches with a supervised program. Eleven event batches had none. Those batches contributed no writer gradient. The routing contribution to the combined event objective rose from 0.0469 to 0.0748. These are different input mixes and stages. The observations alone cannot attribute the routing errors to clipping. Keep the unit threshold.

The worker and collector checked the journal metadata against both publications. At 07:37:59 UTC, project storage plus temporary reserve occupied 42,285,301,760 bytes against the 42,420,262,400-byte decision cap, with 142,504,136,704 bytes physically available. [Stage-specific storage and recovery](OPERATIONS.md#elementary-admission-and-recovery)

## Elementary activation

The four transfer evaluations on `e9f005b44887c133cb4c5c130f0aa0c0e1c27934` cost 1,430.767 seconds in total. The corrected run spent 220.27 seconds evaluating transfer, 85.77 on greedy text, 44.43 on alternative language depths and 2.99 on pairing. Its peak MLX allocation was 1,289,722,414 bytes. [Measurements](../figures/iii-confluence-transfer.json) · [Outcomes](EVALUATION.md#transfer-after-correction)

Promotion on `c1850afe9275ba1501b1f600ca2123f5be5ff56e` cost 19.051 seconds with a 1.201 GiB peak. Both 427 and 428 reproduced the original depth-three proof at loss 2.790708303451538 and the elementary depth-two proof at 2.790921926498413. Both used absolute target 106,000,384 with identical trained parameters, optimizer and learning-rate fraction 1. The first training step used exactly the signed depth-two batch and produced loss 2.7907874584198 on the separately compiled gradient path. As in the [earlier restore](#post-reboot-recovery), compare no-gradient proofs to each other for exact equality.

The first cover at 28,248 links to the corrected foundation. The following work matched its publication. Row 428 has a 14,489-second cap, a 1,140-second review reserve and a separate 16,000-step ceiling. When less than 75 seconds remain, the worker closes at the next boundary. It uses 150 seconds if a health check is due. Disjoint blocks of 360 natural and 40 event updates use [the original throughput thresholds](ELEMENTARY.md#exposure-and-stability).

The first proposal was left unused when writing its own evidence moved allocated storage across a MiB boundary. The fresh training decision allocated 550 MiB above the original project cap for the two new generations and journal growth while preserving independent temporary space. Its active cap is 42,420,262,400 bytes. The combined allowance projected for overlapping production rotation and a future pin is 2,535 MiB above baseline, including the active increase. The contingency remains limited to 4 GiB. No protected history was removed.

## Corrected gradient and parameter measurements

Row 422 restored the immutable 28,247 correction under `e9f005b44887c133cb4c5c130f0aa0c0e1c27934`, reproduced loss 2.790708303451538, completed in 569.990 seconds and peaked at 2,908,758,403 bytes in MLX. Endpoint probes did not step the optimizer. Row 421 had a separate [pairing failure](OPERATIONS.md#diagnostic-observation-recovery) and charged 570.205 seconds. Both are included in [accounting](../figures/iii-confluence-accounting.json).

| Change norm divided by starting norm | A | III.1 | Correction |
| --- | ---: | ---: | ---: |
| Shared pair | 0.6893 | 0.6899 | 0.4232 |
| Outer blocks | 0.7028 | 0.7027 | 0.4292 |
| Embedding | 0.4323 | 0.4345 | 0.3037 |
| Clock | 0.2337 | 0.2610 | 0.1260 |
| Native writer | 0.0516 | 0.2768 | 0.1949 |
| Reader excluding new width projection | 0.2196 | 0.2322 | 0.1240 |
| Selector | — | 0.5045 | 0.2738 |
| Final normalization | 0.0453 | 0.0452 | 0.1912 |

The blend and remaining-width matrices started at zero. Their final norms were 0.5762 and 4.4976 for the first III.1 and 0.5768 and 3.3411 for the correction. Both acquired nonzero optimizer moments. Shared and embedding movement decreased while the final normalization moved further. These are net displacements over 3,072 applications, distinct from the [within-step measurements](../figures/iii-confluence-repair-training.json).

The [same six event positions](../figures/iii-confluence-repair-probes.json) cover early and late batches at all three depths. Each row averages six probes. The last two rows share the same natural gradient in each pair. For each objective the projection is its gradient dotted with the total event gradient divided by the squared total norm. Small decomposition residuals remain.

| Weights and event material | Text norm | Event norm | Event–text cosine | Routing | Reply | Fields | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First III.1 on original | 1.188 | 1.849 | −0.0149 | 34.6% | 27.7% | 34.2% | 3.5% |
| Correction on original | 1.274 | 2.067 | −0.0022 | 51.8% | 38.1% | 9.4% | 0.7% |
| Correction on corrected | 1.274 | 1.869 | +0.0054 | 31.1% | 60.4% | 5.1% | 3.3% |

On corrected material the event norm divided by the sum of objective norms averaged 0.653. Individual event–text cosines ranged from −0.0079 to +0.0189. The observed event signal came mainly from reply and routing. The small sample cannot establish global gradient compatibility, isolate rate effects from curriculum or show that frequent clipping impeded learning. Preserve the registered unit clip.

## Corrective Metal window

Eight disjoint blocks cover the [verified endpoint](CONFLUENCE.md#corrected-endpoint). Row 417 charged 87.239 seconds and row 418 charged 3,531.766 seconds. Together they took 3,619.006 seconds for 11,534,336 natural targets. Synchronized application time was 3,525.696 seconds. This gives **3,271.5 synchronized and 3,187.2 charged targets/s**. Every block sustained between 3,247 and 3,291 targets/s. All exceeded the 95% investigation threshold relative to A. Mean loss over the matched natural training targets was 3.48682 nats. Development bits per byte provide the independent language check.

### What clipping changed

The [training aggregate](../figures/iii-confluence-repair-training.json) covers all 3,072 updates, including the 64 qualification steps. Peak MLX allocation was 2.411 GiB. The two health checks and four saves on row 418 used 11.14 and 17.01 seconds respectively. The last save covered 952 new steps after the previous roll.

Each triple is the 10th percentile, median and 90th percentile. The original III window uses earlier batches. The three other rows share the same natural targets. Post-clip summaries apply the actual logged multiplier to each step.

| Natural · 2,816 steps | Clipped | Norm before | Multiplier | Norm after |
|---|---:|---:|---:|---:|
| III, preceding window | 2,548 | 1.004 / 1.195 / 1.706 | 0.586 / 0.837 / 0.996 | 1.000 / 1.000 / 1.000 |
| Control A | 2,554 | 1.005 / 1.172 / 1.565 | 0.639 / 0.853 / 0.995 | 1.000 / 1.000 / 1.000 |
| III.1 | 2,552 | 1.003 / 1.172 / 1.575 | 0.635 / 0.854 / 0.997 | 1.000 / 1.000 / 1.000 |
| Correction | 2,604 | 1.016 / 1.196 / 1.580 | 0.633 / 0.836 / 0.984 | 1.000 / 1.000 / 1.000 |

| Events · 256 steps | Clipped | Norm before | Multiplier | Norm after |
|---|---:|---:|---:|---:|
| III, preceding window | 189 | 0.532 / 2.543 / 15.912 | 0.063 / 0.393 / 1.000 | 0.532 / 1.000 / 1.000 |
| Control A | 197 | 0.533 / 2.405 / 12.186 | 0.082 / 0.416 / 1.000 | 0.533 / 1.000 / 1.000 |
| III.1 | 235 | 1.106 / 3.024 / 8.391 | 0.119 / 0.331 / 0.904 | 1.000 / 1.000 / 1.000 |
| Correction | 247 | 1.633 / 3.622 / 6.523 | 0.153 / 0.276 / 0.612 | 1.000 / 1.000 / 1.000 |

**The correction clipped more event steps while reducing the upper tail.** Its event median was 3.62 versus 3.02 in III.1, while the 90th percentile fell from 8.39 to 6.52. To examine large gradients, rank steps by pre-clip norm separately within each stream and recipe. The largest eighth includes 32 events or 352 natural steps. This split was chosen during block seven after observing a large reader gradient. It is descriptive and has no effect on eligibility.

![Concentration before and after clipping](../figures/iii-confluence-repair-clipping.svg)

The table compares the upper 32 with the remaining 224 event gradients. The reader column counts steps where the numerical reader had the largest squared norm. The mean share averages the reader's fraction within each step. The last column instead sums squared norms before taking the upper group's fraction of the total.

| Recipe | Upper norm range | Reader largest, upper / rest | Mean reader share, upper / rest | Upper share of total, before / after |
|---|---:|---:|---:|---:|
| Control A | 10.76–51.89 | 28 / 73 | 78.2% / 28.0% | 80.0% / 14.6% |
| III.1 | 7.64–38.74 | 28 / 91 | 71.8% / 28.9% | 75.2% / 13.2% |
| Correction | 6.04–21.93 | 19 / 94 | 51.3% / 30.0% | 53.8% / 12.7% |

The loss components below use the actual batch denominators, including the unit floor on empty supervision. The first two shares of the assistant loss separate later reply tokens from the routing token. The remaining terms use the program field loss and one quarter of the place loss. Means give equal weight to each batch. A large loss and a large gradient need not come from the same component.

| Recipe | Upper 32, reply / route / fields / places | Other 224 in the same order |
|---|---:|---:|
| Control A | 0.644 / 0.034 / 0.412 / 0.120 | 0.095 / 0.018 / 0.298 / 0.029 |
| III.1 | 0.328 / 0.148 / 0.419 / 0.104 | 0.090 / 0.064 / 0.240 / 0.033 |
| Correction | 0.327 / 0.208 / 0.804 / 0.091 | 0.128 / 0.083 / 0.316 / 0.053 |

The largest event gradients cluster in the reader more often than in any other parameter group. For the correction, high-norm batches also have higher routing and program losses. Unit clipping greatly reduces the influence of extreme gradients on the inputs to Muon and AdamW. Momentum, preconditioning and per-group rates still govern actual updates. These observations give no independent reason to increase the clip threshold.

### Parameter changes per sampled event

Median L2 change relative to the same tensor immediately before a step. The 13 sampled events are the first five and then every 32nd event at the same eight indices on both schedules. A zero starting norm excludes the first ratio for the two zero-initialized tensors. The original instrumentation omitted the embedding. The [recipe](REPAIR.md) halves the base rates while changing the procedural batches.

| Tensor | Correction samples | III.1 | Correction |
|---|---:|---:|---:|
| Residual gate | 12 | 0.6904% | 0.4869% |
| Remaining width | 12 | 0.4405% | 0.2592% |
| Reader output | 13 | 0.1446% | 0.0630% |
| Selector convolution | 13 | 0.2972% | 0.1621% |
| Writer | 13 | 0.1145% | 0.0400% |
| Clock | 13 | 0.1409% | 0.0777% |
| Block 5 query | 13 | 0.3168% | 0.1620% |
| Block 0 query | 13 | 0.2683% | 0.1329% |
| Tied embedding | 13 | No sample | 0.0839% |

The selector received nonzero gradients on 255 events. The residual gate started at zero and received 256 nonzero gradients. The native writer, reader, shared recurrent pair, embedding, bridge and clock each received 256. Natural work contributed 11,534,336 targets, while procedural work had 16,950 assistant labels including 3,456 routing decisions, 5,440 program fields and 8,239 decimal place labels. Each objective retains its own normalization.

## Aligned training blocks

The [applied journals](../figures/iii-confluence-repair-blocks.json) cover 3,072 updates through 28,247, including the qualification. Each row uses a disjoint block of 352 identical natural batches and 32 event batches per arm. Natural loss is negative log likelihood per target in nats. The synchronized rate includes compilation and procedural updates. Checkpoint, health and admission time enter the separate charged rate. An applied step can precede its covering save. Use [status](OPERATIONS.md#corrected-fork-admission-and-recovery) to locate the durable state.

| Update through | Natural loss A / III.1 / correction | Targets/s A / III.1 / correction | Natural clipped /352 in correction | Event clipped /32 in correction |
|---:|---:|---:|---:|---:|
| 25,559 | 3.7186 / 3.7191 / 3.6328 | 3,327 / 3,203 / 3,259 | 249 | 32 |
| 25,943 | 3.5937 / 3.5949 / 3.4508 | 3,330 / 3,246 / 3,247 | 302 | 32 |
| 26,327 | 3.6168 / 3.6186 / 3.4520 | 3,329 / 3,250 / 3,256 | 321 | 32 |
| 26,711 | 3.7048 / 3.7063 / 3.5473 | 3,329 / 3,075 / 3,272 | 337 | 31 |
| 27,095 | 3.5616 / 3.5634 / 3.3873 | 3,334 / 3,309 / 3,291 | 347 | 32 |
| 27,479 | 3.6500 / 3.6502 / 3.4603 | 3,330 / 3,299 / 3,288 | 350 | 29 |
| 27,863 | 3.6056 / 3.6046 / 3.4268 | 3,330 / 3,288 / 3,283 | 348 | 29 |
| 28,247 | 3.7135 / 3.7168 / 3.5372 | 3,333 / 3,264 / 3,278 | 350 | 30 |

![Training loss, throughput and clipping on aligned blocks](../figures/iii-confluence-repair-blocks.svg)

In the first two blocks the correction clipped 551 of 704 natural steps, compared with 629 for A and 630 for III.1. It clipped all 64 event steps. The median event gradient norm in the second block was 3.68, versus 1.62 for A and 2.37 for III.1. All 64 events reached the gate and 63 reached the selector. The initially zero gate suppresses its first selector derivative. Event labels differ across arms. The lower loss on shared natural training batches cannot determine held-out language quality or isolate the effects of the rate change.

**Halfway at 26,711.** Over the first 5,767,168 natural targets, the correction averaged 3.5207 nats per target, against 3.6585 for A and 3.6597 for III.1. Across the same four blocks, corrected synchronized throughput was 3,258 targets/s. The fourth block of the original III.1 includes six cold steps immediately after the reboot. Its 3,075 targets/s crossed the investigation line. Substituting within-block stream and depth medians for those steps estimates 3,291 targets/s. The measured rate retains all six costs. The [original resumed block](#first-resumed-throughput-block) starts 17 steps later and uses a different grouping.

**At 27,479.** In blocks five and six the correction clipped 697 of 704 natural steps, compared with 664 for A and 667 for III.1. Its median natural norm rose from 1.08 in the opening block to 1.26 in block six. Corrected event steps went from 32 of 32 clipped in the first block to 29 of 32 in the sixth. The simultaneous changes in clipping frequency and training loss warrant a check on the held-out documents and gradient components before drawing a conclusion.

### Corrective gradient comparison

**Additional diagnostic specified after the first 1,152 applications and before endpoint evaluation.** In the three completed blocks the correction clipped all 96 event steps, versus 90 for III.1 and 72 for control A. The third block's median event norms were 3.55, 2.77 and 2.72 respectively. The correction's natural clipping frequency in that block was within one step of both references. No change to clipping, loss weights, rate or the training schedule.

The [registered comparison](TRANSFER.md) uses six common original III.1 batches at each endpoint. In the same read-only job on the corrected checkpoint, also decompose the six accepted **corrective** batches at those event indices. These are 2,098 and 2,350 at depth one, 2,097 and 2,351 at depth two, and 2,096 and 2,348 at depth three. Bind the work digests to both existing seals and the same nearest natural batch at each depth. Require the natural norm to reproduce. Separate reply, routing, field and place contributions to the same full-batch objective. Report their projections and cancellation. This comparison holds the final parameters fixed and changes only the practice examples. It cannot establish what their gradients were earlier in training.

## Matched correction qualification

**Both 64-update qualifications used the same initial tensor trees, optimizer clocks and 59 natural batches.** The correction used five changed event batches. Row 417 restored the same private selector and all 119 compatible tensors, 160 optimizer leaves and 14 additional zero moments. The original and corrected model digests were both `7a26df12b3b6e19f86cf298bbd12cd320632f262def13f39cc887bc88123e873`. Both optimizer digests were `513f4ac57a4d1eac82324ab22e02a7d5bb3bb775891a345e9780ffa445c2cc6c`. Both next-work probes measured 3.851632595062256 on text 23,063 at depth one. The learning-rate change starts with the first applied update. [Signed inputs and aggregate checks](../figures/iii-confluence-repair-material.json).

| Metal qualification | III.1 · 406 | Correction · 417 |
|---|---:|---:|
| Synchronized seconds | 78.313 | 73.526 |
| Charged seconds | 90.575 | 87.239 |
| Natural targets / synchronized second | 3,086 | 3,287 |
| Natural targets / charged second | 2,668 | 2,770 |
| Peak MLX GiB | 2.418 | 2.410 |
| Natural clipped /59 | 51 | 46 |
| Events clipped /5 | 5 | 5 |
| Gate and selector active /5 | 5 and 4 | 5 and 4 |
| Maximum cached writer difference | 0.00561 | 0.00394 |

Different compilation and checkpoint costs affect short windows. The correction advanced to text 23,122, event 2,101 and 94,707,712 natural targets. Both saves verified on disk. A new process on 418 reproduced both tensor hashes, the event index 2,101, depth two and loss 1.9490859508514404 exactly, then saved at 25,240. These reference losses come from the no-gradient path. The compiled training path has its own BF16 reduction and loss measurement.

### Correction health at 25,356

One scenario per family and two Python groups make this a health observation only. The [observation](../figures/iii-confluence-repair-health.json) shares the exact panel, documents, inference settings and ordering of the [first III.1 check](#confluence-at-the-system-update-pause). Health timing follows active duration, so the correction ran five more updates. On 23 required requests it made 17 calls, all valid. Six had supported exact answers, ten gave wrong values and one agreed accidentally. It answered 7/18 direct requests cleanly and made four false calls on one temporal scenario across four clocks. Verified exact was 24/24. Pooled BPB was 1.3947 on 14 document groups and Python BPB was 1.2977 on two. All promotion decisions require the full development review.

### Correction health at 26,913

The [second signed observation](../figures/iii-confluence-repair-health.json) preceded application 26,914 on row 418. At 26,913 the correction made **20/23** required calls, all valid. Seven were supported with exact answers. Ten gave a wrong value, three agreed accidentally and three requests were declined. Direct answers improved from 7 to 11 of 18 with zero false calls. All 24 verified returns were exact. Pooled and Python BPB were 1.3837 and 1.2628.

The original III.1 observation at 26,881 made fewer calls but gave **10** supported exact answers. It answered 9 direct requests cleanly, made zero false calls and read 20 verified returns exactly. Pooled and Python BPB were 1.4777 and 1.4420. These checks share one scenario per family and only two Python groups. They differ by 32 updates because the health schedule follows active time. They do not clear any promotion gate.

![Paired health observations and endpoints on the identical requests](../figures/iii-confluence-repair-health.svg)

## Retention diagnostic cost

Row 415 closed at 05:03:22 UTC with 852.935 charged seconds and 1.201 GiB peak MLX. Three fresh restores verified model, optimizer and next loss. The three language passes per network together took 69.48, 70.02 and 70.36 seconds in III, A, III.1 order. Each network also ran 896 verified numerical traces and 6,144 autonomous routing requests. [Results](EVALUATION.md#retention-results) · [Aggregate](../figures/iii-confluence-retention.json).

## Restored endpoint gradients and movement

[Private measurements, public aggregates](../figures/iii-confluence-probes.json). The first and last III.1 event at each depth and the nearest same-depth natural batch were identical across endpoints. This measures the gradient of the new material at the three endpoints, distinct from the historical [training comparison](#matched-gradient-comparison). Differentiate the answer loss on the first routing token and the remaining positions separately. Use the original full-batch denominators and weights for those parts, the writer fields and the decimal positions. No update. The projection of each part is its inner product with the total gradient divided by the total squared norm. Negative projections indicate opposition. BF16 arithmetic can leave small residuals.

| Endpoint | Ledger | Charged seconds | Peak GiB | Event norm range | Event/text cosine range | Largest relative residual |
|---|---:|---:|---:|---:|---:|---:|
| III | 413 | 304.231 | 2.708 | 7.3236 to 11.6652 | -0.0277 to 0.0214 | 0.5659% |
| A | 412 | 667.163 | 2.708 | 8.4789 to 10.5358 | -0.0175 to 0.0162 | 0.5707% |
| III.1 | 411 | 345.216 | 2.709 | 0.6007 to 5.1728 | -0.0458 to 0.0066 | 0.5126% |

| III.1 event index | Depth | Norm | Reply | Route | Program | Place | Total norm / sum of part norms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2098 | 1 | 1.331 | 0.003 | 0.032 | 0.964 | 0.001 | 0.812 |
| 2350 | 1 | 1.484 | 0.624 | 0.376 | 0.000 | 0.000 | 0.797 |
| 2097 | 2 | 5.173 | 0.657 | 0.000 | 0.143 | 0.200 | 0.723 |
| 2351 | 2 | 0.601 | 0.027 | 0.972 | 0.001 | 0.001 | 0.845 |
| 2096 | 3 | 1.295 | 0.001 | 0.052 | 0.943 | 0.004 | 0.776 |
| 2348 | 3 | 1.207 | 0.349 | 0.641 | 0.001 | 0.007 | 0.672 |

The largest of these six event derivatives came from a mixture led by the reply term. On other batches the writer or routing dominated. The small cross-stream cosines and the stable natural clipping rate do not establish systematic destructive interference. Six probes cannot identify interference over the entire training trajectory. Keep the unit clipping rule and the loss normalizations unchanged.

| Group | Parameters | A relative movement | III.1 relative movement | III.1 absolute movement |
|---|---:|---:|---:|---:|
| embedding | 12,582,912 | 0.4323 | 0.4345 | 190.6754 |
| shared | 10,619,904 | 0.6893 | 0.6899 | 239.4826 |
| outer | 56,048,640 | 0.7028 | 0.7027 | 534.9870 |
| clock | 14,592 | 0.2337 | 0.2610 | 5.5250 |
| message | 768 | 0.1790 | 0.1747 | 0.7507 |
| bridge | 36,864 | 0.1403 | 0.1888 | 6.1546 |
| writer | 540,672 | 0.0516 | 0.2768 | 7.8088 |
| reader | 101,120 | 0.2196 | 0.2322 | 11.5646 |
| selector | 20,991 | — | 0.5045 | 5.9045 |
| blend | 128 | — | — | 0.5762 |
| remaining | 704 | — | — | 4.4976 |
| final norm | 768 | 0.0453 | 0.0452 | 1.4158 |

Movement uses Euclidean distance from the actual initialization, divided by initial norm for the relative column. A dash marks an absent group or zero initialization. The selector starts from its own pretrained archive. Absolute movement of the initially zero blend and remaining-width projection confirms that both changed. The [aggregate](../figures/iii-confluence-probes.json) includes optimizer moment RMS by group. A and III.1 moved similar relative distances in the shared and outer blocks. Their writer displacement differed substantially. These cumulative displacements cannot establish a per-update learning rate or causal influence.

## Matched gradient comparison

The [audit](../figures/iii-confluence-matched.json) checked every global norm against the sum of squared group norms and verified the multiplier against the fixed unit limit. Compare the last 3,072 updates of III to the two equal-exposure successors. The III interval precedes the comparison and uses different natural documents.

| History | Stream | Clipped | p10 / median / p90 norm | Median multiplier | Median post-clip |
|---|---:|---:|---:|---:|---:|
| III last 3,072 | text | 2,548/2,816 | 1.004 / 1.195 / 1.706 | 0.837 | 1.000 |
| III last 3,072 | event | 189/256 | 0.532 / 2.543 / 15.912 | 0.393 | 1.000 |
| Control A | text | 2,554/2,816 | 1.005 / 1.172 / 1.565 | 0.853 | 1.000 |
| Control A | event | 197/256 | 0.533 / 2.405 / 12.186 | 0.416 | 1.000 |
| III.1 | text | 2,552/2,816 | 1.003 / 1.172 / 1.575 | 0.854 | 1.000 |
| III.1 | event | 235/256 | 1.106 / 3.024 / 8.391 | 0.331 | 1.000 |

Event steps contribute very different amounts of supervision. Assistant, fields and places are label counts. Percentages are mean shares of squared pre-clipping norm across event steps, with minor components omitted. The blend receives nonzero gradients on 256 events and the selector on 255, consistent with a zero starting gate.

| Event history | Assistant | Fields | Places | Embedding | Outer blocks | Shared pair | Reader | Writer | Blend |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| III last 3,072 | 15,050 | 2,048 | 7,549 | 7.82% | 12.25% | 3.57% | 43.43% | 32.62% | — |
| A | 14,985 | 2,048 | 7,465 | 10.42% | 19.47% | 3.72% | 34.28% | 31.84% | — |
| III.1 | 16,618 | 7,584 | 8,813 | 21.59% | 26.80% | 2.43% | 34.26% | 10.87% | 2.89% |

The matched text distributions are nearly identical. III.1 events clip more often and have a higher median, but the 90th percentile is lower. The embedding accounts for a larger share while the native writer accounts for less. Global clipping rescales all gradient groups together before the optimizer transforms them. These aggregate observations do not establish the cause of Python drift or justify a higher clipping threshold.

All six complete synchronized blocks cleared the stop threshold. Ordered rates on rows 407 and 408 were 3,234, 3,246 and 3,079, 3,306, 3,303, 3,284 natural targets/s. The [first resumed block](#first-resumed-throughput-block) includes cold kernels. The complete-window rate below retains every partial block and cold step.

## Matched Metal window

The reboot preserved the original natural cursor, event schedule and optimizer. The [pause](../figures/iii-confluence.json) and [completed aggregate](../figures/iii-confluence-training.json) include the same rows 406–407. Subtract the prefix exactly once. The three training rows include qualification and exclude the separate preparation and review rows.

![Charged and synchronized rates before and after the reboot](../figures/iii-confluence-training.svg)

| Interval | Updates | Natural targets | Event rows | Charged seconds | Synchronized targets/s | Charged targets/s |
|---|---:|---:|---:|---:|---:|---:|
| Before reboot | 1,169 | 4,386,816 | 1,568 | 1,407.226 | 3,231.4 | 3,117.3 |
| Row 408 | 1,903 | 7,147,520 | 2,528 | 2,257.005 | 3,245.7 | 3,166.8 |
| Full window | 3,072 | 11,534,336 | 4,096 | 3,664.231 | 3,240.2 | 3,147.8 |

The model reached stage zero update 28,247 with 106,000,384 natural targets, 25,879 text steps and 2,352 fresh event updates. Its final matched interval used 2,816 text and 256 event steps. Across the three training rows the peak MLX allocation was 2,596,456,159 bytes. The eight saves took 32.60 seconds, with 8.43 seconds recorded for restoration and migration. Charged throughput accounts for that time.

The median text gradient norm was 1.172, with clipping on 2,552/2,816 updates and a median multiplier of 0.854. Event gradients had median norm 3.024, with clipping on 235/256 updates and a median multiplier of 0.331. Clipping frequency alone cannot identify which loss, if any, limits learning.

Training loss per natural label averaged 3.6467 nats. Each event objective has its own denominator. The assistant loss was 0.1937 over 16,618 labels, program fields 0.2928 over 7,584 labels and numerical places 0.1770 over 8,813 labels. The 3,584 routing labels are part of the assistant total.

Sampled median event-step changes relative to the starting weight norm were blend 0.690%, selector convolution 0.297%, remaining-width projection 0.440%, writer 0.114%, reader output 0.145%, clock 0.141%, block 5 query 0.317%, block 0 query 0.268%. The two new zero-initialized tensors have 12 ratios because the first denominator was zero. The others have 13. These observations measure local movement on selected updates. Cumulative displacement requires comparing the endpoint with its initialization.

Run `uv run --frozen python -m scripts.confluence_analysis.window` to recompute the resumed totals on public data. Add `--render` to regenerate the figure. The [earlier recovery checks](#post-reboot-recovery) and small health samples retain their original denominators.

**Confluence migration.** The [integrated successor](CONFLUENCE.md) preserves all 119 compatible weight tensors and all 160 optimizer entries. Fourteen new Adam slots start at zero. Qualification consumed 90.575 active seconds on Metal including restores, checks and two saves. Its peak MLX allocation was 2,595,841,753 bytes. The largest writer discrepancy in the post-qualification cached event check was 0.00562 rounded up. These are engineering measurements.

## Post-reboot recovery

On December 16 at 03:27 UTC, decision `7a2a635b8a388a86b3c2e088e1f665c85b1acbbfafa920099961e142fc3a6d65` admitted row 408 at source `8efc9fdf03e0f5bd7c7e2b383d7e779910162ede`. The machine had restarted on macOS 27.4 and was on AC. Both locks were free before admission. Recovery checked the 26,260 and 26,344 generations, the original corpus and tokenizer, and all 1,169 applied work identities. The [pause aggregate](../figures/iii-confluence.json) reproduced byte for byte. At admission 1,414.991 active seconds had been charged since row 404.

| Boundary | Observed value |
|---|---|
| Restored model digest | `6d825da6a2a760688ecb46be1e30b00ad96bc733dec84efacf2c475b2d812f3e` |
| Restored optimizer digest | `093169f8e19120b797cc2ef6c304a272ebd9113476d918332ec22f7586162f09` |
| No-gradient loss before and after reboot | 3.244277238845825 |
| First new update | 26,345, text index 24,134, depth 3, learning-rate fraction 1 |
| Compiled training loss on that work | 3.2445566654205322 |
| First covering checkpoint | `1f2974248125c61f83cfc360e4c72adf883ef8eb512cbe8082e443fe521bfda3` |
| Natural targets at this save | 98,856,960 |

The restart test compares the same no-gradient evaluation before and after restoring. The training step uses a separately compiled value-and-gradient function. Its loss differed by 0.00027943 on the identical work digest. The two paths also differed on rows 406 and 407. The cold step took 18.054 synchronized seconds. Use whole blocks to assess speed. These observations establish recovery only.

### First resumed throughput block

The first 384 updates after the restore (26,345–26,728) supplied 1,441,792 natural targets in 352 text steps and 32 event steps. They took 468.317 synchronized seconds. The measured rate of **3,078.66 targets/s** was 92.45% of control A's 3,330.12, triggering the 5% investigation. The stop rule requires two consecutive blocks at or below 90%. The rate includes every cold step.

Six stream and depth combinations ran for the first time in this process. Their first calls took 36.474 seconds together, 30.808 seconds more than the sum of the six within-block warm medians. Substituting those medians gives a **hypothetical** 3,295.45 targets/s. That calculation describes how much of the gap aligns with first calls. It does not isolate compilation cost, change the measured rate or enter the stop decision. The first depth-three text and event updates accounted for 18.054 and 13.587 seconds.

Clipping applied on 332/352 text steps and 25/32 event steps. Every event step carried nonzero gradients in the selector, blend, reader, writer, bridge, clock and shared pair. [Aggregate](../figures/iii-confluence-resume.json) · [Reproduction](OPERATIONS.md#confluence-throughput-replay). This sample describes applied steps. Check the live status for the durable generation.

### Second resumed throughput block

At 27,112 the next 384 applications completed in 436.070 synchronized seconds. The measured **3,306.33 targets/s** reached 99.29% of control A. All six combinations were warm. Text steps clipped 336/352 times, events 28/32. All 32 events retained nonzero gradients in the selector, blend, reader, writer, clock and shared pair. The slowdown seen in the first block did not persist.

## Health at 26,881

The [two signed health observations](../figures/iii-confluence-health.json) share the exact ordered scenario and document identities. Both times, 18 of 23 required requests triggered valid execution. At 26,881 the number with supporting programs increased from two to eleven, and ten gave the exact terminated reply. Seven returned incorrect values. The earlier accidental agreement disappeared. Clean direct answers rose from four to nine of 18. None of the four time presentations triggered a call this time. That is one scenario, and says little about general temporal sensitivity.

![Small health comparison with development reference subsets](../figures/iii-confluence-trajectory.svg)

Verified-return exact answers fell from 22 to 20 of 24. Pooled BPB moved from 1.48167 to 1.47765 and Python from 1.45137 to 1.44197. Only 14 document groups contribute, including two Python repositories. These observations cannot establish a retention or advancement decision. They refer to the applied boundary sampled during training. Full journal reconciliation follows the closing save.

## Confluence at the system update pause

Rows 406 and 407 cover updates 25,176 through 26,344. All 1,169 journal entries matched the sealed work in order and the last receipt matched the durable checkpoint chain. The 1,071 natural batches contained **4,386,816 targets**. Across both streams, synchronized steps took 1,357.58 seconds, or 3,231 natural targets/s. Including qualification and training overhead gives **3,117 targets/s** over 1,407.23 charged seconds. The separate seal cost 7.76 seconds.

| Stream | Updates | Mean synchronized seconds | Clipped updates | Median gradient norm | Median clip multiplier |
|---|---:|---:|---:|---:|---:|
| Text | 1,071 | 1.196 | 964 | 1.169 | 0.856 |
| Event | 98 | 0.781 | 92 | 3.336 | 0.300 |

The 1,568 procedural presentations supplied 6,194 assistant labels, 2,908 program fields and 1,372 routing decisions, including 709 positive targets. Of 905 supervised numerical returns, 427 were negative, 421 positive and 57 zero. Counts for widths one through six were 243, 422, 183, 38, 18 and 1. These counts include supplied returns. The blend received nonzero gradients on 98/98 event updates and the selector on 97/98, consistent with the initial zero gate. Gradient connectivity alone cannot establish improved binding.

At 25,351 the small health sample contained 41 autonomous requests. Of 18 direct requests, four were clean and four triggered unnecessary calls. Of 23 requiring computation, 18 triggered a call and two combined supported execution with an exact terminated answer. One required request was exact without calling and earned neither direct nor joint credit. This sample predates the pause by 993 steps. The registered full Standard assessment remains pending.

![Exploratory health comparison with all denominators](../figures/iii-confluence-health.svg)

**Exploratory comparison on identical inputs.** We joined the health sample to the two stored Standard reviews by scenario, member, intervention and document identity. These checkpoints have different training exposures. The sample includes one scenario per family, with 14 language groups including only two Python groups. It cannot establish a retention verdict.

| Checkpoint | Required calls /23 | Supported exact /23 | Verified return exact /24 | Clean direct /18 | False calls /18 | Pooled BPB | Python BPB |
|---|---:|---:|---:|---:|---:|---:|---:|
| III parent 25,175 | 10 | 4 | 20 | 8 | 0 | 1.4311 | 1.3174 |
| Control A 28,247 | 10 | 5 | 22 | 9 | 0 | 1.4523 | 1.3663 |
| III.1 health 25,351 | 18 | 2 | 22 | 4 | 4 | 1.4817 | 1.4514 |

All four false calls occurred on one temporal question under four clock settings. All 18 required calls executed successfully in the sandbox, yet 15 gave the wrong value and one matched accidentally. Accurate responses when supplied a verified result coexist with poor autonomous computation. Check whether this pattern persists across independent roots in the full review.

[Aggregate data](../figures/iii-confluence.json) include timing, losses, clipping and sampled relative parameter changes. The movement statistic divides each measured event update norm by the preceding weight norm and omits zero denominators. Reproduce from the matching private checkpoint with both locks free using `uv run --frozen python -m scripts.iii_confluence_report`. Run `uv run --frozen python -m unittest tests.iii.test_confluence.Release.test_training_report` anywhere with the public dependencies to check the released arithmetic and rejection cases.

## Public CPU profile · December 14, 2026

M3 Pro, MLX 0.32.5, production parameterization, public inputs, random initialization. All times below are milliseconds. Each column reports medians over three independent fresh processes with a single precision setting. The profile synchronizes each component. It includes no campaign step and checks both state digests. Repeat the following commands sequentially three times.

```sh
uv run --frozen python -m tests.iii.test_profile
uv run --frozen python -m tests.iii.test_profile --bf16
```

The first two 128-position, single-row microbatches use Standard depth and the same global denominators. The second accumulation includes tree addition. Each optimizer group consumes real clipped gradients in separate scratch state containers. The profile discards the proposed parameters. Group times are eager isolated costs. Neither the total nor the fractions estimate compiled Metal throughput. BF16 denotes compute precision. Weights, gradients and optimizer state here remain FP32.

| Component | FP32 | BF16 |
|---|---:|---:|
| First gradient | 164.078 | 218.503 |
| Second gradient | 125.164 | 173.648 |
| Second gradient accumulation | 15.328 | 15.439 |
| Gradient reduction | 20.922 | 20.738 |
| Clipping | 7.129 | 7.064 |
| Muon, 84 matrices | 746.470 | 748.663 |
| AdamW, tied embedding | 32.891 | 32.759 |
| AdamW, remaining 34 leaves | 2.456 | 2.444 |
| Finite scan, initial state | 199.072 | 198.578 |
| Prefix, 35 tokens | 21.161 | 30.552 |
| Marker through logits | 7.680 | 21.782 |
| Wait for writer | 2.813 | 9.136 |
| Writer scores to host | 0.073 | 0.065 |
| Decode, execute and verify proposal | 0.295 | 0.299 |
| Result vector | 0.018 | 0.018 |
| Verified reference | 0.074 | 0.070 |

The dispatch example uses one supplied marker. Host and executor times are nested in the marker time. The reference time is the median of five verified program executions. The writer's proposed tape executed successfully, which says nothing about task correctness. Each profile took about 2.706 or 3.095 seconds respectively.

## Inference cache decision

One real global attention layer, batch one. Prefill measures attention over the given input length after Q/K/V projection. Expanded and grouped measure only the single-query attention primitive. Append and pre-sized measure only extending the two tensors and segment tags. Decode includes RoPE, append, causal mask, attention and the resulting cache view. The pre-sized candidate uses a buffer with 64 spare positions while keeping its predecessor alive. Report medians of five repeats in each process. The last two columns cover a separate compiled one-query probe, first call and median of three subsequent calls. Production generation uses eager MLX.

| Compute | Keys | Prefill | Expanded | Grouped | Append | Pre-sized | Decode | Pre-sized decode | First graph | Reused |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 256 | 1.772 | 0.159 | 0.062 | 0.061 | 0.042 | 0.207 | 0.209 | 0.555 | 0.059 |
| FP32 | 1024 | 20.356 | 0.552 | 0.136 | 0.152 | 0.056 | 0.324 | 0.241 | 0.180 | 0.124 |
| FP32 | 2048 | 65.032 | 1.105 | 0.269 | 0.287 | 0.088 | 0.500 | 0.321 | 0.264 | 0.208 |
| BF16 | 256 | 4.896 | 0.164 | 0.079 | 0.056 | 0.036 | 0.219 | 0.247 | 0.594 | 0.072 |
| BF16 | 1024 | 70.518 | 0.573 | 0.160 | 0.139 | 0.056 | 0.329 | 0.350 | 0.209 | 0.141 |
| BF16 | 2048 | 207.205 | 1.246 | 0.353 | 0.234 | 0.063 | 0.483 | 0.492 | 0.367 | 0.249 |

MLX traced once per distinct key length in the probe. Short queries can use the existing three KV heads by folding groups of four query heads into the row dimension. This removes explicit repetition of the history. Maximum observed expanded versus grouped difference was 2.39×10⁻⁷ in FP32 and zero for these BF16 inputs. Independent CPU gradient comparisons cover one, three and eight query positions and multiple histories. The expanded path remains the reference. Keep ordinary concatenation for the live cache. Pre-sizing sped up isolated append but failed to improve full BF16 decoding in these trials, and the limited FP32 gains at long lengths do not justify a second production strategy. Retest on the target device before drawing a device performance conclusion.

An active global KV slot requires two 192-channel vectors and an int32 tag per position, 772 BF16 bytes or 1,540 FP32 bytes. Standard has five global invocations. Local attention exposes at most 256 positions per invocation. These logical sizes exclude views retaining larger allocations, delta carry, convolution, reader, allocator cache and execution workspaces. Doubling global context does more than double the pairwise attention work. A single layer at 2,048 keys is not evidence for long-context training or useful recall.

## Disposable first boundary

```sh
CAHOKIA_III_BOUNDARY_CPU=1 CAHOKIA_III_TIMINGS=1 uv run --frozen python -m unittest tests.iii.test_boundary
```

One public FP32 eager opening application on 16 × 128 at Standard and a second application in a fresh process. On this invocation the first synchronized step was 2.420 s, including 1.454 s for forward, backward and accumulation, 0.028 s for reduction and 0.938 s for optimizer application **including** the mandatory full-state check. Preparation took another 0.0037 s. A separately timed extra full-state scan of the changed tensors took 0.198 s. It cannot establish the isolated marginal cost inside a compiled update. The additional scan runs only on the first application. The normal integrity check stays in every step.

The second publication took 2.298 s including digest and read-back verification through the generation inspection. The generation occupied 692,784,741 logical file bytes, including 692,754,468 tensor bytes. Restoring and authenticating the updated state took 1.030 s. The subsequent synchronized step took 2.394 s. This ephemeral test discards the new in-memory state and deliberately damages only its disposable copy to exercise recovery. It has no training or promotion authority.

After the parent verification change at `dac0e44`, repeating the check at `0c3c83e` measured 2.370 s for the first step, 2.691 s to publish, 0.989 s to restore and 2.385 s for the continuation. The extra finite scan took 0.195 s. Both sets of figures are single CPU observations. Retain the parent integrity check.

## Device verification still required

The separately authorized qualification runs all six stream/depth specializations, recording each synchronized microbatch and accumulation, the isolated transform costs on actual opening gradients, writer dispatch and cache comparisons. Timing includes real graph creation on first use, with no inferred compile-time subtraction. The preflight has extra barriers. It does not estimate normal throughput. Use `run-report` for those timings, actual measured first post-update scan, production step components, saves, restores and assessment charges. Investigate a sustained 5% throughput loss against a matched qualified baseline and pause for diagnosis at 10%. The [first broad window](#first-broad-endpoint--december-14-2026) supplies the first measured III baseline at foundation geometry. Compare charged and synchronized rates separately, retaining data, validation, recovery, compilation and startup costs.

## Production Metal opening · December 14, 2026

Native Apple M3 Pro with 18 GiB unified memory, MLX 0.32.5. [Source ef82052](https://github.com/lukifer23/Cahokia-98M-MLX/tree/ef82052b28ef84a3356770a783b7ccf3a0426309) used the [production corpus](DATA.md#production-corpus--december-14-2026) and the unchanged 79,946,240-parameter model. The initial and final read-only digests of the preflight agreed. All three depths used compiled BF16 computation with four 1 × 1,024 natural microbatches and four 4 × 128 event microbatches per gradient. A single short measurement at each setting includes specialization and warm-up.

| Depth | Natural objective | Event objective | Cache wrap relative error | Message gradient norm | Reader gradient norm | Writer gradient norm |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 10.1844 | 12.9340 | 0.01136 | 0 | 1.2283 | 7.3584 |
| Standard | 10.1995 | 12.9121 | 0.01195 | 0.3178 | 1.2281 | 7.3584 |
| Deep | 10.1926 | 12.9698 | 0.01205 | 0.3143 | 1.2399 | 7.3584 |

The three component norms are from event gradients before clipping. Standard clock and bridge norms were 3.0271 and 0.8757. Short prefix and writer mismatches were zero. Maximum absolute short cached discrepancy was 0.0625. The wrap check crossed a document reset and used the existing BF16 relative limit of 0.05. The initial Standard second-pass message was 1.00% of anchor RMS on the return probe. It had a measurable gradient. Its usefulness requires matched outcomes.

**Opening learning.** The same 16 examples appeared 16 times. The Standard probe objective fell from 12.909729 to 0.608883, passing both ≤1.0 and ≤20% of initial loss. The differentiated first objective was 12.912065. The value used for the predicate is the separately reproduced no-gradient probe. The opening supplied 1,136 assistant, 768 field and 832 role labels. There were zero fresh broad updates in this proof.

**Recovery.** Rows 345 and 346 charged 24.017 and 47.663 seconds against the same 600-second deadline. The worker saved at update 1, replaced its process image, restored the same weights, moments and counters in 2.58 seconds and matched the next batch, rate, depth and probe loss. The first forward/backward after restore took 19.74 seconds. The following three took 0.418–0.421 seconds. The worker authenticated both rolls (2 and 16), retained the `opening` pin and released both locks. Broad row 347 then restored update 16 with the same tensor digests and probe. It applied Deep text update 17 from offset zero and saved the covering generation in 4.05 seconds. The first fresh procedural update was 28.

**Isolated costs.** Preflight retained the old parameters and optimizer. A single synchronized transform took 300.3 ms for the 84 Muon matrices, 18.6 ms for the tied embedding and 2.4 ms for the 34 other AdamW leaves. Clipping took 12.0 ms and the full finite scan 37.1 ms. These eager measurements cannot be added to predict compiled update latency. One marker-to-logits path took 8.18 ms, including a 2.79 ms writer wait and 0.35 ms dispatch. A single global layer at 1,024 positions took 0.422 ms median for growing-cache decode versus 0.491 ms with reserved storage. At 2,048 the values were 0.510 and 0.515 ms. Keep the current cache and integrity checks.

**Inactive numerical paths.** A read-only comparison of the opening and first covering roll found zero ordinary-text gradients on the reader, bridge and writer. The stored relative L2 changes were 0.1243%, 0.0982% and 0.0496% respectively. We compared the relevant FP32 tensor ranges in the two published files and the first text receipt before rotation. The auxiliary AdamW group has zero decay and retained moments from the opening. This observation is consistent with moment-driven updates. The covering roll rotates, so reproducing that single-step difference requires the original pair. No optimizer settings changed. No downstream damage or benefit follows from that displacement measurement alone.

| Evidence | SHA-256 |
|---|---|
| Training lineage | `7af2bf6e483470949cb0ad05a743bc42c811be1359f674ee3c67a47aab61238c` |
| Initial calibration | `7393367d770ad9e0ca023a046ce79a9d270378d63a123712f963414410d05075` |
| Fresh-process restore | `ccd9cce7aea47db484573fa6e4cce0c9b81fddf30a6ecb7b0ae75914f9ca4e3d` |
| Opening certification | `b9003b7220f2175a37a701834a356addb3e2bfda34a2f730fc69ba2aed4a0ca5` |
| Opening state | `3afc0858c52fcd8de659a64d0b2c0817feaddfb4f8ff06eb6dc60e016edce1d1` |
| Opening model tensors | `1cc64600033c90c8d36db35ab65cffce3a2f8cd4920b644a94413906762ab67a` |
| Opening optimizer tensors | `7c6d8ec4fcd8d7a4f08b2ee442f5b164b4ea5f6b1c7b4b929e52b5ecb6ccb6c0` |
| First broad covering state | `22a795d9a7bc500bcc845e9a62f2f79a1db48a4adb50c2d489beda11f30f45f5` |

## 90-minute health update

On December 14, the first broad window used ledger row 347 and the same frozen production source `ef82052`. The third periodic observation, at update **4,733**, covered 4,324 natural batches and 393 fresh procedural batches. The 16 opening updates are separate. This is an in-training observation. The next timed recovery roll at 5,243 covered it. No new training window or advancement was requested.

### Training and throughput

| Update | Natural targets | Fresh examples | End-to-end targets/s | Synchronized targets/s | Text loss | Event objective | Validation s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,566 | 5,820,416 | 2,064 | 3244 | 3314 | 5.1095 | 2.7801 | 5.88 |
| 3,145 | 11,751,424 | 4,160 | 3247 | 3313 | 4.7199 | 1.8699 | 5.64 |
| 4,733 | 17,711,104 | 6,288 | 3252 | 3317 | 4.2612 | 1.2509 | 5.11 |

End-to-end rates use the interval from the broad ledger start through the publication time of each periodic receipt, including startup, checkpoints and evaluation. The [closed ledger](#first-broad-endpoint--december-14-2026) gives the final training charge. Synchronized rates divide natural targets by all synchronized text and event update time. Text-only synchronized throughput at the third check was 3,499/s. Loss columns average the last 100 applied updates of each stream. At 4,733, 40/100 recent natural updates and all 100 procedural updates clipped. Their median gradient norms were 0.935 and 4.563 and their median multipliers were 1.000 and 0.219.

### Fixed development observations

Fourteen complete documents, two per domain, were identical at all three checks. Lower BPB is better. Pooled BPB fell **16.5%** from the first observation to the third, and Python BPB fell **23.7%**. All 14 documents had lower loss at the third check. These are short, repeatedly observed samples. They cannot establish broad generalization.

| Domain | Labels | BPB at 1,566 | BPB at 3,145 | BPB at 4,733 |
|---|---:|---:|---:|---:|
| dialogue | 661 | 2.1618 | 1.9982 | 1.9724 |
| educational | 1,043 | 1.7738 | 1.7548 | 1.6513 |
| encyclopedic | 1,175 | 2.0862 | 1.9671 | 1.6898 |
| math | 3,806 | 1.9663 | 1.8397 | 1.7271 |
| pooled | 22,412 | 2.1133 | 1.9805 | 1.7639 |
| python | 8,327 | 2.5020 | 2.3401 | 1.9089 |
| records | 4,293 | 1.9151 | 1.8067 | 1.7219 |
| science | 3,107 | 1.8592 | 1.7102 | 1.5823 |

Each Standard health check used one root per family, with 91 presentations including 41 autonomous requests. The dependent variants share a scenario. The five correct computations at 4,733 came from only two roots.

| Measure | 1,566 | 3,145 | 4,733 |
|---|---:|---:|---:|
| Exact terminated autonomous answer | 1/41 | 4/41 | 12/41 |
| Correct direct answer without calling | 1/18 | 1/18 | 8/18 |
| Required call made | 8/23 | 10/23 | 9/23 |
| Unnecessary call | 0/18 | 0/18 | 0/18 |
| Valid executions among calls | 8/8 | 10/10 | 9/9 |
| Correct computed value | 1/23 | 1/23 | 5/23 |
| Correct call, value and terminated answer together | 0/23 | 0/23 | 1/23 |
| Same success with a supported program | 0/23 | 0/23 | 0/23 |
| Supplied verified result, exact answer | 1/24 | 7/24 | 3/24 |
| Genuine and substituted supplied pair both exact | 0/1 | 0/1 | 1/1 |
| Direct time answers exact | 0/4 | 0/4 | 0/4 |

At 4,733 the model correctly copied the selected number and followed both the genuine and substituted single-digit payloads on the one echo root. It also returned the right number for the opposite-sign control. Broader supplied exact performance fell from 7 to 3 out of 24. Four correct computations were variants of the same clock-invariance scenario and none ended in an exact answer. The single joint success on an edit used a program that failed an operand perturbation. Preserve this as accidental agreement. There was no supported joint success or correct matched action pair.

The [preselected larger endpoint diagnostic](EVALUATION.md#first-broad-endpoint--diagnostic-selection) tests whether these behaviors recur on more roots. The three health receipts share protocol `845aa2b47b7c5fe9bee46a51167e60d9e1b9fe34244b0dd549d990e3b9eb1c8f`, panel `9faf6b2d96e07e3bd026123b70b9341b1500d8117decf346298d2116e95574b4` and document identity `374ef6b6012e265ce2043494a3ba5f42d1df792df7dd4f45143b52799f71d68a`. Each observation's chain matches the corresponding signed training journal entry.

## First broad endpoint · December 14, 2026

**Training stopped at update 6,243.** Ledger row 347 ran from 17:50:04 to 19:49:49 UTC and charged 7,184.21 seconds. The worker reserved time for the last save before the 7,200-second deadline. The `limited` status records this time limit. It exited successfully and released both locks. Inspection verified the opening pin, both recovery generations (5,243 and 6,243) and the new `broad-2h` pin. The next scheduled batch is Deep event index 518. The [later continuation decision](MASTER_PLAN.md#foundation-continuation) is separate from this completed window.

### Applied work and cost

The first three samples are live observations. The last uses the closed ledger. At each sample, losses average the preceding 100 applied updates per stream. Applied counts include work ahead of the most recent checkpoint. All comparisons below exclude the 16 opening updates unless stated.

| Charged s | Applied | Durable | Natural targets | Fresh rows | Targets/s | Text loss | Event objective |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 905.57 | 801 | 17 | 2,949,120 | 1,040 | 3,257 | 5.5942 | 3.7639 |
| 1,802.86 | 1,573 | 1,065 | 5,849,088 | 2,064 | 3,244 | 5.1316 | 2.7801 |
| 3,608.28 | 3,140 | 2,105 | 11,730,944 | 4,160 | 3,251 | 4.7383 | 1.8699 |
| 7,184.21 | 6,243 | 6,243 | 23,384,064 | 8,288 | 3,255 | 4.1724 | 1.0689 |

The journal contains **5,709 text updates** at 4,096 shifted targets each and **518 event updates** at 16 examples each. Independent replay of stream, depth, learning-rate fraction and exposure counts matched every receipt. The saved update and optimizer counters agree with the journal. The recovery report found zero uncovered or repeated updates, rows or natural targets. The worker accumulated 1,716.12 seconds of training toward the next 1,800-second health check, so there was no fourth periodic measurement.

| Rate | Natural targets/s |
| --- | ---: |
| Synchronized text only | 3,499.46 |
| Synchronized text and events | 3,318.29 |
| Full charged broad window | 3,254.92 |
| Including the Metal opening | 3,222.77 |

Synchronized updates took 7,047.02 seconds, including 364.81 seconds of events (1.42 event updates/s). Forward, backward and accumulation took 5,291.04 seconds, reduction 86.35 and optimizer application with the mandatory state checks 1,658.08. The optimizer and checks account for 23.5% of synchronized time. About 11.54 seconds fall between these component timings. Mean synchronized times by Fast, Standard and Deep were 1.019, 1.170 and 1.323 seconds on text and 0.648, 0.705 and 0.760 on events. These include first uses of compiled graphs. There is no independent estimate of compilation time inside them.

Outside that denominator, input preparation took 9.97 seconds. Three health checks took 16.64 seconds. The seven checkpoint publication receipts totalled 22.10 seconds at updates 17, 1,065, 2,105, 3,145, 4,196, 5,243 and 6,243. The wider final save including its probe took 4.10 seconds. Restore took 1.19 seconds. The remaining 87.30 seconds include startup, probes, reporting and other costs outside those timings. Subtotals are independently timed and rounded. Keep the existing checks and cadence. Saving is a small share of cost.

### Supervision and gradients

The foundation stream contained 3,112 echo, 1,544 copy, 1,552 binding and 2,080 matched action presentations. It supplied 30,568 assistant labels, 4,160 program fields and 15,223 numerical roles. The 5,176 supervised routing decisions included 1,040 positive calls, evenly split between addition and subtraction, and 4,136 direct decisions. Echo supplies its own marker. The 4,152 numerical returns included 2,080 negative, 1,992 positive and 80 zero targets. The numbers of returns with one through six decimal digits were 1,429, 1,411, 766, 308, 218 and 20. None of these labels counts as a model success.

First and last 100 event updates, weighted by active labels within each diagnostic. The rows overlap. The optimized objective combines assistant, field and role means per update. Its mean fell from 3.3822 to 1.0689. Text loss went from 7.1490 to 4.1724. Both use different examples over time.

| Loss in nats per label | First labels | First mean | Last labels | Last mean |
| --- | ---: | ---: | ---: | ---: |
| Assistant | 5,804 | 2.5837 | 5,949 | 0.5759 |
| Direct answer | 2,754 | 2.5969 | 2,740 | 0.1737 |
| Routing position | 1,008 | 2.4802 | 992 | 0.1653 |
| Positive marker | 208 | 1.7664 | 196 | 0.0142 |
| After return | 2,842 | 2.6307 | 3,013 | 0.9782 |
| End of turn | 1,600 | 1.7375 | 1,600 | 0.4916 |
| Numerical role | 2,842 | 1.1099 | 3,013 | 0.7462 |
| Program fields | 832 | 0.9324 | 784 | 0.4649 |
| Opcode including HALT | 416 | 0.5192 | 392 | 0.0830 |
| Left address | 208 | 1.3110 | 196 | 0.8507 |
| Right address | 208 | 1.3804 | 196 | 0.8428 |

| Last 100 per stream | Text | Event |
| --- | ---: | ---: |
| Clipped | 39 | 99 |
| Median multiplier | 1.0000 | 0.2102 |
| Global norm | 0.9306 | 4.7572 |
| Tied embedding | 0.878962 | 3.165403 |
| Outer blocks | 0.304408 | 0.969929 |
| Shared blocks | 0.053324 | 0.204395 |
| Recurrent message | 0.017605 | 0.046257 |
| Clock | 0.000236 | 0.000776 |
| Return bridge | 0.000000 | 0.000032 |
| Place reader | 0.000000 | 2.266381 |
| Writer | 0.000000 | 1.398346 |
| Final norm | 0.099276 | 0.155832 |

Component and global norms are medians before clipping. Across the entire window, 1,912/5,709 natural and 517/518 procedural updates clipped at 1.0. The hybrid optimizer can still move a parameter on a batch with a zero gradient. Measure displacement before changing optimizer behavior. The low marker loss applies only to positive supervision. Matched routing and correct execution require independent tests.

### Checkpoint evidence

| Identity | SHA-256 |
| --- | --- |
| Broad decision | `7f7fd54ad220a35f6f46d4f5b4188309acf525a357ad53fa92beb13a655efa80` |
| Pinned state | `63edff7e0348ab9a978a70621d47a6cadddc8ea115c0a258f20a1316259edb76` |
| Model tensors | `c8b37a129962d8dbdb39ae0393c02cb7205f7f6c89550b62e4c732e9db6ab285` |
| Optimizer tensors | `11292ca4397ddbfbe5da6f0404c5932d26cdf08ebaaa3beff8e0eb0cfcadc796` |

## Two-hour development assessment

We evaluated the fixed `broad-2h` checkpoint under the [preselected diagnostic protocol](EVALUATION.md#first-broad-endpoint--diagnostic-selection). Standard is primary. Each setting uses 84 documents and 192 scenario roots, with 1,422 procedural presentations across generation and intervention conditions. Members of one scenario are dependent. The development sample includes the smaller health panel. Neither the transfer nor the protected final panel was used. The intermediate tier cannot qualify a stage.

### Language at Standard

Each domain has 12 held-out groups. The exposure column counts actual shifted training targets by source. BPB pools 397,950 bytes across all seven domains. Documents and domains contribute unequal numbers of bytes.

| Domain | Consumed targets | Review labels | BPB | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| dialogue | 120,048 | 12,731 | 1.83872 | 148.56 |
| educational | 15,145,476 | 12,742 | 1.31469 | 57.64 |
| encyclopedic | 4,370,053 | 7,217 | 1.74941 | 82.71 |
| math | 608,252 | 16,135 | 1.87007 | 79.18 |
| python | 2,477,769 | 23,293 | 1.79187 | 73.77 |
| records | 241,011 | 16,693 | 1.77128 | 126.28 |
| science | 421,455 | 15,828 | 1.72126 | 126.04 |
| pooled | 23,384,064 | 104,639 | 1.72288 | 93.85 |

On the **same 14 documents** as the periodic checks, the endpoint measured 1.71858 BPB pooled and 1.79803 on the two Python groups. This is 18.7% and 28.1% lower respectively than at 1,566. All 14 improved relative to 1,566 and 10 improved relative to 4,733. These changes use a repeated subset, with no full-panel earlier baseline. The short samples and the education-heavy training mixture limit comparisons.

### Autonomous behavior at Standard

A joint success requires the model to make a required call, execute a valid program, compute the correct value and give the exact terminated answer on **one presentation**. The supported count excludes accidental or untested agreement with the reference program. A dash means no applicable cases. Echo has no autonomous condition.

| Autonomous family | Exact | Direct, no call | Required calls | False calls | Correct value | Joint | Supported joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| copy | 14/16 | 14/16 | – | 0/16 | – | – | – |
| binding | 36/64 | 36/64 | – | 1/64 | – | – | – |
| action | 24/64 | 22/32 | 27/32 | 0/32 | 18/32 | 2/32 | 2/32 |
| conditional | 21/64 | 21/64 | – | 0/64 | – | – | – |
| edit | 9/64 | – | 32/64 | – | 17/64 | 7/64 | 6/64 |
| records | 12/64 | 9/32 | 18/32 | 0/32 | 9/32 | 3/32 | 3/32 |
| register | 1/64 | – | 55/64 | – | 0/64 | 0/64 | 0/64 |
| reduction | 4/64 | – | 15/64 | – | 0/64 | 0/64 | 0/64 |
| time | 0/64 | 0/64 | – | 0/64 | – | – | – |
| invariance | 4/64 | 4/16 | 32/48 | 0/16 | 8/48 | 0/48 | 0/48 |
| integrated | 0/64 | 0/16 | 6/48 | 2/16 | 0/48 | 0/48 | 0/48 |
| all | 125/656 | 106/304 | 185/352 | 3/304 | 52/352 | 12/352 | 11/352 |

- All 188 generated calls executed successfully. Mean initial marker probability was 0.518 on required and 0.010 on direct presentations. Only 52 of the 185 required calls that fired produced the right value. Of those programs, 40 matched the reference, 11 had structural support and one agreed accidentally. All 11 supported joint replies used reference programs and came from ten of the 108 roots containing a required computation. The remaining joint success was accidental. All 12 joint answers were one or two digits in magnitude.
- The 125 exact autonomous replies include 106 direct successes, six exact answers where the model skipped the required call, one correct answer after a wrong value and 12 joint successes. None of the three false calls produced an exact answer. Overall, 606/656 terminated correctly.
- On the designated retrieval/computation pair within each action root, routing split correctly on 11/16. Neither member called on five. Retrieval itself was correct on 11/16, the computation had program support on 8/16 and both actions and answers succeeded on 2/16. Visible copy was correct on 11/11 one-to-three-digit and 3/5 longer examples.
- When called autonomously on required prompts, the writer matched 143/320 non-HALT opcodes, 115/185 reference stops, 134/320 left addresses and 75/320 right addresses. The writer emitted HALT instead of the required operation in 70 slots. Another 65 slots were missing after an early stop. With the **marker supplied**, 352/352 programs executed, 59/352 returned correct values and 15/352 answers were exact. Only 14 had both the right value and answer, 13 with support. No base/edit or register scenario got both computations right under either routing condition.
- Time-only outputs changed around the threshold on 2/16 roots. There were no correct transitions, no correct missing-time responses and no integrated successes. Calls and outputs were unchanged under irrelevant clock variation on 16/16 roots, yet only 1/16 had all required answers and actions right. Temporal decision tasks are outside the current foundation bag.

### Reading verified values at Standard

Exactness includes end-turn. Sign counts negative versus nonnegative on canonical numerical strings. Width and places are decimal, with positions measured from the right. Genuine supplied returns combine the 352 required cases with 16 neutral echoes. The adjacent, opposite-sign and missing-payload rows are controlled changes on that subset. They never count as autonomous.

| Condition | Exact | Terminated | Sign | Width | Magnitude | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All supplied, genuine | 92/368 | 362/368 | 368/368 | 109/368 | 92/368 | 320/868 |
| Neutral echo, genuine | 1/16 | 14/16 | 16/16 | 3/16 | 1/16 | 24/47 |
| Adjacent payload | 5/16 | 14/16 | 16/16 | 8/16 | 5/16 | 21/48 |
| Opposite sign | 1/14 | 11/14 | 14/14 | 3/14 | 1/14 | 19/45 |
| Missing payload | 0/16 | 0/16 | 8/16 | 0/16 | 0/16 | 2/47 |
| Visible copy | 14/16 | 16/16 | 16/16 | 15/16 | 14/16 | 41/43 |

Genuine supplied exactness was **23/45 one-digit, 69/192 two-digit and 0/131 three-or-more-digit**. Just 5/131 longer replies even had the correct width. Genuine units, tens and hundreds matched on 194/368, 116/323 and 5/131 respectively. This is a substantial length and continuation problem despite reliable sign selection.

The adjacent payload changed the decoded output on 15/16 neutral roots. The model followed **both values exactly on 0/16**. It changed the output on all 16 when the payload was removed. Fourteen pairs kept a strictly positive or strictly negative sign, with 1/14 genuine and 3/14 substituted exact. The other two include zero. Opposite-sign changes were available on 14 roots.

With correct prefixes supplied, both payloads favored their own sequence over the other on 14/16 roots. Mean bidirectional sequence margin was 4.889 nats (exploratory 95% interval 3.052 to 7.841 over 2,000 root resamples). Both conditional comparisons favored the correct token over its foil at the first divergence on 12/16 roots, and both ranked their token first against the entire vocabulary on 7/16. Rank one includes ties.

In the genuine neutral condition the first magnitude digit ranked first on 16/16 correct prefixes, yet only 27/47 digit positions ranked first overall. Seven roots ranked every magnitude digit first. Six of those then missed the turn token at the correct boundary. These teacher-forced observations locate errors after the first digit. They cannot establish reliable free generation or a specific architectural cause.

### Does recurrence help?

Zero and Permuted both use Standard depth. They respectively remove the recurrent message and permute its channels at inference. All settings share the same frozen tensors. Decoding time sums timed responses, while the charge also includes restore, language evaluation, teacher-forced and rehearsal work, and verification.

| Setting | Pooled BPB | Python BPB | Exact auto | Recall | False calls | Computed | Joint | Supported joint | Supplied exact | Decoding s | Charged s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 1.72973 | 1.80687 | 127/656 | 174/352 | 0/304 | 51/352 | 13/352 | 12/352 | 94/368 | 50.54 | 63.57 |
| Standard | 1.72288 | 1.79187 | 125/656 | 185/352 | 3/304 | 52/352 | 12/352 | 11/352 | 92/368 | 53.99 | 68.78 |
| Deep | 1.72239 | 1.79081 | 128/656 | 186/352 | 2/304 | 52/352 | 12/352 | 11/352 | 89/368 | 62.25 | 79.33 |
| Zero | 1.72977 | 1.80691 | 128/656 | 174/352 | 0/304 | 51/352 | 13/352 | 12/352 | 93/368 | 50.82 | 64.42 |
| Permuted | 1.73386 | 1.81379 | 124/656 | 175/352 | 0/304 | 51/352 | 14/352 | 13/352 | 102/368 | 52.28 | 66.67 |

| Setting | Copy | Echo | Both payloads | Matched routing | Correct action computation and answer | Transition | Invariance | Sequence discrimination, nats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 16/16 | 1/16 | 0/16 | 11/16 | 3/16 | 0/16 | 1/16 | 4.874 |
| Standard | 14/16 | 1/16 | 0/16 | 11/16 | 2/16 | 0/16 | 1/16 | 4.889 |
| Deep | 14/16 | 1/16 | 0/16 | 11/16 | 2/16 | 0/16 | 1/16 | 4.904 |
| Zero | 16/16 | 1/16 | 0/16 | 11/16 | 3/16 | 0/16 | 1/16 | 4.874 |
| Permuted | 16/16 | 1/16 | 0/16 | 11/16 | 3/16 | 0/16 | 1/16 | 4.843 |

All five settings scored 0/16 on each of the base/edit program pairs, base/edit joint pairs, register program pairs, register joint pairs, missing-time answers and integrated scenarios. These repeated measurements share roots and a checkpoint.

| Paired change | Mean group Δ BPB [95%] | Worse groups | Autonomous changed | Corrected | Regressed | Supported joint +/− | Δ discrimination [95%], nats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast → Standard | -0.00585 [-0.00718, -0.00466] | 8/84 | 77/656 | 9 | 11 | 0/1 | 0.014 [-0.012, 0.044] |
| Standard → Deep | -0.00044 [-0.00064, -0.00027] | 26/84 | 21/656 | 4 | 1 | 0/0 | 0.016 [-0.001, 0.033] |
| Zero → Standard | -0.00587 [-0.00719, -0.00468] | 6/84 | 75/656 | 8 | 11 | 0/1 | 0.015 [-0.015, 0.051] |
| Permuted → Standard | -0.00957 [-0.01108, -0.00809] | 4/84 | 92/656 | 9 | 8 | 0/2 | 0.046 [-0.005, 0.106] |

The paired table reports second minus first, with 2,000 resamples of the 84 document groups or 16 echo roots. Group-mean BPB weights each group equally. The pooled BPB above weights bytes. Corrected and regressed refer to exact terminated autonomous replies. The supported joint column gives gains and losses in that order. All four comparisons reproduced all 352 supplied-marker program tapes. No jointly invoked autonomous tape changed either. The first invocation writes the program. Later passes can affect the decision to call and the generated reply.

Only two registered binary root outcomes changed. Switching from Fast, Zero or Permuted to Standard lost two copy roots (−12.5 percentage points, interval −31.25 to 0) and one joint action root (−6.25 points, interval −18.75 to 0). Standard to Deep changed none. All other binary root differences were constant zero on this sample. Such intervals cannot rule out differences in the population.

The learned message helped language. Standard lowered pooled BPB by 0.40% against Fast, 0.40% against Zero and 0.63% against Permuted. Deep improved on Standard by 0.028% at a further 8.26 seconds of decoding. No extra invocation gained a supported joint success, so cost per additional joint success is undefined. The small counts do not establish a procedural benefit or a reason to disable recurrence.

A fixed rehearsal probe measured Standard second-pass message RMS at 16.1% of anchor RMS on 128 text labels, 18.5% on three routing labels, 28.8% on ten return labels and 16.2% on two direct-tail labels. Mean gate activation was 0.138. At return positions the relative pass change fell from 21.2% on the second pass to 2.7% on the third. Gradients reached the first pass under native recurrence and were zero there in the zero-message control. This tiny rehearsal sample measures connectivity. It does not establish reasoning quality.

### Cost, recovery and next decision

The five read-only jobs charged **342.77 seconds** against the 3,600-second review ceiling. Each fresh process restored update 6,243, its model and optimizer digests, the identical next batch and the same probe loss of 0.706602 at full rate. All verified the tensor digests again after evaluation. A final inspection matched both rolls and both pins. No further optimizer steps occurred.

Broad peak MLX allocation was 2.41 GiB against the 11 GiB guard. At the four training snapshots, swap was 219.56, 219.56, 219.56 and 211.56 MiB. Reported memory free was 59%, 59%, 61% and 51%. The Mac was on AC with no thermal warning at these checks. Post-review allocation was 29,675,782,144 bytes out of 41,843,545,600, with about 167 GiB free on the volume. Reserving 2 GiB for transients plus 1,387,606,088 bytes for rotation and a further milestone leaves about 8.04 GiB under the project cap. Retain the 15 GiB system floor.

At ledger row 352, III has **165.28 active hours** remaining, including 110.98 broad and 54.30 other. Data used 2,183.02 seconds, qualification 71.68, broad 7,184.21 and assessment 342.77. Remaining budget is separate from permission to spend it.

The 921,272,320 remaining natural targets would take 78.62 broad hours at the observed rate. At least 2,306 targets/s are needed to fit the remaining broad allowance. Different stage mixtures, validation and any interruptions can change that estimate. No complete scientific review has been timed. The diagnostic prices only its own protocol.

**Recommendation at the two-hour review.** Continue foundation on this checkpoint and the unchanged recipe to the first eligible review, with a maximum of 18,932 more updates or 6.5 active hours, whichever comes first. Exact schedule replay places the first eligible position at update 25,175 with 23,063 text and 2,096 event updates after opening, or 94,466,048 natural targets. At the first window's rate that takes about 6.07 further hours. Preserve the normal safety stops and investigate sustained throughput loss at 5%, pausing at 10%. Do not advance early.

The language trend and matched action behavior justify testing additional foundation exposure. Only 2.48% of the registered natural targets have been consumed. Watch whether the reader learns how many digits to generate and when to stop. At eligibility the [registered foundation criteria](EVALUATION.md#registered-decision-rules-and-review-cost--before-any-trained-iii-outcome) require at least 48/64 copies, 16/64 genuine echoes and 4/64 correct pairs. The one-to-three-digit subsets must reach 31/41 copies and 10/40 echoes. Echo successes must span both signs and at least three widths, paired successes both signs and at least two widths. Each language domain requires at least 24 groups. Scoring 16 roots per family cannot decide those gates. If copying stays strong while neutral echo and supplied substitutions stall, examine length and stopping errors before any architecture or loss change. Leave composition and temporal claims open until those skills have actually been taught.

### Reproducing the assessment

Use the production source `ef82052` with the original private evidence. The [protocol identities](EVALUATION.md#first-broad-endpoint--diagnostic-selection) bind settings and inference policy. All reports share evaluator `f5fa82108b872b3f5827e3d5d2ec5e21c546369403644d43a579088e6e7e08d1`, panel `cc2ca28fe09ff24e618265140677d9a87b9e875853c8db66cfaa257d641ddf17` and document identity `e491d9d258b128e93e3c371506b65b255c194ad9aa0f3aca3c6bd5bb6797d24f`.

| Setting | Ledger | Committed report SHA-256 |
| --- | ---: | ---: |
| Standard | 348 | `ca613652672e60f4a184062064a89f2c48082c177c7b49e64c6ca2835824deae` |
| Fast | 349 | `24dadebe808569679e74339f3fa1e7f9d8a240613376fb2b040a0ba315155d99` |
| Deep | 350 | `c3e7f87f96f4733a3ad0a43d7eeaa0dffd3b164f29f5bf091f6045c688811539` |
| Zero | 351 | `6a69bd06af085a983deeaa3f526c074d554dc1eadebb845d740345f394109d52` |
| Permuted | 352 | `11decd9b5d28d36f55083b86d13bb76e5334bf1675a8e5fcc080a8125c4ffdc7` |

Use `uv run --frozen python -m cahokia.iii results REPORT_SHA` for an authenticated aggregate and `uv run --frozen python -m cahokia.iii compare LEFT_SHA RIGHT_SHA` in the order given above. Both commands read existing evidence without launching a model. The training series is from the row 347 journal. The language subset joins the health documents on domain, document, group, byte count and target count. For supported joints intersect the autonomous joint flag with program support in the same row. Count widths over genuine verified rows and exclude the optional minus and final turn token from digit ranks. Keep private scenario evidence local.

## Foundation continuation evidence

**Authorization, admission and work are separate.** The operator allowed at most another 18,932 updates or 23,400 active seconds on the same foundation schedule. Decision `a3cbd742b141f622f84e69cffbc5eb1408f036dd8d483aed7a4ff36c58d8c42b` at boundary 352 was consumed on row 353 at 20:02:45 UTC on December 14. The detached worker at `13dc453` reproduced the model, optimizer and next probe from `broad-2h`. The first new application was Deep event 518 at 6,244. Its covering state `462439bc27176884856d831836e9e365e63c8eb679a8b02aab8fffd64ee9afa3` advanced only the event cursor. The next application took the saved natural batch starting at target 23,384,064.

The timed save at 7,283 names that cover as parent. Its identity was `9dc881917da13deab3349ccd9f05134899429847a579adfbe97ed8e2457b1f0e`. The journal and state agree on 953 more natural and 87 more event steps since the pin, bringing total natural exposure to 27,287,552. Both continuation saves are ordinary rolling generations subject to rotation.

### What failed at broad-2h?

This exploratory analysis uses the [existing development reports](#reproducing-the-assessment), the production tokenizer and recorded work identities. All behavior below is **Standard at 6,243**, before the continuation. The unit is a presentation. Related edits and clock variants share roots. No new inference, change to decoding or change to promotion criteria was made.

#### Width, continuation and stopping

Of 368 genuine supplied results, 109 replies had the right width and 92 were exact. Width was wrong on 259 of 276 errors. Sign was correct throughout. There were **207 confirmed short replies, 40 confirmed long replies and 12 of unresolved direction**. All short replies selected end-turn. Of the long replies, 34 selected end-turn late and six exhausted the generation limit.

| First divergence in unrestricted generation | Presentations |
| --- | ---: |
| Exact digits and turn | 92 |
| Turn after a strict correct prefix | 138 |
| Wrong second digit | 95 |
| Wrong third digit | 2 |
| Extra digit after complete correct answer | 27 |
| First divergence unresolved | 14 |

Among the 207 short replies, 69 already had a wrong digit before stopping. Among the 27 confirmed overruns of a correct answer, 26 immediately repeated its last digit. On at least 53 of the 97 replies that first failed on a digit, the model repeated the preceding digit. A width miss alone is therefore a poor measure of stopping failure. The first digit was correct on all 354 classifiable replies. Among those with sufficiently long targets, 106/309 survived through two correct digits and 1/118 through three. These are selected denominators. The receipts do not identify the model's chosen internal decimal place.

The decoder retained output fingerprints and right-aligned place matches. For equal widths, reverse the place matches to find the first error. For unequal widths, join identical output fingerprints across the five settings to known widths or exact numerical outputs. Also test exact fingerprint equality for strict target prefixes, one appended digit, a single deletion or duplication and runs repeating the last prefix digit. Require the recorded stop, control and complete numerical grade to match. A matched highest target place at unequal width proves excess length, as does exhausting the 16-token limit on a canonical digit-only magnitude here. Count unresolved cases explicitly. Short, simple patterns are easier to identify. These are **lower bounds** on specific failure types.

With **teacher forcing** on 16 neutral echo roots, the first magnitude digit ranked first on 16/16 for either payload. On genuine returns the second ranked first on 5/12 and only 1/9 retained first rank through three digits. With adjacent substitutions those counts were 6/12 and 2/9. The correct turn ranked first after the supplied complete string on 9/16 and 13/16 respectively. Seven roots in each condition ranked every digit first. Only 1/7 genuine and 5/7 substituted also ranked the turn first. Rank one allows ties. Correct prefixes bypass earlier errors.

#### Exposure and transfer

Replay of all 518 fresh event batches matched every work digest and exposure counter through the pinned journal head. The following table separates true numerical return supervision from supplied evaluation. Copying, direct answers, repeated opening examples and ordinary text do not enter these training counts. No edit, register or other family supplied training returns.

| Source | Rows | Widths 1 / 2 / 3 / 4 / 5 / 6 | Positive / negative / zero | Repeated | Internal zero | Boundary | Carry / borrow / eligible | Exact |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: |
| Training echo | 3,112 | 990 / 810 / 766 / 308 / 218 / 20 | 1476 / 1556 / 80 | 878 | 388 | 430 | 172 / 1723 / 3112 | — |
| Training action | 1,040 | 439 / 601 / 0 / 0 / 0 / 0 | 516 / 524 / 0 | 91 | 0 | 89 | 261 / 160 / 1040 | — |
| Supplied echo | 16 | 4 / 3 / 2 / 4 / 3 / 0 | 8 / 8 / 0 | 7 | 4 | 1 | 2 / 10 / 16 | 1 |
| Supplied action | 32 | 1 / 23 / 5 / 3 / 0 / 0 | 22 / 10 / 0 | 6 | 2 | 0 | 10 / 10 / 27 | 6 |
| Supplied edit | 64 | 20 / 34 / 5 / 5 / 0 / 0 | 31 / 30 / 3 | 7 | 1 | 1 | 8 / 5 / 22 | 25 |
| Supplied register | 64 | 4 / 26 / 24 / 8 / 2 / 0 | 33 / 31 / 0 | 13 | 3 | 0 | 7 / 7 / 18 | 12 |
| Supplied other | 192 | 16 / 106 / 54 / 16 / 0 / 0 | 107 / 85 / 0 | 31 | 14 | 7 | 36 / 16 / 96 | 48 |

Repeated means any digit occurs twice or more. Internal excludes both ends. Boundaries are powers of ten from ten upward and their immediate predecessors, measured in absolute value. For final ADD or SUB, combine signed arguments, then test any decimal carry in magnitude addition or borrow in magnitude subtraction. Among two-digit targets alone, exactness was 2/31 with carry, 6/32 with borrow and 19/51 with neither. Operations, prompts and numbers differ across groups.

All 1,312 training returns with at least three digits came from echo. **None of 131 longer supplied cases succeeded**, including 22 with signed values seen in that stream and 109 absent from fresh returns. On one- or two-digit non-echo prompts, 39/132 were exact for values previously returned only in echo, 50/96 for values returned by both families and 2/2 for action alone. This is consistent with some short readout across contexts. Overlap with copying and ordinary text and the lack of a training control preclude causal attribution to echo.

#### Routing, program choice and readout

| Required presentations | No call | Invalid | Valid, wrong value | Right value, wrong reply | Accidental value and exact reply | Supported value and exact reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Autonomous, 352 | 167 | 0 | 133 | 40 | 1 | 11 |
| Supplied marker, 352 | — | 0 | 293 | 45 | 1 | 13 |

Six missed calls and one wrong computation still gave exact autonomous answers. Among the 52 correct autonomous computations, 40 programs matched the reference, 11 were structurally equivalent and one failed perturbation. All 52 output fingerprints matched the outputs on the same prompts with verified returns, including the 40 errors. Exactness was 3/5 for single digits, 9/41 for two digits and 0/6 for three. Of 12 joint successes, 11 were supported. The supplied marker bypasses routing.

Every required call produced one ADD or SUB followed by HALT. All 70 autonomous calls with multi-instruction references halted early and returned wrong values. Supplying the marker yielded 0/128 correct on multi-instruction references. On the 133 wrong autonomous computations, the first mismatch was a different opcode on 41, left address alone on 14, right alone on 45, both addresses on 22 and premature HALT on 11. Early HALT overlaps prior errors on the other 59.

Among first instructions with the correct opcode, the left and right addresses matched on 96/143 and 65/143. **The difference is concentrated in registers.** The respective counts were 44/44 and 11/44 on multi-instruction references with matching first opcode, all registers, versus 52/99 and 54/99 on single-instruction references. A global right-address defect is not established. The taught action tapes have just one instruction. Compare matched first slots and subsequent HALT decisions separately after composition exposure.

### Gradient and movement evidence

| Interval | Clipped event steps | Median norm / multiplier | Median event reader / writer / bridge norms | Clipped text steps |
| --- | ---: | --- | --- | ---: |
| First window | 517/518 | 5.723 / 0.175 | 1.520 / 1.835 / 0.0000614 | 1,912/5,709 |
| Continuation through 7,283 | 86/87 | 4.323 / 0.231 | 1.953 / 1.200 / 0.0000170 | 360/953 |

The component norms are pre-clip and include zeros. All 6,662 text steps recorded zero gradients for these three groups. Their stored Adam moments still move the parameters. At 6,243 → 6,244 the measured FP32 change divided by prior weight norm was **0.27790% reader, 0.08689% bridge and 0.00292% writer**. This batch had 12 neutral echoes and four copies. Writer gradient was zero. It is not an example of a supervised writer update.

At full constant rate, the auxiliary AdamW group has no decay or bias correction. For zero subsequent gradients, each coordinate's step relative to the preceding event step is `0.9^j (sqrt(v) + eps) / (0.95^(j/2) sqrt(v) + eps)` at text step *j*, with *v* from the event. The 11-step net norm is bounded between approximately 6.176 and 7.037 event steps in unrounded arithmetic for nonzero movement. Applying the stored 6,244 moments gives 7.037 reader, 6.659 bridge and 7.036 writer. The same bound applies after 7,276, which did supervise eight writer fields. Both stretches had 11 zero-gradient text steps at unchanged rate. These are **analytical estimates**, distinct from measured tensor changes. The single-step reconstruction from saved moments agreed with the observed 6,244 change to within 0.027% relative L2 error for each group. The snapshots were inspected before normal rotation. Continuing momentum can be substantial without direct text supervision. Its effect on accuracy is unknown.

## Foundation health checks

At **21:39:28 UTC on December 14**, row 353 had applied update **11,275**. Its 5,032 updates comprised 4,612 text batches and 420 event batches. They added 18,890,752 natural targets, 6,720 fresh examples, 24,930 assistant labels and 3,312 program fields. Cumulative exposure reached 42,274,816 natural targets and 15,008 fresh examples. The latest published roll at that observation was **10,426**, covering 39,088,128 natural targets and 13,872 fresh examples. The health result at 11,075 was still ahead of that roll.

The continuation averaged **3,255 natural targets/s** over the first 5,802.83 elapsed seconds including startup, saves and checks. The synchronized rate including event work was 3,323/s. Both locks were held, peak MLX allocation was 2.41 GiB and swap remained at 211.56 MiB. The snapshot showed AC power, no thermal warning and 166.48 GiB of physical space free.

These checks repeat the [same 14 documents and 12 procedural roots](#90-minute-health-update) at Standard depth. Each signed observation matches its applied journal entry. The first check inherited the previous validation timer. The 12 continuation checks took 69.35 seconds in total.

| Applied | Pooled BPB | Python BPB | Direct exact | Required calls | False calls | Right value | Joint | Supported joint | Roots with support | Supplied exact | Echo genuine / adjacent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6,318 | 1.67940 | 1.72596 | 7/18 | 9/23 | 0/18 | 6/23 | 1/23 | 0/23 | 0 | 6/24 | 0 / 0 |
| 7,898 | 1.69833 | 1.83717 | 5/18 | 10/23 | 0/18 | 6/23 | 1/23 | 0/23 | 0 | 5/24 | 0 / 0 |
| 9,487 | 1.56636 | 1.49369 | 7/18 | 10/23 | 0/18 | 5/23 | 1/23 | 0/23 | 0 | 6/24 | 1 / 1 |
| 11,075 | 1.54668 | 1.48534 | 8/18 | 10/23 | 0/18 | 6/23 | 5/23 | 5/23 | 2 | 11/24 | 0 / 0 |
| 12,664 | 1.53273 | 1.49084 | 7/18 | 10/23 | 0/18 | 1/23 | 1/23 | 0/23 | 0 | 13/24 | 1 / 1 |
| 14,241 | 1.53595 | 1.49076 | 9/18 | 10/23 | 0/18 | 6/23 | 5/23 | 4/23 | 1 | 14/24 | 1 / 1 |
| 15,823 | 1.47485 | 1.38365 | 7/18 | 10/23 | 0/18 | 6/23 | 2/23 | 1/23 | 1 | 12/24 | 1 / 1 |
| 17,413 | 1.52051 | 1.44451 | 8/18 | 10/23 | 0/18 | 6/23 | 2/23 | 1/23 | 1 | 13/24 | 1 / 1 |
| 19,003 | 1.48639 | 1.38684 | 9/18 | 10/23 | 0/18 | 6/23 | 5/23 | 4/23 | 1 | 12/24 | 1 / 1 |
| 20,592 | 1.46600 | 1.38588 | 8/18 | 10/23 | 0/18 | 6/23 | 1/23 | 0/23 | 0 | 4/24 | 1 / 1 |
| 22,181 | 1.37013 | 1.14607 | 10/18 | 10/23 | 0/18 | 1/23 | 1/23 | 0/23 | 0 | 19/24 | 1 / 1 |
| 23,771 | 1.50218 | 1.49739 | 8/18 | 10/23 | 0/18 | 6/23 | 6/23 | 5/23 | 2 | 16/24 | 1 / 1 |

Direct requires an exact terminated reply without a call when none was needed. Joint requires the call, correct execution value and exact terminated reply on the same presentation. Support additionally checks the program against the reference or perturbations. Supplied exact uses genuine verified returns. The two echo columns score one paired root, one point per reply.

- **Language improved on 13/14 documents** from 6,318 to 11,075. Python recovered after the rise at 7,898. Two documents per domain make these observations sensitive to individual examples.
- **Five supported joint replies came from two roots** at 11,075. One used the reference action program. Four used a structurally equivalent program on clock variations of one arithmetic problem. All five had two-digit targets. The one joint reply at each earlier check was accidental agreement on an edit.
- Autonomous exact replies rose from 9/41 to 14/41. Binding was 3/4 at both ends. The model still missed 13/23 required calls at 11,075. Every required call ended after one instruction at the first five checks. Neither the complete matched action nor the true temporal transition succeeded at any check.
- Copy succeeded each time. Both echo values were correct at 9,487 and 12,664. At 11,075, 13/24 genuine supplied replies had the right width, 23/24 the right sign and 21/24 a proper turn terminator. One three-digit supplied reply was exact. At 12,664 the genuine supplied count rose to 13/24 while supported autonomous joint success fell to zero. Keep the full foundation criteria unchanged.

### Four hours into the continuation

At 00:04:08 UTC on December 15 (18:04 Central on December 14), the worker had applied **18,810** and published **18,793**. The applied total was 70,565,888 natural targets and 25,056 fresh events. The journal through the saved generation matched its chain and cumulative counters for 70,504,448 natural targets, 25,024 fresh events, 92,782 assistant labels and 12,480 program fields. Its rolling identity was `ef1b0f9808b5068a7424d08dfef8b3b7dfe24a69176aff2e9419bb2c233def49`.

Across the continuation the worker averaged 3,258 natural targets/s over 14,482.46 elapsed seconds and 3,323/s synchronized, including procedural work. Both locks were held. Peak MLX allocation was 2.41 GiB, swap was 211.56 MiB and physical space free was 169.60 GiB. No thermal warning was present.

- All 14 documents improved at 17,413 relative to 6,318, despite a rise in both pooled and Python BPB since 15,823. The same neutral echo root passed both payloads four times in succession. At 15,823 a three-digit record update achieved a supported joint answer. The one supported joint success at 17,413 came from a different family. No complete matched action or genuine temporal transition succeeded on these checks.
- The four clock variants of one addition distinguish two failure modes. At 12,664 the autonomous program returned the wrong value four times, while the supplied correct result produced four exact answers. At 15,823 and 17,413 all four autonomous programs returned the **right** value, but each reply had the wrong width even with the verified result supplied. Both paths produced identical output fingerprints on those later checks. These are repeated measurements of one problem.
- Through the 18,793 save, 987/1,046 new event and 7,424/11,504 new text updates clipped. Median pre-clip norms were 4.728 and 1.066 respectively. Median event norms for reader, writer and bridge were 2.907, 0.979 and 0.0000214. Text gradients stayed zero in all three groups.
- Split the last 512 event updates at the save into consecutive halves. On returned answers the label-weighted training loss dropped from 0.5646 to 0.4159 nats and the place loss from 0.4419 to 0.3279. Left and right address losses went from 0.7858 and 0.7864 to 0.7943 and 0.7943, on 520 then 504 labels per side. The scheduled mix can vary. The trend supports finishing the authorized exposure and reviewing address selection separately from numerical readout before any further decision.

## Why five computations reversed

**Operand binding is the immediate failure.** This is a read-only analysis of existing records through update 12,664. The five supported autonomous successes at 11,075 all became incorrect executions on the next check. No required call decision changed. In all five cases, the first operation stayed the same and the writer switched from using the two literals in display order to using the **second literal twice**. The left selection changed. On the four addition variants the previous operand order was already reversed relative to the reference, which is valid by commutativity. One subtraction and four versions of one addition are two independent problems. The reader received a wrong value in each case. Faithfully reading it could only give a wrong answer.

### Checking the labels

- All 16 opening receipts match the dedicated repeated batch. It contains two action calls, one per order, four forward register first instructions and three integrated first instructions using other positions. Opening repetitions contribute no fresh roots.
- Through 12,664, replay matched the production work digest and exposure counters on all 762 fresh writer-bearing batches. For each two-key action prompt, parse the displayed key assignments and the requested expression independently. Resolve the operand indices by matching key strings, apply signed arithmetic and compare with the recorded example, execution, tokenized prefix, shifted answer and terminator. Check CALL alignment, masks, first instruction, HALT and absence of fields on retrieval. **All 2,104 fresh calls and 2,104 matched direct rows passed.** This rules out swapped training labels on the checked prefix.
- Each of 1,052 fresh roots trained both literal orders and neither repeated a literal. Forward and reverse counts were equal at every depth (264 each at Fast, 524 each at Standard, 264 each at Deep). During the 133 event batches between checks the 268 writer targets were split 134/134.
- Each root changes operation **and** order together. Addition was forward 581/1,052 times and subtraction 471/1,052. All 60 combinations of ordered key names and operation occurred in both directions somewhere. But holding the ordered names, values and operation fixed, only 12 of 2,072 distinct combinations occurred in both directions, even allowing different wording and clocks. This is weak direct practice on reversing the same calculation.

### What the writer learned

On the 16 action roots of the larger Standard diagnostic at 6,243, a supplied marker fixes routing. Resolve the unique single-instruction tape matching the recorded fingerprint among legal addresses. Require agreement with both field grades, the opcode, HALT and executed-value grade. The last column is a descriptive shortcut using the **same chosen opcode** with literals always taken in display order.

| Requested operation | Prompts | Correct opcode | Forward / reverse / duplicate | Correct value | Display-order shortcut |
| --- | ---: | ---: | ---: | ---: | ---: |
| Addition | 11 | 11 | 7 / 0 / 4 | 7 | 11 |
| Subtraction | 16 | 16 | 16 / 0 / 0 | 11 | 11 |
| Multiplication | 5 | 0 | 5 / 0 / 0 | 0 | 0 |
| All | 32 | 27 | 28 / 0 / 4 | 18 | 22 |

Six roots had both computation values correct. **None had both reference address pairs correct.** Reversing an addition is a valid alternative. Subtraction is the stronger test. Every forward subtraction succeeded and every reverse subtraction failed. Seven roots also retrieved both keys correctly without a call, yet only four of those seven subtractions succeeded. All 32 prompts used at least one operand outside the fresh foundation action range of −19 to 19. Development names and wording also differ. These observations leave in-distribution generalization unresolved.

### Training and architecture

| Training interval | Left / right labels each | Mean left NLL | Mean right NLL | Opcode including HALT NLL |
| --- | ---: | ---: | ---: | ---: |
| Fresh through 6,243 | 1,040 | 0.9852 | 0.9904 | 0.1729 |
| 6,244–12,664 | 1,064 | 0.8066 | 0.8061 | 0.0680 |
| 11,076–12,664 only | 268 | 0.8175 | 0.8227 | 0.0704 |

Divide summed negative log likelihood by the actual label count in each interval. These are online training losses. A rule putting half its probability on each displayed literal scores 0.6931 nats per address. The model also competes against register constants, so the gap cannot separate uncertain ordering from probability spent elsewhere. Both sides struggle similarly. Clipping occurred on 109/113 writer-bearing updates between checks. This does not identify an optimizer cause.

The [field losses](../../src/cahokia/iii/objectives.py) and [decoder](../../src/cahokia/compute/program.py) use matching legal addresses. Independent left and right choices can select the same literal. Some tasks legitimately reuse an operand. The [writer](../../src/cahokia/iii/model.py) reads one first-pass marker state, before the result or later messages. All 352 supplied-marker tape identities matched across the five existing depth and message settings. Additional passes cannot revise these selections. The records do not contain address logits or establish an architectural capacity limit.

**Next discriminator, subject to a separate decision.** First stratify the existing science review by requested operand order, duplicate selection and same-root clean retrieval. For a separate diagnostic, cross both display orders with both subtraction directions on identical facts. Keep the names, operation, clock and wording fixed within each root. Test familiar ranges before separately varying names, phrasing and range. Require both subtraction directions and invariance under display reversal, then report the intersection with exact terminated answers. If familiar binding fails, the smallest training change to test is replacing a balanced subset of action pairs with same-operation reversals, preserving total calls, direct labels and operation frequencies across blocks. If only transfer fails, vary the failing factor instead. Consider an address mechanism change only if matched supervision still fails on seen contexts. No decoder restriction, curriculum change or new evaluation was applied.

### Which repair to test first

**Give the writer practice reversing a subtraction while everything else stays fixed.** This proposal is exploratory and requires a later decision. All current training, assessment and stage definitions stay frozen.

1. **Check for persistence first.** On the next authorized Standard science review, tabulate subtraction by requested order, duplicate addresses, correct opcode, value and supported joint answer. Score actually requested calls and supplied markers separately. Compare against always using display order. The [existing support control](EVALUATION.md#arithmetic-support-controls) can test familiar arithmetic under new names and wording, but it changes both together. A recovery across both orders on the unchanged recipe would weaken the case for intervention.
2. **Localize the failure.** In a separately approved diagnostic, use 64 independent, disjoint two-record roots. Cross two display orders with two subtraction directions. Query reversal must reverse the difference. Display reversal must preserve it while swapping literal addresses. Exclude zero, equal and opposite operands. Verify each reference and vary one factor at a time from familiar phrasing and ranges. Compare with direct retrieval of either key. Score all four programs per root and all four supported autonomous replies separately. Keep clock variants within the same root. Resample paired roots, never the variants. If only unfamiliar wording or larger operands fail, address that shift first.
3. **If order still fails in familiar contexts, change only action pairing.** For a future foundation period with 16 action roots, retain eight mixed roots. Use four subtraction-only roots and four addition-only roots, each with two retrieval questions and both operand orders on the same facts. Balance within depth in the ratio 1:2:1 for subtraction-only, mixed and addition-only. Preserve random record order independently of the requested order. This retains 32 calls, 32 direct decisions, 16 of each operation and 128 writer fields per period. Mirrored addition produces a repeated correct value. Count that concentration and score both valid orders as equivalent. Keep noncommutative subtraction primary.

**Feasibility on observed data.** Of the 1,052 previously consumed roots, 295 disjoint pairs could preserve the following marginals under such a change. Match depth, wording style, clock availability, signed sum width and difference width. Require opposite signs of the original differences and opposite requested subtraction orientations. Group also by the XOR of difference sign and orientation. Sum the smaller sign count in each group. That gives 66 Fast, 161 Standard and 68 Deep pairs. Changing one root to two subtractions adds a difference of the opposite sign. Changing its partner to two additions restores the lost sum's sign and width. Counts of both operations, operand orders, labels and target widths then balance across the pair. This preserves neither distinct answer counts nor the full value distribution. Only 42 pairs also matched within the same 64-batch block. Do not resample old work or impose a costly matching search. Generate new balanced blocks prospectively and audit their realized marginals before any decision to train.

A future 16-period exposure would contain 64 matched subtraction roots, 256 event batches and 2,816 text batches. The latter contain 11,534,336 targets, about 59 minutes at 3,255 targets/s before a separate review. This estimate applies only while still in foundation. A new version, source continuity checks and explicit authorization would be required. For an order-specific improvement, require paired gains on roots with all four programs correct with a positive lower 95% root-bootstrap bound, improved reverse subtraction and no reduction in forward subtraction or clean retrieval and no increase in false calls. Require replication with held-out names and ranges. This evidence cannot substitute for the registered promotion gates. More exposure on one trajectory still confounds attribution.

#### Alternatives and failure tests

- **Objective.** Simply scoring all ordered pairs by adding the present left and right logits and taking cross-entropy over their Cartesian product gives exactly the current sum of two cross-entropies. There is no new signal. For a later controlled test, let *D* be the score of the forward pair minus the reverse pair. A contrastive loss `softplus((D(reverse query) − D(forward query)) / 2)` cancels shared positional preference. It adds no parameters but cannot prevent duplicates by itself. Keep full field supervision. Reject it if it only improves pair margins without improving unconstrained program choice.
- **Architecture.** If familiar order errors persist after matched practice, test a small learned pointer to causal first-pass states at literal ends. Keep constants and intermediate registers in the existing head. With width 768 and rank 32, one shared key projection, two role queries and 16 slot-role vectors add 74,240 parameters, about 0.85 MiB for FP32 weights and Adam moments. Caching 32 projected keys in BF16 costs 2 KiB per sequence. These are design estimates. Zero query and slot terms with nonzero keys would preserve initial logits. This would require exact literal-to-token alignment, cache parity and a new checkpoint identity. Test transfer under record reordering. A pointer can still select a literal twice.
- **Avoid hard exclusions.** A program can legitimately use the same operand twice. Banning repeats cannot fix the five reversed subtractions at 6,243, where both inputs were already distinct. Extra recurrent passes cannot alter the first-pass proposal. The present evidence does not justify changing clipping or the optimizer.

[Min et al.](https://aclanthology.org/2020.acl-main.212/) tested subject/object inversion on language inference. Their results motivate controlled reversals here. [Counterfactual augmentation experiments](https://aclanthology.org/2022.acl-long.256/) found narrow perturbations can preserve other shortcuts, motivating independent changes to names, values and display order. [Gur-Arieh et al.](https://arxiv.org/abs/2510.06182) distinguished positional and lexical retrieval in other models. [Kim et al.](https://aclanthology.org/2020.emnlp-main.308/) tested contextual operand pointers with pretrained encoders on algebra. These are precedents for the tests. None estimates the likely gain for Cahokia.

## Foundation repair preparation

### Routing and competing explanations

At the two-hour Standard intermediate review, a rule requesting computation whenever the prompt contains a standalone “plus” or “minus” agreed with greedy routing on **644/656** decisions and on every decision within **170/176** roots that had autonomous trials. These are agreements with the model, not accuracy against the task. The [CPU replay](EVALUATION.md#foundation-repair-preparation--supplementary-only) verifies the development receipt and rejoins each observation to its generated prompt by scenario identity and request position.

| Underlying requirement | Presentations | Calls | CALL at least one logit below best alternative |
| --- | ---: | ---: | ---: |
| Required, cue present | 178 | 177 | 0 |
| Required, cue absent | 174 | 8 | 165 |
| Direct, cue absent | 304 | 3 | 299 |

All 178 cued cases required computation. No direct trial in this panel contained either cue. The 16 action roots had 27 calls on 32 required rows and none on 32 retrieval rows, of which 22 were answered correctly. The five missed action calls were multiplication. The taught operation and prompt surface are confounded. The cue might stand for familiar operations or templates. Attribution needs both the unseen paraphrase and the irrelevant mention on direct prompts. A small margin adjustment would leave at least 165 of the 167 missed calls unresolved. Do not add a routing threshold.

### Conditional pointer design

Test the [paired-practice alternative](EVALUATION.md#matched-comparison-decision-rules) first. Only consider changing the architecture if address errors also persist on familiar training contexts. A possible additive term on each **literal** logit is the dot product of its first-pass projected key with a marker query plus a slot-role offset, divided by the square root of rank. Derive character spans from the same strict integer scan that feeds execution. Map the end digit to the final token of the occurrence in the user segment, including control offsets. Repeated numbers must retain separate positions. Reject incompatible alignments. Leave the clock unchanged. Do not redirect constant or intermediate register logits, alter the legal-address mask or execute a partial program.

At rank 32, initialize the two role-query matrices and all slot offsets to zero, the key matrix to finite nonzero values. This makes the initial added logits exactly zero. Field cross-entropy can train the queries and offsets immediately. The key matrix gets no gradient from this term until queries move. Execution stays discrete. Test exact zero-step equivalence, gradient onset and full versus cached parity on duplicates, signed literals, distractors, constants and prior writes. Require a new authenticated source and optimizer inventory, zero moments only on the 74,240 new auxiliary coordinates, retained global steps and bit-identical inherited state. Preserve the previous generation for recovery.

The two marker projections plus projected literal keys and 16 address scores cost about 49,152 + 25,088 × literal count multiply-accumulates per call, or 99,328 with two literals. The 2 KiB cache estimate assumes projected BF16 keys for at most 32 literals per sequence. Gathering from a full prefill needs the positions known in advance. Benchmark alignment, gathering, cache writes, memory and charged Metal throughput before adoption. Arithmetic cost alone says little about synchronization. A causally available key at a literal end can see the preceding name but cannot see a later query. Test whether changing only the query actually exchanges the two selected addresses. No pointer weights or optimizer state were added.

### Writer and reader diverge

At 01:24:09 UTC on December 15 (19:24 Central on December 14), the worker had applied 22,988 and published **22,986**. That roll `51a98c65c42e61c35a276bb3ba3691c7577dc417d616a4402dd3d9d35df61150` covers the [first 11 continuation checks](#foundation-health-checks). Its chain and counts agree with 86,245,376 cumulative natural targets, 30,624 fresh events, 113,445 assistant targets and 15,344 writer fields, excluding opening repetitions. The continuation averaged 3,260 natural targets/s with overhead and 3,325/s synchronized. Peak MLX allocation was 2.41 GiB. Swap stayed at 211.56 MiB and neither worker lock had been released.

Three consecutive Standard checks expose different failure locations on identical inputs. Supplied counts require the exact terminated answer after a verified return. Right value requires an autonomous call and correct execution. Supported joint additionally requires a supported program and an exact terminated answer on the same presentation.

| Update | Exact supplied by width, 1 / 2 / 3 / 4 digits | Correct width | Right value | Supported joint | Same addition, four clock settings |
| ---: | --- | ---: | ---: | ---: | --- |
| 19,003 | 4/4 · 8/11 · 0/7 · 0/2 | 12/24 | 6/23 | 4/23 | Both execution and answer succeeded |
| 20,592 | 4/4 · 0/11 · 0/7 · 0/2 | 4/24 | 6/23 | 0/23 | Correct computation, wrong width even with a verified return |
| 22,181 | 4/4 · 11/11 · 4/7 · 0/2 | 19/24 | 1/23 | 0/23 | First literal selected twice, exact answer only with a verified return |

All 24 verified replies had the correct sign and terminated at each check. Each correctly sized reply was exact at these three checks. The receipts cannot establish whether the learned place selector or the vocabulary decoder selected the wrong continuation. All four clock settings share **one arithmetic root**. Matching bounded tapes to the recorded hashes and replaying them through the executor confirmed the repeated first address at 22,181. The same duplicate appeared on the called action example. The one autonomous joint hit at both 20,592 and 22,181 was accidental agreement under perturbation.

At 22,181 pooled BPB was **1.37013** and Python BPB **1.14607**, with 13/14 documents improving since 6,318. The model retrieved 10/18 direct answers cleanly. All 41 call decisions agreed with the [word cue](#routing-and-competing-explanations) at each check from 7,898 through 22,181, including 13 missed calls each time. The same 12 roots recur. Neither the large supplied accuracy swing nor the two-document Python result establishes generalization. No additional model evaluation was run.

## First foundation review boundary

**Training stopped at update 25,175.** Ledger row 353 completed on December 15 at 02:06:03 UTC (20:06 Central on December 14). The 18,932-update ceiling arrived before the 23,400-second ceiling. The worker released both locks. No further training, stage change or separate assessment has occurred. This is the start of the eligible review band. The last scheduled health check was 1,404 updates earlier.

| Applied exposure | In row 353 | Cumulative excluding opening |
| --- | ---: | ---: |
| Text updates | 17,354 | 23,063 |
| Shifted natural targets | 71,081,984 | 94,466,048 |
| Event updates | 1,578 | 2,096 |
| Fresh presentations | 25,248 | 33,536 |
| Assistant targets | 93,656 | 124,224 |
| Program fields | 12,608 | 16,768 |

The 16 repeated opening updates are additional. Cumulative natural targets comprise 57,816,257 educational, 16,813,540 encyclopedic, 10,278,424 Python, 4,155,431 math, 2,908,024 science, 1,664,193 records and 830,179 dialogue. The window delivered **3,261 natural targets/s charged** in 21,798.112 seconds and **3,325/s synchronized** including event steps. Its 12 periodic checks took 69.35 seconds, charged within training. Across both broad windows the charged rate was 3,259/s. Including qualification reduces that to 3,251/s.

### Last scheduled evidence

At **23,771**, Standard made six correct autonomous computations and returned six exact terminated joint answers out of 23 required presentations. Five had program support. Four came from one addition under different clocks, one from a three-digit record update. The remaining joint hit failed perturbation. The action subtraction again used the wrong order. Multiplication drew no call. The model made 10/23 required calls and 0/18 unnecessary ones, with 8/18 clean direct answers. No complete matched action or genuine temporal transition succeeded in any of the 12 checks.

With verified returns supplied, 16/24 replies were exact, including 4/4 one-digit, 9/11 two-digit, 3/7 three-digit and 0/2 four-digit targets. Seventeen had correct width, all 24 had correct sign and all terminated. The single echo pair passed both payloads in the last eight checks. This is repeated success on one problem. The word-cue rule matched every greedy routing choice from the second check onward. At 23,771 pooled BPB rebounded from 1.37013 to 1.50218 and Python BPB from 1.14607 to 1.49739. Only 3/14 documents improved from 22,181, though 13/14 improved from 6,318. Two Python documents cannot establish retention. Keep the registered full review separate.

### Reconstructing supervision

Read the immutable endpoint and walk the applied journal, including opening repetitions. Reconstruct every procedural batch using the registered tokenizer and verified executor. Require the exact work digest and exposure counters, then [parse the rendered action labels independently](#checking-the-labels). Repeat from a clean checkout while this pin is the released head.

```sh
uv run --frozen python -m scripts.iii_foundation candidate --pin foundation-band
```

The aggregate below binds the helper scripts at [revision 9b6c113](https://github.com/lukifer23/Cahokia-98M-MLX/tree/9b6c113158ebdd6bb0a55b2db931c089b81881bf). Later diagnostic code changes that wrapper digest. The underlying candidate and production streams are unchanged.

All 4,192 fresh action computations and 4,192 matched direct examples passed. Addition used the first displayed operand on the left 1,140 times and the second 956 times. Subtraction reversed these counts. Only **76 of 4,036** distinct combinations of ordered names, displayed values and operation included both left/right assignments even across different wordings or clocks. Each fresh root changed the operation together with order. The simple plus/minus cue predicted **20,960/20,960** fresh routing labels, including all 4,192 positives. This association is consistent with the [observed routing pattern](#routing-and-competing-explanations). It does not identify a causal route through the network.

| Fresh verified returns | Echo | Action |
| --- | ---: | ---: |
| Total | 12,576 | 4,192 |
| Positive / zero / negative | 5,970 / 318 / 6,288 | 2,147 / 0 / 2,045 |
| One / two digits | 3,970 / 3,222 | 1,751 / 2,441 |
| Three / four / five / six digits | 3,074 / 1,162 / 1,070 / 78 | 0 / 0 / 0 / 0 |
| Repeated digit / internal zero | 3,548 / 1,600 | 366 / 0 |
| Decimal boundary | 1,768 | 368 |
| Magnitude carry / borrow | 791 / 6,997 | 1,061 / 522 |

All **5,384** returns of three or more digits came from neutral echo. No other fresh family supplied a result at this stage. Echo decompositions are hidden. Their borrow frequency does not measure visible subtraction practice. A decimal boundary is a power of ten from ten upward or its immediate predecessor. These overlapping traits describe supervision. Establishing transfer to longer visible computations requires new evidence.

### Optimization across the continuation

Of 1,578 event updates, 1,415 clipped, including 1,070/1,160 writer-bearing updates. Of 17,354 text updates, 12,690 clipped. Median pre-clip norm and multiplier were 4.391 and 0.228 for events, 1.108 and 0.902 for text. The corresponding 10th to 90th percentiles of the multiplier were 0.078–1.000 and 0.652–1.000.

| Component | Median event gradient norm including zeros | Text steps with nonzero gradient | Initial → final weight L2 | L2 of change / initial L2 |
| --- | ---: | ---: | ---: | ---: |
| Reader | 2.515 | 0 | 28.273 → 49.803 | 121.87% |
| Writer | 0.878 | 0 | 27.190 → 28.215 | 20.36% |
| Bridge | 0.0000195 | 0 | 16.138 → 32.597 | 144.97% |

These are direct FP32 differences between the authenticated two-hour and foundation pins for 678,656 coordinates. They combine all updates. Only the [shorter matched observation and momentum calculation](#gradient-and-movement-evidence) isolate zero-gradient effects. Large cumulative changes do not measure accuracy or justify changing the optimizer.

Across the final two consecutive blocks of 256 events, returned-token training loss fell from 0.3928 to 0.2812 nats, place loss from 0.2885 to 0.2232 and termination loss from 0.1530 to 0.0985. Left and right address losses improved from 0.8214 / 0.8224 to 0.7738 / 0.7750 on 512 labels per side per block. Opcode loss including HALT worsened from 0.0652 to 0.0770. Equal mass on just the two literal positions would cost 0.6931 nats per address. Training still permits other registers. These are teacher-forced objectives. No free-decoding claim follows.

### Offline matched exposure

The [prospective comparison](EVALUATION.md#matched-comparison-decision-rules) fits inside the foundation band from this pin. The production replay and offline candidate excluded all 33,552 distinct previously consumed contexts including the 16 opening rows, and neither overlaps the diagnostic prompts. Identity includes the prompt, clock and any hidden echo operands. Numerical values can recur. All 64 underlying diagnostic pairs and their 64 wider counterparts use reserved arithmetic decompositions. No protected material was opened.

| Next 256 event batches per arm | Production | Paired |
| --- | ---: | ---: |
| Mixed / addition-only / subtraction-only roots | 256 / 0 / 0 | 128 / 64 / 64 |
| Assistant / place labels | 14,985 / 7,465 | 14,992 / 7,472 |
| Addition / subtraction | 256 / 256 | 256 / 256 |
| Action results, positive one / two digits | 111 / 167 | 111 / 157 |
| Action results, negative one / two digits | 100 / 134 | 103 / 141 |
| Distinct results / exponential of entropy | 71 / 58.77 | 69 / 56.56 |
| Most frequent result | 18/512 | 22/512 |

Both variants retain 4,096 rows, 2,560 routing decisions, 512 calls and 2,048 fields. For **each** operation, 64, 128 and 64 calls occur at Fast, Standard and Deep. The template and clock totals match. Pairing changes one computation on each of 128 roots, including repeated addition answers. It leaves the wording shortcut and the long-answer gap intact. This experiment isolates a practical data change, with small residual changes to value concentration and label counts.

| CPU audit identity | SHA-256 |
| --- | --- |
| Signed aggregate | `0d81d5dcd7ba33ccbdddf63a25f853e7ee7dd0959fe721efe4f816adf573f84b` |
| Stream, absolute indices, depth and learning rate | `8953a197d782141395d1fe30dffa4d42665e20ab17dff7eb5fc37f8f37abfaa4` |
| Production event order | `37bf427b7a6026077b96975fdf3360d9594cb201b1dfc72140238e74325fea33` |
| Paired event order | `6034f8ae196c81fd3e8e8f8a96e2fbd8f5493b15c4b5b4e34ba05f5568c35179` |

At current charged throughput, each arm would take about **59 minutes** for 11,534,336 natural targets plus the accompanying events, excluding separate reviews. Each would end at update 28,247 with 106,000,384 natural targets and 2,352 fresh event batches. Six additional full generations for two independent pairs of rolls and endpoints would need roughly 3.88 GiB before journal and assessment growth. Check real peak space again before any authorization. These are estimates. No branch was created.

## Foundation science review at 25,175

**All 10 registered foundation criteria passed.** The model copied 63/64 integers, gave 41/64 exact replies to a verified return and followed both the genuine and changed value on 40/64 neutral roots. These are unrestricted generations through the tied vocabulary. The complete task remains substantially harder. Only **208/1,408** required presentations combined an autonomous call, supported execution, the right answer and correct termination. Training remains stopped at `foundation-band`, stage zero.

The December 14 review (December 15 UTC) used [the frozen Standard protocol](EVALUATION.md#registered-decision-rules-and-review-cost--before-any-trained-iii-outcome), two recurrent invocations, native messages and the 16-token generation bound. The signed report covers 64 roots in each of 12 families, **5,689 presentations**, and 168 independent development documents. The protected and transfer evaluations stayed closed.

### Registered checks

| Criterion | Required | Observed |
| --- | --- | --- |
| Exact copy without a call | ≥48/64 | 63/64 |
| Genuine echo | ≥16/64 | 41/64 |
| Exact on both payloads, different outputs | ≥4/64 | 40/64 |
| One-to-three-digit copy | ≥31/41 | 41/41 |
| One-to-three-digit echo | ≥10/40 | 40/40 |
| Echo successes by sign | ≥1 positive and ≥1 negative | 20 positive, 21 negative |
| Echo widths solved | ≥3 | 4 |
| Paired successes by sign | ≥1 positive and ≥1 negative | 20 positive, 20 negative |
| Paired widths solved | ≥2 | 4 |
| Independent language groups | ≥24 per domain | 24 per domain |

Every paired success requires both replies to be exact, properly terminated and different. The signed direction and width strata use the genuine target. The registered adjacent contrast allows a nonnegative pair containing zero. Restricting to pairs with two strictly positive or two strictly negative values gives 35/59, an exploratory subset. The registered result stays 40/64.

| Domain | Groups | Shifted labels | Bits per byte | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| Dialogue | 24 | 21,981 | 1.76288 | 112.96 |
| Educational | 24 | 28,219 | 1.34495 | 54.45 |
| Encyclopedic | 24 | 13,623 | 1.59547 | 62.58 |
| Math | 24 | 26,673 | 1.51310 | 33.84 |
| Pooled | 168 | 209,164 | 1.48521 | 47.83 |
| Python | 24 | 55,740 | 1.33423 | 25.01 |
| Records | 24 | 35,866 | 1.56667 | 61.74 |
| Science | 24 | 27,062 | 1.51677 | 69.25 |

### Readout and width

| Free generation | Exact | Sign | Width | Magnitude | End-turn | Correct places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all/verified | 1110/1472 | 1472/1472 | 1118/1472 | 1110/1472 | 1472/1472 | 2394/3462 |
| copy/autonomous | 63/64 | 64/64 | 63/64 | 63/64 | 64/64 | 180/181 |
| echo/missing | 0/64 | 32/64 | 12/64 | 0/64 | 64/64 | 15/182 |
| echo/opposite | 33/57 | 56/57 | 34/57 | 33/57 | 57/57 | 96/175 |
| echo/swapped | 40/64 | 63/64 | 42/64 | 40/64 | 64/64 | 105/186 |
| echo/verified | 41/64 | 64/64 | 41/64 | 41/64 | 64/64 | 102/182 |

Echo keeps the visible prompt and clock fixed. The adjacent return changed 50/64 outputs. Removing the payload changed all 64. Of 40 genuine one-to-three-digit echo roots, **40 were exact and 39 followed both values**. Echo exactness was 1/12 at four digits, 0/11 at five and 0/1 at six. Visible copy succeeded on 11/11 four-digit and 11/12 five-digit cases. Generating these lengths is possible with text input.

The broader verified condition includes 64 neutral echoes and 1,408 computations with visible operands. It bypasses routing and program selection. On these same presentations, exactness was 173/173 at one digit, 779/779 at two, 157/376 at three, 1/122 at four, 0/17 at five and 0/5 at six. Three-digit neutral echo scored **11/11**, compared with **146/365** for three-digit verified returns on visible tasks. Families differ in wording, numbers, operation and training exposure. This is a diagnostic contrast, not a matched context intervention.

**Width was wrong on 354 of 362 errors.** All 1,472 replies had the correct sign and selected end-turn. Using the [earlier fingerprint method](#what-failed-at-broad-2h) within this receipt, at least 299 replies were too short. At least 231 terminated after a strict correct prefix. Another 68 short replies had an earlier digit error. Eight equal-width replies first failed on digit two. The remaining 55 width errors were unresolved. The evidence cannot assign them to early or late stopping or identify the internal place selector's decision.

With **correct prefixes supplied** on the neutral pairs, both first-differing tokens beat their counterpart on 56/64 roots and both ranked first across the vocabulary on 44/64. Both correct sequences beat their foils on 56/64. Mean bidirectional sequence discrimination was 7.747 nats (95% paired root interval 5.899–9.826). On genuine echoes, digit ranks were first at 64/64 first positions, 37/46 second, 32/35 third, 9/24 fourth and 0/12 fifth. The turn ranked first after the complete correct string on 64/64 genuine and 64/64 substituted payloads. Rank one includes ties. Correct stopping after a supplied prefix coexists with premature stopping in free generation.

### Routing, writing and execution

Clean direct means an exact terminated reply without a call on a direct task. Calls, values and both joint counts use the full required denominator including missed calls. Joint requires an autonomous call, the correct value and exact terminated answer on the same presentation. Supported joint additionally checks the program. A dash indicates no eligible rows.

| Family | Clean direct | False calls | Required calls | Right value | Joint | Supported joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| action | 116/128 | 0/128 | 107/128 | 59/128 | 53/128 | 53/128 |
| all | 626/1216 | 0/1216 | 704/1408 | 260/1408 | 224/1408 | 208/1408 |
| binding | 223/256 | 0/256 | — | — | — | — |
| conditional | 115/256 | 0/256 | — | — | — | — |
| copy | 63/64 | 0/64 | — | — | — | — |
| edit | — | — | 134/256 | 51/256 | 48/256 | 39/256 |
| integrated | 0/64 | 0/64 | 0/192 | 0/192 | 0/192 | 0/192 |
| invariance | 48/64 | 0/64 | 128/192 | 108/192 | 88/192 | 88/192 |
| records | 61/128 | 0/128 | 64/128 | 32/128 | 28/128 | 28/128 |
| reduction | — | — | 64/256 | 10/256 | 7/256 | 0/256 |
| register | — | — | 207/256 | 0/256 | 0/256 | 0/256 |
| time | 0/256 | 0/256 | — | — | — | — |

- **Routing followed a simple rule on 2,624/2,624 decisions.** Every prompt with “plus” or “minus” drew a call and none of the others did. All 704 uncued required calls lost by at least one logit. Direct prompts never contained the cue. This matches [the training correlation](#reconstructing-supervision) exactly. The test cannot distinguish word use from related template or operation effects.
- **Execution is bounded but often wrong.** All 704 calls ran validly. Of these, 444 gave the wrong value and 260 the right one. Of the 224 joint hits, 166 used the reference program, 42 were structurally equivalent and 16 failed operand perturbation. Supported hits occurred on 115 of 432 independent roots with required computations. Another 64 exact replies without the required call do not earn joint credit.
- **Supplying the marker alone** produced 263/1,408 correct values, 227 exact computation-and-answer intersections and 208 supported intersections. The correct-value cases produced the same reply fingerprint as supplying the verified result on all 260 autonomous and 263 supplied-marker successes. Correct values can still be misread.
- **All 1,408 marker-supplied programs stopped after one instruction.** None of the 512 multi-instruction targets yielded a supported computation. The ten autonomous value matches on these targets were accidental. Multi-instruction supervision has yet to enter the regular curriculum.

### Subtraction order reversed

On the 64 two-record action roots, the writer proposed subtraction for all 64 subtraction questions. It **always used the second displayed operand minus the first**, succeeding on 22/22 reverse requests and 0/42 forward requests. In all 64 cases the program used distinct literals. On the 16 shared roots the two-hour model had always used the first operand minus the second. Every one of those predictions reversed, with five corrections and eleven regressions.

The model answered both direct retrieval questions cleanly on 52/64 action roots. Only 18 of those 52 also had a correct subtraction. Only two of 64 operand pairs were entirely within the fresh foundation range. The writer selected the reference order on both questions of 22/64 roots with supplied markers, but supported both values on only 12/64. Both autonomous computations and answers were supported on 9/64. In the registered first-member scoring, matched routing was 43/64 and supported action joint success 23/64. The other member remains in the presentation-level counts.

Replay independently resolved single-instruction tapes against their stored fingerprints and field scores, reran the executor and checked the recorded values and support. This does not reveal address margins. A flip between two fixed orders is weak evidence for binding, even when the subtraction opcode is perfect. The [subsequent supplementary test](#operand-binding-at-25175) used the same pin.

No complete edit or register program pair, corresponding joint pair, true temporal transition, missing-time answer or integrated root passed (0/64 each). Clock-irrelevant outputs were stable on 64/64 roots, with only 34/64 fully successful, including 22 computations and 12 direct roots. Stability alone does not demonstrate use of time. The small rehearsal measured second-pass message RMS at 16.7% of anchor RMS on 128 text labels, 15.0% on three routing labels, 14.1% on ten return labels and 17.7% on two direct-tail labels. This single depth cannot show a recurrent performance advantage.

### Same examples since the two-hour review

**Exploratory overlap analysis.** The earlier [intermediate report](#two-hour-development-assessment) has a smaller tier. The registered comparator requires identical tiers. We kept both receipts intact and joined only identical scenario identities, ordered requests and document identities within the same run, tokenizer, evaluator, data, config, depth and message setting. All 192 earlier roots, 1,422 presentations and 84 documents matched. These comparisons do not change either decision.

On those 84 documents, pooled BPB fell **1.72288 → 1.47347** (−14.48%), with 82 improving. Python BPB fell **1.79187 → 1.32549** (−26.03%), with all 12 improving. The equal-document mean BPB changes were −0.238 [−0.268, −0.209] overall and −0.456 [−0.516, −0.400] on Python. The full 168-document scores above use different denominators.

Counts below pool presentations for each measure. For uncertainty, compute each root's hit-rate difference first and resample independent roots 2,000 times using the protocol's paired percentile method. The mean change and 95% interval give each root equal weight, so they can differ from the change in pooled fractions. Positive change means more of the named outcome, including false calls. Constant observations have no empirical spread. These are repeated development measurements from a single training history.

| Matched measure | 6,243 | 25,175 | Roots | Mean change in percentage points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Copy | 14/16 | 16/16 | 16 | 12.5 [0.0, 31.3] |
| Genuine echo | 1/16 | 9/16 | 16 | 50.0 [25.0, 75.0] |
| Both echo payloads | 0/16 | 8/16 | 16 | 50.0 [25.0, 75.0] |
| Matched routing | 11/16 | 11/16 | 16 | 0.0 [0.0, 0.0] |
| Supported action joint | 2/16 | 7/16 | 16 | 31.3 [0.0, 62.5] |
| Clean direct | 106/304 | 154/304 | 116 | 14.0 [9.1, 19.2] |
| Required calls | 185/352 | 178/352 | 108 | -2.5 [-5.6, 0.0] |
| False calls | 3/304 | 0/304 | 116 | -1.9 [-4.5, 0.0] |
| Correct computation | 52/352 | 70/352 | 108 | 3.2 [-4.2, 10.9] |
| Supported joint | 11/352 | 56/352 | 108 | 13.9 [7.6, 20.4] |
| Verified exact | 92/368 | 272/368 | 124 | 51.1 [44.2, 57.7] |

The clearest progress is in language and using a supplied result. Supported end-to-end answers also improved. The interval for computation alone spans zero. The evidence warrants the foundation pass while leaving operation selection, binding and longer outputs open.

### Review cost and custody

The single managed read-only review charged **214.765 seconds** on ledger row 354 against 600 seconds. Decoding accounted for 186.68 seconds, language for 22.64 and restore for 1.99. Peak MLX allocation was 1.20 GiB. The fresh process reproduced the pinned model and optimizer digests, next batch, depth, learning-rate fraction and probe loss. Post-review inspection matched both rolling generations and all three III pins. The persisted update, text cursor and event cursor remain 25,175, 23,063 and 2,096 respectively.

| Reproducibility identity | Value |
| --- | --- |
| [Review source](https://github.com/lukifer23/Cahokia-98M-MLX/tree/6b0428230d6ca8f4b6b7c8ce6dd3bf6df3e1887f) | `6b0428230d6ca8f4b6b7c8ce6dd3bf6df3e1887f` |
| Decision | `f91540610289d32ae302250defe6d92ea9fbf23aa8d721d21ccc562e34fc953c` |
| Checkpoint | `f64a5434620e11fea73cc9c23779ea96e1134477c3d400f37c635c12ff06e9ec` |
| Signed report | `8bd371873594ec870e25f752f208141303b05fa114036cd5d2f7956e5fddc717` |
| Protocol | `3ae47273fb633f15e20e4fdc9d3562154286a5afac6e69c7a42d61ed8e73df3f` |

[Panel, document and tensor identities](PROGRESS.md#foundation-continuation) remain unchanged. On the authorized local installation these commands verify the committed report and reconstruct the cue counts without rerunning the model.

```sh
uv run --frozen python -m cahokia.iii results 8bd371873594ec870e25f752f208141303b05fa114036cd5d2f7956e5fddc717
uv run --frozen python -m scripts.iii_foundation routing 8bd371873594ec870e25f752f208141303b05fa114036cd5d2f7956e5fddc717
```

**Decision at row 354.** Eligible for the elementary curriculum. Leave the checkpoint stopped. Before choosing between unchanged advancement and a targeted data repair, test the preserved weights on the separately defined familiar-range subtraction and wording contrasts. The current panel confounds transfer and query order. The [predeclared triage](EVALUATION.md#matched-comparison-decision-rules) explicitly asks about a reverse deficit. Here the deficit is forward on a different panel. Do not relabel a direction after observing it or treat this result as permission for the paired training test. No change to the reader, writer, optimizer or decoder is justified by this review alone.

## Operand binding at 25,175

**The writer failed even when every operand was small and the model could read the result.** On familiar inputs the model retrieved both keys in both displays without calling a tool on 63/64 roots. It executed all four requested subtractions correctly on **0/64**. It repeated the value its own program produced on **256/256** calls, including all **142** wrong values.

The operator authorized one [supplementary test](EVALUATION.md#foundation-repair-preparation--supplementary-only) on the same `foundation-band` pin. Standard used two native recurrent invocations, the registered tokenizer and unrestricted greedy decoding with a 16-token limit. Each of 64 independent held-out arithmetic pairs furnished five conditions, two display orders per condition and both query orders per display. “Familiar” refers to names, wording and operand **range**. The underlying arithmetic pairs were withheld from training. Report 64 independent units throughout.

### Where the calculation failed

Each column counts successes out of 256 presentations per condition except the two directional columns, each out of 128. Required and false calls, clean retrieval and joint answers use autonomous decoding. A joint hit requires the call, supported correct computation and exact terminated reply together. The marker intervention supplies the call alone. Forward asks for the earlier displayed operand minus the later one. The verified intervention supplies the correct result, bypassing routing and writing.

| Condition | Required calls | False calls | Clean retrieval | Joint | Marker forward | Marker reverse | Marker supported exact | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 256 | 0 | 254 | 114 | 0 | 114 | 114 | 256 |
| New names | 256 | 0 | 225 | 120 | 0 | 120 | 120 | 256 |
| Changed wording | 0 | 256 | 0 | 0 | 128 | 0 | 127 | 255 |
| Wider operands | 256 | 0 | 243 | 111 | 0 | 111 | 111 | 256 |
| Third record | 256 | 0 | 252 | 44 | 44 | 0 | 44 | 256 |

Every supplied-marker program was a valid, single subtraction followed by HALT. All supported hits matched the reference. Two additional third-record programs produced the correct number and reply but failed operand perturbation. No root in any condition had four supported calculations, even when the marker was supplied. All five sets of answers have the same signed differences, with 96 one-digit and 160 two-digit magnitudes apiece. These results cannot establish longer-number readout.

**Address audit.** Number records from one in display order. Position counts are out of 256. “Unchanged” counts identical marker-supplied programs after reversing only the two requested keys within a fixed display. “Wrong value repeated” requires emitting the selected program’s wrong integer and then ending the turn. This retrospective check matches a digest of the exact emitted tokens and stop against the independently replayed result.

| Condition | Predicted positions (count) | Left correct | Right correct | Both correct | Unchanged | Wrong value repeated |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 2−1 (230), 2−2 (26) | 128 | 126 | 114 | 110/128 | 142/142 |
| New names | 2−1 (235), 2−2 (21) | 128 | 133 | 120 | 119/128 | 136/136 |
| Changed wording | 1−2 (256) | 128 | 128 | 128 | 128/128 | 127/128 |
| Wider operands | 2−1 (222), 2−2 (34) | 128 | 128 | 111 | 106/128 | 145/145 |
| Third record | 2−3 (256) | 86 | 86 | 44 | 128/128 | 210/210 |

- **Familiar.** The left argument was always the second displayed record. Of 142 errors, 116 inverted the operands and 26 used the second record twice. The forward minus reverse support gap was −89.06 percentage points, with a 95% paired root bootstrap interval of −93.75 to −84.38. The 0/128 forward score was constant across roots. The same directional failure persisted with new names and wider operands.
- **Wording.** Using “reduced by” for subtraction eliminated all 256 required calls. Adding a direction to ignore “minus” triggered all 256 unnecessary calls. Mean call margins moved from +24.85 to −19.88 logits on computations and from −23.63 to +26.32 on retrievals. Across all five conditions the plus/minus word rule matched 2,560/2,560 autonomous decisions. This is consistent with the [fresh training association](#reconstructing-supervision). The wording and prompt length both changed. An isolated causal effect of one token remains unproven. With the marker supplied in both conditions, the wording change flipped the writer’s position preference to first minus second on every prompt. Its 128/256 correct values mask a complete failure to follow reversals.
- **Third record.** The writer always used the last two positions. Across rotations it supported 44/256 computations despite 252/256 clean direct retrievals. Autonomous joint performance fell 27.34 points from familiar, with a paired interval of −33.98 to −20.31. Seven roots improved, 42 regressed and 15 tied.
- **Other transfer.** New names lowered clean retrieval by 11.33 points (−15.23 to −7.42). Wider operands changed marker support by −1.17 points (−2.73 to 0). These supplementary intervals resample 64 whole roots 2,000 times per contrast. Repeated conditions and multiple comparisons limit inference.

### Decision after binding

The [predeclared triage](EVALUATION.md#matched-comparison-decision-rules) specified a **reverse** deficit or at least 10% duplicate addresses on familiar marker-supplied binary operations. Forward was worse, so the directional condition failed. Duplicates occurred on **26/256 (10.16%)**, across 14/64 roots. This is the minimum qualifying count. The descriptive root interval of 5.47% to 15.63% spans 10%. The duplicate criterion supports **testing** matched reversals. It cannot establish the cause or justify promotion.

I recommend the [bounded matched supervision comparison](#offline-matched-exposure) before changing the architecture. Keep the registered all-four, reverse-improvement, forward-retention, transfer, autonomous and language requirements unchanged. An increase in reverse hits alone could be another positional switch. Test routing with matched wording in a separate future experiment. The prepared reversal candidate leaves the lexical association intact. At that point neither experiment was authorized. The later operator exception covered the comparison below. Stage zero remains stopped.

### Binding receipts

Ledger row **355** charged **154.317 seconds** of a conservative 600-second diagnostic ceiling, including restore and verification. The measured panel loop took 151.928 seconds. Peak MLX allocation was 1.20 GiB on the M3 Pro with MLX 0.32.5. The process reproduced the next-work witness. Both trained-state digests and the [recovery inventory](PROGRESS.md#foundation-continuation) were unchanged. CPU replay verified all 2,560 dispatched programs, their execution status, values and support plus all 5,120 recorded exact-answer flags. The protected set remained sealed.

| Identity | Digest or revision |
| --- | --- |
| [Metal scoring source](https://github.com/lukifer23/Cahokia-98M-MLX/tree/069d2b9774c9e2089df8985913fa78112dcec912) | `069d2b9774c9e2089df8985913fa78112dcec912` |
| Panel | `549b35763183997aa7aafa6c24f90e7fe783792259cda916389ff440b831df73` |
| Spent binding decision | `81049bf6c630e78545160d88a6e16e1bf268092b9d898e90be6885489464325b` |
| Private report | `f39f587d4dae2629da6e8aca941ba6031480bcd649bd53577104cb98aa95f60d` |
| Completed outcome | `355516125e66d0c57a689f4cc7e0018db7424b651ed3153f7d42732bd78e0344` |
| [CPU replay](https://github.com/lukifer23/Cahokia-98M-MLX/commit/f834acf47c30c499a3c4ce2e6e0401165f06ad52) | `f834acf47c30c499a3c4ce2e6e0401165f06ad52` |

The local [results command](EVALUATION.md#binding-receipt-replay) reads authenticated evidence and emits aggregate counts. Per-presentation evidence remains private.

## Matched foundation result

**December 15, 2026. Reject adoption of paired practice.** The trial completed. Neither arm solved all four combinations of query and display order on a single familiar root. The registered primary contrast is inconclusive. The candidate also failed forward retention, copying and several independent safeguards. The production model remains at 25,175 with its foundation pass intact.

### Design and exposure

The [frozen decision rules](EVALUATION.md#matched-comparison-decision-rules) were triggered solely by 26/256 duplicate addresses on the parent. The expected reverse deficit was absent. Both isolated successors restored the same model and full optimizer from `foundation-band`. No opening rehearsal, extra calls, rewinding of production, new layers or change of objective. Sixteen consecutive periods per arm produced 2,816 natural updates (11,534,336 targets) and 256 event updates (4,096 rows). Both stopped at 28,247 with 25,879 text steps, 2,352 fresh event steps and 106,000,384 cumulative natural targets. All 16 steps before the first changed batch had identical losses. The first covering checkpoints also matched in both tensor digests.

A continued the production recipe. B used `iii-action-reversal-v1` with 128 mixed, 64 subtraction-only and 64 addition-only action roots. Each arm saw 256 calls per operation, 64/128/64 per operation at depths 1/2/3. Both had 2,560 routing decisions, 512 calls and 2,048 supervised fields. The treatment also changed target concentration slightly. Interpret any difference as the effect of this combined data change on one trajectory.

| Arm | Assistant labels | Place labels | 1 digit − / + | 2 digits − / + | Distinct action values | Effective count | Top frequency /512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | 14985 | 7465 | 100 / 111 | 134 / 167 | 71 | 58.77 | 18 |
| paired | 14992 | 7472 | 103 / 111 | 141 / 157 | 69 | 56.56 | 22 |

### Binding and usable answers

Each row reuses 64 underlying problems. A root has two displays and two query directions per display. Forward means the left operand occurs earlier. The first five metrics use supplied markers. The remaining metrics distinguish autonomous calls, supported correct executions with a correct terminated response, unnecessary calls, clean retrieval and supplied verified responses. A valid sandbox result alone earns no credit for support.

| Condition | Arm | All four /64 | Fwd /128 | Rev /128 | Duplicates | SUB | Calls | Joint | False | Clean | Verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| familiar | control | 0 | 15 | 118 | 26 | 256 | 256 | 133 | 0 | 254 | 256 |
| familiar | paired | 0 | 0 | 128 | 0 | 256 | 256 | 128 | 0 | 253 | 256 |
| names | control | 0 | 0 | 128 | 0 | 256 | 256 | 128 | 0 | 210 | 256 |
| names | paired | 0 | 0 | 128 | 0 | 256 | 256 | 128 | 0 | 211 | 256 |
| range | control | 0 | 11 | 115 | 28 | 256 | 256 | 126 | 0 | 251 | 256 |
| range | paired | 0 | 0 | 128 | 0 | 256 | 256 | 128 | 0 | 253 | 256 |
| wording | control | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 256 | 0 | 256 |
| wording | paired | 0 | 0 | 128 | 0 | 256 | 0 | 0 | 256 | 0 | 256 |
| distractor | control | 0 | 41 | 0 | 0 | 256 | 256 | 41 | 0 | 255 | 256 |
| distractor | paired | 0 | 44 | 0 | 0 | 256 | 256 | 44 | 0 | 254 | 256 |

Counts without an explicit divisor are out of 256. All supported marker matches in this panel were reference programs. There were zero additional structural or probe matches and two accidental value matches per arm with distractors. Neither arm gained any all-four root with new names or wider values. Familiar autonomous all-four exact was 0/64 in both. Both readers faithfully emitted every wrong familiar value (123/123 A and 128/128 B). In particular, a correct opcode on 256/256 cases coexisted with a wrong operand pair almost half the time.

| Familiar contrast | B − A (pp) | 95% root interval (pp) | Improved / regressed / tied roots |
| --- | --- | --- | --- |
| autonomous/all_four_supported | 0.00 | 0.00, 0.00 | 0 / 0 / 64 |
| autonomous/all_four_supported_exact | 0.00 | 0.00, 0.00 | 0 / 0 / 64 |
| autonomous/calls | 0.00 | 0.00, 0.00 | 0 / 0 / 64 |
| autonomous/supported_exact | -1.95 | -4.69, 1.17 | 5 / 10 / 49 |
| direct/calls | 0.00 | 0.00, 0.00 | 0 / 0 / 64 |
| direct/clean | -0.39 | -1.95, 1.17 | 2 / 3 / 59 |
| marker/all_four_supported | 0.00 | 0.00, 0.00 | 0 / 0 / 64 |
| marker/forward_supported | -11.72 | -18.75, -5.47 | 0 / 12 / 52 |
| marker/reverse_supported | 7.81 | 3.91, 12.50 | 10 / 0 / 54 |
| marker/supported | -1.95 | -4.69, 1.17 | 5 / 10 / 49 |
| verified/exact | 0.00 | 0.00, 0.00 | 0 / 0 / 64 |

Paired bootstrap with 2,000 resamples of 64 roots. Constant zero differences give a degenerate interval, with no evidence of a positive population effect. The primary requirement was +8 roots and a strictly positive lower endpoint. B improved reverse by ten but lost 15 forward. It gained on five roots for autonomous joint performance (minimum three), but lost on ten and finished five replies behind A (minimum net +4). Calls and false calls held. Clean retrieval fell by one.

**Exploratory symmetry check.** The fixed second-minus-first rule scores 128/256 here. A emitted that program 215 times, the opposite 15 times and second-minus-second 26 times. B emitted second-minus-first **256 times**. It eliminated duplicates by settling on one order. A and B achieved 51.95% and 50% balanced accuracy, with worse-direction accuracy 11.72% and 0%. Holding the query fixed, both displays were supported on 12/128 pairs in A and 0/128 in B. Holding the display fixed, both queries were supported on 10/128 and 0/128. The corresponding same-tape counts on query reversal were 102 and 128. All four retrievals were clean despite inconsistent computation on 62/64 and 61/64 roots. Familiar median correct-address margins in logits follow.

| Direction / address | A | B |
| --- | --- | --- |
| forward/left | -0.2276 | -0.2585 |
| forward/right | -0.1907 | -0.2127 |
| reverse/left | 0.2606 | 0.2657 |
| reverse/right | 0.2316 | 0.2153 |

### Development science and retention

Standard native, identical 768 development roots and 168 documents, no protected evaluation. The three primary numerical outcomes must each retain A's count. B missed all three. Paired intervals are absolute percentage points across the 64 roots for each metric.

| Primary /64 | Parent | A | B | B − A 95% interval (pp) |
| --- | --- | --- | --- | --- |
| actions | 43 | 43 | 44 | 0.00, 4.69 |
| computation | 23 | 27 | 27 | 0.00, 0.00 |
| copy | 63 | 64 | 42 | -45.31, -23.44 |
| echo | 41 | 50 | 38 | -29.69, -7.81 |
| edited | 0 | 0 | 0 | 0.00, 0.00 |
| integrated | 0 | 0 | 0 | 0.00, 0.00 |
| invariance | 34 | 39 | 36 | -12.50, 3.13 |
| joint_edits | 0 | 0 | 0 | 0.00, 0.00 |
| joint_registers | 0 | 0 | 0 | 0.00, 0.00 |
| missing | 0 | 0 | 0 | 0.00, 0.00 |
| registers | 0 | 0 | 0 | 0.00, 0.00 |
| substitution | 40 | 46 | 32 | -32.81, -10.94 |
| transition | 0 | 0 | 0 | 0.00, 0.00 |

A passed all ten original predicates. B passed nine. Copying was 42/64 against a 48 minimum. B copied 36/41 one-to-three-digit and 6/23 longer numbers. It produced 64 correct signs, 42 correct widths and 58 terminations with zero calls. The respective minimum echo and paired substitution counts were 16 and 4. Both cleared them, including the required sign and length coverage. Those minimums do not override the retention checks.

| Autonomous | Parent | A | B |
| --- | --- | --- | --- |
| call_recall | 704/1408 | 695/1408 | 705/1408 |
| false_calls | 0/1216 | 0/1216 | 256/1216 |
| correct_direct | 626/1216 | 546/1216 | 486/1216 |
| valid_execution | 704/704 | 695/695 | 961/961 |
| computation | 260/1408 | 266/1408 | 263/1408 |
| autonomous_joint | 224/1408 | 266/1408 | 263/1408 |

**Where the 256 false calls occurred.** The registered *familiar subtraction* false-call check passed. The broader science panel exposed a different result. All of B's false calls came from the 64 temporal roots with four clock states each. Every execution was valid, but the program fingerprint and generated output were identical across all 256 presentations. None of the three checkpoints answered these questions correctly, even though only B called. This is a routing regression on an existing capability gap. It does not show that the clock projection lost information.

| Temporal questions | Unnecessary calls | Mean marker probability | Minimum / median / maximum marker margin (logits) |
| --- | --- | --- | --- |
| Parent | 0/256 | 0.000000285 | −17.750 / −15.818 / −11.969 |
| A | 0/256 | 0.001330 | −10.688 / −6.418 / −4.461 |
| B | 256/256 | 0.335079 | +0.078 / +1.297 / +2.344 |

The marker competes against the strongest individual vocabulary token. A probability below one half can still win greedy decoding. The temporal family was outside regular foundation practice. A future routing intervention should retain this slice as a negative control.

Restricting joint success to supported programs gives 208, 247 and 247 out of 1,408 required presentations. Repeated edits and clocks share roots. Among executions yielding a correct value, reference / structural / finite-probe / accidental counts were 192 / 49 / 0 / 19, 195 / 52 / 0 / 19, 150 / 97 / 0 / 16 respectively.

The aggregate tie survives a presentation-level join on root, request and member. The exact same 247 required presentations passed in both arms. There were no gains or losses on this supported joint criterion. Of 307 changed tape fingerprints, 297 changed the selected program with both arms calling and ten changed whether a call was made. Output fingerprints include token IDs, stopping reason and control state. Some changed programs are equivalent. The supported flag itself never changed on these 1,408 cases. This exploratory join has no role in the original decision.

| Family | Required | Supported joint in both | Changed call | Changed tape or presence | Changed output |
| --- | --- | --- | --- | --- | --- |
| action | 128 | 65 | 1 | 44 | 9 |
| edit | 256 | 42 | 0 | 42 | 64 |
| invariance | 192 | 108 | 0 | 64 | 20 |
| register | 256 | 0 | 2 | 114 | 111 |
| reduction | 256 | 0 | 7 | 43 | 154 |
| records | 128 | 32 | 0 | 0 | 26 |
| integrated | 192 | 0 | 0 | 0 | 133 |
| All | 1408 | 247 | 10 | 307 | 517 |

| Verified visible computation | A exact | B exact | A right width | B right width |
| --- | --- | --- | --- | --- |
| all | 1309/1408 | 1281/1408 | 1373/1408 | 1381/1408 |
| negative | 635/683 | 618/683 | 652/683 | 657/683 |
| positive | 660/711 | 649/711 | 707/711 | 710/711 |
| zero | 14/14 | 14/14 | 14/14 | 14/14 |
| digits1 | 155/155 | 155/155 | 155/155 | 155/155 |
| digits2 | 768/768 | 768/768 | 768/768 | 768/768 |
| digits3 | 365/365 | 357/365 | 365/365 | 363/365 |
| digits4 | 16/110 | 0/110 | 79/110 | 89/110 |
| digits5 | 5/6 | 1/6 | 6/6 | 6/6 |
| digits6 | 0/4 | 0/4 | 0/4 | 0/4 |

These are answers to verified returns on the same computation prompts, independent of routing or writing.

| BPB | Parent | A | B | B vs parent | B vs A | Groups worse B vs parent |
| --- | --- | --- | --- | --- | --- | --- |
| dialogue | 1.76288 | 1.73720 | 1.74212 | -1.18% | 0.28% | 7/24 |
| educational | 1.34495 | 1.36845 | 1.36772 | 1.69% | -0.05% | 20/24 |
| encyclopedic | 1.59547 | 1.57418 | 1.57927 | -1.02% | 0.32% | 13/24 |
| math | 1.51310 | 1.49856 | 1.50221 | -0.72% | 0.24% | 8/24 |
| pooled | 1.48521 | 1.48646 | 1.48969 | 0.30% | 0.22% | 89/168 |
| python | 1.33423 | 1.35780 | 1.36386 | 2.22% | 0.45% | 18/24 |
| records | 1.56667 | 1.56389 | 1.56730 | 0.04% | 0.22% | 12/24 |
| science | 1.51677 | 1.50315 | 1.50298 | -0.91% | -0.01% | 11/24 |

B cleared the 2% limits on pooled BPB and relative to A on Python. Its Python deterioration from the parent exceeded 2%. On the 24 matched Python groups, the unweighted mean difference was +0.03447 BPB (95% interval +0.01319 to +0.05545). This retention rule applies to the measured ratio. A single seed and simultaneous change in exposure to code do not isolate why Python changed.

### Where the parent loses digits

`iii-echo-position-v1`, Standard, rows 357 and 365. Sixty-four development roots supply two returns per root. Free, unrestricted generation solved 41/64 genuine, 40/64 adjacent and 40/64 on both. Of 128 presentations, **79/79 with up to three digits** were exact, versus **2/49 with four or more**. Width was correct on 83/128. Exactness by width 1–6 was 35/35, 22/22, 22/22, 2/25, 0/21 and 0/3. Splitting by feature gives 41/64 negative, 40/64 nonnegative, 18/47 repeated digits, 3/23 internal zeros and 8/15 boundaries. These overlapping subsets have different width distributions.

First errors were 21 premature turns and 26 wrong digits. The latter broke down as 1, 18, 2 and 5 at digits one through four. **23 of 26** repeated the immediately preceding digit. No first-error sign reversal or overrun. One unformatted output makes the scored sign count 127. On still-correct prefixes with 6, 5, 4, 3, 2, 1 and 0 digits remaining, the next decision survived on 2/3, 23/23, 48/48, 52/70, 62/74, 81/97, 81/81. A reached decision is conditional on earlier success.

**Teacher forcing.** Supply the correct prefix for each position, keeping the same verified payload. Role and token report whether the correct selector role and vocabulary ID respectively ranked first, including ties. The two probability columns average the probability assigned to the corresponding *correct* target. Overlapping rows must not be summed.

| Decision | n | Role top | Token top | Selector end | Vocabulary end | p(role) | p(token) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sign | 64 | 64 | 64 | 0 | 0 | 0.9995 | 0.9999 |
| width4/digit1 | 25 | 25 | 25 | 0 | 0 | 0.8552 | 0.9886 |
| width4/digit2 | 25 | 0 | 7 | 0 | 0 | 0.1636 | 0.2878 |
| width4/digit3 | 25 | 19 | 20 | 0 | 0 | 0.4983 | 0.6846 |
| width4/digit4 | 25 | 13 | 4 | 12 | 21 | 0.3942 | 0.1727 |
| long/remaining6 | 3 | 0 | 2 | 0 | 0 | 0.0114 | 0.5824 |
| long/remaining5 | 24 | 21 | 24 | 0 | 0 | 0.8661 | 0.9925 |
| long/remaining4 | 49 | 46 | 49 | 0 | 0 | 0.8006 | 0.9897 |
| long/remaining3 | 49 | 21 | 31 | 0 | 0 | 0.4349 | 0.6189 |
| long/remaining2 | 49 | 40 | 33 | 3 | 6 | 0.4952 | 0.5983 |
| long/remaining1 | 49 | 13 | 4 | 36 | 45 | 0.2392 | 0.0881 |
| early_stop | 21 | 4 | 0 | 17 | 21 | 0.1839 | 0.0301 |
| wrong_digit | 26 | 7 | 0 | 0 | 0 | 0.2735 | 0.0692 |
| turn | 128 | 128 | 128 | 128 | 128 | 0.9710 | 1.0000 |

The turn itself is easy after a complete gold prefix on this panel. The model frequently behaves as though the answer is already complete one digit too early. The selector was wrong on 36/47 first failures. On 11/47 it was correct but the vocabulary still missed, including four early turns. The errors implicate both stages. These observations cannot identify whether particular selector errors caused the vocabulary failures. The training audit found no three-digit or longer foundation action returns. Explicit positions have helped [synthetic addition](https://arxiv.org/abs/2405.17399), a different task from reading an executed integer. Test broader visible-context supervision before adding a length head.

**Measurement correction.** Row 357 used softmax over a matrix of positions in the supplementary probe. Discard those confidence values. Row 365 normalized each row over its last axis, checked unit mass and reproduced free responses and ranks. Only corrected probabilities appear here. Both measurements were charged. The affected statistic has no training or promotion role.

**Context.** Row 366 kept operands, execution, value, metadata and clock fixed while exposing the arithmetic in the prompt. Verified exact fell to 76/128, with 76/79 short and 0/49 long. Five losses, no gains, paired root interval −8.59 to 0.00 points. Autonomous calls occurred 128/128 times but only four executions were supported and three also produced exact terminated replies. This isolates excellent short-result readout from far weaker program construction.

### Routing interventions on the parent

On the same displays the subtraction wording was paraphrased and a suffix asked the model to ignore a word. Each row contains 128 direct requests and 128 calculations drawn from 64 roots. Substituting a familiar operation word for a neutral word changed every routing decision. A future five-keyword label rule does not describe today's model.

| Ignored word | Direct calls | Required calls | Clean direct | Supported joint |
| --- | --- | --- | --- | --- |
| table | 0 | 0 | 59 | 0 |
| times | 0 | 0 | 66 | 0 |
| minus | 128 | 128 | 0 | 63 |
| plus | 128 | 128 | 0 | 64 |

Prepending a different key with the same value left 127/128 clean retrievals. An earlier, superseded entry for the same key left 105/128. Both gave 64/128 supported joint answers and 128/128 verified replies. The missing-key request scored 0/64 despite making no calls. These perturbations change surface form and context length. [HANS](https://aclanthology.org/P19-1334/) motivates counterexamples to superficial rules in language inference. Here the task is a routing decision.

The [prospective practice data](DATA.md#prospective-practice) allowed a separate out-of-template test on row 371. Rebuilt the manifest before scoring 3,552 presentations on 336 development roots. The other 384 development roots remain unscored. Each choice root has two matched decisions per action type. Of 240 pairs **zero** got both routing decisions right. The 120-root bootstrap is constant zero. Full vocabulary, Standard, frozen parent.

| Group | Required | Called | Supported autonomous | Joint | Supported with marker | Verified exact |
| --- | --- | --- | --- | --- | --- | --- |
| choice/all | 240 | 47 | 4 | 4 | 12 | 240 |
| visible/width1 | 96 | 48 | 25 | 25 | 36 | 96 |
| visible/width2 | 96 | 48 | 33 | 33 | 48 | 96 |
| visible/width3 | 96 | 48 | 27 | 14 | 37 | 69 |
| visible/width4 | 96 | 48 | 34 | 0 | 48 | 0 |
| order/steps1 | 240 | 0 | 0 | 0 | 36 | 215 |
| order/steps2 | 240 | 160 | 0 | 0 | 0 | 158 |

On 240 choice retrievals, 48 false calls and 140 clean replies. These routing failures occur before the arithmetic engine runs. Conversely the 34 supported four-digit calculations with no joint successes show a separate serialization failure. These probes are exploratory, with one model and dependent variants. They do not alter the registered decision.

### Additional depth on the same parent

Row 364 used 192 matched intermediate development roots, 1,422 presentations per depth and 84 documents. Timing below is for document scoring and decoding within the same managed session. Cache warm-up and execution order may affect it.

| Invocations | Pooled BPB | Python BPB | Echo /16 | Both /16 | Supported /352 | Joint /352 | Docs s | Decode s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.47723 | 1.33164 | 9 | 8 | 67 | 56 | 9.33 | 40.61 |
| 2 | 1.47347 | 1.32549 | 9 | 8 | 67 | 56 | 11.12 | 46.53 |
| 3 | 1.47321 | 1.32516 | 9 | 8 | 67 | 60 | 13.29 | 52.76 |

Fast to Standard improved mean document BPB by 0.00345 (paired change −0.00416 to −0.00276). Across 656 autonomous presentations there were seven corrections and seven regressions, and 15 corrections with no losses on 368 verified presentations. Standard to Deep yielded eight autonomous corrections and one regression, six verified corrections and no verified losses. The latter mean document BPB change was −0.00016 (−0.00039 to +0.00005). All four additional supported joint hits came from **one** already correctly computed problem repeated under four clocks. No demonstrated broad computational gain. The first-pass writer has no later revision step. Results from [large recurrent-depth pretraining](https://arxiv.org/abs/2502.05171) cannot supply that missing evidence here.

### Conditional pointer screen

After the failed comparison, rows 369–370 tested an isolated [position-selection prototype](EVALUATION.md#literal-pointer-diagnostic) inspired by [Pointer Networks](https://arxiv.org/abs/1506.03134). No optimized weights. Its 74,240 parameters were a seeded 24,576-weight key projection and zero-initialized role and slot terms of 49,152 and 512 weights. At initialization, 256/256 familiar proposals retained exact native scores. The role and slot gradient norms were 6.018 and 0.217. Key gradient was zero as expected. FP32 parameter and two-moment storage would cost 0.85 MiB. The isolated two-literal eager increment measured 0.244 ms per marker. No full training speed estimate follows.

Cross-display gradient alignment on the same facts looked promising (writer −0.796, pointer +0.759). A harder check compared directions on different facts. Each of 64 test roots was averaged over both displays and a fixed bank of 64 subtraction-only practice contrasts, then bootstrapped over test roots.

| Condition | Writer | Pointer | Pointer minus writer | 95% interval |
| --- | --- | --- | --- | --- |
| familiar | 0.02323 | 0.01303 | -0.01021 | -0.01810, -0.00290 |
| names | 0.00631 | -0.00032 | -0.00663 | -0.00974, -0.00366 |
| range | 0.02499 | 0.01305 | -0.01194 | -0.01899, -0.00512 |
| wording | 0.01644 | 0.00789 | -0.00855 | -0.01311, -0.00375 |

No condition passed the transfer screen. This rules out taking the within-fact advantage alone as justification for training this initialization. It does not test a trained pointer. In 256 cached versus full-prefix checks, literal states matched. Maximum relative marker and writer differences were 0.00473 and 0.00145, maximum absolute writer-logit difference 0.1027, and zero decoded tapes changed. Preserve the production architecture.

### Optimization and cost

| Arm | Charged s | Natural/s charged | Natural/s sync | Event s/update sync | Saves s | Health s | MLX peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | 3537.902 | 3260.219 | 3330.123 | 0.703 | 10.437 | 11.436 | 2.411 |
| paired | 3536.446 | 3261.562 | 3331.599 | 0.702 | 10.306 | 11.504 | 2.411 |

Both rates divide the 11,534,336 natural labels by time across **both** streams. Neither throughput investigation threshold tripped. The first application, two roughly 20-minute rolls and final boundary were published at updates 25,176, 26,222, 27,269 and 28,247. Both inherited the validation clock and recorded two health reviews, first at 25,360 and again at 26,949 (A) or 26,950 (B). The last two verified generations remain independently recoverable, with an immutable pin at the endpoint. End-of-arm observations showed AC power, no thermal warning and 211.56 MiB swap used on both. MLX peak is allocator telemetry, not total unified memory pressure.

| Arm | Stream | Clipped / steps | Median norm | Median multiplier | Preparation s | Forward + backward s | Reduction s | Optimizer s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | text | 2554/2816 | 1.172 | 0.853 | 3.47 | 2492.16 | 39.93 | 746.47 |
| control | event | 197/256 | 2.405 | 0.416 | 1.62 | 107.98 | 3.36 | 68.08 |
| paired | text | 2552/2816 | 1.175 | 0.851 | 3.46 | 2491.01 | 39.64 | 746.49 |
| paired | event | 197/256 | 2.606 | 0.384 | 1.77 | 107.86 | 3.37 | 68.07 |

Per-label NLL in nats. First and last quarters comprise 704 natural updates or 64 event updates each. Diagnostics overlap and must not be added.

| Training term | A early / late | B early / late | A overall | B overall |
| --- | --- | --- | --- | --- |
| natural | 3.6561 / 3.6595 | 3.6565 / 3.6600 | 3.6456 | 3.6458 |
| assistant | 0.1469 / 0.2220 | 0.1292 / 0.1698 | 0.1984 | 0.1717 |
| direct | 0.0261 / 0.0787 | 0.0318 / 0.0603 | 0.0740 | 0.0644 |
| fields | 0.4860 / 0.3630 | 0.3940 / 0.3822 | 0.4123 | 0.3936 |
| left | 0.9359 / 0.7174 | 0.7505 / 0.7454 | 0.7865 | 0.7466 |
| marker | 0.0042 / 0.0033 | 0.0053 / 0.0008 | 0.0215 | 0.0021 |
| opcode | 0.0380 / 0.0078 | 0.0378 / 0.0188 | 0.0375 | 0.0404 |
| places | 0.2137 / 0.2314 | 0.2032 / 0.1846 | 0.2246 | 0.2221 |
| returned | 0.2725 / 0.3717 | 0.2309 / 0.2841 | 0.3273 | 0.2840 |
| right | 0.9322 / 0.7191 | 0.7499 / 0.7455 | 0.7879 | 0.7468 |
| routing | 0.0249 / 0.1521 | 0.0607 / 0.0416 | 0.1170 | 0.0699 |
| termination | 0.1268 / 0.2112 | 0.1109 / 0.0892 | 0.1611 | 0.1126 |

Median component gradient norms and actual endpoint displacement relative to each parent tensor group's L2 norm. Zero medians can reflect inactivity on many batches. Endpoint movement is a net vector change across both streams.

| Group | A text | B text | A event | B event | A change % | B change % |
| --- | --- | --- | --- | --- | --- | --- |
| bridge | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14.027 | 13.712 |
| clock | 0.0008 | 0.0008 | 0.0011 | 0.0010 | 23.374 | 23.131 |
| embedding | 1.0011 | 0.9992 | 0.7631 | 0.6392 | 43.236 | 43.178 |
| final_norm | 0.0870 | 0.0881 | 0.0420 | 0.0383 | 4.528 | 4.635 |
| message | 0.0158 | 0.0157 | 0.0099 | 0.0054 | 17.900 | 17.665 |
| outer | 0.5803 | 0.5797 | 0.7921 | 0.8393 | 70.278 | 70.289 |
| reader | 0.0000 | 0.0000 | 0.2854 | 0.2659 | 21.964 | 21.780 |
| shared | 0.0798 | 0.0795 | 0.3036 | 0.2410 | 68.930 | 69.131 |
| writer | 0.0000 | 0.0000 | 0.8500 | 0.7653 | 5.155 | 7.108 |

The first update was ordinary text. All three auxiliary gradients were zero. Relative movement still measured 0.03340% reader, 0.03035% writer and 0.00745% bridge. The stored [Adam](https://arxiv.org/abs/1412.6980) moments under the actual implementation (β₁ 0.9, β₂ 0.95, no bias correction or decay for this group) predicted that movement to below 4.2 × 10⁻⁹ RMS in each group. Both first covers agreed. One step cannot apportion total movement between streams or establish damage. Leave clipping and optimizer settings unchanged.

### Study receipts

| Ledger | Job | Git | Seconds | SHA-256 of result |
| --- | --- | --- | --- | --- |
| 356 | prepare | 9f12b4b | 11.920 | `8b9ad8ddfc6e28114fe69399f702c336adf876daa29f63a09895d24070f4776e` |
| 357 | echo | 9f12b4b | 11.364 | `69901ae87d7158c90403a4a52692ed44430db71709e21578054e5d73e5477e19` |
| 358 | control | 9f12b4b | 3537.902 | `7dbdc8530b77738baae81a748cebe9563a58784edbc91347199b8c77b90ac371` |
| 359 | paired | 9f12b4b | 3536.446 | `fd54a12529887b9ce3b87f4996212b772533cf8ed7e75c04daa59fd43c5eba71` |
| 360 | science-control | 9f12b4b | 221.955 | `d85798d68fdcc507b3660493a459a65d70bdf549a31732d3110c87f1036e80ea` |
| 361 | binding-control | 9f12b4b | 159.460 | `cff0add4c641e6e3ca26e3bf32de4c997c7085c0d23278197dfa5200602889be` |
| 362 | science-paired | 9f12b4b | 229.709 | `1d81394d1fd15be846d54ac6ea94ab1a99f70910ef5b386b7ce957cde2e89427` |
| 363 | binding-paired | 9f12b4b | 160.603 | `0e731c323a518a4570708797df4e0e08c817ba8b0309bcc48f52250e5d2b4b15` |
| 364 | depth | 9f12b4b | 178.107 | `3d27c7736d076f23893671d7418724ddec4281a2e6905fbb25b8aa3df33bf91e` |
| 365 | confidence | 09aa6e3 | 11.515 | `809f251db0064af539e6a15476fddae6d318e6e88497ff91c9e2cd79a8512c7a` |
| 366 | context | 09aa6e3 | 74.047 | `a77da92a0b6075d88268b83652d018c1d552ec7315dbf13acbe13f0474c928f6` |
| 367 | compare | 09aa6e3 | 8.609 | `5bdb8b6eca99d410cd1220dd4c1cb6e85100c82945f3a17751d7a148e444ddf8` |
| 368 | audit | 09aa6e3 | 21.219 | `92504a021323ad5abf5e238aa936b7d6183108412f3073aaf758ef6f87fa0c8e` |
| 369 | pointer | dac9fac | 6.716 | `38c10ea68f001903056597bd75e222258e038f894aaab381850ff56c47d79ba8` |
| 370 | geometry | f059d8a | 16.856 | `0b6ab31cf94990444995e99e44e9db76e6b1016cc1f0791397688c3077651348` |
| 371 | practice | f1da428 | 122.584 | `b2f3ed43e88eed11947b6d11e127137371b8c0f695952eb588dd30462d4d9749` |

The two training results above identify the endpoints. Supplementary report containers also include measured margins or other supporting evidence. The production head remains the [original foundation pin](#first-foundation-review-boundary).

| Checkpoint | Model digest | Optimizer digest |
| --- | --- | --- |
| Parent | `b92374c376c84b0ba5f8bcce913de7ce8a41a09fcdbc0ca41a25ef3cc9fc1448` | `0d1c93c9496842ebd5da5e4fb0e908375ab906210b5aeaec9abc3ae83103cabc` |
| A | `21d388a6cffb6c3d124576f68e57539a2283ec4c2444388190a18a6493de9375` | `c64726c8a3cd184783ddfd602040e720550c22292d741a8462ec3864a4a748d1` |
| B | `923768f1244d19f7922534f485ef4041f08aacaff0d90a1edc083962bdba95cf` | `22f8f3168db108201ac5dabd4c456d4847cd2944ea0ef1800449d92130a3a4fd` |

The ordered natural input digest was `8755134a8348a07d3089b8223efb39cb8bbb1c0a4eae80c2656b275febe61d15` and schedule digest `8953a197d782141395d1fe30dffa4d42665e20ab17dff7eb5fc37f8f37abfaa4`. Order and per-step work were verified from the journals. Independent science and binding processes reproduced each endpoint's optimizer, counters, next work and loss. Window receipt-set digest `598a0b2c6a36587de19f9644119d7a12dc14adb0cbe4fdd74dfd50302349e3e2`. See [local replay](OPERATIONS.md#matched-foundation-window). No failed ledger attempts, recoveries, extra optimizer applications or change to production.

## Semantic routing result

**December 15, 2026 · No-go.** After replacing half the action practice, the model distinguished some matched requests but usually called on both. **None of the 29 correctly routed pairs included a supported computation with an exact terminated reply.** The original production model remains at 25,175.

### Held-out choice

We compared one isolated successor of `foundation-band` with archived control A at update 28,247 using the same Standard native greedy decoder. See the [preregistered decision](EVALUATION.md#semantic-routing-test) and [actual treatment](DATA.md#routing-practice-at-28247). Each of 120 previously unscored fact sets provides two clause orders, with a retrieval and a computation per order. A pair counts as separated if only the computation requests a call. Clean retrieval requires an exact terminated reply without a call. Joint requires the call, a supported program, the correct value and an exact terminated reply together. Each primary interval resamples 120 **roots** 2,000 times, retaining both orders and both checkpoints. Changes are percentage points. Up means a higher count, including for errors.

| Held-out measure /240 | Control A | Routing | Change in points [95%] | Roots up / down / tied |
| --- | --- | --- | --- | --- |
| Separated | 0 | 29 | +12.08 [+7.50, +17.92] | 20 / 0 / 100 |
| Required call | 41 | 228 | +77.92 [+71.25, +84.17] | 100 / 0 / 20 |
| False call | 46 | 199 | +63.75 [+55.42, +71.67] | 82 / 0 / 38 |
| Clean direct reply | 104 | 22 | -34.17 [-42.92, -25.83] | 5 / 56 / 59 |
| Supported joint | 19 | 20 | +0.42 [-1.67, +3.33] | 3 / 3 / 114 |

The gain of 29 pairs exceeded the required 24 with a positive lower bound. Nine roots passed both orders and eleven passed one. Joint gains occurred on three roots, but +1 net fell short of +4 and its interval includes zero. Clean retrieval and false calls both failed retention. Of 240 pairs, A called on both members 41 times, neither 194 and the wrong member alone five times. The candidate called on both 199 times, neither 12 and the wrong member alone zero times.

Each block of rows below partitions those same cases by wording or by operation. Entries go from A to routing. Only addition and subtraction appeared in the new practice.

| Subset | Pairs | Separated | Required calls | False calls | Clean direct | Marker supported | Supported joint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arithmetic cue | 120 | 0 → 16 | 41 → 111 | 46 → 95 | 35 → 11 | 24 → 20 | 19 → 20 |
| Paraphrase | 120 | 0 → 13 | 0 → 117 | 0 → 104 | 69 → 11 | 8 → 0 | 0 → 0 |
| Addition | 48 | 0 → 3 | 17 → 47 | 22 → 44 | 15 → 2 | 26 → 14 | 13 → 14 |
| Subtraction | 48 | 0 → 0 | 24 → 47 | 24 → 47 | 11 → 1 | 6 → 6 | 6 → 6 |
| Multiplication | 48 | 0 → 9 | 0 → 44 | 0 → 35 | 27 → 10 | 0 → 0 | 0 → 0 |
| Minimum | 48 | 0 → 8 | 0 → 46 | 0 → 38 | 20 → 2 | 0 → 0 | 0 → 0 |
| Maximum | 48 | 0 → 9 | 0 → 44 | 0 → 35 | 31 → 7 | 0 → 0 | 0 → 0 |

**Where the gains went.** Operations outside practice account for 26 of 29 separations and zero supported programs even with a supplied marker. Both models answered 240/240 when given verified returns. The autonomous calls on required requests all executed successfully (41 and 228), but only 19 and 20 had supported, correct programs. For every invoked case the autonomous and supplied-marker program and reply digests agreed. The candidate already invoked all 20 successful supplied-marker cases. A missed 13 of its 32. All 20 belonged to pairs where it also called on the direct request. A perfect call decision alone would still leave 220 failed computations on this panel with this writer.

**Exploratory check of the first decision.** For the same facts and words, subtract the largest competing vocabulary logit from the call logit. Count a ranking success when this margin is strictly larger for the computation. A correct ordering need not produce different greedy actions. [Receipt replay](OPERATIONS.md#routing-receipt-replay) uses recorded logits and decisions without changing any threshold.

| Requested tasks in display order | Higher margin for computation /120 | Median direct margin | Median computation margin |
| --- | --- | --- | --- |
| Computation listed first | 66 → 112 | −8.41 → +2.27 | −8.50 → +2.81 |
| Retrieval listed first | 39 → 99 | −8.17 → +2.44 | −8.46 → +3.08 |

Both orders ranked correctly on **20 → 94/120** roots. This is evidence of relative sensitivity to the instruction alongside a large shift toward calling in both conditions. It does not establish semantic understanding or identify the cause of the shift. Neither model solved both tasks on a single pair (0/240 each). No threshold was fitted.

### Retention after routing practice

The original science review includes 768 roots, 5,689 presentations and 168 documents. The ten foundation checks still passed, with copying 64 → 64, verified echo 50 → 47 and both genuine and changed echo exact 46 → 46, each of 64. In visible contexts with verified returns, both decoded all 1,288 one- to three-digit answers. Four or more digits fell from 21/120 to 4/120. The perfect short choice readout does not generalize to long results.

| Standard development measure | A | Routing |
| --- | ---: | ---: |
| Required calls /1,408 | 695 | 1,400 |
| False calls /1,216 | 0 | 1,104 |
| Clean direct /1,216 | 546 | 96 |
| False calls on direct temporal controls /256 | 0 | 252 |
| Matched actions /64 | 43 | 13 |
| Supported joint /1,408 | 247 | 279 |
| Pooled bits per byte | 1.48646 | 1.48733 |
| Python bits per byte | 1.35780 | 1.36256 |

All 247 supported successes persisted. The 32 additions came entirely from record tasks. Raw joint counts of 266 and 299 include 19 and 20 accidental matches. Complete edits, register compositions, integrated roots and true clock transitions remained zero of 64 each. Relative pooled BPB changed by +0.059% versus A and +0.143% versus the parent. Python changed by +0.350% versus A and **+2.123% versus the parent**, failing the 2% rule. Eighteen of 24 Python groups worsened versus the parent. The paired equal-group mean difference was +0.03259 BPB [0.00894, 0.05697]. The registered ratio uses pooled bytes.

Binding used the same 64 underlying roots across variants, two display orders and two query directions. Last two columns count supported executions with the marker supplied. Other columns use autonomous replies.

| Binding variant | Required calls /256 | False calls /256 | Clean /256 | Joint /256 | Forward /128 | Reverse /128 |
| --- | --- | --- | --- | --- | --- | --- |
| familiar | 256 → 256 | 0 → 16 | 254 → 234 | 133 → 128 | 15 → 0 | 118 → 128 |
| names | 256 → 256 | 0 → 227 | 210 → 22 | 128 → 128 | 0 → 0 | 128 → 128 |
| range | 256 → 256 | 0 → 10 | 251 → 233 | 126 → 128 | 11 → 0 | 115 → 128 |
| wording | 0 → 256 | 256 → 256 | 0 → 0 | 0 → 128 | 0 → 0 | 0 → 128 |
| distractor | 256 → 256 | 0 → 23 | 255 → 220 | 41 → 44 | 41 → 44 | 0 → 0 |

On familiar roots both writers supported all four orderings on 0/64. The candidate eliminated duplicates (26 → 0) but always used reverse display order. Paired forward change was −11.72 points [−18.75, −5.47], reverse +7.81 [+3.91, +12.50] and autonomous joint −1.95 [−4.69, +1.17]. Familiar direct, false-call and forward retention all failed. With unfamiliar names the candidate made 227 false calls, versus 16 with familiar names on the same facts. These results rule out adopting the treatment under the registered criteria.

### Routing cost and custody

After update 25,176 the model and optimizer tensor hashes matched A. Losses matched up to the first intervention at 25,180. All 3,072 schedule entries reconciled, including 2,816 identical text batches. No recovery, replay, or additional optimizer step. Peak MLX allocation was 2.41 GiB. Three fresh evaluation processes restored the endpoint with the same next-work probe. The retained rolls are 28,245 and 28,247. The separate immutable endpoint contains 106,000,384 cumulative natural targets and 2,352 event batches.

| Training measure | A | Routing |
| --- | ---: | ---: |
| Charged seconds | 3,537.90 | 3,629.38 |
| Natural targets per charged second | 3,260.22 | 3,178.05 |
| Natural targets per synchronized second | 3,330.12 | 3,252.65 |
| Text / event steps clipped | 2,554 / 197 | 2,552 / 211 |
| Median global norm on events | 2.405 | 5.402 |
| Natural / assistant NLL per label | 3.6456 / 0.1984 | 3.6460 / 0.2542 |
| Routing / positive marker NLL | 0.1170 / 0.0215 | 0.5426 / 0.7529 |
| Field / returned-answer NLL | 0.4123 / 0.3273 | 0.6707 / 0.2768 |

Event losses describe different supervision. They cannot establish transfer. Median event clipping multiplier was 0.185 in the new arm. The second small periodic review at 26,931 already showed 8/18 false calls and 5/23 supported joint successes versus 0 and 5 on A at 26,949.

Training spanned 13:18:21–15:44:43 UTC including system sleep. The active clock excludes sleep. The fifth 384-step block fell to 92.88% of A's overall synchronized rate. Four delayed steps accounted for 14.22 s of the 33.64 s excess over the matching block, spanning both text and events. The last three blocks reached 97.42%, 96.16% and 95.38%. No sustained stop condition or resource violation. Sampled swap rose from 212 to 1,158 MiB and ended training at 1,038 MiB. Sleep and power changes limit performance attribution.

All seven single-use operations used [`6e23eb3`](https://github.com/lukifer23/Cahokia-98M-MLX/tree/6e23eb3bf9519f1d2830b92127eea72f03a9ada8). Parent `f64a5434620e11fea73cc9c23779ea96e1134477c3d400f37c635c12ff06e9ec`, control `7dbdc8530b77738baae81a748cebe9563a58784edbc91347199b8c77b90ac371`. The routing result below is the endpoint checkpoint identity.

| Row | Operation | Charged s | Result SHA-256 |
| --- | --- | --- | --- |
| 372 | prepare-routing | 10.958 | `a134fda0036eed652c2c912f4c12b65c05007c276d19ecac4861bb8139df3365` |
| 373 | routing | 3629.377 | `7c25ab1a3396faa5d6723f19aa7b162f36bacc81dcb8b26225d8ed81fa13ca08` |
| 374 | science-routing | 239.351 | `801bc4a867f2da0a506f1d9e13353d11e77acefd437434a24f51367d4551a185` |
| 375 | binding-routing | 200.282 | `e19458ccded4b461b5032c06f61b5ddded1ac62036dc0907fa3df29bca2401d7` |
| 376 | choice-control | 36.676 | `eecb61987a208b4ee18b883ce39157a7656f39ed8f27b60a6e295bbec19bde28` |
| 377 | choice-routing | 39.558 | `3ce0f96fca20badf714b92b7b7966a6867911f00bda0f60ce684af4e6d865d7c` |
| 378 | report-routing | 7.588 | `2c0542ab7a5c70fe905d874f6c6eb73f6d563f0e58ebe511a0b498ab3ad16bfc` |

Single-ledger cost was **4,163.789 seconds**, including 534.413 outside training. Review use was 545.890 of 1,800 seconds including the 11.478 seconds of health work already charged within training. [Remaining resources and next decision](PROGRESS.md#semantic-routing-study). This was a single-seed follow-up selected after observing control A. The intervals reflect test-root variation only. No sealed test, change in curriculum stage or production adoption.

## Choice fit and transfer result

**December 15, 2026.** The routing model learned part of the practiced task and transferred that skill to fresh two-record examples. It still chose operands by position. Changing only the directive verbs mainly damaged call selection. Adding an irrelevant record left call separation nearly unchanged but eliminated every supported calculation. Keep the original production head.

### Same facts, two requests

We compared archived control A and the routing successor at update 28,247 under the [prospective protocol](EVALUATION.md#choice-fit-and-transfer). Each pair asks for retrieval and calculation separately on the same facts and words. Each root has two such pairs with opposite clause orders. The 128 practiced roots were in the routing model's training stream. The remaining conditions use the same 64 fresh roots. [Sampling and exclusions](DATA.md#choice-fit-panel).

All arrows go from A to routing. **Separated** requires a call only on the calculation. **Clean retrieval** requires an exact terminated direct answer without a call. **Marker supported** tests the writer with the marker supplied. **Joint** requires a self-initiated call, supported program, correct execution and exact terminated answer. **Both served** requires clean retrieval and joint success on the same pair.

| Input | Pairs | Separated | False calls | Clean retrieval | Marker supported | Joint | Both served |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Practiced | 256 | 1 → 153 | 118 → 103 | 85 → 81 | 145 → 186 | 72 → 186 | 1 → 50 |
| Fresh | 128 | 2 → 73 | 61 → 55 | 35 → 41 | 73 → 95 | 45 → 95 | 2 → 29 |
| Rename | 128 | 0 → 72 | 64 → 56 | 35 → 38 | 67 → 94 | 44 → 94 | 0 → 26 |
| Rephrase directives | 128 | 2 → 20 | 61 → 108 | 34 → 7 | 77 → 95 | 44 → 95 | 2 → 5 |
| Append record | 128 | 2 → 74 | 62 → 54 | 29 → 25 | 0 → 0 | 0 → 0 | 0 → 0 |

A made 110/256 required calls on the practiced set and 61, 60, 60 and 58 of 128 on the four fresh conditions in table order. Routing made every required call. On the fresh two-record set, 73 pairs passed routing, 43 of those also passed joint computation, and 29 passed both tasks. The latter gain over A occurred on 17 roots with two regressions and 45 ties.

The next table counts **roots** that succeed in both clause orders. Ranking requires the marker margin over the best alternative token to be higher on the calculation. The final column instead estimates the change in **pair-level** success on both tasks, in percentage points. All intervals use 2,000 whole-root bootstrap draws.

| Input | Roots | Ranked in both | Separated in both | Served in both | Δ both served per pair [95%] |
| --- | --- | --- | --- | --- | --- |
| Practiced | 128 | 19 → 124 | 0 → 74 | 0 → 21 | +19.1 [+12.9, +26.2] |
| Fresh | 64 | 11 → 64 | 0 → 34 | 0 → 12 | +21.1 [+11.7, +31.3] |
| Rename | 64 | 9 → 64 | 0 → 32 | 0 → 9 | +20.3 [+11.7, +29.7] |
| Rephrase directives | 64 | 13 → 51 | 0 → 8 | 0 → 2 | +2.3 [−2.3, +7.8] |
| Append record | 64 | 13 → 64 | 0 → 35 | 0 → 0 | 0.0 [0.0, 0.0] |

Fit was incomplete even on practiced examples. The fresh gain was similar, contrary to a simple account based on memorizing individual questions. On fresh roots the model ranked both orders correctly 64/64 but separated both on 34/64 and served both tasks in both orders on 12/64. That leaves substantial uncertainty about broader instruction following. These short two-record contrasts differ from the [earlier five-operation test](#held-out-choice), where neither model served both tasks on any pair. The earlier no-go stands.

### What changed the behavior

Within the routing checkpoint, each row is variant minus the same fresh roots in percentage points [paired 95% interval].

| Change | Δ separated | Δ joint | Δ both served |
| --- | --- | --- | --- |
| Rename | −0.8 [−3.9, +2.3] | −0.8 [−2.3, 0.0] | −2.3 [−7.8, +3.9] |
| Rephrase directives | −41.4 [−53.9, −29.7] | 0.0 [0.0, 0.0] | −18.8 [−28.1, −10.2] |
| Append record | +0.8 [−1.6, +3.9] | −74.2 [−84.4, −64.1] | −22.7 [−32.8, −13.3] |

- **Names.** Small differences on this panel, with the interval for both tasks spanning zero. The [separate binding test](#retention-after-routing-practice) showed a larger name effect in a different template. Neither result establishes name invariance generally.
- **Directive wording.** Changing only the verbs shifted the median direct call margin from −0.87 to +5.63. False calls rose from 55 to 108/128. Clean retrieval fell from 41 to 7. Supported computation stayed at 95/128. Separation declined on 31 roots and improved on none.
- **Third record.** The distractor was appended, so neither correct address moved. The routing model selected the right opcode 126/128 times, yet got the right-hand address wrong 128/128 times. Both models lost every supported calculation. A had one accidental value match, excluded from the joint count. Unchanged outcomes give constant bootstrap samples and do not establish population equivalence.

**Operation and cue splits.** On fresh examples, routing separated 16/64 addition and 57/64 subtraction pairs. All 64 additions had supported exact calculations. Subtraction succeeded on 31/32 reverse requests and 0/32 forward requests. Only 14 addition and 15 subtraction pairs passed both tasks. With familiar arithmetic keywords the model separated 25/64 pairs and served 7. Without them it separated 48/64 and served 22. These strata describe the same 64 roots.

### Program and answer audit

In a post hoc [CPU replay](OPERATIONS.md#choice-fit-replay), we matched each recorded marker program digest to a unique single-instruction tape with that opcode and legal literal positions. We checked its fields, evaluated the arithmetic independently and compared the resulting digit sequence and turn stop to the recorded output digest. No new model calls, changes to decoding or answer substitutions.

- Across all **640** two-record calculations the routing writer chose the second record as its left operand and the first as its right. With the third record appended it chose the second and third on **128/128**. A also chose the third record on the right every time. The left address in A was first, second or third in 81, 34 and 13 cases respectively.
- The routing model emitted the actual program value and terminated on **768/768**, including 298 incorrect computations. A did so on **768/768** marker-supplied cases, including 405 incorrect computations. These small signed values give strong evidence for short-result readout under these conditions. They do not cover longer outputs.
- [Foundation actions](../../src/cahokia/iii/events.py) and [routing replacements](../../scripts/iii_route/practice.py) use two visible records. [Field loss](../../src/cahokia/iii/objectives.py) masks unavailable literal addresses. Three-record direct binding supplies no writer loss. Consequently the 4,704 fresh call examples per endpoint offered no competition from a third address. The repeated opening included broader programs. At inference [decoding](../../src/cahokia/compute/program.py) admits the third address when a third literal appears. A training coverage gap is plausible. Appending a record also changes context and length, so the mechanism is unresolved.

These are descriptive development results from two checkpoints of a single lineage. The practiced set includes repeated operand pairs. The three variants share roots, and the intervals do not correct for multiple comparisons. No final panel was opened. [Decision and next experiment](PROGRESS.md#choice-fit-study).

### Choice fit receipts

Source [`b8acb28`](https://github.com/lukifer23/Cahokia-98M-MLX/tree/b8acb285f263995a4540bcd6ca810406006ac559), Standard native greedy, two recurrent invocations, limit 16, M3 Pro, MLX 0.32.5. [Prior study](#routing-cost-and-custody) retained both endpoint inventories.

| Endpoint | Checkpoint SHA-256 |
| --- | --- |
| A | `7dbdc8530b77738baae81a748cebe9563a58784edbc91347199b8c77b90ac371` |
| Routing | `7c25ab1a3396faa5d6723f19aa7b162f36bacc81dcb8b26225d8ed81fa13ca08` |

| Ledger | Operation | Charged s | Result SHA-256 |
| --- | --- | --- | --- |
| 379 | prepare-fit | 10.861 | `b9ec1438682f9caa29bbd68bbd65a819c7a01f17187599707e2e19bb560a9c06` |
| 380 | fit-control | 81.273 | `d2dd308bc444405796794b5a856ff09d8b62cd96fb8bb1e4cfde94ff1c75f326` |
| 381 | fit-routing | 80.771 | `332bcde95424c469153f1d1d5d40d0262a8584882510320ad68c1c494b24abb4` |

Total charged **172.904 of 600 s**, including CPU preparation and the two fresh-process reviews of 2,304 presentations each. Both restored their exact next-work probes and passed post-inference model and optimizer checks. Peak MLX allocation was 1.20 GiB per process. Both completion readings showed 958.31 MiB swap and no thermal warning. No failed attempts, optimizer applications or broad-time charges.

## Three-record binding result

**December 15, 2026 · Reject the insertion treatment.** The writer changed its preferred addresses without learning to select both requested keys. Retain the original production pin at 25,175. This is a single paired continuation with one seed. The [decision rules](EVALUATION.md#three-record-binding-screen) and [data treatment](DATA.md#three-record-action-exposure) were frozen at `91427e4bd5611d897b053284b79bb3a753249ad3`. A is the preserved unmodified continuation. Both endpoints are at 28,247.

![Control and candidate literal address heatmaps and matched execution rates](../figures/iii-three-record.svg)

[Public aggregate](../figures/iii-three-record.json) · [Figure source](../../scripts/iii-display-figure.py) · [Regeneration and receipt checks](OPERATIONS.md#three-record-replay)

### Display permutations

Each of 64 fact sets contributes six displays with two subtraction directions, each paired with a direct question. Counts below use native Standard decoding. Differences are insertion minus A in percentage points with 95% intervals from 2,000 paired whole-root resamples. Shared observations within a fact set do not increase its weight. Resampling seeds include the metric name, so identical paired observations can have slightly different interval endpoints. Dashes denote measures without a registered interval.

| Outcome | A | Insertion | Change [95%] |
| --- | --- | --- | --- |
| Clean direct /768 | 761 | 758 | -0.39 [-2.21, 1.17] |
| False calls /768 | 0 | 0 | 0.00 [0.00, 0.00] |
| Required calls /768 | 768 | 768 | — |
| Valid executions /768 | 768 | 768 | — |
| Correct values /768 | 135 | 79 | — |
| Supported forward /384 | 129 | 0 | -33.59 [-35.16, -32.29] |
| Supported reverse /384 | 0 | 75 | 19.53 [16.67, 22.40] |
| Supported marker /768 | 129 | 75 | -7.03 [-8.85, -5.34] |
| Supported autonomous /768 | 129 | 75 | -7.03 [-8.72, -5.47] |
| Supported exact autonomous /768 | 129 | 75 | -7.03 [-8.85, -5.34] |
| Complete pairs /768 | 129 | 75 | -7.03 [-8.85, -5.47] |
| Both queries supported per display /384 | 0 | 0 | 0.00 [0.00, 0.00] |
| Query supported under all six displays /128 | 0 | 0 | 0.00 [0.00, 0.00] |
| All twelve supported /64 | 0 | 0 | 0.00 [0.00, 0.00] |
| Both tasks complete on all twelve /64 | 0 | 0 | 0.00 [0.00, 0.00] |

Both autonomous and supplied-marker execution gave the same direction counts and the same tapes on identical marker prefixes. Every calculation had the right subtraction opcode. Neither writer solved both query directions on **any** display. A always chose the third displayed value on the right. The candidate always chose the third on the left. One-based ordered choices were 2→3 (719) and 1→3 (49) for A, versus 3→1 (453) and 3→3 (315) for insertion. All 75 supported candidate successes requested 3→1. A constant distinct pair would match 128/768 reference programs on this balanced panel.

Complete pairs fell by **54** against a required gain of 24. One root improved, 41 regressed, 22 tied. The paired upper bound was below zero. Stable queries stayed at zero and the all-display gain was zero against a required four. Clean retrieval fell by three. Reverse performance improved at the expense of forward performance. The candidate failed the screen even though it kept the call counts.

**Exploratory replay.** Restricting to the 48 arithmetic pairs absent from the earlier familiar binding panel gave 96 → 55 complete pairs out of 576. The other 16 yielded 33 → 20 out of 192. Query reversal changed the tape on 31 → 105 of 384 displays. The output and turn digest matched the replayed program value on 768/768 for each model, including 633 and 689 incorrect values respectively. This short signed subtraction test isolates the operand failure. It does not establish reliable readout at other widths.

### Retained binding panel

Each row contains 64 matched roots with two display orders and two query directions. Arrows show A → insertion. Direction and duplicate counts use supplied markers. Clean retrieval, routing and supported joint success use autonomous requests. The final column supplies a verified reference result.

| Condition | Calls /256 | False /256 | Clean /256 | Forward /128 | Reverse /128 | Duplicates /256 | Joint /256 | Verified /256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| distractor | 256 → 256 | 0 → 0 | 255 → 250 | 41 → 0 | 0 → 26 | 0 → 105 | 41 → 26 | 256 → 256 |
| familiar | 256 → 256 | 0 → 0 | 254 → 254 | 15 → 0 | 118 → 0 | 26 → 256 | 133 → 0 | 256 → 256 |
| names | 256 → 256 | 0 → 0 | 210 → 224 | 0 → 0 | 128 → 0 | 0 → 256 | 128 → 0 | 256 → 256 |
| range | 256 → 256 | 0 → 0 | 251 → 254 | 11 → 0 | 115 → 0 | 28 → 256 | 126 → 0 | 256 → 256 |
| wording | 0 → 0 | 256 → 256 | 0 → 0 | 0 → 0 | 0 → 0 | 12 → 256 | 0 → 0 | 256 → 256 |

In the familiar condition both writers remained at 0/64 all-four supported roots. The candidate subtracted the first record from itself on all 256 cases and faithfully emitted every wrong result. For 62/64 roots it also retrieved both individual values under both displays. The familiar median correct-minus-strongest-legal-competitor logits for left/right addresses were -0.228/-0.191 forward and 0.261/0.232 reverse for A, versus 0.651/-0.639 forward and -0.651/0.639 reverse for insertion. One operand strongly missed whichever direction was requested.

### Standard science and language

| Autonomous measure | A | Insertion |
| --- | --- | --- |
| Required calls /1,408 | 695 | 704 |
| Valid executions /1,408 | 695 | 704 |
| Correct execution value /1,408 | 266 | 14 |
| Correct value and exact terminated reply /1,408 | 266 | 11 |
| Supported and exact /1,408 | 247 | 0 |
| Correct direct /1,216 | 546 | 513 |
| False calls /1,216 | 0 | 0 |
| Time false calls /256 | 0 | 0 |

All 14 correct candidate execution values were accidental agreements under the existing perturbation check. Eleven also had exact replies. Across the 1,408 required cases the candidate lost every supported joint success in action (65), edit (42), invariance (108) and records (32) with no gains elsewhere. The two earlier health observations at 25,351 and 26,873 had 0 and 6 supported joint successes out of 23. They did not predict endpoint retention.

| Primary roots /64 | A | Insertion | Gained | Lost |
| --- | --- | --- | --- | --- |
| actions | 43 | 43 | 0 | 0 |
| computation | 27 | 0 | 0 | 27 |
| copy | 64 | 64 | 0 | 0 |
| echo | 50 | 32 | 0 | 18 |
| edited | 0 | 0 | 0 | 0 |
| integrated | 0 | 0 | 0 | 0 |
| invariance | 39 | 11 | 0 | 28 |
| joint_edits | 0 | 0 | 0 | 0 |
| joint_registers | 0 | 0 | 0 | 0 |
| missing | 0 | 0 | 0 | 0 |
| registers | 0 | 0 | 0 | 0 |
| substitution | 46 | 31 | 0 | 15 |
| transition | 0 | 0 | 0 | 0 |

Both models passed all ten original foundation checks. These include supplied-return learning and copying. Passing them did not protect integrated performance. The decline in echo and substitution is also evidence against generalizing the short familiar readout result to the entire numerical pathway.

| BPB | Parent | A | Insertion | vs parent | vs A | Worse than A |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | 1.48521 | 1.48646 | 1.48899 | 0.25% | 0.17% | 96/168 |
| python | 1.33423 | 1.35780 | 1.36511 | 2.31% | 0.54% | 18/24 |
| educational | 1.34495 | 1.36845 | 1.36521 | 1.51% | -0.24% | 10/24 |
| encyclopedic | 1.59547 | 1.57418 | 1.57468 | -1.30% | 0.03% | 11/24 |
| math | 1.51310 | 1.49856 | 1.50102 | -0.80% | 0.16% | 16/24 |
| science | 1.51677 | 1.50315 | 1.50423 | -0.83% | 0.07% | 14/24 |
| records | 1.56667 | 1.56389 | 1.56572 | -0.06% | 0.12% | 11/24 |
| dialogue | 1.76288 | 1.73720 | 1.74134 | -1.22% | 0.24% | 16/24 |

The 2% ceiling failed for Python against the parent. Python worsened on 19/24 groups versus the parent with an unweighted mean change of +0.03795 BPB [0.01521, 0.06374]. Relative BPB limits use pooled bytes within each domain. A comparison against A alone would have missed this failure.

### Optimization and custody

| Training diagnostic | A | Insertion |
| --- | --- | --- |
| assistant NLL | 0.19840 | 0.18079 |
| routing NLL | 0.11695 | 0.06060 |
| fields NLL | 0.41232 | 0.55000 |
| opcode NLL | 0.03746 | 0.04177 |
| left NLL | 0.78646 | 1.03972 |
| right NLL | 0.78791 | 1.07677 |
| returned NLL | 0.32733 | 0.31720 |
| places NLL | 0.22459 | 0.21101 |
| Clipped event updates /256 | 197 | 206 |
| Median writer gradient norm | 0.8500 | 1.6660 |

The insertion treatment adds a legal competitor. The address losses use different choice sets. Lower assistant loss did not guarantee useful programs. Median global norm and clipping multiplier were 3.424 and 0.292 on events, 1.170 and 0.855 on text. Text clipped on 2,541/2,816 updates. These gradient and clipping statistics do not measure optimizer displacement.

The first model and optimizer digests matched A at 25,176, with identical losses before the first changed batch at 25,192. All 3,072 updates reconciled with the schedule. The original ledger attempt continued across system sleep. The training row charged 3624.119 active seconds, averaging **3182.66 charged** and **3251.26 synchronized** natural targets/s against A's 3,260.22 and 3,330.12. The first three 384-update blocks reached 93.9%, 93.7% and 93.7% of the reference. The last five reached 100.05% to 100.17% of the reference. Mean synchronized batch seconds were 1.1661 → 1.1944 for text, 0.7026 → 0.7232 for unchanged events and 0.7028 → 0.7151 for changed events. The early slowdown was not specific to the intervention. No throughput stop fired.

Peak MLX allocation was 2.41 GiB. Final training swap was 918.31 MiB with no reported thermal warning. Recovery rolls at 27,193 and 28,247 and the immutable endpoint verified. Three separate review processes restored the same model, optimizer and next-work probe. No extra updates or production changes.

| Identity | SHA-256 |
| --- | --- |
| Production parent | `f64a5434620e11fea73cc9c23779ea96e1134477c3d400f37c635c12ff06e9ec` |
| Archived control A | `7dbdc8530b77738baae81a748cebe9563a58784edbc91347199b8c77b90ac371` |
| Insertion run | `909c1a25d4628ff2198ae982878d566b1c43d5c9d07a0fe1f648b73fcbbf0c87` |
| Endpoint model tensors | `6a9a77434699208dc97492aed0c56d86717a968e4045de62441b04a1771e6b90` |
| Endpoint optimizer tensors | `c8ef269b6299234819f4a8813754f6525c86caaea794f1deb71b00b9e8398550` |
| Endpoint next-work probe | `5f33b2df41c0df3435e2dd1e0b9fc5f055e2b107533c8d3e51dd8878cf6cf0c8` |

| Ledger | Operation | Active seconds | Result SHA-256 |
| --- | --- | --- | --- |
| 382 | prepare-triple | 11.253 | `efad8bdda1391da6f6ed2b8ba01ad764b6890f94fd30f7697d5ad240c247451b` |
| 383 | triple | 3624.119 | `a2fd027b67bb2f02aee3b8155c7b4c97b22646dc28df2f8a7457f68c4efefa62` |
| 384 | science-triple | 244.895 | `b3a38b1067b89ab8a2a32913fa4122ce7e975516c5a480fc1b145528e63d72f3` |
| 385 | binding-triple | 148.290 | `8fab2cda7eb163edf01f300a158915bceb2e40e4ecef1ff6be39482c4569fc7b` |
| 386 | display-control | 72.786 | `b1c820d17b244470184c5a4fdf2edfbaae21ac873b0517e88c11d62250faaf5f` |
| 387 | display-triple | 67.956 | `628c0c544255b63c672ed4a2ecc620b51695809176312eea051ba6322a51e136` |
| 388 | report-triple | 9.126 | `15feedf2c8e4ec5026f15a55dc04e3b222b88674cc7d221af7a6bab2a31d8368` |

Total new charge 4178.423 seconds. The preparation and review ceiling used 566.279/1,800 seconds including 11.974 seconds of health evaluations already charged in training. Count those seconds only once. [Private evidence replay](OPERATIONS.md#three-record-replay) · [Decision and remaining budget](PROGRESS.md#three-record-study).

## Operand study cost

The [operand investigation](OPERAND.md) used one Apple M3 Pro with 18 GB unified memory. All ten decisions completed once, without a failed campaign attempt or broad update. The CPU seal is included in diagnostics and counts against the nested preparation balance. Auxiliary optimizer work used its own training category. No charge appears twice.

| Rows | Work | Active seconds |
|---|---|---:|
| 389 | CPU reconstruction, arithmetic and tokenizer seal | 29.040 |
| 390–392 | Frozen features, paired probes and pre-execution recurrence | 171.502 |
| 393 | Auxiliary seal and historical audits | 13.841 |
| 394 | Categorical, marker and prefix fits | 49.166 |
| 395 | Matched cached inference and interventions | 2,451.721 |
| 396 | Standard development retention | 421.761 |
| 397 | Wording-only seal | 8.272 |
| 398 | Matched categorical and prefix refits | 59.066 |
| **Total from unrounded ledger** | | **3,204.368** |

Diagnostic charges totaled 222.655/7,200 seconds, targeted training 108.232/10,800 and final assessment 2,873.482/3,600. The three studies together used 53.41 active minutes. Repeated native generation and retention took 89.7% of the total. No later inference was eligible after the wording decision. The ten rows brought cumulative III usage to 51,977.380 seconds out of 604,800. The ledger digest after row 398 is `693e05470e56809e7182d9914ffad5d40f72fac612d93f1fd06e481e585469f8`.

The highest reported MLX allocation was 1,840,977,968 bytes on row 398. Restored Metal jobs reported no thermal warning on completion, with endpoint swap readings from 894.31 down to 878.31 MiB. Each arm had 512 auxiliary steps. Including common extraction, scoring and verification, rows 394 and 398 processed roughly 2,999 and 1,664 training presentations per charged second respectively. These are end-to-end study costs and cannot predict backbone training speed. [Coverage and limitations](COVERAGE.md#operand-investigation) · [Full costs, custody and controls](OPERATIONS.md#operand-evidence-replay).
