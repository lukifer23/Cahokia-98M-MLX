# Cahokia III.2 · Training through 62,761

**The first slice closed at 05:33:02 UTC on December 18, 2026.** The Mac saved all 13,600 updates since migration. At 233,234,432 text targets, the model had seen 24.69% of the full plan. All 34 registered speed blocks cleared the investigation threshold. The fixed capability comparison remains at 283,398,144 targets.

[Training and recovery](../figures/iii-deliberation-segment.json) · [Device samples](../figures/iii-deliberation-segment-telemetry.json) · [Storage](../figures/iii-deliberation-segment-storage.json) · [Replay](OPERATIONS.md#reproducing-deliberation-milestones)

## What the worker applied

| Ledger | Updates | Text batches | Practice batches | Charged seconds | Saves |
| --- | ---: | ---: | ---: | ---: | ---: |
| 457 · Qualification | 128 | 115 | 13 | 181.987 | 2 |
| 458 · Sustained training | 13,472 | 12,125 | 1,347 | 15,813.130 | 15 |
| Total | 13,600 | 12,240 | 1,360 | 15,995.117 | 17 |

The 50,135,040 new text targets include the 471,040 used for qualification. Every natural batch matched the historical control's work at the same position. The 21,760 practice presentations include 19,052 supervised routing decisions and 2,708 supplied returns. The model received numerical supervision on 12,736 examples, including 1,108 five-digit, 1,058 six-digit and 20 seven-digit results. The verification counts digits at each place up to the reader's actual ten-place limit. These counts describe exposure. Long-number accuracy needs the evaluation.

The independent replay checked each application against its sealed work identity, cursor, decision, learning rate, clipping and previous journal entry. It recovered the [published observation](../figures/iii-deliberation-observation.json) at 53,767, its last saved generation and the exact first 11 block rates. Both tickets closed normally with no repeated applications. The last two generations were 62,663 and 62,761. No uncovered suffix, staged generation or incomplete publication remained. The next work was text index 31,063 at depth three, rate fraction 1, with a stored loss of 3.8529787063598633.

## Training speed

Each 400-update block includes 360 text batches and 40 practice batches. The numerator counts 1,474,560 text targets. The [reference](DELIBERATION_DATA.md) is 3,166.8931 targets/s. The investigation line is 3,008.55. Two consecutive blocks at or below 2,850.20 require a stop.

| Scope | Blocks | Low | Median | Latest | Cold text / practice | Investigate / slow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qualification and next ticket | 1 | 3,208.36 | 3,208.36 | 3,208.36 | 6 / 6 | 0 / 0 |
| Entirely inside row 458 | 33 | 3,150.61 | 3,201.32 | 3,255.59 | 0 / 0 | 0 / 0 |
| All | 34 | 3,150.61 | 3,202.69 | 3,255.59 | 6 / 6 | 0 / 0 |

The synchronized work took 15,592.479 seconds at **3,215.33 targets/s**. With all training charges included the rate was **3,134.40/s**. Seventeen saves took 82.545 seconds (0.52%), including 43.968 seconds inside publication. The two initial restorations took 2.821 seconds. Document scoring and decoding in eight periodic checks took 45.493 seconds. These internal timers do not partition the entire ledger. At the observed charged rate, the remaining 50,163,712 text targets would take approximately 4 h 27 min of training, before assessment.

### Same positions on the historical III.1 control

The previous table uses the recent pre-migration speed. This table uses the older 76,369 control over the same training positions. Include only positions where both executions were warm. The two models saw identical text and a different practice mixture. All entries after the pair count are mean milliseconds per update. Positive differences indicate longer execution in III.2.

| Stream and depth | Pairs | III.1 | III.2 | Change in preparation | Forward and backward | Reduction | Optimizer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text 1 | 3,058 | 1,020.3 | 1,035.4 | +0.1 | +10.5 | +4.3 | −0.6 |
| Text 2 | 6,117 | 1,170.4 | 1,192.4 | +0.2 | +16.5 | +4.7 | +0.1 |
| Text 3 | 3,056 | 1,322.6 | 1,348.9 | +0.2 | +19.3 | +5.0 | +1.5 |
| Practice 1 | 337 | 664.0 | 677.1 | +1.8 | +14.2 | +1.1 | −1.7 |
| Practice 2 | 676 | 722.0 | 734.3 | +1.6 | +14.0 | +1.1 | −1.9 |
| Practice 3 | 338 | 780.0 | 791.9 | +1.8 | +13.1 | +1.6 | −2.1 |

Across 13,582 warm pairs, synchronized time rose from 15,296.27 to 15,574.43 seconds (+1.82%). Text forward and backward work accounted for 191.93 extra seconds, followed by 57.08 seconds of text reduction. Preparation occurs outside the synchronized interval. Internal timers omit some bookkeeping and the table rounds each figure. The change is below the investigation level. Workload, system conditions and the combined model changes limit attribution to any one mechanism.

## What the gradients show

The global norm limit applied to 12,238/12,240 text and 1,024/1,360 practice updates. The largest 170 practice norms accounted for 88.96% of squared norm before clipping and 15.34% after it. This describes how clipping changes relative size. Optimizer history and update direction still matter. Across 43 sampled practice steps, median displacement relative to parameter norm was 0.002017 for the signed blend, 0.000809 for the selector convolution, 0.000506 for the old clock projection, 0.000471 for the reader output and 0.000260 for the writer matrix.

| Mixed practice batch containing | Updates | Clipped | Mean training loss | Mean squared norm before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| Integrated computation | 336 | 287 | 0.4183 | 140.50 | 0.914 |
| Reduction | 339 | 128 | 0.1236 | 39.24 | 0.441 |
| Other practice | 685 | 609 | 0.2665 | 67.15 | 0.951 |

The learned refinement received a nonzero gradient on every practice batch. Its median share of squared norm was 0.34% and its mean was 6.17%. Those two numbers describe very uneven activity. Each practice update mixes examples, so the group comparisons do not isolate a single task's effect. The scheduled checks saw 24/24 verified numbers on every visit, 14–16/23 supported exact computations and 0–4/18 unnecessary calls. They repeatedly sample the same small set. They cannot establish generalization or select a preferred checkpoint.

## Memory, power and disk

All 92 distinct archived training readings (seven on 457 and 85 on 458) matched the closed journal. All showed AC and none reported a thermal warning. The readings spanned 50–58% free memory, 775.06–799.06 MiB of swap and 144.23–145.80 GiB physically free. Peak MLX allocation was 2.443 GiB. Samples do not measure every instant.

| Campaign accounting | Binding closure | After row 458 |
| --- | ---: | ---: |
| File paths / unique inodes | 2,275 / 2,207 | 2,399 / 2,323 |
| Logical bytes across paths | 46,245,453,775 | 49,848,044,414 |
| Allocated bytes counted once per inode | 35,437,592,576 | 37,629,669,376 |
| Bytes counted twice by summing hard links | 10,813,722,624 | 12,224,860,160 |
| Model and optimizer tensor allocation | 26,620,379,136 | 28,774,551,552 |

Independent filesystem accounting agreed with the campaign total. Growth of 2,192,076,800 bytes includes a migrated source, two rolls and their evidence. The incoming pin links 693,047,296 bytes to Binding and the migrated pin links 718,057,472 bytes to its source. The two tensor pairs share their respective inodes. The scanner verifies both links and the checkpoint identities. APFS clone sharing may also exist. Block accounting alone cannot assign whole-volume changes to this project.

The closing forecast reserved 42,737,980,928 bytes, using 853 MiB of the single contingency. It includes the future pin, simultaneous serialization, production rollback, evidence and 2 GiB temporary allowance. The physical floor is separate. A second survey of 22 worktrees, Git objects, environments and local caches found 826,327,040 allocated bytes outside the campaign, up from 802,213,888. Hashing all 79 eligible large files with same-size peers confirmed just the previously identified 42,232,839-byte pair of archival II logs. Both remain protected. No campaign files were retired or savings claimed.
