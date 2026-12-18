# Cahokia III.2 · Training through 76,369

**The 30% milestone closed at 09:58:58 UTC on December 18, 2026.** All 27,208 successor updates are saved. The final text batch brought exposure to 283,398,144 targets, leaving 661,258,240 in the full plan. All 68 complete speed blocks cleared the investigation line. The [separate assessment](DELIBERATION_PROTOCOL.md#decision) determines whether the model can advance.

[Training and recovery](../figures/iii-deliberation-training.json) · [Device samples](../figures/iii-deliberation-training-telemetry.json) · [Storage](../figures/iii-deliberation-training-storage.json) · [Replay](OPERATIONS.md#reproducing-deliberation-milestones) · [First slice at 62,761](https://github.com/lukifer23/Cahokia-98M-MLX/blob/c165d89815b5f26b1206fd513a2ac2dea37eabba/docs/iii/DELIBERATION_TRAINING.md)

## What the worker applied

| Ledger | Updates | Text batches | Practice batches | Charged seconds | Saves |
| --- | ---: | ---: | ---: | ---: | ---: |
| 457 · Qualification | 128 | 115 | 13 | 181.987 | 2 |
| 458 · First slice | 13,472 | 12,125 | 1,347 | 15,813.130 | 15 |
| 459 · Second slice | 13,608 | 12,247 | 1,361 | 15,667.123 | 14 |
| Total | 27,208 | 24,487 | 2,721 | 31,662.240 | 31 |

Qualification counts once. All 100,298,752 new text targets follow the same work identities as the historical extension over these steps. The 43,536 practice presentations included 38,108 routing decisions, of which 20,066 called for a program, and 5,428 supplied returns. The worker supervised 116,543 program fields and 118,135 numerical places. Of 25,494 numerical returns, 2,231 had five digits, 2,113 had six and 38 had seven. These are counts of training examples.

The replay checked every application against its sealed identity, cursor, decision, learning rate, clipping and previous journal entry. It reproduced the [200 million](../figures/iii-deliberation-observation.json) and [quarter](../figures/iii-deliberation-quarter.json) observations, their saved generations and all then-complete timing blocks. All three tickets closed normally with no repeated applications. The rolls at 75,349 and 76,369 and a permanent milestone pin remain. No journal gap, staged generation or incomplete publication remained. The next-work proof binds text index 43,310 at depth three, learning-rate fraction 1 and loss 3.6328024864196777. No update was applied to measure that loss.

## Training speed

The [reference](DELIBERATION_DATA.md) was 3,166.8931 text targets/s. Each block divides 1,474,560 targets by synchronized seconds for both streams, 360 text and 40 practice batches. Investigation starts at or below 3,008.55. Two consecutive blocks at or below 2,850.20 require a stop. The first block spans qualification and the next ticket. The second slice starts exactly on a block boundary. No block includes III.1 work.

| Scope | Blocks | Low | Median | Latest | Cold text / practice | Investigate / slow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Across rows 457 and 458 | 1 | 3,208.36 | 3,208.36 | 3,208.36 | 6 / 6 | 0 / 0 |
| Inside row 458 | 33 | 3,150.61 | 3,201.32 | 3,255.59 | 0 / 0 | 0 / 0 |
| Inside row 459 | 34 | 3,234.98 | 3,283.39 | 3,279.65 | 3 / 3 | 0 / 0 |
| All | 68 | 3,150.61 | 3,260.07 | 3,279.65 | 9 / 9 | 0 / 0 |
| Within tickets, no cold starts | 66 | 3,150.61 | 3,263.06 | 3,279.65 | 0 / 0 | 0 / 0 |

Including the last eight updates after block 68, synchronized work took 30,895.799 seconds at **3,246.36 targets/s**. The rate across all charged training time was **3,167.77/s**. Saving took 150.527 seconds (0.48%), including 79.697 seconds inside publication. The three initial restorations took 4.359 seconds. Document scoring and decoding took 95.176 seconds across 17 periodic checks. Those internal timers cover only part of the ledger. The second slice averaged 3,201.85 charged targets/s. The data show no sustained slowdown against the registered reference.

### Same positions on the historical III.1 control

The following comparison uses the older equal-exposure control over the same steps. Only positions where both executions were warm contribute. Entries after the pair count are mean milliseconds per update. Positive changes indicate longer execution in III.2.

| Stream and depth | Pairs | III.1 | III.2 | Change in preparation | Forward and backward | Reduction | Optimizer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text 1 | 6,117 | 1,021.5 | 1,025.2 | −0.01 | +1.85 | +3.20 | −1.89 |
| Text 2 | 12,239 | 1,171.3 | 1,180.5 | +0.00 | +6.38 | +3.54 | −1.13 |
| Text 3 | 6,116 | 1,324.0 | 1,335.9 | +0.08 | +7.70 | +3.76 | +0.19 |
| Practice 1 | 675 | 664.8 | 672.8 | +1.17 | +10.80 | +0.24 | −2.55 |
| Practice 2 | 1,355 | 722.7 | 730.4 | +0.99 | +11.02 | +0.22 | −2.85 |
| Practice 3 | 676 | 781.1 | 787.1 | +1.00 | +9.21 | +0.49 | −3.10 |

Across 27,178 warm pairs, synchronized time rose from 30,637.29 to 30,866.12 seconds (+0.75%). Text forward and backward work added 136.49 seconds and text reduction added 85.91. Text optimizer time fell by 24.21 seconds. Preparation falls outside the synchronized interval. Rounding, bookkeeping, different system conditions and a changed practice mix limit attribution to any one mechanism.

## What the gradients show

The norm limit applied to 24,485/24,487 text and 2,064/2,721 practice updates. The largest 340 practice norms accounted for 87.72% of squared norm before clipping and 15.19% after it. Clipping reduced their relative size. Update direction and optimizer history also affect learning. Across 85 sampled practice steps, median displacement relative to parameter norm was 0.001700 for the signed blend, 0.000770 for the selector convolution, 0.000477 for the old clock projection, 0.000468 for the reader output and 0.000251 for the writer matrix.

| Mixed practice batch containing | Updates | Clipped | Mean training loss | Mean squared norm before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| Integrated computation | 676 | 564 | 0.3498 | 121.47 | 0.909 |
| Reduction | 680 | 293 | 0.1275 | 29.95 | 0.493 |
| Other practice | 1,365 | 1,207 | 0.2557 | 62.40 | 0.944 |

The new refinement received gradients in all 2,721 practice batches. Its median squared share was 0.25%, its mean 5.19%. The distribution is uneven. Mixed batches prevent assigning these changes to individual examples. All 17 checks recovered 24/24 supplied numbers. Supported exact computations ranged from 10 to 16 of 23 and unnecessary calls from 0 to 5 of 18. Repeated visits to this small set establish neither generalization nor a preferred checkpoint. The selection rule remained fixed.

## Memory, power and disk

All 166 distinct archived training readings (7, 85 and 74 by ticket) matched the closed journal. All showed AC and none showed a thermal warning. Samples spanned 50–64% free memory, 759.19–799.06 MiB swap and 144.23–145.80 GiB physically free. Peak MLX allocation was 2.443 GiB. Samples miss changes between observations.

| Campaign accounting | Binding closure | Row 458 | Row 459 |
| --- | ---: | ---: | ---: |
| File paths / unique inodes | 2,275 / 2,207 | 2,399 / 2,323 | 2,462 / 2,382 |
| Logical bytes across paths | 46,245,453,775 | 49,848,044,414 | 50,585,243,506 |
| Allocated bytes counted once per inode | 35,437,592,576 | 37,629,669,376 | 37,649,981,440 |
| Bytes counted twice by summing hard links | 10,813,722,624 | 12,224,860,160 | 12,942,938,112 |
| Model and optimizer tensor allocation | 26,620,379,136 | 28,774,551,552 | 28,774,551,552 |

Independent filesystem accounting agreed with the campaign total. Allocated growth since Binding closure was 2,212,388,864 bytes. Only 20,312,064 bytes accrued between the last two slices. The milestone pin shares 718,057,472 tensor bytes with the last roll. The migrated origin shares the same quantity with its own pin. The incoming pin shares 693,047,296 bytes with Binding. The scanner verifies inode links and checkpoint identities. APFS clone sharing can also occur. These totals cannot explain changes across the entire volume.

The closing forecast of 42,757,903,872 bytes uses 872 MiB of the single contingency. It includes space for another generation while the milestone remains pinned, simultaneous serialization, production rollback, evidence and 2 GiB temporary allowance. The physical floor is separate. The survey of 22 worktree entries, Git objects, environments and local caches found 828,325,888 allocated bytes outside the campaign, up from 802,213,888. Hashing all 79 eligible large files with same-size peers confirmed only the known 42,232,839-byte pair of archival II logs. Both remain protected. No campaign files were retired or savings claimed.
