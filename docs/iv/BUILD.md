# Building Assembly on the M3 Pro

[Illustrated interim study](../Cahokia-IV-Assembly.pdf) · [Architecture and evidence](ASSEMBLY.md) · [Tensor and time arithmetic](../../scripts/iv_budget.py) · [Last III study](../iii/COMPOSITIONAL.md)

**Paused by the operator.** The original authorization was received December 23, 2026 at 03:20:43 UTC. The IV ceiling is 604,800 charged seconds through January 6, 2027 at 03:20:43 UTC. [III was retired](../iii/COMPOSITIONAL.md) before completion. Its balances and private assets confer no authority or prerequisite. The [original migration proposal](https://github.com/lukifer23/Cahokia-98M-MLX/blob/5ac96df5ec795e3e2ca1eb5599baa7a68352965f/docs/iv/BUILD.md) was cancelled.

## Current execution

**Leave training stopped.** At Luke’s request, the supervisor forwarded a managed stop to the Metal worker. [Row 60](../figures/iv-progress.json) closed on December 27, 2026 at 19:36:48 UTC. The worker finished the current optimizer application, published the checkpoint and exited. Applied and durable progress both reached **109,545**. The supervisor and sleep inhibitor exited. The global, IV and supervisor locks were free. No restart is scheduled.

| Verified state | At shutdown |
| --- | --- |
| Current generation, 109,545 | `e28ab78192289d19ed9d0e3655e97bb9aabac6821dd0d7f5593a50dfe7e90c6a` |
| Previous generation, 109,494 | `b6fd2bc6ee6fefe6aac973fcdab6357de820b4df7cd96c665f295d0d8dd6ad7d` |
| Shared clocks and event clock | 109,545 / 109,545 / 109,545 / 16,784 |
| Next unexecuted application | 109,546 · natural index 92,761 · depth two · 2,048 positions |

We rehashed both model and optimizer files in each generation, verified the parent link and journal entries, and matched the next input digest against the corpus bytes without executing a step. No staging directory or unsaved tail remained. Keep both generations and the pre-repair pin private. The [measurements](#after-the-repair) cover an incomplete trajectory. No later development review, supervised training, blind evaluation or trained export took place.

**Earlier continuation.** The pinned source is [5d8e428](https://github.com/lukifer23/Cahokia-98M-MLX/tree/5d8e428e80dc8f9c199ceb9319bad6f0c65ef54f). The [boundary evidence](../figures/iv-repair.json) verifies continuity across both transitions. The first new application at 100,357 used the recorded natural batch. The first rewritten event at 100,359 used the validated phase 1 batch at index 10,589. After a planned restart at 100,612 the next worker recovered the model, optimizer and four clocks. There were zero abandoned steps. The save at 100,868 includes the expected next application at 100,613. Follow [the latest public measurements](../figures/iv-progress.json) and [training diagnostics](REVIEW.md#learning-after-the-repair). The private status is authoritative.

**Targeted repair at update 100,356.** Luke directed a treatment change at 16:08:47 UTC on December 27. The managed stop on row 45 saved all 85,165 natural and 15,191 event applications, with 348,835,840 natural targets and no unsaved tail. Row 46 verified both generations, exact Metal restoration, the journal and next input, and pinned the incoming state. Preserve this pin and all earlier observations. The original executable is retired. Preserve the verified repair on the same trajectory.

**Portable recovery.** At 101,879, system swap had risen from 615.62 to 1,744.75 MiB during job 59. Two consecutive readings exceeded the 1,024 MiB growth threshold. Training saved and exited with no unsaved work. After swap stopped growing, memory pressure returned to normal and all ownership locks were free, job 60 resumed 41.41 seconds after the previous job closed. Its first journal entry at 101,880 took 5.84 seconds from admission, including a 1.17-second synchronized update. The exact next batch matched. The power source was AC and there was no thermal warning. All guards stayed enabled.

**Earlier mixed pretraining.** [Qualification](#native-qualification) passed on December 23, 2026 at 04:43 UTC. A new worker restored the checkpoint and applied update 513. The original executable was pinned at [bee756a](https://github.com/lukifer23/Cahokia-98M-MLX/tree/bee756a7a5fc53f9b666aa1c6a77c976f89f77a9), lineage `0763b643fad9d1cf58232416ad44d3261236e1a4166c8532094ee7afd5aa3223`. The [opening review](REVIEW.md#opening-results) completed at update 30,683. A new process verified the stored state, accepted the review and resumed at 30,684. The [main review](REVIEW.md#main-decision) at 283,000,832 natural labels supported continuing. Row 45 began at the verified successor. The treatment changed after main. Training stopped before the planned 70% review.

The [repair](REVIEW.md#treatment-change-at-100356) requires the original lineage and the verified, unchanged pin. The builder at `ae1c6ce` ran `python -m cahokia.iv.repair_material` once on row 49. On row 57 the clean successor ran `python -m tests.iv.transition`. It checked causal parity, joint choices and six real gradients at lengths 128–1,024 and depths one through three. Norms were 5.25–12.88 before clipping. Peak MLX allocation was 2,966,385,240 bytes. Exact restoration passed after the probes without applying gradients. Its private receipt binds source, lineage, material and exposure. The worker verified those identities and published the transition at unchanged clocks. Do not repeat construction or qualification on resume.

Status comes from `python -m cahokia.iv.campaign` under the frozen environment. The [material](DATA.md#the-procedural-pool), [initial native observations](../figures/iv-engineering.json) and [full-size export test](../../tests/iv/integration.py) cover preparation. The test reloads the fresh model with all optimizer clocks at zero and exercises the CLI in a new process. It does not establish answer quality. Check the private ledger and committed head for actual progress. The latest public observation may be older.

### Status and conditional recovery

Use the verified interpreter and a **clean detached checkout of the repair receipt’s revision**. From that checkout with the original private artifact home, inspect the campaign without starting a worker. `PYTHON` must be the absolute path to the frozen Python 3.12 interpreter. The owner records the package versions and lockfile identity. Never change a running checkout or install into its environment.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/src"
"$PYTHON" -m cahokia.iv.campaign
```

**Only if Luke directs a resume**, check the original time limits, reserve, resource guards, both verified generations, ledger and all three locks first. Keep the original lineage and use the following command in the verified checkout.

```sh
caffeinate -i "$PYTHON" -u -m cahokia.iv.run
```

For any future managed stop, inspect the recorded supervisor and worker PIDs, process command lines and checkout. Send SIGTERM to the verified live supervisor for a managed stop. The worker completes its optimizer boundary and publishes before exit when resources permit. Never remove a lock or kill a writer. With a power or pressure warning inspect both the last observation and current readings. An unplugged adapter alone causes no stop. On battery a reading at or below 27% requests a save. The existing 25% hard guard remains. Two consecutive pressure, swap or thermal warnings request a managed landing ahead of the sustained guard.

The [supervisor](../../src/cahokia/iv/run.py) runs one child at a time. A clean restart follows update 32. The first 512 updates count toward the trajectory. Qualification checks finite active gradients, the direct gain and downstream projection, frozen event state over text, real learning, and the restored next microbatch. It selects a single natural target from the measured text and event times, including a conservative allowance for later shapes and overhead. Pretraining keeps 34 hours reserved for reviews, recovery, supervised work and delivery. The supervisor advances on durable boundaries only. An unexpected exit requires inspection of status, ledger, journal and head. No score selects a rolling generation.

[Pretraining and supervised endpoints](../../src/cahokia/iv/delivery.py) retain independently checked files with hard links for tensor custody. An inference bundle includes its own model, BPE, configuration, fixed program interpreter, Python source and lockfile. From a verified bundle use `PYTHONPATH="$PWD/src" "$PYTHON" -m cahokia.iv --interactive` or pass one quoted prompt. Add `--trace`, `--depth 1`, `--utc` and `--elapsed` in seconds as needed. `--complete` requests plain text continuation. No host wall time enters the model. See [export and CLI examples](../export.md#cahokia-iv). Keep bundles and output private.

## Sustained pretraining

[Committed measurements](../figures/iv-progress.json) · [Reproduce the figure and paper](../figures/README.md#iv-assembly). The reporting script follows the authenticated parent chain and checks optimizer clocks, depth, context and natural domain against the deterministic schedule. It reports only complete 400-update speed blocks. Consecutive 2,048-update windows compare training signals. Any partial window is retained separately and counted in total exposure.

| Supervised training signal | 1–2,048 | 2,049–4,096 | 4,097–6,144 |
| --- | ---: | ---: | ---: |
| Required calls selected | 1,507/1,780 | 1,717/1,777 | 1,734/1,779 |
| Unnecessary calls | 221/1,932 | 54/1,935 | 37/1,933 |
| Correct first action | 181/1,780 | 342/1,777 | 443/1,779 |
| Correct operation, all writes | 1,416/2,505 | 2,044/2,572 | 2,109/2,505 |
| Correct operation and addresses | 264/2,505 | 522/2,572 | 674/2,505 |
| Correct eighth write | 0/10 | 0/18 | 2/20 |
| Clipped applications | 1,503/2,048 | 914/2,048 | 972/2,048 |

The first three complete windows show a large gap between recognizing the operation and selecting a full instruction. In the third window, **1,435 supervised writes** had the right operation and wrong arguments. First-action accuracy remained below 25%. Gate decisions use the default threshold. The writer receives a marker and preceding reference actions. The [opening review](REVIEW.md#opening-results) tests greedy programs and exact terminated answers on unfamiliar cases.

### After the repair

At shutdown, [update 109,545](../figures/iv-progress.json) covered 92,761 natural batches with 379,949,056 unique targets and 16,784 event batches with 268,544 presentations. All journaled applications were committed. The 9,189 steps following the change included 1,593 revised event batches. The [two-window analysis](REVIEW.md#learning-after-the-repair) uses different examples, with the later window crossing into the 20% event phase. The [earlier report at 104,631](https://github.com/lukifer23/Cahokia-98M-MLX/blob/9a8623516d02d4e524df36bc8b1e72ef2a635be6/docs/iv/BUILD.md#after-the-repair) compares two windows in the same phase.

**Optimization.** On those 1,593 events, preclip norm had median 4.40, mean 6.51, p90 10.37, p95 15.51, p99 37.93 and maximum 248.91. Of these, 1,590 clipped. The mean multiplier was 0.243 over all events. The action head, occurrence memory and binding accounted for 50.64%, 0.60% and 0.47% of mean squared gradient share. Over 14 sampled events their mean update norms relative to weight norms were 0.205%, 0.150% and 0.252% respectively. All 14 sampled binding updates were nonzero.

The [health report](../figures/iv-health.json) separates the two treatments and reports RMS, motion, gate saturation, clocks, context, depth and prefix exposure. The four rates remained 0.015, 0.001, 0.001 and 0.0006. Over the latest 2,048 updates, 1,621/1,645 natural updates clipped. Median norm was 1.30 and mean multiplier 0.742. The small language check moved from 1.5607 to 1.5520 pooled bits per byte between 104,960 and 109,056. Python worsened from 1.1742 to 1.2861 on just 3,134 bytes. The larger paired language review predates the repair.

**[Cost at shutdown](../figures/iv-forecast.json).** The campaign used 133,618.80 seconds including 129,423.80 in training over 112.27 hours of elapsed time. Throughput reached 2,970 natural labels/s synchronized, 2,936/s including training overhead and 2,844/s including all campaign charges. Across 442 saves, publication took 333.01 seconds. Language checks used 20.33 seconds and two development reviews used 106.82. Peak training allocation was 3.64 GiB. At shutdown, project files occupied 19.87 GiB by unique inode and 115.27 GiB was physically free.

**Observed costs by shape.** The curriculum moved to one event per four natural updates after 107,698. There were 20 event batches of 512 positions. At depth two without generated prefixes, this shape took 2.155 seconds cold and averaged 2.125 seconds over eight warm updates. With generated prefixes we observed one cold update at 2.618 seconds. At 128 positions, corresponding warm means were 0.805 and 0.973 seconds. The trajectory included 1,300 generated-prefix updates. No 4K or 8K natural batches ran in training.

**Budget at the pause.** Of 130.88 active hours unspent, the schedule reserved 34 hours. At that boundary the remaining 719,745,024 targets would have required 2,064/s. The original planning cost left 13.25 hours of margin. Repricing the remaining shapes suggested another 77.35–77.93 hours of pretraining and a margin of 18.96–19.54 hours. Those estimates assumed uninterrupted execution from the save. There is no projected finish date while paused.

### At the main review after both warmups

At 09:45:35 UTC on December 27, [update 81,068](https://github.com/lukifer23/Cahokia-98M-MLX/blob/e0d006aaa10da9ece085f0ed9149b70da195c1b2/docs/figures/iv-progress.json) covered 69,092 text batches with 283,000,832 unique natural labels and 11,976 event batches with 191,616 presentations. No journaled application was abandoned. The clocks read 81,068 / 81,068 / 81,068 / 11,976. Rates remained 0.015, 0.001, 0.001 and 0.0006. The [previous snapshot at 58,630](https://github.com/lukifer23/Cahokia-98M-MLX/blob/bbf7277307b26c75aceddbaa06989fe71e8db847/docs/iv/BUILD.md#after-both-warmups) preserves the earlier cost estimate.

**[Optimization](https://github.com/lukifer23/Cahokia-98M-MLX/blob/e0d006aaa10da9ece085f0ed9149b70da195c1b2/docs/figures/iv-health.json).** From 2,049 through 81,068, 61,534/67,300 natural updates and 11,718/11,720 procedural updates clipped. Mean multipliers were 0.790 and 0.112. Preclip norms for natural and procedural work respectively had median 1.24 and 10.30, mean 1.33 and 19.43, p90 1.70 and 31.23, p95 1.95 and 50.48, p99 2.99 and 158.98, maximum 29.18 and 2,059.31. Of 49 event norms over 300, 48 fell below 100 at the next event and none stayed above 300. The largest spike at 76,959 was 88.1% outer blocks by squared norm. Mean update-to-weight ratios were 0.246% for action, 0.216% decoder, 0.268% binding, 0.218% memory and 0.114% carry over 159 sampled events. Outer blocks averaged 0.300% over 87 sampled natural updates.

Over the most recent 2,048 updates, 3,510/3,784 supervised writes had the right operation, 1,779/3,784 the whole instruction, 797/2,370 a correct first instruction and 23/30 a correct eighth write. The absolute gate logit exceeded six on 2,919/4,946 decisions. Relative to the first 2,048 after warmup, joint loss per write fell from 3.216 to 1.731, route loss from 0.106 to 0.052 and predecessor loss from 0.330 to 0.272. Role loss rose from 1.190 to 1.323. The examples and lengths changed. The [main investigation](REVIEW.md#investigation-of-remaining-failures) examines which skills transfer.

**[Time and cost at main](https://github.com/lukifer23/Cahokia-98M-MLX/blob/e0d006aaa10da9ece085f0ed9149b70da195c1b2/docs/figures/iv-forecast.json).** Row 43 closed after 102.41 elapsed campaign hours and 99,157.02 active seconds including preparation. Earlier system sleep explains most of the gap. Mixed training used 95,631.70 seconds. Natural targets per second reached 2,994 synchronized, 2,959 including training overhead and 2,854 including all campaign charges. The 326 saves used 246.82 seconds, language checks 14.99 seconds and the opening review 21.05 seconds. Peak training allocation was 3.64 GiB. Minimum physical free space was 116.22 GiB and there were no thermal warnings. Row 44 then used 85.77 seconds to evaluate the committed generation. Row 45 verified unchanged tensor digests, optimizer clocks and journal position across acceptance and applied the recorded next work at 81,069.

With 140.46 active hours left at the training boundary and 34 hours reserved, the remaining 816,693,248 labels require 2,131/s. The original estimate allowed 117,613 seconds for the work since qualification. Actual charge was 95,028 seconds. The remaining margin at the registered cost was 11.56 hours. Repricing by observed shape projects uninterrupted completion between 00:49 and 02:11 UTC on December 31 under the three prefix cost scenarios. Future downtime and review costs can delay that projection.

There were 36,875 text updates at context 2,048. All 4,494 scheduled natural batches at 4,096 and 208 at 8,192 were still ahead. Effective context remains unknown. Generated prefixes began at update 78,717. The first 98 such updates supplied 855 compatible write labels, 366 halt labels and 1,041 compatibility judgments. Warm depth-two event times at context 128 were 0.961 seconds with prefixes and 0.808 without. At 256 they were 1.387 and 1.171 seconds. These groups contain different inputs. Another 1,626 future prefix updates lack eight warm observations at the same shape.

## Native qualification

[Measured at update 512](../figures/iv-qualification.json) · [Public checks](../figures/README.md#iv-assembly) · [Exposure selection](../../src/cahokia/iv/course.py)

Rows 39 and 40 applied 448 text batches and 64 event batches, starting from zero. The checkpoint contains 1,835,008 natural targets and 1,024 procedural presentations. All three common optimizer clocks reached 512 and the fourth reached 64. There were no abandoned applications. Fresh processes verified both generations, exact stored state and next-work continuity after updates 32 and 512. The latter generation is `39ab9a59344ae40303021ccd661d773c79b74d22ded54fc428b3bee82fcdb370`. The update 513 work digest matched its recorded successor.

**Early evidence.** On the same 16,985 held-out bytes at depth two, pooled bits per byte went from 4.443 at initialization to 2.707. Python went from 4.810 to 3.059 on just 3,134 bytes. These are small monitoring samples. All other measurements in this table are on successive training batches, before their updates. The writer sees the marker and the reference prefix. False calls and recall use the uncalibrated gate.

| Measured during training | Updates 1–128 | Updates 385–512 |
| --- | ---: | ---: |
| Text loss per target | 7.593 | 5.913 |
| Routing loss per decision | 0.864 | 0.362 |
| Required calls selected | 45/111 | 89/112 |
| Unnecessary calls | 46/121 | 24/120 |
| Action loss per supervised write | 7.084 | 4.657 |
| Correct first action | 2/111 | 8/112 |
| Correct writes over all slots | 3/166 | 11/155 |

All required components received gradients. The zero-initialized direct gain had gradient norm 0.11590 on the first event. Its projection went from zero to 0.00004029 on the second. Four natural steps preserved event weights and moments bit for bit. **All 512 updates clipped.** Mean multipliers were 0.373 on text and 0.025 on events. The joint action and decoder groups accounted for 47.8% of mean squared gradient share on events. Only 18/445 first writes and 0/8 eighth writes were right over qualification. Monitor whether binding and writing improve as warmup ends. These observations justify continued training and cannot establish autonomous accuracy.

**Cost.** The trajectory delivered 3,119 natural targets/s across 588.34 synchronized application seconds and 3,042/s over 603.23 charged training seconds. The five serialization and verification intervals, including both origin copies, totaled 3.91 s. Peak MLX allocation in production was 2.62 GiB. The 61 readings showed no thermal warnings or swap growth. Total IV charges reached 4,107.51 s at row 40 after 4,949.81 s elapsed. Warm 1,024-position text updates averaged 1.198 s and 128-position events averaged 0.791 s.

**Selected exposure.** Allowing for longer contexts, the higher event share and 12% overhead, the forecast was 1.713 s per natural batch including intervening events. This left room for 268,480 text batches plus 62,056 events while reserving 34 hours. The resulting pretraining target is 1,099,694,080 natural labels and 992,896 procedural presentations. Qualification is included. These counts are prospective until verified at the endpoint.

| Review | Cumulative natural labels | Planned update |
| --- | ---: | ---: |
| Opening development sample | 109,969,408 | 30,683 |
| Main continuation decision | 283,000,832 | 81,068 |
| Late review | 769,785,856 | 228,514 |
| Pretraining endpoint | 1,099,694,080 | 330,536 |

## Retirement and fresh inputs

The [III closure](../figures/iii-compositional-retirement.json) reports a managed boundary at 55,494 with zero unsaved work. The public replay checked historical aggregates, including the first model's factorial bits per byte, II reports and the III training and retirement figures. Custody checks ran before cleanup. Historical private checkpoints can no longer be restored or rescored, including the revised 40,783 fallback. Only use published observations for old-model comparisons.

The [storage measurements](../figures/iv-storage-retirement.json) cover the same project root immediately before and after unlinking 235 verified files on 191 unique inodes. Each candidate had an owner, canonical path, device, inode, complete link set, allocation, manifest and matching SHA-256. Upstream metadata also matched the public downloads. Directory and file identities were checked again at deletion. All 2,476 retained historical file records matched on rescan. The private archive includes original evidence, accounting, digests, configuration, validation files, protected assets and two decoder-only vocabulary maps for validation bytes. The archive supplies no IV vocabulary, merges or tensors.

| Measurement | Before, bytes | After, bytes |
| --- | ---: | ---: |
| Allocated files by inode | 39,169,630,208 | 772,169,728 |
| Free physical storage | 108,556,824,576 | 146,954,866,688 |

The measured allocation drop was 38,397,460,480 bytes. Free disk rose by 38,398,042,112 bytes. Filesystem activity and the private removal log account for differences between measurements. These measurements precede IV acquisition.

**Acquisition.** The [fresh snapshot catalog](../../configs/iv-sources.json) fixes repository, revision, path, length and SHA-256. The initial 46 public files totaled 7,517,275,610 compressed bytes. After eligibility filters exhausted the seven initial Python shards, three additional pinned Python downloads brought the total to 49 files and 8,062,555,910 bytes. The additional files went through the same filters before tokenizer fitting. See [corpus and rights](DATA.md) for selection rules. A downloaded byte does not count as a training position.

**Numerical input.** [The IV occurrence parser](../../src/cahokia/iv/spans.py) accepts all six operator examples, including both apostrophes, grammatical hyphens, corrected counts and dollar amounts. Four failed the unchanged historical parser. [Tests](../../tests/iv/test_spans.py) check independently chosen WASM tapes on those inputs. This is extraction and ABI evidence only. Each span has a distinct occurrence index and half-open codepoint offsets. Token alignment uses the encoding of the unmodified prompt. Unsupported forms invalidate the whole numeric list and leave prose available to the language path. An attempted call in that case remains an unavailable execution.

## Fresh start

The [fresh corpus and BPE](DATA.md#verified-material) passed private file checks. [Assembly](../../src/cahokia/iv/model.py) instantiated on M3 Pro Metal with MLX 0.32.5. The observed inventory matches the contract at 98,939,487 unique trainable scalars, 214 model leaves and 352 optimizer leaves including rates and steps. The fresh state contains 920,673,444 tensor bytes. Seed 20261223 determines initialization. No checkpoint import, tokenizer reuse or inherited cursor is permitted.

[Native checks](../../tests/iv/native.py) compared the complete legal action distribution with independent enumeration at 0, 2 and 32 occupied literals. Full and incremental decoders agreed on forced prefixes through eight writes. Changing a future label left earlier distributions invariant. Changing a selected instruction changed downstream states and banks. Full versus cached event processing agreed at depths one through three and a future result could not change the route or writer. [Real process interruptions](../../tests/iv/interrupt.py) exercised the first backward pass, partial serialization, both sides of the atomic head replacement and rollback after corruption of a private test copy. Exact restored tensors and the next real input matched. These engineering checks at initialization make no capability claim.

Initialize the 79,406,272 backbone, clock, bridge and reader parameters from a recorded seed and explicit initializer rules. Initialize the following 19,533,215 specialized scalars independently.

| New group | Exact inventory | Parameters | Dominant cost |
| --- | --- | ---: | --- |
| Interface | Three 512 × 768 input maps, 512 × 32 numbers, 8 × 512 types, 768 × 24 elapsed periods, 8 × 129 distances, 512 carry gains | 1,220,104 | Projecting prompt tokens at each pass |
| Memory | Two layers and output norm as below | 8,130,048 | 36 slots attending over the accessible prompt |
| Binding | 128 × 512 identity, two 128 × 512 predecessor projections, 128 null, 5 × 512 roles | 199,296 | Quadratic in at most 32 literal mentions |
| Comparison | Two 32 × 512 node maps, 32 × 10 differences, 32 biases, 4 × 32 order, 4 offsets, 8 × 6 head bias map | 33,300 | Building numeric pairs once and learning relations at each pass |
| Answer | 512 route and scalar bias, 768 × 512 output, 768 channel gains | 394,497 | Per-token memory read on direct answers |
| Prefix | Seven 512-wide operation rows, one start, eight slot and eight register rows, three 512 × 512 projections | 798,720 | Sequential state updates and gather gradients |
| Decoder | Two independent layers and output norm | 8,130,048 | Short, dependent kernels at up to eight steps |
| Action | 7 × 512 operation, 13 queries and two keys of 64 × 512, two pair maps and six gates of 32 × 512, two 512-wide heads with scalar biases | 627,202 | Up to 9,640 continuation scores per step |

Each layer has eight 512 × 512 matrices for self- and cross-attention, three 512-vector pre-norm gains and three 512 × 1,280 or transposed matrices for the gated feed-forward network. Two layers plus a 512-vector output norm give `2 × (8 × 512² + 3 × 512 + 3 × 512 × 1280) + 512`. No unlisted projection biases, copied output embeddings or per-depth copies. The two stacks account for 16,260,096 new parameters. Width 512 gives eight full 64-channel heads, leaves the 768-wide language path intact and confines the cost to event data. The first memory layer gathers context, the second uses learned relations. The decoder can first resolve history and then attend again with the provisional action context.

### Optimizer and initialization

Use fresh Muon velocities for eligible block matrices. Start all AdamW moments and group steps at zero. Use separate groups for tied embeddings, common auxiliary parameters and the event stack. The event group includes the return bridge and reader because ordinary text never receives a tool result. Natural updates must leave their weights, moments and clock byte-identical along with the specialized stacks. Clip across active gradients once. Measure the learning-rate warmup and decay over the fresh trajectory. Check real state, gradients, cost and restart in the first 256–1,024 production updates. Count these updates once.

## Data and progression

[Available natural work](../figures/iv-corpus.json) covers 1,199,964,160 targets at 30% explanatory or general prose, 20% narrative or dialogue, 15% technical Q&A, 20% permissively labeled Python and 15% quantitative text. A separate 6,623,156 answer targets are available for instruction tuning. See [source limits, encoding and the final 5%](DATA.md#verified-material).

The [selected schedule](../../src/cahokia/iv/schedule.py) starts at 12.5% event applications, rises to 16.7%, 20% and 25%, then consolidates at 14.3%. Progress from 128 toward 1,024 structured positions, and from 1,024 toward 2,048 natural positions with selected longer contexts up to 8,192 only after verified device checks. Record actual trained and effective length separately. Maintain language, numerical reading, direct and computational rehearsal across all phases.

* Begin with many one-step decisions, including all operations, matched retrieval and abstention. Keep every length present throughout. Balance lengths **within reductions**, including seven plus halt and eight with no halt. Expose the same numbers under changed syntax, requested time, role and operation. Change the first write while maintaining a valid continuation. Include expressions that require an earlier nonfinal register. Use the bounded verifier and counterfactual inputs to check dependence.
* Mix plain requests with direct numbers, short answers, missing information and corrections. Teach calls without arithmetic keywords and no-calls with them. Separate the semantic question from display choices. In III.3, [literal count alone](../iii/COMPOSITIONAL_DATA.md#realized-material) predicted 74.81% of the route labels. Balance matched routes exactly within each comparable count, syntax and metadata cell. Report cross-validated shortcut rates for the entire stream, including prompt length, count, last literal, opening and their interactions. Keep one world in one fold. Report exclusions and any unavoidable semantic dependence.
* Freeze test families, not just strings. Use [SCAN](https://arxiv.org/abs/1711.00350) to motivate novel reuse of familiar primitives and [CFQ](https://arxiv.org/abs/1912.09713) to separate the distribution of primitives from their compositions. Partition by scenario, rewrite family, entity lexicon, expression tree and operand group before rendering. Hold out combinations such as a changed right operand in a passive deduction and an elapsed boundary choosing a multiplication. Also hold out complete natural phrasings and identifiers. Ensure each component has separate training witnesses. Score entirely unseen primitives separately. Preserve all III exclusions and protect the final tier.
Use the staged quality and provenance approach of [SmolLM2](https://arxiv.org/abs/2502.02737) at this much smaller scale. Keep novel rewrite families and linked counterfactuals out of the training split.

### Optimization contract

Keep the language batch objective. For an event update, take a separate active-label mean over all microbatches in that application for each term. Supply the denominators up front. A term with zero eligible labels contributes zero. The [objective](../../src/cahokia/iv/objectives.py) uses the following weights.

| Weight | Loss and eligible labels |
| ---: | --- |
| 1 each | Binary call decision, conditional answer tokens including end-turn, joint action likelihood per emitted write, binary halt decisions at legal positions only |
| 0.25 | Existing occupied-place reader loss on successful supplied or reference returns |
| 0.1 each | Same-entity binary labels, predecessor choice including null, original and current assignment, role labels, numeric order, pass-two improvement penalty |
| 0.1 | Additional compatible-prefix action and halt loss, using the same two normalizers on that branch |
| 0.05 | Compatibility classification on the additional branch |

Use teacher-forced verified returns for reading. Mask the call token from text loss and all supplied actions from the gate and writer objectives. Keep the answer branch causal, and pair a wrong generated return only with its own faithful reading target if explicitly used. No policy gradient through the executor. Report clipping frequency, gradient share by group, drift per retained tensor, role gains and losses across passes and unsupported agreement. A lower training objective alone cannot advance the model.

## Feasibility on an 18 GB M3 Pro

Use native MLX and Metal on either power source. [Real native backward checks](../figures/iv-engineering.json) reached 8,192 natural and 1,024 structured positions. The maximum measured MLX allocation was 4,258,890,108 bytes. The 128-position event shape took 19.639 s at first use and 0.424 s on the second call. The depth-three 1,024-position text update's gradient took 1.089 s warm. These are synchronized gradients before applying an optimizer. Longer contexts retain 4,096 scored labels with recomputation above 2,048. The longest shape adds the preceding 4,096 inputs from the same work. Training and effective context remain separate questions.

The [III.2 reference](../iii/DELIBERATION_TRAINING.md) sustained 3,246 synchronized and 3,168 charged natural targets/s with one event per ten updates. Its mean warm application took 1.18054 seconds for text and 0.73019 seconds for an event. The [thirteenth III.3 block](../figures/iii-compositional-progress.json) measured 3,235 synchronized targets/s. Interruptions and replay increase the cost per unique target. None of these numbers measures Assembly.

Set the trajectory from real post-compilation measurements. Initially reserve 12 hours for corpus and engineering, two for hardware qualification, 120 for pretraining, eight for interim assessment and recovery, 12 for supervised post-training and 14 for export, final review and contingency. Charge failures and repeated work. Preserve assessment and post-training capacity when adjusting allocations. An average of 2,315 natural targets per charged second would cover a billion labels in 120 hours. This is a planning rate.

**Memory.** State plus one FP32 gradient is 1.226 GiB. Relative to III.2, stored state grows by 202,652,352 bytes. Two simultaneous gradient buffers add another 135,101,560 bytes of growth. For four rows and eight writes, an FP32 action grid costs 1.18 MiB. One 35 × 35 × 32 comparison bank across the batch costs 0.60 MiB, one layer's prompt attention scores 0.56 MiB and eight register snapshots 0.50 MiB. Activations for backward, additional prefix decoding, temporary optimizer arrays, graph retention, cache and serialization can dominate. Use 6 GiB as an initial engineering target, investigate above 8 GiB, retain the hard 11 GiB device limit and pressure, swap, battery and thermal protections. Measure active, peak, cache and OS readings separately. No additive estimate certifies the peak.

**Storage.** Five complete states would require about 4.29 GiB before headers. Maintain two verified rolling generations and a bounded export. Count physical allocation by inode against 49 GiB total. Project simultaneous serialization, evidence and rollback, with another 2 GiB of operating room and 15 GiB physically free.

**Performance path.** The [IV stepper](../../src/cahokia/iv/training.py) builds on III with BF16 backbone work and FP32 losses, action scores and optimizer state. Keep the language path free of memory, decoder and auxiliary optimizer work. The [MLX compilation guide](https://github.com/ml-explore/mlx/blob/v0.32.5/docs/src/usage/compile.rst) describes shape-driven recompilation. Compile fixed shapes by stream, depth and training branch, pad legal axes and pass changing values as arrays. Use explicit state as in the [MLX language example](https://github.com/ml-explore/mlx-examples/blob/main/transformer_lm/main.py). Follow the [lazy evaluation guidance](https://github.com/ml-explore/mlx/blob/v0.32.5/docs/src/usage/lazy_evaluation.rst) and avoid host reads per instruction. Synchronize at real microbatch boundaries to bound retained graphs, and once before the fixed executor. Compare recomputation costs against [MLX LM's trainer](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py) on the same hardware before enabling more checkpointing. Profile prompt projections, pair scores, eight dependent prefix steps and end-to-end cached inference individually. Optimize those measured costs before writing custom kernels.

## Recovery with one durable cursor

1. Keep one owner with the existing two locks. Separate the immutable work manifest, the append-only attempt log and the latest **committed** generation. Record attempted applications and all elapsed charges even between saves. Only a committed generation advances durable exposure.
2. At an optimizer boundary, synchronize and flush the attempt log. Write a unique staging directory on the same filesystem with model, moments, scheduler, random state, cursors, health clock, parent, last included attempt and next-work digests. Flush contents. Independently reopen and compare every stored tensor bit and manifest field with the outgoing state. Rename to an immutable generation. Flush the directory. Publish one atomic head file containing the new and preceding verified generations. Retain the older pair until the new head is durable and verified.
3. After a crash, validate the head and parent link. A staged directory or an orphan without a committed head grants no progress. Quarantine it. An invalid committed head requires investigation and a recorded rollback to the verified prior generation. Restore exact tensor bytes, clocks and next work in a fresh process. Never accept a torn manifest, schedule gap or divergent stored tensor.
4. Mark abandoned attempt ranges and retain original hashes, metrics and charges. Rebuild the deterministic schedule from the durable cursor using the sealed inputs. New attempts have distinct identities. Match work, roles, labels and depths exactly. Compare overlapping numerical summaries and record differences. The abandoned tensor values are unknown. Count each position once in the committed chain. Never choose by score. The same algorithm handles any endpoint.
5. Test live process termination during a step, during serialization and on either side of the head swap. Verify exactly two valid generations after rotation, single ownership, full charged time and uninterrupted committed work order. A power-source transition alone is telemetry. Ask for a managed save before resource exhaustion.

Start with a save every 300 active seconds or 256 applications, whichever comes first. Review the measured save cost and the frequency of unsaved losses before adjusting. Separate power-source telemetry from the managed low-charge landing and hard resource guards.

## Evaluation and delivery

Use [strict scoring](../../src/cahokia/iv/scoring.py) on the same request, including an exact terminated reply. Only reference and structurally proven programs receive computational credit. Keep unresolved finite agreement and counterexamples separate. Calibrate a positive scalar temperature on the 128 calibration worlds, maximizing recall within a 2% false-call cap with ties toward fewer calls. Report default and calibrated behavior. Use 2,000 whole-world resamples within families. The [independent diagnostic policy](REVIEW.md) checks computational development separately. The main review flags a joint collapse for investigation if pooled BPB has improved less than 2% over initialization, no strict computation succeeds and verified reading is below 5%. A missed final capability target alone cannot trigger this stop. The private blind set opens at final evaluation.

Inspect progress at 10%, the earlier of 283M targets and 40%, 70%, end of pretraining and end of supervised tuning. The second review is the principal scientific continuation decision. Require finite, causally correct optimization and successful recovery for qualification. Judge semantic skill later.

Reserve at least 256 development worlds and 384 separate blind roots. Measure strict same-request success, direct no-call retrieval, invocation precision and recall, first action, complete tape, ordered roles, stale and current values, register use and termination. Compare generated and forced prefixes, supplied markers and verified, substituted, missing and invalid returns. Vary depths, carry, comparison features and clocks on the same weights. Measure extraction coverage separately. Include language and Python BPB, practical generation and latency. Preserve whole-scenario pairing and state when a historical comparison is aggregate only.

Final engineering goals are ≥60% strict autonomous computation, ≥80% clean direct retrieval, ≤2% false calls, ≥99% verified reading, ≥95% familiar register and edit retention, and clear progress in clock transitions and reversed roles. Preserve language and Python. Finish one bounded supervised instruction phase, then verify a private local export in a clean process with actual prompts. No general RL sweep.

Defer search, live execution feedback and further parameter expansion. Consider verifiable post-training only after the supervised model transfers. Then use provable equivalence and exact termination for positive examples and documented counterexamples for negatives, with explicit language and no-call retention checks. Never reward a lucky final number.
