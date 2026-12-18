# Cahokia III.2 Deliberation at 30% text exposure

**Keep the revised 40,783 checkpoint as the qualified fallback. Do not advance III.2 to composition.** The successor retained excellent arithmetic and read the calculator's output reliably. Its mistakes often came earlier. It could choose a number from the wrong record, ask for the wrong operation or stop writing a program before every input contributed. Fewer unwanted calls did not restore direct retrieval.

[Illustrated paper](../Cahokia-III-Deliberation.pdf) · [Protocol](DELIBERATION_PROTOCOL.md) · [Training](DELIBERATION_TRAINING.md) · [Native results](DELIBERATION_REVIEW.md) · [Matched diagnostics](DELIBERATION_DIAGNOSTICS.md) · [Final aggregate](../figures/iii-deliberation-result.json) · [Reproduction](OPERATIONS.md#reproducing-deliberation-milestones)

![Matched checkpoints and the minimums for individual tests](../figures/iii-deliberation-result.svg)

## What changed

One M3 Pro trained one successor. III.2 gives the writer a second shared pass before committing at depths two and three, and learns separate operand refinements for all eight instruction positions. It adds elapsed-time features at multiple scales and practices state, time, routing and calculations with intermediate results. The [migration](DELIBERATION.md) copied every original parameter and all compatible optimizer state. The 2,083,729 new parameters bring the total to 82,051,792. Exact transfer establishes the starting point. The tests below measure what survived training.

The [prior Binding run](BINDING_TRAINING.md) ended early at 49,161 by operator request. It has no endpoint grade. The [baseline at that point](DELIBERATION_BASELINE.md) saw less text than either 76,369 model. The [revised parent](RETENTION_RESULTS.md) at 40,783 saw still less. The [historical control](EXTENSION_RESULTS.md) and successor saw the same 283,398,144 natural targets in the same order. Their procedural histories already differed before migration. This experiment measures the combined change across two related trajectories. One cannot attribute the difference to timing, additional parameters or supervision alone.

## Native decision

The historical rule gives credit only when the same autonomous request has a supported calculation and a correctly terminated answer. A clean lookup also requires no call. The [full tables](DELIBERATION_REVIEW.md) include Standard, transfer, earlier checkpoints and the stricter semantic audit. The extra audit never changes a registered score.

| Recovery requirement | Revised parent | Source | Control | III.2 | Required |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean Standard numbers /896 | 651 | 686 | 553 | **523** | ≥651 |
| Current calculations /128 | 90 | 68 | 55 | **54** | ≥90 |
| Standard false calls /1,216 | 0 | 2 | 24 | **2** | 0 |
| Transfer false calls /1,216 | 0 | 164 | 11 | **4** | 0 |
| Sums on both displays /64 | 0 | 0 | 0 | **8** | ≥32 |
| Differences on both displays /64 | 54 | 51 | 35 | **29** | ≥54 |

Both primary intervals include zero. Against the control, Standard numerical retrieval changed by −3.35 percentage points (95% paired interval −7.48 to +0.67) and current calculations by −0.78 (−10.94 to +8.59). We resampled whole scenarios 2,000 times within families. Retrieval contributed 336 scenarios, current calculations 64. Both lower bounds had to exceed zero. Standard had 524 exact numerical replies, one after an unnecessary call. This explains the clean count of 523.

| Mandatory tests | Passed | Evidence |
| --- | ---: | --- |
| Historical foundation and elementary | 10/10 and 14/14 | Copy, echo, substitution, elementary work and language criteria passed |
| Companion | 12/13 | Two unwanted Standard calls |
| Original retention targets | 6/9 | 697 clean direct answers needed 700, two false calls needed zero and 54 current calculations needed 60 |
| Earlier paired tests | 2/2 | Against the original elementary checkpoint, lower bounds +11.35 points for all clean direct answers and +29.69 for current computation |
| Retention safeguards | 10/15 | Failed five checks detailed below |
| New paired tests and recovery | 0/2 and 0/6 | Intervals and table above |
| New preservation | 12/12 | All floors and both language limits held |

The five safeguard misses were the untouched record (12/64, minimum 32), both current records (12/64, minimum 24), current sums (17/64, minimum 20), ordered address pairs on ordinary questions (2,052/2,304, minimum 2,100) and zero unwanted transfer calls. The transfer check also required 680 clean answers and 540 supported calculations. III.2 delivered 739 and 896. The separate four-question historical test asks for old and current values with a different rendering. It scored 89/128 original values and 10/64 complete scenarios. Repeated references scored 192/192 and the full distinct-address equal-value panel scored 128/128.

The 12 preservation checks cover 562/896 clean transfer numbers, 847/1,408 and 896/1,408 supported calculations in Standard and transfer, register results of 255/256 and 254/256, edit results of 254/256 and 256/256, crossed arithmetic at 896/896 including 400/400 long answers, 1,471/1,472 verified Standard returns, and pooled and Python bits per byte. The last two changed by −0.181% and +0.192% against the control. Lower is better. The decision used unrounded scores. Against the corrected foundation they changed by −1.683% and −1.498%.

The separate historical challenges passed for missing time (64/64) and “taken away” (109/384). They failed for complete present-time transitions (0/64) and “deducted” (0/384). A more detailed [diagnosis](DELIBERATION_DIAGNOSTICS.md) follows the same cases through dispatch, execution and reading, and compares language, Python and gradients.

## Independent evaluation

We reserved [192 new scenarios](DELIBERATION_DATA.md) before training. Each model faced 4,672 autonomous requests at depth three. We also supplied a call marker and a verified number separately on the same 1,408 required questions. That makes 7,488 observations per checkpoint. The marker test scores the program alone. Supplying a number tests the reader alone. The protected final tier stayed sealed.

These questions use the [published design](GENERALIZATION.md) with the [single-successor amendment](DELIBERATION_PROTOCOL.md#decision). Only the reference program or a proved equivalent earns strict support. A counterexample disqualifies a program. Finite agreement, unresolved comparisons and declined calls earn no proof credit. Each autonomous success also requires exact termination. The original support score remains available separately.

| Autonomous task | Questions | III.1 control | III.2 | Gains | Losses | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Look up old or current values | 1,536 | 922 | 1,085 | 386 | 223 | 927 |
| Calculate with updated records | 768 | 454 | 277 | 61 | 238 | 469 |
| Look up a value near an inactive label | 128 | 99 | 31 | 11 | 79 | 38 |
| Calculate near the same label | 128 | 25 | 42 | 24 | 7 | 97 |
| Choose by a written threshold | 640 | 189 | 136 | 116 | 169 | 355 |
| Use or ignore elapsed time | 960 | 627 | 459 | 109 | 277 | 574 |
| Calculate across a list | 512 | 0 | 147 | 147 | 0 | 365 |

The [recount](../../scripts/iii_deliberation_panel.py) pairs individual questions before counting switches. Ties include both right and both wrong. Clean direct responses fell from 1,837 to 1,711 out of 3,264. Unnecessary calls rose from 77 to 404. On the entire panel, 42 control replies and 16 III.2 replies ran to the length limit. Neither model emitted an invalid control token. Median time per autonomous reply rose from 34.90 to 43.22 ms (+23.8%, limit +10%). Both ran at depth three. The cost includes differences in call frequency and reply length.

### The primary test of updated records

Each of 32 scenarios contributes six calculations. To pass one calculation, the model must answer it correctly in both orders with familiar names and again in both orders with unfamiliar names. A single failure among the four variants loses the cell.

| What changed | Sums, control → III.2 | Ordered differences, control → III.2 |
| --- | ---: | ---: |
| Left input | 5 → 8 | 9 → 1 |
| Right input | 4 → 6 | 1 → 0 |
| Unrelated entry | 15 → 18 | 18 → 0 |
| Total out of 96 per operation | 24 → 32 | 28 → 1 |

**The model lost 19 complete calculations.** The autonomous and marker results each went from 52 to 33 of 192. Each contrast had 20 gains, 39 losses and 133 ties. Counting complete calculations per scenario, 7 improved, 15 regressed and 10 tied. Neither model solved all six in any scenario. On both displays with familiar names alone the score fell from 87 to 65 out of 192. With unfamiliar names alone it fell from 93 to 52.

We resampled whole scenarios 2,000 times, drawing 16 with small numbers and 16 with held-out numerical endings each time. The change was −9.90 percentage points. The paired 95% intervals were **−18.75 to −1.56** for autonomous answers and **−18.75 to −1.04** with a supplied marker. The two draws use separate random streams. We required at least 96 cells, at least ten points gained and two positive lower bounds. Only two of eight mandatory checks passed, reading verified numbers and solving at least 16/32 sums after unrelated edits. Ordered differences failed the same 16/32 minimum. Latency also failed.

A lookup and a calculation on the same record have different failure modes. Clean lookups of a revised entry improved for both its earlier value (116 → 123 of 256) and its latest value (125 → 209). For untouched entries the earlier queries improved (321 → 410 of 512) while the current queries regressed (360 → 343). In 121 of the 256 earlier queries about revised entries, III.2 returned the other version.

### Where the calculation failed

We inspected the first instruction at a supplied marker. The table counts both positions correct, accepting either order for a sum. The original selector and new refinement adjust address scores. Operation choice is measured separately.

| Out of 384 per row | Raw writer | With original selector | Final pair | Right operation | Both pair and operation | Proven program |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control sums | 0 | 233 | 233 | 384 | 233 | 233 |
| III.2 sums | 52 | 140 | 228 | 384 | 228 | 222 |
| Control differences | 0 | 221 | 221 | 384 | 221 | 221 |
| III.2 differences | 35 | 143 | 237 | 108 | 55 | 55 |

Within III.2 the final refinement repaired 239 pairs and damaged 57. Relative to the control the final count rose by only 11, from 454 to 465. The new writer chose addition on **276 of 384 differences**. Even a correct address pair cannot rescue that choice. On six sums the first instruction had the right operation and positions while the complete program failed. On all 491 wrong state calculations the reader accurately repeated the wrong return.

A fixed pair of positions could get at most 88/384 sums and 44/384 differences right. The newest entry belongs in 256 of each 384. The most common final pair for III.2 repeated the newest entry, on 38 sums and 40 differences. Repetitions at any one address occurred 116 times in total. The [aggregate](../figures/iii-deliberation-result.json) supplies every pair count, including less common patterns. Surpassing a fixed pair leaves substantial room for other shortcuts.

### What changes when the writer waits?

On **the same trained III.2 weights**, we also wrote after pass one at depth three (4,224 observations) and tested supplied markers and verified returns at depth two with first-pass writing (2,816 observations). At equal depth the delayed writer gains one pass before the calculation and loses one pass with the result.

| At depth three | Early | Later | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Right state positions with a marker /768 | 462 | 465 | 18 | 15 |
| Autonomous state calculations /768 | 268 | 277 | 21 | 12 |
| Autonomous routing calculations /128 | 39 | 42 | 3 | 0 |
| Autonomous list calculations /512 | 160 | 147 | 0 | 13 |
| All autonomous required questions /1,408 | 467 | 466 | 24 | 25 |

The call decision never switched. A different program appeared 114 times and the final response changed 79 times. Of 18 repaired address pairs, 16 brought a new success. Of 15 pairs lost, 11 cost a success. Among 447 pairs correct both ways, five calculations improved and one regressed. The remaining 288 pairs were wrong both ways.

With the same valid return features on 1,329 marker pairs, no reading switched between success and failure. Verified reading was perfect on all 1,408 in each of the three timing conditions. With a verified number, the median second-pass hidden-state norm fell from 753.42 to 734.76 under later writing. The median third-pass message norm was 159.07 versus 158.94. A change in magnitude alone cannot explain a decision. The two first-pass conditions produced identical marker programs. Comparing those two depths also changes the depth signal. The proposed contrast between two separately trained timing variants is inapplicable here.

### Routing, conditions and time

The new [training mix](DELIBERATION_DATA.md#procedural-supervision) associated a tracked word with 85.6% correct route labels under a keyword rule. The independent experiment replaces a neutral quoted label with an inactive arithmetic term, holding the operative request and facts fixed. A keyword-only rule gives 128/256 correct routes here. The label itself can influence a reply even if the decision to call stays fixed.

| 32 pairs each, neutral → arithmetic label | Control calls | III.2 calls | III.2 mean call probability | III.2 mean margin | III.2 successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two values, direct | 0 → 2 | 21 → 22 | .646 → .700 | 3.06 → 4.19 | 11 → 10 |
| Three values, direct | 2 → 1 | 26 → 26 | .776 → .816 | 4.35 → 5.80 | 5 → 5 |
| Two values, required | 16 → 17 | 32 → 32 | .9998 → .9998 | 14.36 → 14.74 | 12 → 12 |
| Three values, required | 28 → 28 | 32 → 32 | 1.000 → 1.000 | 18.92 → 18.99 | 11 → 7 |

The margin compares the call score with the strongest competing token. The probability columns are rounded. Of 95 false calls, 47 occurred with the neutral label. Only one pair switched from direct to calling and none switched back. For three-value calculations the label changed six programs and cost four successes with the route fixed. Unwanted calling on these particular forms extends well beyond the effect of the quoted word. The result cannot identify the effects of all arithmetic vocabulary.

| Correct at each offset /128 | Far below | One below | Equal | One above | Far above | Missing | Complete sets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Written number, III.1 | 35 | 38 | 39 | 39 | 38 | — | 0 |
| Written number, III.2 | 28 | 30 | 26 | 26 | 28 | — | 0 |
| Elapsed time, III.1 | 0 | 0 | 128 | 128 | 128 | 128 | 0 |
| Elapsed time, III.2 | 55 | 54 | 73 | 74 | 75 | 128 | 1 |

The written comparison changes sign, scale, branch order and predicate. Reversing the comparison changed the answer in 55 of 320 pairs. III.2 never solved both directions on the same values. It returned only the flag on 114 requests, only the cutoff on 19, their common value on 44 and the opposite branch on 137. Unwanted calls accounted for another 99. A rule using only equality and direction could score 384/640 while missing every complete set. The earlier sign test cannot establish a general comparison skill.

On time, III.2 recognized all 128 missing readings, yet gave a constant response across five present readings in 109 sets. A strategy using only availability and the majority branch could score 512/768. The control achieved 512, III.2 achieved 459. The answer changed between one below and equality three times. The signed yes-versus-no margin moved in the correct direction 29 times and had three distinct local values eight times. Its median change was zero. **No margin switched strictly from negative to positive.** In the only complete set, in the hours range with UTC absent, the scores tied at equality. This counts as an observed success under the frozen rule. Evidence for a reliable learned boundary is weak.

Reversing the time predicate yielded two correct replies in 30/320 present-time pairs. Toggling UTC changed the response in 51/384 pairs. On the separate 192 lookups where elapsed time was irrelevant, III.2 called every time. Twenty-six of 32 groups had identical replies throughout, zero had six clean answers. Consistent output can still be wrong.

### Lists, intermediate results and program proof

Every cell below has 32 questions. III.1 solved zero with proven programs across all 512. III.2 solved 147.

| List length | Sum | Minimum | Maximum | Sum then deduct | All four |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 32 | 15 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 0 |
| 6 | 0 | 28 | 8 | 0 | 0 |
| 8 | 32 | 32 | 0 | 0 | 0 |

With the marker supplied, III.2 used intermediate results in 384/512 programs. Every required input reached the last expression in 314. Against the reference length, 198 programs were shorter, 104 matched and 210 were longer. Length equality by itself earns no credit.

* All 128 plain sums used seven instructions. All 32 eight-value sums succeeded. All shorter sums failed. On three values, every input reached the last result, yet all 32 answers were wrong.
* On four values the writer emitted only two instructions for each minimum and maximum. No such tree can combine four inputs. Other lengths show why the [semantic audit](PROGRAM_AUDIT.md) allows provably equivalent reorderings.
* Every adjusted sum stopped after one write. The [training examples](DELIBERATION_DATA.md#which-presentation-choices-varied-together) did not supervise an eighth write. That gap affects the longest adjusted test. It cannot explain the failures on shorter lists by itself.

Of 250 III.2 list answers with the right number, 14 lacked even historical support. The other 236 comprised 78 reference programs, 69 structurally equivalent programs and **89 disproved by counterexample**. The control's one historically supported answer was also disproved. The next table covers all 1,408 questions requiring computation. Each credit requires an autonomous call and an exact terminated answer.

| Across 1,408 calculations | Historical credit | Of those, disproved | Reference | Other proof | Strict credit |
| --- | ---: | ---: | ---: | ---: | ---: |
| III.1 | 480 | 1 | 475 | 4 | 479 |
| III.2 | 555 | 89 | 396 | 70 | 466 |

The historical method would suggest a gain of 75. With proof the model lost 13. Of 158 III.2 invocations credited through numerical probes, 69 were proven and 89 disproved. No probed case remained finite-only or unresolved. The one such control invocation was disproved. All these exclusions came from lists. These figures describe actual programs on new questions. The [earlier adversarial checks](PROGRAM_AUDIT.md) describe evaluator vulnerability.

The III.2 calculator ran 1,408 times. Its result was wrong in 839, right without valid support in 103 and right with proof in 466. The reader faithfully repeated 838 of the 839 wrong returns. Giving either model a verified result produced 1,408/1,408 exact responses. Neither excellent numerical reading nor a working calculator makes the model a reliable autonomous problem solver.

### Challenges and decision

| Exploratory challenge | Control | III.2 | Proposed threshold |
| --- | ---: | ---: | ---: |
| Both lookups and both calculations | 8/64 | 4/64 | ≥48, zero false calls |
| Complete written contrasts | 0/128 | 0/128 | ≥64 |
| Complete time contrasts | 0/128 | 1/128 | ≥64 |
| Complete clean invariance groups | 1/32 | 0/32 | ≥30 |
| All four list tasks at each length | 0/32 each | 0/32 each | ≥16 each |

None of these five challenges passed. They were reported separately from mandatory acceptance. Both the native and independent mandatory decisions failed. The gain on several list lengths is real on this panel. It coexists with losses in reliable lookups, subtraction, routing and latency. **III.2 is a useful research checkpoint, with insufficient evidence to replace the qualified parent.**

## Cost and custody

The [training record](DELIBERATION_TRAINING.md) follows 27,208 updates from migration to the first complete batch reaching 30% of the natural plan. All 100,298,752 added text targets and 43,536 procedural presentations count once, including qualification. The shared III ledger retained every earlier charge.

| Rows | Work | Charged seconds |
| --- | --- | ---: |
| 454–456 | Preparation, transition assessment and migration | 1,076.762 |
| 457–459 | Qualification and training | 31,662.240 |
| 460 | Native review | 948.431 |
| 461–462 | Matched diagnostics | 1,302.396 |
| 463–464 | Independent questions and timing interventions | 1,073.143 |
| 465 | Verification | 81.249 |
| Total from unrounded rows | Complete release | **36,144.222** |

Verification closed at 11:10:37 UTC on December 18, 2026, 11.54 hours from receipt. Training ran at 3,167.77 natural targets per charged second, 3,246.36 per synchronized second. The 31 saves took 150.53 s. All 68 complete blocks cleared the registered speed threshold. Training peaked at 2.443 GiB of MLX allocation. The largest post-training peak was 3.378 GiB during the control diagnostic. The six assessment and verification receipts recorded AC power, no thermal warnings, 759.19 MiB of swap at closure and 1.44–1.48 seconds per restore.

| Campaign inventory | Binding stop | III.2 training end | Verified end |
| --- | ---: | ---: | ---: |
| Ledger row | 453 | 459 | 465 |
| Allocated bytes counted once per inode | 35,437,592,576 | 37,649,981,440 | 37,700,845,568 |
| Distinct inodes | 2,207 | 2,382 | 2,427 |
| Additional hard links | 68 | 80 | 80 |

The [closing inventory](../figures/iii-deliberation-result-storage.json) agrees with independent campaign accounting. All 2,263,252,992 bytes of net growth since row 453 fell under the successor. Assessment added 50,864,128 bytes without increasing tensor allocation. The 2,507 paths totalled 50,635,959,668 logical bytes, or 37,693,194,762 counting each inode once. Hard links alone would double-count 12,942,938,112 allocated bytes. This measure cannot determine exact APFS clone sharing or explain [earlier volume-wide fluctuations](PERFORMANCE.md).

At closure the Mac had 145.15 GiB physically free. The forecast including serialization and temporary space was 42,809,284,096 bytes, 921 MiB above the base and within the single contingency. The separate survey of worktrees, Git, environment and local caches grew from 802,213,888 to 831,283,200 bytes through row 465. Hashing 79 large files with same-size peers confirmed only the previously known pair of identical archival II logs. Both have historical references. No campaign files were retired. After rendering, removing 270 temporary page previews outside campaign storage reduced their measured allocation from 29,769,728 bytes to zero.

All twelve decisions are spent. Verification checked the signed [evidence chain](DELIBERATION.md), regenerated the sealed material and regraded saved invocations. The journal reaches 76,369 with no gap. The 75,349 and 76,369 generations and immutable pins remain intact. The model and optimizer reproduced the expected next work at text index 43,310, depth three, loss 3.6328024864196777. No incomplete publication remained. The release closed with 43,055.778 unused charged seconds and no authority for another job. The overall III pools have charged 162,457.738 broad seconds and 24,008.205 other seconds, leaving 418,334.057 seconds across both pools.

## Next experiment

**Test whether the writer can learn the same operation across different wordings and roles.** Keep the migrated 49,161 origin, architecture, optimizer, natural order, exposure, task mix and time budget fixed. Compare one separately authorized continuation with frozen III.2. Reuse the existing weights and optimizer moments. This proposal adds no parameters. Change the rendering of the practice material to break the [measured associations](DELIBERATION_DATA.md#which-presentation-choices-varied-together) among setting, operation, role order, note position, list length and time range. Use matched questions about both versions of the same entry within the existing lookup budget.

Reserve unfamiliar names, phrases and combinations before training. Include unseen ways to express subtraction and keep an inactive label fixed across opposite requests. Require the existing native and independent gates, including 96/192 state cells, a gain of at least ten points and positive paired lower bounds. Also require a positive paired lower bound for ordered differences on the new wording against III.2. Reject a gain confined to practiced language, or one with material routing, reading, language or latency losses. Keep list length and time transitions visible as separate challenges.

The reason to try this first is specific. The model often chose addition when subtraction was needed, repeatedly used fixed program lengths, and lost almost every reversed-role subtraction despite near-perfect familiar arithmetic. Delaying the writer alone at inference changed few correct pairs. These findings give limited reason to expand the model or replace the optimizer now. A comparable run at the measured rate would need about 8.8 training hours and roughly 10 charged hours including preparation and assessment. This is a planning estimate on the same Mac.

The full text plan still has 661,258,240 targets left. At unchanged cadence and speed that is about 58 training hours before assessment and stage changes. The next release would need fresh authority, a verified source, prospective criteria and sufficient reserves. The failed gates rule out the conditional five-hour continuation. No extra training or protected evaluation took place.
