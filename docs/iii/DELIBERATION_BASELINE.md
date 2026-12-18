# Deliberation · what the successor inherited

**One assessment at 49,161, before migration.** Row 455 closed in 973.342 charged seconds with the model, optimizer, cursor and journal unchanged. The [aggregate](../figures/iii-deliberation-baseline.json) binds this observation to the [verified transition](BINDING_TRAINING.md) and the [prospective design](DELIBERATION_PROTOCOL.md). The operator ended Binding early. Its original equal-exposure question has no verdict.

## What changed before migration

All three columns used the same development requests. They have different natural exposures. The revised 40,783 model is the qualified fallback. The two later checkpoints descend separately from it. The 76,369 control matches the intended III.2 milestone.

| Measure | Revised 40,783 | Transition 49,161 | Control 76,369 |
| --- | ---: | ---: | ---: |
| Standard clean numerical retrieval /896 | 651 | **686** | 553 |
| Standard current computation /128 | **90** | 68 | 55 |
| Standard supported exact /1,408 | **900** | 871 | 843 |
| Standard unnecessary calls /1,216 | **0** | 2 | 24 |
| Transfer clean numerical retrieval /896 | **612** | 567 | 555 |
| Transfer current computation /128 | **94** | 71 | 65 |
| Transfer supported exact /1,408 | **937** | 914 | 897 |
| Transfer unnecessary calls /1,216 | **0** | 164 | 11 |
| Current sums on both displays /64 | 0 | 0 | 0 |
| Ordered differences on both displays /64 | **54** | 51 | 35 |
| Standard verified reading /1,472 | 1,471 | **1,472** | **1,472** |
| Pooled bits per byte, lower is better | 1.39470 | 1.40254 | **1.38089** |
| Python bits per byte, lower is better | 1.25591 | 1.26477 | **1.23363** |

The transition preserved 896/896 crossed computations and all 256 edits and 256 register programs on each panel. It passed the 14 elementary inequalities. Across the focused historical retrieval questions it solved all four questions in 36/64 development scenarios and 46/64 transfer scenarios. In contrast, its Standard decisions never crossed the elapsed boundary. On both comparison directions it answered correctly at equality and after, missed every preceding value and missed every missing-time case. Neither time-only nor integrated computation solved any complete group.

### Same questions before and after

The counts are presentation gains, losses and ties at the transition relative to each reference. We estimated changes in percentage points by drawing whole scenarios with replacement within families 2,000 times, using 336 roots and 896 presentations for numerical retrieval and 64 roots and 128 presentations for current computation. The [independent recount](../../scripts/iii_native_pairs.py) also saves aggregate root changes and bootstrap distributions. These intervals describe question sampling at fixed checkpoints. They do not measure variation across training seeds.

| Panel and measure | Reference | Gains | Losses | Ties | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard numerical | 40,783 | 173 | 138 | 585 | +3.91 | +1.23 to +6.70 |
| Standard current | 40,783 | 12 | 34 | 82 | −17.19 | −25.78 to −7.81 |
| Transfer numerical | 40,783 | 178 | 223 | 495 | −5.02 | −9.15 to −0.78 |
| Transfer current | 40,783 | 9 | 32 | 87 | −17.97 | −26.56 to −9.38 |
| Standard numerical | 76,369 | 265 | 132 | 499 | +14.84 | +10.94 to +18.64 |
| Standard current | 76,369 | 16 | 3 | 109 | +10.16 | +3.91 to +16.41 |
| Transfer numerical | 76,369 | 219 | 207 | 470 | +1.34 | −3.24 to +6.14 |
| Transfer current | 76,369 | 11 | 5 | 112 | +4.69 | −1.56 to +11.72 |

## Where the computation failed

On Standard, 270 required calls were declined, 256 returned the wrong value, 11 accidentally matched and 871 produced a historically supported exact answer. Supplying the call marker raised the last count by six. Supplying the verified result allowed the model to read all 537 otherwise missed answers. On transfer the respective counts were 256, 224, 14 and 914. Reading a supplied number and choosing a valid computation are separate achievements.

All 64 original current sums dispatched and chose addition. The model chose the first and second slots in 49 cases, the first and third in three and the third and second in 12. The first two patterns included an obsolete number in 52/64. The old fixed-slot diagnostic returned zero across both displays. That statistic missed the prevalence of the first pair. For ordered differences, all 64 dispatched and chose subtraction. The right address was correct throughout. Eight cases reused the third address on both sides. Supplying the marker rescued none of these 60 record failures. Supplying the number rescued all 60. This locates the observed error at operand choice without isolating its internal neural cause.

The transfer model called unnecessarily 164 times across 79/464 direct roots, including 88 binding requests, 46 actions, 16 invariance checks, 12 record requests and two integrated requests. None of those calls produced a correct finished answer.

| Required task at 49,161 | Standard calls | Transfer calls |
| --- | ---: | ---: |
| With a tracked arithmetic word | 1,004/1,004 | 998/998 |
| Without one, edited program | 84/84 | 90/90 |
| Without one, reduction | 47/128 | 64/128 |
| Without one, time with calculation | 3/192 | 0/192 |

Calls come from the observed decisions on the same examples. All direct requests lacked the tracked words. Task and wording vary together. These results cannot isolate causal reliance on the cue. The [independent panel](GENERALIZATION.md) separates them.

## Counterexamples to the historical numerical probes

The [supplemental verifier](PROGRAM_AUDIT.md) reran real programs using bounded WebAssembly. Every historically `probed` program in these observations had a counterexample. The unresolved count and the count surviving stronger checks were zero in every row. The two conditions can share a program, so their counts must stay separate.

| Panel | Checkpoint | Autonomous supported exact /1,408 | Disproved among these | After exclusions | Supplied marker exact with support /1,408 | Disproved among these |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 40,783 | 900 | 16 | 884 | 914 | 30 |
| Standard | 49,161 | 871 | 12 | 859 | 877 | 18 |
| Standard | 76,369 | 843 | 0 | 843 | 851 | 8 |
| Transfer | 40,783 | 937 | 16 | 921 | 944 | 23 |
| Transfer | 49,161 | 914 | 11 | 903 | 922 | 19 |
| Transfer | 76,369 | 897 | 0 | 897 | 901 | 4 |

For the two historical models this is a targeted recheck of the `probed` subset. The [trace replay](../../scripts/iii_native_semantics.py) matched the original Standard marker tapes or recovered identical program digests using checked traces and retained instruction fields. Two control marker invocations, one per panel, needed field recovery. Each reconstructed tape had to reproduce the fingerprint, field comparisons, execution, answer and original support classification. The remaining historical successes have not all been proved structurally.

For 49,161, the new capture retained every invoked program privately and the audit covered every required request. Standard had 856 exact-reference and three structurally equivalent successes. Transfer had 903 exact-reference successes. All 12 Standard and 11 transfer reduction successes under the historical definition were disproved. Strict autonomous reduction success was zero on both panels. Published historical grades stay unchanged.

## Reproduction

```sh
set -o pipefail
uv run --frozen python -m scripts.iii_deliberation_report baseline | cmp - docs/figures/iii-deliberation-baseline.json
```

Add `--private` only while both locks are free on the campaign host. The reporter authenticates the assessment and original development records, reruns the targeted program checks, joins the exact presentation identities and repeats both paired calculations. It never runs the model. The [preparation record](DELIBERATION_DATA.md) fixes what follows this measurement.
