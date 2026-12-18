# Cahokia III.2 · Native results at 76,369

**III.2 improved call discipline but missed the recovery targets.** It kept all 896 arithmetic challenges, including the 400 long results. Against the equal-exposure control it made 22 fewer unnecessary calls on Standard and seven fewer on transfer. It lost 30 clean Standard number lookups and one current calculation. The fallback remains the revised III.1 model at 40,783.

[Native data](../figures/iii-deliberation-review.json) · [Reference data](../figures/iii-deliberation-baseline.json) · [Training](DELIBERATION_TRAINING.md) · [Decision rules](DELIBERATION_PROTOCOL.md#decision) · [Illustrated paper](../Cahokia-III-Deliberation.pdf)

Row 460 closed at 10:19:25 UTC on December 18, 2026. It took 948.431 charged seconds, including a 1.471-second restoration. The original next-work proof, model and optimizer reproduced at the [pinned checkpoint](DELIBERATION.md#training-closed-at-30). The native review made no optimizer updates. It recorded 5,689 Standard and 5,696 transfer presentations across 768 scenarios each. The matched probes, independent research panel and terminal replay have separate receipts.

## Two reference points and an equal-exposure control

The revised parent and migration source saw less text. The two 76,369 models saw the same text in the same order. Architecture and practice changed together. These results describe one trajectory. The partial III.1 Binding comparison was never completed.

| Task | Out of | Parent 40,783 | Source 49,161 | Control 76,369 | III.2 76,369 | Change vs control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard clean numbers | 896 | 651 | 686 | 553 | 523 | −30 |
| Standard current calculation | 128 | 90 | 68 | 55 | 54 | −1 |
| Standard supported exact | 1,408 | 900 | 871 | 843 | 847 | +4 |
| Standard all clean direct | 1,216 | 747 | 814 | 759 | 697 | −62 |
| Standard unnecessary calls | 1,216 | 0 | 2 | 24 | 2 | −22 |
| Standard verified return | 1,472 | 1,471 | 1,472 | 1,472 | 1,471 | −1 |
| Transfer clean numbers | 896 | 612 | 567 | 555 | 562 | +7 |
| Transfer current calculation | 128 | 94 | 71 | 65 | 58 | −7 |
| Transfer supported exact | 1,408 | 937 | 914 | 897 | 896 | −1 |
| Transfer all clean direct | 1,216 | 708 | 695 | 756 | 739 | −17 |
| Transfer unnecessary calls | 1,216 | 0 | 164 | 11 | 4 | −7 |
| Transfer verified return | 1,472 | 1,472 | 1,472 | 1,472 | 1,472 | 0 |

**Why 523 rather than 524?** The numerical summary counts 524 correctly terminated Standard answers. One record answer followed an unnecessary call. The paired definition requires a clean direct answer. The reporter now checks both counts by family against actual dispatch. The other unnecessary call was on a binding request and gave a wrong answer. The two calls affected two of 464 direct scenarios. On transfer, all four unnecessary calls produced wrong answers across four scenarios, one action, one binding and two record requests.

### Matched changes

Each triple gives gains / losses / ties. At scenario level these count positive, negative and zero net changes. The last columns are percentage points. [Two independent counts](../../scripts/iii_native_pairs.py) agree. The registered 2,000 draws resample complete scenarios within families, keeping 336 scenarios for 896 clean number lookups and 64 for 128 current computations. Neither primary Standard interval lies strictly above zero. The intervals describe scenario sampling, with no estimate of variation across model seeds.

| Task | Reference | Questions | Scenarios | Change | Paired 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard lookup | Parent | 91 / 219 / 586 | 33 / 119 / 184 | −14.29 | −17.86 to −10.60 |
| Standard current | Parent | 11 / 47 / 70 | 10 / 35 / 19 | −28.12 | −39.84 to −16.41 |
| Standard lookup | Source | 65 / 228 / 603 | 13 / 140 / 183 | −18.19 | −21.43 to −14.96 |
| Standard current | Source | 15 / 29 / 84 | 12 / 24 / 28 | −10.94 | −21.09 to −1.56 |
| Standard lookup | Control | 164 / 194 / 538 | 76 / 99 / 161 | −3.35 | −7.48 to +0.67 |
| Standard current | Control | 19 / 20 / 89 | 18 / 16 / 30 | −0.78 | −10.94 to +8.59 |
| Transfer lookup | Parent | 142 / 192 / 562 | 67 / 99 / 170 | −5.58 | −9.04 to −1.90 |
| Transfer current | Parent | 3 / 39 / 86 | 3 / 33 / 28 | −28.12 | −37.50 to −19.53 |
| Transfer lookup | Source | 150 / 155 / 591 | 66 / 95 / 175 | −0.56 | −4.58 to +3.35 |
| Transfer current | Source | 6 / 19 / 103 | 5 / 17 / 42 | −10.16 | −17.97 to −3.12 |
| Transfer lookup | Control | 186 / 179 / 531 | 86 / 91 / 159 | +0.78 | −3.12 to +4.80 |
| Transfer current | Control | 9 / 16 / 103 | 8 / 15 / 41 | −5.47 | −13.28 to +3.12 |

## Where answers changed

| Clean direct family | Out of | Standard control → III.2 | Transfer control → III.2 |
| --- | ---: | ---: | ---: |
| Single actions | 128 | 92 → 110 | 96 → 108 |
| Named quantities | 256 | 156 → 179 | 154 → 209 |
| Conditional choice | 256 | 94 → 48 | 93 → 36 |
| Copying | 64 | 64 → 64 | 64 → 64 |
| Irrelevant context | 64 | 39 → 46 | 48 → 58 |
| Latest record | 128 | 108 → 76 | 111 → 87 |
| Time only | 256 | 192 → 160 | 192 → 160 |
| Missing time in a calculation | 64 | 14 → 14 | 9 → 17 |

The first six families make up numerical retrieval. On Standard, gains of 18, 23 and 7 were outweighed by losses of 46 on conditionals and 32 on current records. Transfer gains were concentrated in named quantities. The native conditional tasks classify the sign of ±1 and switch the predicate. They cannot establish general threshold comparison. III.2 solved no entire Standard four-member conditional group.

| Required family | Out of | Standard control → III.2 | Transfer control → III.2 |
| --- | ---: | ---: | ---: |
| Single action | 128 | 117 → 115 | 128 → 128 |
| Edited programs | 256 | 256 → 254 | 256 → 256 |
| Register programs | 256 | 256 → 255 | 256 → 254 |
| Irrelevant context | 192 | 159 → 168 | 192 → 190 |
| Current calculation | 128 | 55 → 54 | 65 → 58 |
| Reduction | 256 | 0 → 1 | 0 → 10 |
| Time and arithmetic | 192 | 0 → 0 | 0 → 0 |

The registered rule requires a supported computation and an exact terminated answer on the same request. The first failed step partitions the Standard cases into 156 declined calls, 390 wrong returns, 14 accidental matches, one answer failure after supported execution and 847 successes. Transfer had 117 declines, 378 wrong returns, 17 accidental matches and 896 successes. Neither split had an invalid or overflowing invoked program in this test. The model sometimes answered a required question correctly without calling (37 and 34 cases) or after an unsupported calculation (14 and 17). Neither path earned supported credit.

### State after a correction

On the 64 Standard sums, the writer chose addition all 64 times. It selected the newest literal twice in **37/64** original displays and used an obsolete operand in 9/64. The same duplicate-newest choice occurred on 43/64 transfer sums. In ordered differences III.2 chose the right operation on only 45/64 Standard cases, and chose the newest address twice in 16. These observations can overlap. Failure to solve a revision is not always use of a stale number.

| Standard calculation | Original | Reversed | Both | Neither | Control both | Required both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sum /64 | 17 | 14 | 8 | 41 | 0 | 32 |
| Ordered difference /64 | 37 | 35 | 29 | 21 | 35 | 54 |

The original grammar revises the first entity for sums and the second for differences. Reversal tests display sensitivity within that grammar. It cannot establish transfer to arbitrary revision sides. On a separate four-question history check III.2 recovered the current changed record in 62/64 Standard cases but the untouched record in only 14/64. It retrieved the two old values in 44 and 45 cases. Only 10/64 scenarios passed all four, down from 36 at migration. Transfer had 63, 21, 45 and 50 respectively, with 12/64 complete, down from 46.

### How words and time affected decisions

Each entry gives calls / questions, then the mean probability of the call token and its mean score margin over the best alternative. The numbers come from the actual first-token distributions, including cases where the model declined.

| Request | Standard | Transfer |
| --- | ---: | ---: |
| All direct | 2/1,216 · 0.0053 · −10.91 | 4/1,216 · 0.0046 · −12.41 |
| Required with arithmetic word | 1,004/1,004 · 0.9990 · +22.20 | 997/998 · 0.9987 · +22.25 |
| Without word, edit | 84/84 · >0.9999 · +20.53 | 90/90 · >0.9999 · +20.86 |
| Without word, reduction | 5/128 · 0.0652 · −5.95 | 22/128 · 0.1599 · −4.34 |
| Without word, time calculation | 159/192 · 0.6420 · +1.54 | 182/192 · 0.7300 · +1.97 |

All direct cases lack the tracked word. The native data do not isolate a word's causal effect. Calling rose sharply on time calculations compared with [the source](DELIBERATION_BASELINE.md), but **none** of the 192 supplied-marker programs in either split selected the reference operation. [Training](../../scripts/deliberation/scenarios.py) rehearsed time selection followed by addition. The native [integrated task](../../src/cahokia/iii/events.py) revises a rate, selects by time and multiplies by quantity. That exact composition was absent from the new time rehearsal.

In 64 direct Standard clock scenarios the model preferred the missing token every time the clock disappeared. The median shift in its margin was +16.79. Across the adjacent time boundary the oriented margin increased 16 times, stayed exactly level 37 times and decreased 11 times. Its median change was zero. No margin crossed, no first token switched and no group passed. All 64 kept an identical answer over the three present readings. The model solved 32/32 before and 0/32 at or above for each offset under “at least”. It solved 0/32 before and 32/32 at each other present offset under “below”. These counts and 64 correct missing cases give 160/256. Detecting an absent clock and acting on its value are distinct.

## Checking computational support

The [supplemental checker](PROGRAM_AUDIT.md) re-executes the actual programs in bounded WebAssembly. Each score below requires an exact terminated answer. The original registered grades remain unchanged. Strict credit requires the reference or a proven equivalent. The last three columns partition the original numerically probed successes.

| III.2 · /1,408 | Registered | Strict | Probed and proven | Disproved | Finite only or unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard autonomous | 847 | 846 | 0 | 1 | 0 |
| Standard with marker | 882 | 847 | 1 | 35 | 0 |
| Transfer autonomous | 896 | 886 | 0 | 10 | 0 |
| Transfer with marker | 913 | 886 | 0 | 27 | 0 |

The counterexamples remove every credited autonomous reduction in both splits. Supplying the call marker leads to one genuinely equivalent reduction on Standard and zero on transfer. On Standard the writer omitted 723 of 982 reference reduction instructions and matched only 3 of 726 intermediate references. Transfer missed 721 of 977 instructions and matched none of 721 intermediate references. These are order-sensitive diagnostics. The strict audit accepts different legal orders when equivalence is proven. The earlier [targeted retrospective checks](DELIBERATION_BASELINE.md#counterexamples-to-the-historical-numerical-probes) cover the probed subset at the parent and control. Only the migration source and III.2 have an audit of every required native call in this series.

## Reading a returned number

Supplying a marker recovered 35 of the original 561 Standard failures and 17 of the 512 transfer failures under the registered rule. Supplying the correct number let the model answer 560 and 512 of those same failures respectively. This isolates a large gap before reading. The two interventions differ and their counts cannot be added.

On Standard, all 1,472 verified answers terminated and all 3,462 magnitude digits matched. The sole error was the sign of a one-digit negative number. All 14 zero cases passed. Transfer passed all 1,472 verified cases including 16 zeros and 3,624 magnitude digits. Both models at 30% solved the separate 896 crossed arithmetic challenges autonomously, including all 128 five-digit and 272 six-digit results.

III.2 read the swapped returns in 64/64 on each panel and the sign inversions in 57/57 Standard and 64/64 transfer. The denominator changes because only exact nonzero sign pairs qualify. Removing the return produced a number-shaped output each time, with **zero normal stops in 64 trials per panel**. This intervention tests missing features. It cannot establish behavior on arbitrary corrupt returns.

## Language

The panels reuse these documents. Lower bits per byte means better text prediction. The pooled score weights by bytes. Both one-percent limits pass on unrounded values. The smaller differences within individual domains are descriptive.

| Domain | Groups | Parent | Source | Control | III.2 | Relative to control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dialogue | 24 | 1.673174 | 1.681053 | 1.663802 | 1.661521 | −0.14% |
| Educational | 24 | 1.296104 | 1.306335 | 1.260480 | 1.251277 | −0.73% |
| Encyclopedic | 24 | 1.489421 | 1.522944 | 1.519609 | 1.514948 | −0.31% |
| Math | 24 | 1.374781 | 1.383713 | 1.365988 | 1.358596 | −0.54% |
| Python | 24 | 1.255907 | 1.264767 | 1.233629 | 1.236003 | +0.19% |
| Records | 24 | 1.468821 | 1.471215 | 1.459522 | 1.458512 | −0.07% |
| Science | 24 | 1.413456 | 1.410655 | 1.405151 | 1.404429 | −0.05% |
| Pooled | 168 | 1.394702 | 1.402536 | 1.380893 | 1.378396 | −0.18% |

## Native conclusion and replay

Foundation passed 10/10 and elementary passed 14/14. Companion passed 12/13, missing the zero-false-call condition. The stricter requirements missed both primary lower bounds and all six recovery goals. This precludes composition. See the [matched diagnostics](DELIBERATION_DIAGNOSTICS.md) and [final comparison](DELIBERATION_RESULTS.md) for the independent tests and decision. The protected tier stays sealed.

```sh
set -o pipefail
uv run --frozen python -m scripts.iii_deliberation_report review | cmp - docs/figures/iii-deliberation-review.json
uv run --frozen python -m unittest tests.iii.test_deliberation_review
```

For reconstruction on the original host add `--private` with both locks free. The [reporter](../../scripts/iii_deliberation_review.py) joins the authenticated invocations to admitted requests and compares paired outcomes. No generation or new evaluation is required.
