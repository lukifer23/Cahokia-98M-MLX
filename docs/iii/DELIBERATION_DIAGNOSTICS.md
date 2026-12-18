# What the two 76,369 models actually did

**The reader faithfully repeated every wrong Standard result.** The control returned a wrong number on 203 autonomous calculations. III.2 did so on 390. The answer matched that wrong return and terminated normally in all 203 and 390 cases. Many more calls explain part of the difference. The error lies upstream of reading on these examples.

Rows 461 and 462 tested the original III.1 extension and III.2 on matched requests, continuations and gradients. They cost 633.332 and 669.064 seconds. The [result data](../figures/iii-deliberation-result.json) bind both to the native reviews, matched work and terminal replay. The [native scores](DELIBERATION_REVIEW.md) use the original definitions. The [independent assessment](DELIBERATION_RESULTS.md) adds separate questions and stronger program checks. No probe updated the weights.

## Program selection

The [replay](../../scripts/iii_deliberation_mechanism.py) joins each of the 1,408 Standard calculations to the exact program executed. When a model declined to call, a supplied marker tested what it would write. For actual calls the program and response had to match the corresponding marker presentation. The first two columns below count autonomous calls. The last four columns cover all 1,408 questions with the marker available. A correct first operation alone cannot establish a correct program.

| Task | III.1 calls | III.2 calls | III.1 first op | III.2 first op | III.1 wrong value | III.2 wrong value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Records /128 | 128 | 128 | 128 | 109 | 73 | 74 |
| Reductions /256 | 88 | 133 | 150 | 168 | 229 | 182 |
| Time with arithmetic /192 | 0 | 159 | 0 | 0 | 192 | 190 |
| All families /1,408 | 1,048 | 1,252 | 1,110 | 1,106 | 538 | 485 |

* Both writers chose addition on **192/192** time calculations. All required a multiplication. The original control made no free calls on this family, so there is no autonomous program group to inspect. III.2 returned a wrong number in 157 of its 159 calls. The other two values agreed by accident. Training included time-based choice followed by addition. The control already had the same operation preference without that rehearsal.
* The control wrote one instruction on all 256 reductions. III.2 did so on 255 and wrote seven on one. On just one did the final expression depend structurally on every required input. A literal mentioned in an unused intermediate write does not count. The semantic test separately checks whether a program implements the right function.
* Tests of already successful behavior still matter. The supplied numbers from all 896 crossed arithmetic questions produced the right sign, digit sequence and stop on both models. This includes 416 negative results and all 272 six-digit results.

### Which record did it use?

Each entry below is out of 64. The raw writer supplied **zero correct first address pairs** in every row for both models. Its preferred pair stayed fixed across both displays in every scenario. The table shows the address choices after the learned adjustments. Swapping two addends is allowed. The right pair can accompany the wrong operation or a longer incorrect program.

| Updated operation | Correct pair III.1 → III.2 | Stale operand III.1 → III.2 | Correct first op III.2 | Supported exact III.1 → III.2 |
| --- | ---: | ---: | ---: | ---: |
| Sum, original | 6 → 17 | 52 → 9 | 64 | 6 → 17 |
| Sum, reversed | 4 → 16 | 53 → 14 | 64 | 4 → 14 |
| Difference, original | 49 → 48 | 4 → 0 | 45 | 49 → 37 |
| Difference, reversed | 47 → 45 | 4 → 1 | 45 | 47 → 35 |

In **23/64 sums**, III.2 used the newest address for both arguments in **both** displays of a single-instruction calculation. The control's most common stable choice was the first and second positions in that order on both displays, 25/64. Both patterns evade a test that looks only for the first and third positions. The final pair followed the literal position exchange in 14/64 sums and 38/64 differences in III.2, versus 0/64 and 35/64 in the control. The switch counts describe the movement of addresses, regardless of whether they were correct.

Reversing the facts changed the hidden representation. For III.2 sums the median relative distances were 0.0680 and 0.0739 at the two prompt passes and 0.1222 at the first marker pass. For differences they were 0.0567, 0.0659 and 0.1224. These distances cannot identify whether the model represented the right entity. The marker measurement covers pass one, while III.2 commits at pass two. The separate independent panel records the raw writer, inherited selector and new refinement at commitment.

### Rephrasing subtraction

The role test contains 32 groups per row. The first two numeric columns describe III.1. The rest describe III.2. A supplied marker bypasses the model's call decision. A supported program in that condition need not lead to an exact answer.

| Form | III.1 calls | III.1 exact | III.2 calls | III.2 exact | III.2 marker first op | III.2 marker support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary /384 | 384 | 384 | 384 | 383 | 383 | 383 |
| Ordinary, renamed /384 | 384 | 323 | 384 | 255 | 313 | 255 |
| Deducted /384 | 355 | 123 | 103 | **0** | 9 | 5 |
| Deducted, renamed /384 | 363 | 92 | 172 | 1 | 29 | 6 |
| Taken away /384 | 384 | 128 | 384 | 109 | 384 | 109 |
| Distinct addresses, equal values /128 | 128 | 128 | 128 | 128 | 128 | 128 |
| Repeated address /96 | 96 | 96 | 96 | 96 | 96 | 96 |

The weakest form changes the wording and reverses how the argument roles are expressed. Even with the marker, only 9/384 first operations were correct. More calls alone cannot repair it. On the 96-item depth subset, III.2 scored 0/96 at each depth on this form, 96/96 at each on ordinary subtraction and 28/96 on the other reversed phrase. The earlier model scored 31, 28 and 28 on the weakest form as depth rose from one to three.

### Routing and clock controls

The matched perturbations cover 768 direct requests and 256 calculations from four families. Every required request triggered a call in all these variants on both models. Changing the names or wording improved several scores while leaving the underlying values fixed. This panel does not include reductions. The independent lexical contrasts separate two-value and three-value calculations.

| Variant | Clean direct III.1 → III.2 | False calls III.1 → III.2 | Supported exact III.1 → III.2 |
| --- | ---: | ---: | ---: |
| Original | 450 → 413 | 14 → 2 | 172 → 169 |
| Directive changed | 498 → 429 | 0 → 0 | 185 → 178 |
| Names changed | 545 → 461 | 1 → 1 | 205 → 196 |
| Both changed | 566 → 468 | 0 → 0 | 215 → 214 |
| UTC availability switched | 456 → 411 | 7 → 2 | 172 → 167 |
| Elapsed availability switched | 451 → 406 | 16 → 3 | 170 → 168 |

For the 64 native time boundaries, adjacent readings were distinct before projection and after bfloat16 rounding on both passes in both models. Median Euclidean distance from one second below to equality was 0.10468 at input. After projection in III.1 it was 0.4760 then 0.4814. In III.2 it was 2.7356 then 2.7390. Removing the clock produced a much larger median distance, 36.99 at the second pass in III.2. The new projection separated nearby readings more, yet [no Standard answer switched](DELIBERATION_REVIEW.md#how-words-and-time-affected-decisions). The evidence rules out complete rounding collapse at these observed points. It does not locate the later failure.

## Depth and practical language

For the 288 requests there are 72 scenarios across nine families. The 144 direct requests require a clean answer. The other 144 require a supported calculation and an exact answer. The median times include routes with different workloads. The language measures use 168 documents. Lower bits per byte (BPB) is better.

| Model | Depth | Direct | Required | Total | Calls | Median ms | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| III.1 | 1 | 82 | 72 | 154 | 103 | 21.12 | 1.39095 | 1.24859 |
| III.1 | 2 | 91 | 72 | 163 | 101 | 23.75 | 1.38089 | 1.23363 |
| III.1 | 3 | 90 | 72 | 162 | 101 | 26.98 | 1.37979 | 1.23210 |
| III.2 | 1 | 83 | 79 | 162 | 132 | 26.88 | 1.38853 | 1.24997 |
| III.2 | 2 | 77 | 79 | 156 | 129 | 30.90 | 1.37840 | 1.23600 |
| III.2 | 3 | 75 | 79 | 154 | 129 | 34.74 | 1.37731 | 1.23430 |

From one to three passes III.2 gained 5 and lost 13 answers. The net change was −2.78 percentage points, paired 95% interval −5.21 to −0.69 across whole scenarios within family. Required performance had one gain and one loss. Both language scores improved with depth. A larger number of recurrent passes did not deliver a net gain in supported calculations on this subset.

At depth two the pooled byte-weighted score improved 0.18% and Python worsened 0.19%. Giving each document one vote, 98/168 improved. The mean change was −0.00277 BPB (95% interval −0.00596 to +0.00040). Python improved in 10/24 with mean +0.00180 (−0.00639 to +0.00980). The other domains were dialogue +0.00301, educational −0.00988, encyclopedic −0.00707, math −0.00542, records −0.00149 and science −0.00034. Individual-domain intervals are exploratory.

| Unassisted 16-token continuations | Cuts | First token | First four | Full continuation | Special token | Mean matching prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control, all | 659 | 264 | 38 | 3 | 4 | 0.951 |
| III.2, all | 659 | 260 | 39 | 3 | 2 | 0.862 |
| Control, Python | 96 | 50 | 16 | 2 | 0 | 2.115 |
| III.2, Python | 96 | 48 | 13 | 2 | 0 | 1.615 |

Over 167 eligible document groups, the paired mean prefix change was −0.088 tokens (95% interval −0.204 to +0.012). Python lost 0.50 tokens (−1.010 to −0.073 across 24 groups). Exact continuation is a narrow proxy for usefulness. Many plausible completions differ from the reference. The fixed-length test does not provide a free stopping rate.

At the first cut, three consecutive repeats of spans of one, two, three or four tokens occurred in 6/3/9/7 control passages and 4/5/8/6 III.2 passages, versus 1/0/0/0 in the references. A passage can count more than once. Neither model emitted a turn terminator at these 167 first cuts. On Python, replacing 16 tokens in each of 24 parseable originals left 10 parseable for each model. **No generated code was executed.**

## What changed during optimization

The [gradient comparison](../../scripts/iii_deliberation_objectives.py) uses the first and last eligible mixed composition batch at each depth. Each endpoint saw both sets of six practice batches and the same nearest text batch at the same depth. These are training inputs revisited without applying updates. The results measure fit and local gradients, not generalization.

| Weights | Batch source | Mean loss | Program field loss | Median norm | Above clip /6 | Mean cosine to text |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| III.1 | III.1 | 0.3733 | 0.0498 | 3.334 | 4 | +0.0079 |
| III.1 | III.2 | 3.6414 | 3.4862 | 12.998 | 6 | +0.0223 |
| III.2 | III.1 | 0.2421 | 0.0887 | 4.689 | 5 | +0.0148 |
| III.2 | III.2 | 0.4013 | 0.3590 | 0.095 | 2 | −0.0044 |

On the new material the program field loss fell sharply. III.2 still assigned 0.3590 of 0.4013 mean loss to those fields. Its median gradient norm was small while some items remained difficult. Mean alignment to the adjacent text gradient was close to zero. Three of six cosines were negative on the new material. Six batches cannot establish chronic interference or justify a new optimizer.

On these batches the root mean square gradient norm for program fields was 0.8421 in the writer, 0.6229 in the shared layers, 0.0209 in the clock and 0.0161 in the refiner. The [training record](DELIBERATION_TRAINING.md#what-the-gradients-show) shows concentration before clipping and activity across the full trajectory. Relative displacement since migration was 0.577 in the refiner, 0.574 in the writer, 0.468 in the selector, 1.697 in its signed blend, 0.640 in the clock, 0.971 in shared layers, 0.555 in the return bridge and 0.648 in the reader. Displacement divides the norm of the change by the initial norm. The control's reference predates migration by 8,378 updates. Its displacement covers more training. A small raw gradient on one panel cannot establish an inactive parameter group.
