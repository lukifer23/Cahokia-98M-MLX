# Matched elementary training record

**11,459 of 12,536 applications** through update **39,706**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.

This publication accounts for 42,246,144 new natural targets and 18,320 event presentations. Cumulative natural exposure is 148,246,528 of 944,656,384. The last included checkpoint is `162cdd9d733fa5dea74515aee387ef338505f8b726e59e0f6e226dec246af415`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.

## Performance and losses

![Matched elementary training blocks](../figures/iii-retention-blocks.svg)

The largest absolute gap between matched natural loss averages is 0.004851 nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.

The synchronized rate is **3,259.70 natural targets/s**, including cold kernels and the first-step comparison. Of 28 complete blocks, 0 reached the slowdown warning threshold and 0 fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.

The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.

| Stream | Updates | Clipped | Median norm | After clipping | Median multiplier | Mean loss | Work prep (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 1,145 | 980 | 2.7340 | 1.0000 | 0.3658 | 0.3356 | 8.709 |
| text | 10,314 | 10,305 | 1.4991 | 1.0000 | 0.6671 | 3.4050 | 15.773 |

Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.

| Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: |
| 0.07087 | 0.08665 | 0.16214 | 0.01594 |

### Matched blocks

The next two tables compare only the first 11,200 steps of each arm. Each average weights event steps equally. Both arms use the same objective definitions. Their program lengths, requests and target distributions differ.

| Arm | Text clipped | Events clipped | Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 10,073/10,080 | 619/1,120 | 0.04103 | 0.05637 | 0.01630 | 0.00381 |
| Retention | 10,071/10,080 | 956/1,120 | 0.07105 | 0.08691 | 0.16199 | 0.01614 |

| Arm | Calls | Assistant | Fields | Places | Writer share | Selector share | Reader share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 5,544 | 71,285 | 22,176 | 34,173 | 0.572% | 0.114% | 12.015% |
| Retention | 6,228 | 77,053 | 27,600 | 37,129 | 3.519% | 0.594% | 14.299% |

Shares are mean fractions of squared event gradient norm. A pathway can receive gradients from multiple objectives. These fractions cannot attribute the loss difference to individual components.

## Delivered supervision

Of 16,112 routing labels, 6,362 (39.49%) require computation. The stream also supplied 2,208 results. Totals were 78,786 assistant labels, 28,184 writer fields and 37,975 numerical labels.

| Family | Plan | Applied | Depth 1 | Depth 2 | Depth 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 2,208 | 2,016 | 504 | 1008 | 504 |
| binding | 2,404 | 2,196 | 548 | 1100 | 548 |
| conditional | 2,000 | 1,840 | 460 | 920 | 460 |
| contrast | 996 | 912 | 228 | 456 | 228 |
| copy | 1,408 | 1,280 | 320 | 640 | 320 |
| echo | 2,416 | 2,208 | 552 | 1104 | 552 |
| edit | 2,004 | 1,828 | 456 | 916 | 456 |
| invariance | 1,604 | 1,472 | 368 | 736 | 368 |
| records | 2,000 | 1,828 | 456 | 916 | 456 |
| register | 1,008 | 912 | 228 | 456 | 228 |
| time | 1,200 | 1,092 | 272 | 548 | 272 |
| visible | 800 | 736 | 184 | 368 | 184 |

| Width | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Results | 1,076 | 3,318 | 1,467 | 1,215 | 760 | 734 |

## Pathway activity

The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.

| Group | Active | Mean share |
| --- | ---: | ---: |
| blend | 1,145 | 3.8056% |
| bridge | 1,145 | 5.1293e-06% |
| clock | 1,145 | 0.00036385% |
| embedding | 1,145 | 44.08% |
| final_norm | 1,145 | 0.15714% |
| message | 859 | 0.029349% |
| outer | 1,145 | 31.974% |
| reader | 1,145 | 14.229% |
| selector | 1,144 | 0.61118% |
| shared | 1,145 | 1.6636% |
| writer | 1,145 | 3.4501% |

For 36 sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.

| Tensor | P10 | Median | P90 |
| --- | ---: | ---: | ---: |
| `blend` | 0.06897% | 0.18443% | 0.41377% |
| `blocks.0.q.weight` | 0.11250% | 0.14192% | 0.15605% |
| `blocks.5.q.weight` | 0.17078% | 0.18708% | 0.20392% |
| `clock.weight` | 0.05008% | 0.06964% | 0.08612% |
| `embedding` | 0.07634% | 0.08327% | 0.09029% |
| `reader.output.weight` | 0.01856% | 0.04844% | 0.12454% |
| `reader.progress.remaining` | 0.01318% | 0.02273% | 0.04238% |
| `selector.conv` | 0.03286% | 0.09295% | 0.20371% |
| `writer.weight` | 0.01671% | 0.03765% | 0.05534% |

Clean means a correct direct answer without a call. Joint means the autonomous model called, executed a supported computation and generated the exact terminated answer. These small samples only track health.

## Fixed quarter checks

![Measurements on the same fixed sample](../figures/iii-retention-checks.svg)

Each row uses 96 development roots, 28 document groups and 4 Python groups. Independent scenarios per family are limited to 8. A single root can account for several requests. Both references use this same subset of their completed reviews.

| Arm or update | Clean | False calls | Joint | Record direct | Record joint | Time direct | Edit joint | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 92/152 | 0 | 77/176 | 12/16 | 9/16 | 12/32 | 26/32 | 1.3386 | 1.1999 |
| Old elementary | 61/152 | 0 | 63/176 | 5/16 | 0/16 | 0/32 | 32/32 | 1.3275 | 1.2126 |
| 31,381 | 88/152 | 5 | 87/176 | 16/16 | 4/16 | 12/32 | 30/32 | 1.3520 | 1.2351 |
| 34,515 | 86/152 | 0 | 105/176 | 14/16 | 5/16 | 8/32 | 32/32 | 1.3510 | 1.2032 |
| 37,649 | 86/152 | 0 | 93/176 | 9/16 | 8/16 | 12/32 | 32/32 | 1.3463 | 1.2317 |

The first six measures concern requests requiring computation. The last column supplies a verified numerical return and scores exact output separately.

| Arm or update | Called | Valid | Wrong value | Accidental | Supported | Joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 144/176 | 144 | 64 | 3 | 77 | 77 | 184/184 |
| Old elementary | 128/176 | 128 | 65 | 0 | 63 | 63 | 180/184 |
| 31,381 | 159/176 | 159 | 65 | 5 | 89 | 87 | 182/184 |
| 34,515 | 141/176 | 141 | 34 | 2 | 105 | 105 | 183/184 |
| 37,649 | 147/176 | 147 | 52 | 2 | 93 | 93 | 184/184 |

For checks with verified-return errors, this table scores only those errors. The last column counts correct place selections across target digits.

| Update | Errors | Sign correct | Width correct | Magnitude correct | Terminated | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,381 | 2 | 2 | 0 | 0 | 2 | 4/10 |
| 34,515 | 1 | 1 | 1 | 0 | 1 | 4/5 |

The two direct requests ask for the same key. One revision changes that key and the other changes its neighbor. Each scenario also tests two calculations. The operation and address columns score the first instruction among autonomous calls. Structurally equivalent programs are a subset of joint successes, including sums with exchanged operand order. The marker column supplies dispatch. The verified column supplies the answer payload.

| Arm or update | Key changed | Neighbor changed | Both | Newest twice |
| --- | ---: | ---: | ---: | ---: |
| Corrected | 7/8 | 5/8 | 4/8 | 1/8 |
| Old elementary | 5/8 | 0/8 | 0/8 | 5/8 |
| 31,381 | 8/8 | 8/8 | 8/8 | 0/8 |
| 34,515 | 6/8 | 8/8 | 6/8 | 0/8 |
| 37,649 | 3/8 | 6/8 | 2/8 | 1/8 |

| Arm or update | Request | Called | Right opcode | Ordered addresses | Joint | Of which structurally equivalent | Marker joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | sum | 8/8 | 8 | 4 | 4 | 0 | 4 | 8 |
| Corrected | difference | 8/8 | 8 | 5 | 5 | 0 | 5 | 8 |
| Old elementary | sum | 1/8 | 0 | 0 | 0 | 0 | 0 | 7 |
| Old elementary | difference | 8/8 | 8 | 0 | 0 | 0 | 0 | 8 |
| 31,381 | sum | 8/8 | 8 | 3 | 3 | 0 | 3 | 8 |
| 31,381 | difference | 8/8 | 8 | 1 | 1 | 0 | 1 | 8 |
| 34,515 | sum | 8/8 | 8 | 1 | 1 | 0 | 1 | 8 |
| 34,515 | difference | 8/8 | 8 | 4 | 4 | 0 | 4 | 8 |
| 37,649 | sum | 8/8 | 8 | 0 | 4 | 4 | 4 | 8 |
| 37,649 | difference | 8/8 | 8 | 4 | 4 | 0 | 4 | 8 |

Each of eight time scenarios uses identical text before, at and after the boundary. A transition requires all three replies correct. The last column counts false calls on a separate set of eight integrated requests that lack the elapsed time needed to compute.

| Arm or update | Constant | Changed at boundary | Transition | Missing correct | Integrated false calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corrected | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| Old elementary | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| 31,381 | 8/8 | 0/8 | 0/8 | 0/8 | 5/8 |
| 34,515 | 8/8 | 0/8 | 0/8 | 8/8 | 0/8 |
| 37,649 | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |

The extra 16 independent crossed roots alternate five and six digits. The verified condition supplies the correct result. Neither panel controls the stopping point.

| Arm or update | Digits | Supported | Joint | Verified sign | Verified width | Verified stop | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 5 | 8/8 | 6/8 | 8/8 | 7/8 | 8/8 | 6/8 |
| Corrected | 6 | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 | 7/8 |
| 31,381 | 5 | 8/8 | 2/8 | 8/8 | 2/8 | 8/8 | 2/8 |
| 31,381 | 6 | 8/8 | 4/8 | 8/8 | 8/8 | 8/8 | 4/8 |
| 34,515 | 5 | 8/8 | 6/8 | 8/8 | 8/8 | 8/8 | 6/8 |
| 34,515 | 6 | 8/8 | 3/8 | 8/8 | 8/8 | 8/8 | 3/8 |
| 37,649 | 5 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| 37,649 | 6 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |

## Timed health checks

Each row uses 12 development roots, 14 document groups and 2 Python groups. Independent scenarios per family are limited to 1. A single root can account for several requests. Both references use this same subset of their completed reviews.

| Arm or update | Clean | False calls | Joint | Record direct | Record joint | Time direct | Edit joint | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 11/18 | 0 | 11/23 | 1/2 | 2/2 | 2/4 | 2/4 | 1.3660 | 1.2458 |
| Old elementary | 6/18 | 0 | 11/23 | 1/2 | 0/2 | 0/4 | 4/4 | 1.3571 | 1.2466 |
| 28,478 | 11/18 | 0 | 9/23 | 2/2 | 1/2 | 2/4 | 2/4 | 1.3554 | 1.2143 |
| 30,076 | 12/18 | 0 | 11/23 | 2/2 | 1/2 | 1/4 | 3/4 | 1.3533 | 1.2247 |
| 31,675 | 10/18 | 0 | 14/23 | 2/2 | 1/2 | 2/4 | 4/4 | 1.3895 | 1.2876 |
| 33,275 | 10/18 | 0 | 12/23 | 2/2 | 1/2 | 1/4 | 4/4 | 1.3637 | 1.2685 |
| 34,872 | 10/18 | 0 | 15/23 | 2/2 | 1/2 | 1/4 | 4/4 | 1.3732 | 1.2496 |
| 36,435 | 9/18 | 0 | 13/23 | 1/2 | 1/2 | 2/4 | 4/4 | 1.3802 | 1.2823 |
| 38,002 | 11/18 | 0 | 15/23 | 2/2 | 1/2 | 1/4 | 4/4 | 1.3726 | 1.2611 |
| 39,567 | 11/18 | 0 | 13/23 | 2/2 | 1/2 | 2/4 | 4/4 | 1.3906 | 1.3198 |

The first six measures concern requests requiring computation. The last column supplies a verified numerical return and scores exact output separately.

| Arm or update | Called | Valid | Wrong value | Accidental | Supported | Joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 19/23 | 19 | 7 | 1 | 11 | 11 | 24/24 |
| Old elementary | 18/23 | 18 | 7 | 0 | 11 | 11 | 24/24 |
| 28,478 | 19/23 | 19 | 9 | 1 | 9 | 9 | 24/24 |
| 30,076 | 19/23 | 19 | 5 | 0 | 14 | 11 | 21/24 |
| 31,675 | 20/23 | 20 | 4 | 1 | 15 | 14 | 23/24 |
| 33,275 | 18/23 | 18 | 6 | 0 | 12 | 12 | 23/24 |
| 34,872 | 19/23 | 19 | 3 | 1 | 15 | 15 | 24/24 |
| 36,435 | 19/23 | 19 | 4 | 0 | 15 | 13 | 22/24 |
| 38,002 | 18/23 | 18 | 3 | 0 | 15 | 15 | 24/24 |
| 39,567 | 18/23 | 18 | 5 | 0 | 13 | 13 | 24/24 |

For checks with verified-return errors, this table scores only those errors. The last column counts correct place selections across target digits.

| Update | Errors | Sign correct | Width correct | Magnitude correct | Terminated | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30,076 | 3 | 3 | 3 | 0 | 3 | 2/5 |
| 31,675 | 1 | 1 | 1 | 0 | 1 | 1/2 |
| 33,275 | 1 | 0 | 1 | 1 | 1 | 2/2 |
| 36,435 | 2 | 2 | 2 | 0 | 2 | 2/4 |

## Exposure needed after the matched comparison

The first whole text update inside the 30% band would be update 76,369, at 283,398,144 cumulative natural targets. Under the registered cadence this requires 131,182,592 more targets beyond 40,783 across 32,027 text and 3,559 event applications. It also requires separate scientific eligibility and authorization.

## Opening and provenance

The [first state](PERFORMANCE.md#retention-qualification-on-metal) matched the original control checkpoint at 28,248 after 5 native gradient projections. The next eight steps also matched the control’s recorded scientific fields. The control retained no tensor image at step nine. The first different event arrived at 28,257.

The [reader](../../scripts/retention/progress.py) checks the recorded work and publication chain. Reproduce this page and both plots with `uv run --frozen python -m scripts.retention.trajectory`. See [private verification](OPERATIONS.md#retention-training-evidence) for custody requirements.
