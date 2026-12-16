# Matched elementary training record

**10,432 of 12,536 applications** through update **38,679**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.

This publication accounts for 38,457,344 new natural targets and 16,688 event presentations. Cumulative natural exposure is 144,457,728 of 944,656,384. The last included checkpoint is `981aacac062c516b4cda019a6d017793d6c7deb77e29c11ad51aa07f1d0a6cd9`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.

## Performance and losses

![Matched elementary training blocks](../figures/iii-retention-blocks.svg)

The largest absolute gap between matched natural loss averages is 0.004851 nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.

The synchronized rate is **3,263.35 natural targets/s**, including cold kernels and the first-step comparison. Of 26 complete blocks, 0 reached the slowdown warning threshold and 0 fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.

The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.

| Stream | Updates | Clipped | Median norm | After clipping | Median multiplier | Mean loss | Work prep (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 1,043 | 897 | 2.7887 | 1.0000 | 0.3586 | 0.3409 | 7.791 |
| text | 9,389 | 9,381 | 1.4763 | 1.0000 | 0.6774 | 3.4064 | 14.054 |

Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.

| Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: |
| 0.07213 | 0.08729 | 0.16443 | 0.01705 |

### Matched blocks

The next two tables compare only the first 10,400 steps of each arm. Each average weights event steps equally. Both arms use the same objective definitions. Their program lengths, requests and target distributions differ.

| Arm | Text clipped | Events clipped | Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 9,353/9,360 | 566/1,040 | 0.04055 | 0.05679 | 0.00919 | 0.00395 |
| Retention | 9,352/9,360 | 894/1,040 | 0.07160 | 0.08737 | 0.16445 | 0.01710 |

| Arm | Calls | Assistant | Fields | Places | Writer share | Selector share | Reader share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 5,136 | 66,134 | 20,544 | 31,667 | 0.578% | 0.122% | 12.207% |
| Retention | 5,780 | 71,679 | 25,616 | 34,553 | 3.722% | 0.619% | 14.657% |

Shares are mean fractions of squared event gradient norm. A pathway can receive gradients from multiple objectives. These fractions cannot attribute the loss difference to individual components.

## Delivered supervision

Of 14,676 routing labels, 5,794 (39.48%) require computation. The stream also supplied 2,012 results. Totals were 71,877 assistant labels, 25,672 writer fields and 34,661 numerical labels.

| Family | Plan | Applied | Depth 1 | Depth 2 | Depth 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 2,208 | 1,836 | 460 | 920 | 456 |
| binding | 2,404 | 2,000 | 500 | 1000 | 500 |
| conditional | 2,000 | 1,676 | 420 | 840 | 416 |
| contrast | 996 | 832 | 208 | 416 | 208 |
| copy | 1,408 | 1,168 | 292 | 584 | 292 |
| echo | 2,416 | 2,012 | 504 | 1008 | 500 |
| edit | 2,004 | 1,664 | 416 | 832 | 416 |
| invariance | 1,604 | 1,340 | 336 | 672 | 332 |
| records | 2,000 | 1,664 | 416 | 832 | 416 |
| register | 1,008 | 832 | 208 | 416 | 208 |
| time | 1,200 | 992 | 248 | 496 | 248 |
| visible | 800 | 672 | 168 | 336 | 168 |

| Width | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Results | 986 | 2,984 | 1,349 | 1,120 | 685 | 682 |

## Pathway activity

The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.

| Group | Active | Mean share |
| --- | ---: | ---: |
| blend | 1,043 | 3.5469% |
| bridge | 1,043 | 5.4577e-06% |
| clock | 1,043 | 0.0003473% |
| embedding | 1,043 | 43.289% |
| final_norm | 1,043 | 0.1593% |
| message | 782 | 0.03035% |
| outer | 1,043 | 32.362% |
| reader | 1,043 | 14.615% |
| selector | 1,042 | 0.61752% |
| shared | 1,043 | 1.6691% |
| writer | 1,043 | 3.7113% |

For 33 sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.

| Tensor | P10 | Median | P90 |
| --- | ---: | ---: | ---: |
| `blend` | 0.06439% | 0.18462% | 0.41392% |
| `blocks.0.q.weight` | 0.11089% | 0.14195% | 0.15520% |
| `blocks.5.q.weight` | 0.17051% | 0.18710% | 0.20313% |
| `clock.weight` | 0.05380% | 0.06836% | 0.08344% |
| `embedding` | 0.07598% | 0.08249% | 0.09071% |
| `reader.output.weight` | 0.01909% | 0.04918% | 0.12707% |
| `reader.progress.remaining` | 0.01427% | 0.02367% | 0.04286% |
| `selector.conv` | 0.03281% | 0.09619% | 0.20666% |
| `writer.weight` | 0.01779% | 0.03767% | 0.05646% |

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
