# Matched elementary training record

**5,305 of 12,536 applications** through update **33,552**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.

This publication accounts for 19,558,400 new natural targets and 8,480 event presentations. Cumulative natural exposure is 125,558,784 of 944,656,384. The last included checkpoint is `01f19e431adebd13692759fd8219fdc62d864471bec92f01a5e4a916bb3a1714`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.

## Performance and losses

![Matched elementary training blocks](../figures/iii-retention-blocks.svg)

The largest absolute gap between matched natural loss averages is 0.003261 nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.

The synchronized rate is **3,286.70 natural targets/s**, including cold kernels and the first-step comparison. Of 13 complete blocks, 0 reached the slowdown warning threshold and 0 fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.

The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.

| Stream | Updates | Clipped | Median norm | After clipping | Median multiplier | Mean loss | Work prep (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 530 | 476 | 3.2940 | 1.0000 | 0.3036 | 0.4070 | 3.551 |
| text | 4,775 | 4,768 | 1.3829 | 1.0000 | 0.7231 | 3.4226 | 6.425 |

Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.

| Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: |
| 0.08291 | 0.09361 | 0.20457 | 0.02594 |

### Matched blocks

The next two tables compare only the first 5,200 steps of each arm. Each average weights event steps equally. Both arms use the same objective definitions. Their program lengths, requests and target distributions differ.

| Arm | Text clipped | Events clipped | Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 4,673/4,680 | 280/520 | 0.04357 | 0.05587 | 0.00579 | 0.00532 |
| Retention | 4,673/4,680 | 466/520 | 0.08266 | 0.09341 | 0.20379 | 0.02621 |

| Arm | Calls | Assistant | Fields | Places | Writer share | Selector share | Reader share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 2,552 | 33,094 | 10,208 | 15,869 | 0.888% | 0.214% | 18.583% |
| Retention | 2,892 | 35,758 | 12,816 | 17,268 | 6.007% | 0.584% | 18.485% |

Shares are mean fractions of squared event gradient norm. A pathway can receive gradients from multiple objectives. These fractions cannot attribute the loss difference to individual components.

## Delivered supervision

Of 7,456 routing labels, 2,952 (39.59%) require computation. The stream also supplied 1,024 results. Totals were 36,410 assistant labels, 13,104 writer fields and 17,584 numerical labels.

| Family | Plan | Applied | Depth 1 | Depth 2 | Depth 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 2,208 | 936 | 232 | 472 | 232 |
| binding | 2,404 | 1,016 | 252 | 512 | 252 |
| conditional | 2,000 | 848 | 212 | 424 | 212 |
| contrast | 996 | 416 | 104 | 208 | 104 |
| copy | 1,408 | 592 | 148 | 296 | 148 |
| echo | 2,416 | 1,024 | 256 | 512 | 256 |
| edit | 2,004 | 848 | 212 | 424 | 212 |
| invariance | 1,604 | 680 | 168 | 344 | 168 |
| records | 2,000 | 848 | 212 | 424 | 212 |
| register | 1,008 | 432 | 108 | 216 | 108 |
| time | 1,200 | 504 | 124 | 256 | 124 |
| visible | 800 | 336 | 84 | 168 | 84 |

| Width | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Results | 512 | 1,538 | 670 | 564 | 348 | 344 |

## Pathway activity

The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.

| Group | Active | Mean share |
| --- | ---: | ---: |
| blend | 530 | 1.7646% |
| bridge | 530 | 5.5756e-06% |
| clock | 530 | 0.00026162% |
| embedding | 530 | 38.249% |
| final_norm | 530 | 0.1751% |
| message | 398 | 0.034255% |
| outer | 530 | 33.02% |
| reader | 530 | 18.428% |
| selector | 530 | 0.57584% |
| shared | 530 | 1.7733% |
| writer | 530 | 5.979% |

For 17 sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.

| Tensor | P10 | Median | P90 |
| --- | ---: | ---: | ---: |
| `blend` | 0.08465% | 0.22120% | 0.40497% |
| `blocks.0.q.weight` | 0.10847% | 0.13428% | 0.15102% |
| `blocks.5.q.weight` | 0.16909% | 0.17986% | 0.19526% |
| `clock.weight` | 0.04633% | 0.06722% | 0.07945% |
| `embedding` | 0.07739% | 0.08529% | 0.09709% |
| `reader.output.weight` | 0.02024% | 0.04770% | 0.11964% |
| `reader.progress.remaining` | 0.01663% | 0.03351% | 0.04745% |
| `selector.conv` | 0.03491% | 0.10601% | 0.19074% |
| `writer.weight` | 0.01742% | 0.04457% | 0.05868% |

Clean means a correct direct answer without a call. Joint means the autonomous model called, executed a supported computation and generated the exact terminated answer. These small samples only track health.

## Fixed quarter checks

Each row uses 96 development roots, 28 document groups and 4 Python groups. Independent scenarios per family are limited to 8. A single root can account for several requests. Both references use this same subset of their completed reviews.

| Arm or update | Clean | False calls | Joint | Record direct | Record joint | Time direct | Edit joint | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 92/152 | 0 | 77/176 | 12/16 | 9/16 | 12/32 | 26/32 | 1.3386 | 1.1999 |
| Old elementary | 61/152 | 0 | 63/176 | 5/16 | 0/16 | 0/32 | 32/32 | 1.3275 | 1.2126 |
| 31,381 | 88/152 | 5 | 87/176 | 16/16 | 4/16 | 12/32 | 30/32 | 1.3520 | 1.2351 |

The first six measures concern requests requiring computation. The last column supplies a verified numerical return and scores exact output separately.

| Arm or update | Called | Valid | Wrong value | Accidental | Supported | Joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 144/176 | 144 | 64 | 3 | 77 | 77 | 184/184 |
| Old elementary | 128/176 | 128 | 65 | 0 | 63 | 63 | 180/184 |
| 31,381 | 159/176 | 159 | 65 | 5 | 89 | 87 | 182/184 |

For checks with verified-return errors, this table scores only those errors. The last column counts correct place selections across target digits.

| Update | Errors | Sign correct | Width correct | Magnitude correct | Terminated | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,381 | 2 | 2 | 0 | 0 | 2 | 4/10 |

Each of eight time scenarios uses identical text before, at and after the boundary. A transition requires all three replies correct. The last column counts false calls on a separate set of eight integrated requests that lack the elapsed time needed to compute.

| Arm or update | Constant | Changed at boundary | Transition | Missing correct | Integrated false calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corrected | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| Old elementary | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| 31,381 | 8/8 | 0/8 | 0/8 | 0/8 | 5/8 |

The extra 16 independent crossed roots alternate five and six digits. The verified condition supplies the correct result. Neither panel controls the stopping point.

| Arm or update | Digits | Supported | Joint | Verified sign | Verified width | Verified stop | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 5 | 8/8 | 6/8 | 8/8 | 7/8 | 8/8 | 6/8 |
| Corrected | 6 | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 | 7/8 |
| 31,381 | 5 | 8/8 | 2/8 | 8/8 | 2/8 | 8/8 | 2/8 |
| 31,381 | 6 | 8/8 | 4/8 | 8/8 | 8/8 | 8/8 | 4/8 |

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

The first six measures concern requests requiring computation. The last column supplies a verified numerical return and scores exact output separately.

| Arm or update | Called | Valid | Wrong value | Accidental | Supported | Joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 19/23 | 19 | 7 | 1 | 11 | 11 | 24/24 |
| Old elementary | 18/23 | 18 | 7 | 0 | 11 | 11 | 24/24 |
| 28,478 | 19/23 | 19 | 9 | 1 | 9 | 9 | 24/24 |
| 30,076 | 19/23 | 19 | 5 | 0 | 14 | 11 | 21/24 |
| 31,675 | 20/23 | 20 | 4 | 1 | 15 | 14 | 23/24 |
| 33,275 | 18/23 | 18 | 6 | 0 | 12 | 12 | 23/24 |

For checks with verified-return errors, this table scores only those errors. The last column counts correct place selections across target digits.

| Update | Errors | Sign correct | Width correct | Magnitude correct | Terminated | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30,076 | 3 | 3 | 3 | 0 | 3 | 2/5 |
| 31,675 | 1 | 1 | 1 | 0 | 1 | 1/2 |
| 33,275 | 1 | 0 | 1 | 1 | 1 | 2/2 |

## Opening and provenance

The [first state](PERFORMANCE.md#retention-qualification-on-metal) matched the original control checkpoint at 28,248 after 5 native gradient projections. The next eight steps also matched the control’s recorded scientific fields. The control retained no tensor image at step nine. The first different event arrived at 28,257.

The [reader](../../scripts/retention/progress.py) checks the recorded work and publication chain. Reproduce this page and plot with `uv run --frozen python -m scripts.retention.trajectory`. See [private verification](OPERATIONS.md#retention-training-evidence) for custody requirements.
