# Matched elementary training record

**6,335 of 12,536 applications** through update **34,582**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.

This publication accounts for 23,355,392 new natural targets and 10,128 event presentations. Cumulative natural exposure is 129,355,776 of 944,656,384. The last included checkpoint is `38720c4249dec30dcb5a68d24b8f2611112fbf3f77c88a6f29fe6d6b8b1a67b6`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.

## Performance and losses

![Matched elementary training blocks](../figures/iii-retention-blocks.svg)

The largest absolute gap between matched natural loss averages is 0.003261 nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.

The synchronized rate is **3,287.41 natural targets/s**, including cold kernels and the first-step comparison. Of 15 complete blocks, 0 reached the slowdown warning threshold and 0 fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.

The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.

| Stream | Updates | Clipped | Median norm | After clipping | Median multiplier | Mean loss | Work prep (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 633 | 562 | 3.0798 | 1.0000 | 0.3247 | 0.3889 | 4.224 |
| text | 5,702 | 5,694 | 1.3978 | 1.0000 | 0.7154 | 3.4150 | 7.648 |

Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.

| Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: |
| 0.07815 | 0.09123 | 0.19629 | 0.02320 |

### Matched blocks

The next two tables compare only the first 6,000 steps of each arm. Each average weights event steps equally. Both arms use the same objective definitions. Their program lengths, requests and target distributions differ.

| Arm | Text clipped | Events clipped | Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 5,393/5,400 | 321/600 | 0.04399 | 0.05530 | 0.00514 | 0.00497 |
| Retention | 5,393/5,400 | 535/600 | 0.07972 | 0.09215 | 0.19354 | 0.02388 |

| Arm | Calls | Assistant | Fields | Places | Writer share | Selector share | Reader share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old elementary | 2,940 | 38,136 | 11,760 | 18,221 | 0.804% | 0.198% | 16.649% |
| Retention | 3,336 | 41,222 | 14,784 | 19,846 | 5.517% | 0.545% | 17.281% |

Shares are mean fractions of squared event gradient norm. A pathway can receive gradients from multiple objectives. These fractions cannot attribute the loss difference to individual components.

## Delivered supervision

Of 8,908 routing labels, 3,522 (39.54%) require computation. The stream also supplied 1,220 results. Totals were 43,505 assistant labels, 15,624 writer fields and 20,996 numerical labels.

| Family | Plan | Applied | Depth 1 | Depth 2 | Depth 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 2,208 | 1,120 | 280 | 560 | 280 |
| binding | 2,404 | 1,216 | 304 | 608 | 304 |
| conditional | 2,000 | 1,008 | 252 | 504 | 252 |
| contrast | 996 | 496 | 124 | 248 | 124 |
| copy | 1,408 | 708 | 180 | 352 | 176 |
| echo | 2,416 | 1,220 | 308 | 608 | 304 |
| edit | 2,004 | 1,012 | 256 | 504 | 252 |
| invariance | 1,604 | 816 | 204 | 408 | 204 |
| records | 2,000 | 1,012 | 256 | 504 | 252 |
| register | 1,008 | 512 | 128 | 256 | 128 |
| time | 1,200 | 608 | 152 | 304 | 152 |
| visible | 800 | 400 | 100 | 200 | 100 |

| Width | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Results | 603 | 1,836 | 804 | 671 | 416 | 412 |

## Pathway activity

The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.

| Group | Active | Mean share |
| --- | ---: | ---: |
| blend | 633 | 2.1167% |
| bridge | 633 | 5.4421e-06% |
| clock | 633 | 0.00027588% |
| embedding | 633 | 40.046% |
| final_norm | 633 | 0.16928% |
| message | 474 | 0.032581% |
| outer | 633 | 32.956% |
| reader | 633 | 17.072% |
| selector | 633 | 0.62475% |
| shared | 633 | 1.7387% |
| writer | 633 | 5.2438% |

For 20 sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.

| Tensor | P10 | Median | P90 |
| --- | ---: | ---: | ---: |
| `blend` | 0.08933% | 0.19136% | 0.40069% |
| `blocks.0.q.weight` | 0.10948% | 0.13575% | 0.15204% |
| `blocks.5.q.weight` | 0.17002% | 0.17966% | 0.19526% |
| `clock.weight` | 0.04649% | 0.06921% | 0.08276% |
| `embedding` | 0.07546% | 0.08483% | 0.09596% |
| `reader.output.weight` | 0.02094% | 0.04844% | 0.12146% |
| `reader.progress.remaining` | 0.01684% | 0.03111% | 0.04725% |
| `selector.conv` | 0.03589% | 0.10494% | 0.18073% |
| `writer.weight` | 0.01975% | 0.03898% | 0.05758% |

Clean means a correct direct answer without a call. Joint means the autonomous model called, executed a supported computation and generated the exact terminated answer. These small samples only track health.

## Fixed quarter checks

Each row uses 96 development roots, 28 document groups and 4 Python groups. Independent scenarios per family are limited to 8. A single root can account for several requests. Both references use this same subset of their completed reviews.

| Arm or update | Clean | False calls | Joint | Record direct | Record joint | Time direct | Edit joint | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 92/152 | 0 | 77/176 | 12/16 | 9/16 | 12/32 | 26/32 | 1.3386 | 1.1999 |
| Old elementary | 61/152 | 0 | 63/176 | 5/16 | 0/16 | 0/32 | 32/32 | 1.3275 | 1.2126 |
| 31,381 | 88/152 | 5 | 87/176 | 16/16 | 4/16 | 12/32 | 30/32 | 1.3520 | 1.2351 |
| 34,515 | 86/152 | 0 | 105/176 | 14/16 | 5/16 | 8/32 | 32/32 | 1.3510 | 1.2032 |

The first six measures concern requests requiring computation. The last column supplies a verified numerical return and scores exact output separately.

| Arm or update | Called | Valid | Wrong value | Accidental | Supported | Joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 144/176 | 144 | 64 | 3 | 77 | 77 | 184/184 |
| Old elementary | 128/176 | 128 | 65 | 0 | 63 | 63 | 180/184 |
| 31,381 | 159/176 | 159 | 65 | 5 | 89 | 87 | 182/184 |
| 34,515 | 141/176 | 141 | 34 | 2 | 105 | 105 | 183/184 |

For checks with verified-return errors, this table scores only those errors. The last column counts correct place selections across target digits.

| Update | Errors | Sign correct | Width correct | Magnitude correct | Terminated | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 31,381 | 2 | 2 | 0 | 0 | 2 | 4/10 |
| 34,515 | 1 | 1 | 1 | 0 | 1 | 4/5 |

The two direct requests ask for the same key. One revision changes that key and the other changes its neighbor. Each scenario also tests two calculations. The operation and address columns score the first instruction among autonomous calls. The marker column supplies dispatch. The verified column supplies the answer payload.

| Arm or update | Key changed | Neighbor changed | Both | Newest twice |
| --- | ---: | ---: | ---: | ---: |
| Corrected | 7/8 | 5/8 | 4/8 | 1/8 |
| Old elementary | 5/8 | 0/8 | 0/8 | 5/8 |
| 31,381 | 8/8 | 8/8 | 8/8 | 0/8 |
| 34,515 | 6/8 | 8/8 | 6/8 | 0/8 |

| Arm or update | Request | Called | Right opcode | Ordered addresses | Joint | Marker joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | sum | 8/8 | 8 | 4 | 4 | 4 | 8 |
| Corrected | difference | 8/8 | 8 | 5 | 5 | 5 | 8 |
| Old elementary | sum | 1/8 | 0 | 0 | 0 | 0 | 7 |
| Old elementary | difference | 8/8 | 8 | 0 | 0 | 0 | 8 |
| 31,381 | sum | 8/8 | 8 | 3 | 3 | 3 | 8 |
| 31,381 | difference | 8/8 | 8 | 1 | 1 | 1 | 8 |
| 34,515 | sum | 8/8 | 8 | 1 | 1 | 1 | 8 |
| 34,515 | difference | 8/8 | 8 | 4 | 4 | 4 | 8 |

Each of eight time scenarios uses identical text before, at and after the boundary. A transition requires all three replies correct. The last column counts false calls on a separate set of eight integrated requests that lack the elapsed time needed to compute.

| Arm or update | Constant | Changed at boundary | Transition | Missing correct | Integrated false calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corrected | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| Old elementary | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| 31,381 | 8/8 | 0/8 | 0/8 | 0/8 | 5/8 |
| 34,515 | 8/8 | 0/8 | 0/8 | 8/8 | 0/8 |

The extra 16 independent crossed roots alternate five and six digits. The verified condition supplies the correct result. Neither panel controls the stopping point.

| Arm or update | Digits | Supported | Joint | Verified sign | Verified width | Verified stop | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 5 | 8/8 | 6/8 | 8/8 | 7/8 | 8/8 | 6/8 |
| Corrected | 6 | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 | 7/8 |
| 31,381 | 5 | 8/8 | 2/8 | 8/8 | 2/8 | 8/8 | 2/8 |
| 31,381 | 6 | 8/8 | 4/8 | 8/8 | 8/8 | 8/8 | 4/8 |
| 34,515 | 5 | 8/8 | 6/8 | 8/8 | 8/8 | 8/8 | 6/8 |
| 34,515 | 6 | 8/8 | 3/8 | 8/8 | 8/8 | 8/8 | 3/8 |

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
