# Matched elementary training record

**3,198 of 12,536 applications** through update **31,445**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.

This publication accounts for 11,792,384 new natural targets and 5,104 event presentations. Cumulative natural exposure is 117,792,768 of 944,656,384. The last included checkpoint is `e98b576ea3a4dc4b27b52c553cf89425ece1032863cda762206911e2f2caf7e3`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.

## Performance and losses

![Matched elementary training blocks](../figures/iii-retention-blocks.svg)

The largest absolute gap between matched natural loss averages is 0.001214 nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.

The synchronized rate is **3,283.30 natural targets/s**, including cold kernels and the first-step comparison. Of 7 complete blocks, 0 reached the slowdown warning threshold and 0 fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.

The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.

| Stream | Updates | Clipped | Median norm | After clipping | Median multiplier | Mean loss | Work prep (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 319 | 291 | 3.5254 | 1.0000 | 0.2837 | 0.4503 | 2.191 |
| text | 2,879 | 2,873 | 1.3364 | 1.0000 | 0.7483 | 3.4636 | 3.928 |

Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.

| Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: |
| 0.09642 | 0.10174 | 0.21861 | 0.03354 |

## Delivered supervision

Of 4,484 routing labels, 1,774 (39.56%) require computation. The stream also supplied 620 results. Totals were 21,886 assistant labels, 7,864 writer fields and 10,552 numerical labels.

| Family | Plan | Applied | Depth 1 | Depth 2 | Depth 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 2,208 | 556 | 136 | 280 | 140 |
| binding | 2,404 | 608 | 152 | 304 | 152 |
| conditional | 2,000 | 512 | 128 | 256 | 128 |
| contrast | 996 | 240 | 60 | 120 | 60 |
| copy | 1,408 | 364 | 88 | 184 | 92 |
| echo | 2,416 | 620 | 152 | 312 | 156 |
| edit | 2,004 | 512 | 128 | 256 | 128 |
| invariance | 1,604 | 412 | 100 | 208 | 104 |
| records | 2,000 | 512 | 128 | 256 | 128 |
| register | 1,008 | 256 | 64 | 128 | 64 |
| time | 1,200 | 304 | 76 | 152 | 76 |
| visible | 800 | 208 | 52 | 104 | 52 |

| Width | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Results | 310 | 939 | 414 | 314 | 211 | 206 |

## Pathway activity

The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.

| Group | Active | Mean share |
| --- | ---: | ---: |
| blend | 319 | 1.2339% |
| bridge | 319 | 5.9593e-06% |
| clock | 319 | 0.00022354% |
| embedding | 319 | 36.873% |
| final_norm | 319 | 0.173% |
| message | 240 | 0.041044% |
| outer | 319 | 31.604% |
| reader | 319 | 19.681% |
| selector | 319 | 0.56579% |
| shared | 319 | 1.891% |
| writer | 319 | 7.9364% |

For 10 sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.

| Tensor | P10 | Median | P90 |
| --- | ---: | ---: | ---: |
| `blend` | 0.09631% | 0.21258% | 0.36279% |
| `blocks.0.q.weight` | 0.11431% | 0.12968% | 0.14582% |
| `blocks.5.q.weight` | 0.16719% | 0.17781% | 0.18475% |
| `clock.weight` | 0.05979% | 0.07232% | 0.08481% |
| `embedding` | 0.07822% | 0.08547% | 0.09596% |
| `reader.output.weight` | 0.02055% | 0.03925% | 0.11930% |
| `reader.progress.remaining` | 0.01674% | 0.03879% | 0.04829% |
| `selector.conv` | 0.05422% | 0.08826% | 0.13183% |
| `writer.weight` | 0.02117% | 0.04956% | 0.06144% |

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

The first six measures concern requests requiring computation. The last column supplies a verified numerical return and scores exact output separately.

| Arm or update | Called | Valid | Wrong value | Accidental | Supported | Joint | Verified exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 19/23 | 19 | 7 | 1 | 11 | 11 | 24/24 |
| Old elementary | 18/23 | 18 | 7 | 0 | 11 | 11 | 24/24 |
| 28,478 | 19/23 | 19 | 9 | 1 | 9 | 9 | 24/24 |
| 30,076 | 19/23 | 19 | 5 | 0 | 14 | 11 | 21/24 |

For checks with verified-return errors, this table scores only those errors. The last column counts correct place selections across target digits.

| Update | Errors | Sign correct | Width correct | Magnitude correct | Terminated | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30,076 | 3 | 3 | 3 | 0 | 3 | 2/5 |

## Opening and provenance

The [first state](PERFORMANCE.md#retention-qualification-on-metal) matched the original control checkpoint at 28,248 after 5 native gradient projections. The next eight steps also matched the control’s recorded scientific fields. The control retained no tensor image at step nine. The first different event arrived at 28,257.

The [reader](../../scripts/retention/progress.py) checks the recorded work and publication chain. Reproduce this page and plot with `uv run --frozen python -m scripts.retention.trajectory`. See [private verification](OPERATIONS.md#retention-training-evidence) for custody requirements.
