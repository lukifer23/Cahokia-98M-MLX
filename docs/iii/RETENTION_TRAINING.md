# Matched elementary training record

**1,117 of 12,536 applications** through update **29,364**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.

This publication accounts for 4,120,576 new natural targets and 1,776 event presentations. Cumulative natural exposure is 110,120,960 of 944,656,384. The last included checkpoint is `ecf802b425f3b04a23eeaf5043168e9633ee18edde3db84b310edff77927ba02`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.

## Performance and losses

![Matched elementary training blocks](../figures/iii-retention-blocks.svg)

The largest absolute gap between matched natural loss averages is 0.000943 nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.

The synchronized rate is **3,269.36 natural targets/s**, including cold kernels and the first-step comparison. Of 2 complete blocks, 0 reached the slowdown warning threshold and 0 fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.

The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.

| Stream | Updates | Clipped | Median norm | After clipping | Median multiplier | Mean loss | Work prep (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 111 | 103 | 4.0107 | 1.0000 | 0.2493 | 0.5625 | 0.772 |
| text | 1,006 | 1,002 | 1.3202 | 1.0000 | 0.7575 | 3.4619 | 1.381 |

Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.

| Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: |
| 0.10797 | 0.12173 | 0.29867 | 0.03411 |

## Delivered supervision

Of 1,556 routing labels, 614 (39.46%) require computation. The stream also supplied 220 results. Totals were 7,630 assistant labels, 2,696 writer fields and 3,676 numerical labels.

| Family | Plan | Applied | Depth 1 | Depth 2 | Depth 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 2,208 | 192 | 48 | 96 | 48 |
| binding | 2,404 | 208 | 52 | 104 | 52 |
| conditional | 2,000 | 176 | 44 | 88 | 44 |
| contrast | 996 | 80 | 20 | 40 | 20 |
| copy | 1,408 | 128 | 32 | 64 | 32 |
| echo | 2,416 | 220 | 56 | 108 | 56 |
| edit | 2,004 | 176 | 44 | 88 | 44 |
| invariance | 1,604 | 144 | 36 | 72 | 36 |
| records | 2,000 | 188 | 48 | 92 | 48 |
| register | 1,008 | 80 | 20 | 40 | 20 |
| time | 1,200 | 108 | 28 | 52 | 28 |
| visible | 800 | 76 | 20 | 36 | 20 |

| Width | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Results | 116 | 310 | 157 | 103 | 80 | 68 |

## Pathway activity

The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.

| Group | Active | Mean share |
| --- | ---: | ---: |
| blend | 111 | 1.0828% |
| bridge | 111 | 1.1479e-06% |
| clock | 111 | 0.00017831% |
| embedding | 111 | 35.729% |
| final_norm | 111 | 0.15402% |
| message | 83 | 0.030041% |
| outer | 111 | 30.345% |
| reader | 111 | 20.117% |
| selector | 111 | 0.61438% |
| shared | 111 | 2.2502% |
| writer | 111 | 9.6773% |

For 3 sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.

| Tensor | P10 | Median | P90 |
| --- | ---: | ---: | ---: |
| `blend` | 0.26634% | 0.29764% | 0.39035% |
| `blocks.0.q.weight` | 0.10985% | 0.12349% | 0.12837% |
| `blocks.5.q.weight` | 0.16872% | 0.17471% | 0.17712% |
| `clock.weight` | 0.06222% | 0.06506% | 0.07159% |
| `embedding` | 0.07800% | 0.08706% | 0.09388% |
| `reader.output.weight` | 0.01676% | 0.02412% | 0.03011% |
| `reader.progress.remaining` | 0.02564% | 0.03351% | 0.04446% |
| `selector.conv` | 0.09513% | 0.12512% | 0.14664% |
| `writer.weight` | 0.03574% | 0.05010% | 0.05872% |

Clean means a correct direct answer without a call. Joint means the autonomous model called, executed a supported computation and generated the exact terminated answer. These small samples only track health.

## Timed health checks

Each row uses 12 development roots, 14 document groups and 2 Python groups. Independent scenarios per family are limited to 1. A single root can account for several requests. Both references use this same subset of their completed reviews.

| Arm or update | Clean | False calls | Joint | Record direct | Record joint | Time direct | Edit joint | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 11/18 | 0 | 11/23 | 1/2 | 2/2 | 2/4 | 2/4 | 1.3660 | 1.2458 |
| Old elementary | 6/18 | 0 | 11/23 | 1/2 | 0/2 | 0/4 | 4/4 | 1.3571 | 1.2466 |
| 28,478 | 11/18 | 0 | 9/23 | 2/2 | 1/2 | 2/4 | 2/4 | 1.3554 | 1.2143 |

## Opening and provenance

The [first state](PERFORMANCE.md#retention-qualification-on-metal) matched the original control checkpoint at 28,248 after 5 native gradient projections. The next eight steps also matched the control’s recorded scientific fields. The control retained no tensor image at step nine. The first different event arrived at 28,257.

The [reader](../../scripts/retention/progress.py) checks the recorded work and publication chain. Reproduce this page and plot with `uv run --frozen python -m scripts.retention.trajectory`. See [private verification](OPERATIONS.md#retention-training-evidence) for custody requirements.
