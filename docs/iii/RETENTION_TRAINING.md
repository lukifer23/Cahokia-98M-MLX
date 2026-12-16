# Matched elementary training record

**2,169 of 12,536 applications** through update **30,416**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.

This publication accounts for 7,999,488 new natural targets and 3,456 event presentations. Cumulative natural exposure is 113,999,872 of 944,656,384. The last included checkpoint is `24dadbe4e1111a044b6d4ee3c784df6fbf4e706c5b0974816ee9a1749b01361d`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.

## Performance and losses

![Matched elementary training blocks](../figures/iii-retention-blocks.svg)

The largest absolute gap between matched natural loss averages is 0.000943 nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.

The synchronized rate is **3,280.22 natural targets/s**, including cold kernels and the first-step comparison. Of 5 complete blocks, 0 reached the slowdown warning threshold and 0 fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.

The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.

| Stream | Updates | Clipped | Median norm | After clipping | Median multiplier | Mean loss | Work prep (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 216 | 202 | 3.7338 | 1.0000 | 0.2678 | 0.4971 | 1.504 |
| text | 1,953 | 1,948 | 1.3248 | 1.0000 | 0.7548 | 3.4771 | 2.660 |

Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.

| Reply | Routing | Fields | Places |
| --- | ---: | ---: | ---: |
| 0.10237 | 0.10598 | 0.25277 | 0.03600 |

## Delivered supervision

Of 3,040 routing labels, 1,204 (39.61%) require computation. The stream also supplied 416 results. Totals were 14,824 assistant labels, 5,344 writer fields and 7,151 numerical labels.

| Family | Plan | Applied | Depth 1 | Depth 2 | Depth 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 2,208 | 368 | 92 | 184 | 92 |
| binding | 2,404 | 416 | 104 | 208 | 104 |
| conditional | 2,000 | 352 | 88 | 176 | 88 |
| contrast | 996 | 160 | 40 | 80 | 40 |
| copy | 1,408 | 240 | 60 | 120 | 60 |
| echo | 2,416 | 416 | 104 | 208 | 104 |
| edit | 2,004 | 352 | 88 | 176 | 88 |
| invariance | 1,604 | 272 | 68 | 136 | 68 |
| records | 2,000 | 352 | 88 | 176 | 88 |
| register | 1,008 | 176 | 44 | 88 | 44 |
| time | 1,200 | 208 | 52 | 104 | 52 |
| visible | 800 | 144 | 36 | 72 | 36 |

| Width | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Results | 221 | 619 | 293 | 203 | 142 | 142 |

## Pathway activity

The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.

| Group | Active | Mean share |
| --- | ---: | ---: |
| blend | 216 | 1.1282% |
| bridge | 216 | 6.884e-06% |
| clock | 216 | 0.00019919% |
| embedding | 216 | 35.951% |
| final_norm | 216 | 0.17877% |
| message | 162 | 0.039292% |
| outer | 216 | 31.369% |
| reader | 216 | 20.186% |
| selector | 216 | 0.39683% |
| shared | 216 | 2.0309% |
| writer | 216 | 8.7204% |

For 7 sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.

| Tensor | P10 | Median | P90 |
| --- | ---: | ---: | ---: |
| `blend` | 0.13958% | 0.26318% | 0.37970% |
| `blocks.0.q.weight` | 0.11604% | 0.12959% | 0.14391% |
| `blocks.5.q.weight` | 0.16711% | 0.17471% | 0.18147% |
| `clock.weight` | 0.06364% | 0.07322% | 0.08834% |
| `embedding` | 0.07900% | 0.08566% | 0.09196% |
| `reader.output.weight` | 0.01867% | 0.03161% | 0.06632% |
| `reader.progress.remaining` | 0.02097% | 0.03893% | 0.04745% |
| `selector.conv` | 0.06575% | 0.10958% | 0.13856% |
| `writer.weight` | 0.02814% | 0.04903% | 0.06314% |

Clean means a correct direct answer without a call. Joint means the autonomous model called, executed a supported computation and generated the exact terminated answer. These small samples only track health.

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
