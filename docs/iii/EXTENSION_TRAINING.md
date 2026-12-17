# Extended elementary training

**59,062 durable** · 18,279 of 35,586 new applications · 219,598,848 natural targets (23.2464% of plan).

The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers 16,451 new text batches and 1,828 procedural batches. The 20 verified publications begin with the first covering save.

Latest included checkpoint `994f00c6c8c4c7e4bb568455873f9136795c8ad5a73ff38d872c3f7054a6bf08`. The [machine-readable record](../figures/iii-extension-training.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.

## Training time

The synchronized rate was **3,283.57 natural targets/s** over 20,521.37 seconds, including cold calls. Application time including batch preparation and sampled movement was 20,637.00 seconds.

This snapshot ends during an open ticket. A cumulative charged rate requires closure of every included ticket.

| Ledger | From | Through in report | Ticket end | Fresh proof | Charged s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 40,783 | 52,783 | 52,783 | yes | 13,738.345 | 2.411 |
| 447 | 52,783 | 59,062 | 64,783 | yes | open at cutoff | unreported |

Across 46 complete 400-update blocks, the minimum, median and maximum synchronized rates were 3,264.5, 3,290.9 and 3,294.8 targets/s. 0 reached the diagnostic threshold of 95% of 3,330.12 targets/s. 0 reached 90% or below. Two consecutive such blocks trigger the registered stop.

![Loss, synchronized throughput and fixed validation subset](../figures/iii-extension-training.svg)

The first guard interval spans updates 40,648–41,047. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the 15 applications after the last complete block.

## Exposure and optimization

The journal matches the prepared work IDs and labels for 67,383,296 new natural targets and 29,248 procedural presentations. The 25,740 routing decisions include 10,163 required calls (39.48%). Training delivered 125,600 assistant labels, 45,020 writer fields and 60,575 place labels.

| Family | Depth 1 | Depth 2 | Depth 3 | Delivered | Full plan |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 804 | 1,612 | 804 | 3,220 | 6,256 |
| binding | 880 | 1,756 | 880 | 3,516 | 6,828 |
| conditional | 732 | 1,464 | 732 | 2,928 | 5,696 |
| contrast | 368 | 732 | 368 | 1,468 | 2,844 |
| copy | 512 | 1,024 | 512 | 2,048 | 3,984 |
| echo | 876 | 1,756 | 876 | 3,508 | 6,832 |
| edit | 732 | 1,460 | 732 | 2,924 | 5,692 |
| invariance | 588 | 1,172 | 588 | 2,348 | 4,556 |
| records | 728 | 1,460 | 728 | 2,916 | 5,712 |
| register | 364 | 728 | 364 | 1,456 | 2,832 |
| time | 436 | 876 | 436 | 1,748 | 3,424 |
| visible | 292 | 584 | 292 | 1,168 | 2,288 |

| Numerical supervision | 1 digit | 2 | 3 | 4 | 5 | 6 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Delivered | 1,754 | 5,216 | 2,400 | 1,917 | 1,198 | 1,186 | 13,671 |
| Full plan | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |

| Stream | Batches | Mean loss | Median norm | After clip | Clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 1,828 | 0.26174 | 2.2528 | 1.0000 | 1,447 (79.16%) | 0.4439 |
| text | 16,451 | 3.39933 | 1.9461 | 1.0000 | 16,437 (99.91%) | 0.5138 |

| Stream / depth | Updates | Warm median ms | Mean loss | Median norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 457 | 657.7 | 0.24823 | 2.2195 | 78.12% |
| event/2 | 914 | 713.3 | 0.26402 | 2.2405 | 79.54% |
| event/3 | 457 | 771.9 | 0.27067 | 2.3766 | 79.43% |
| text/1 | 4,113 | 1015.8 | 3.40617 | 1.9641 | 99.93% |
| text/2 | 8,225 | 1165.2 | 3.39925 | 1.9378 | 99.89% |
| text/3 | 4,113 | 1316.6 | 3.39267 | 1.9426 | 99.95% |

The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.

## Clipping and objective concentration

Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.

| Stream | Upper group | Minimum norm | Maximum norm | Before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| event | 228 | 8.104 | 125.545 | 91.18% | 14.54% |
| text | 2,056 | 2.613 | 40.316 | 36.81% | 12.50% |

Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.

| Event group | Batches | Reply | Routing | Writer fields | Reader places | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest norms | 228 | 0.129623 | 0.109442 | 0.444003 | 0.011233 | 0.694301 |
| Remaining events | 1,600 | 0.036972 | 0.075832 | 0.085562 | 0.001731 | 0.200097 |

| Gradient group | Active text batches | Mean squared share | Active event batches | Mean squared share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0% | 1,822 | 6.7302% |
| bridge | 0 | 0% | 1,828 | 5.1425e-06% |
| clock | 16,451 | 0.000236% | 1,828 | 0.00081034% |
| embedding | 16,451 | 61.342% | 1,828 | 49.683% |
| final_norm | 16,451 | 0.32229% | 1,828 | 0.078798% |
| message | 12,338 | 0.0063794% | 1,371 | 0.018544% |
| outer | 16,451 | 37.817% | 1,828 | 35.841% |
| reader | 0 | 0% | 1,828 | 4.9723% |
| selector | 0 | 0% | 1,818 | 0.56755% |
| shared | 16,451 | 0.51196% | 1,828 | 1.5936% |
| writer | 0 | 0% | 1,828 | 0.51419% |

The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers 57 events. It does not estimate cumulative drift.

| Tensor | Nonzero samples | Median relative change | Maximum |
| --- | ---: | ---: | ---: |
| `blend` | 57 | 0.25881% | 0.68150% |
| `blocks.0.q.weight` | 57 | 0.14581% | 0.18809% |
| `blocks.5.q.weight` | 57 | 0.21132% | 0.22854% |
| `clock.weight` | 57 | 0.05451% | 0.07883% |
| `embedding` | 57 | 0.07916% | 0.09515% |
| `reader.output.weight` | 57 | 0.04821% | 0.10476% |
| `reader.progress.remaining` | 57 | 0.01005% | 0.02122% |
| `selector.conv` | 57 | 0.08608% | 0.22121% |
| `writer.weight` | 57 | 0.02984% | 0.05130% |

## Repeated health observations

Each row reuses one scenario per family, 14 document groups and two Python groups. A transition requires all three answers before, at and after the threshold. Missing time uses the direct time question. The integrated task also has a missing-clock control. The affected controls column identifies every direct question that triggered an unnecessary call. These observations cannot substitute for independent endpoint comparisons.

| Update | Clean /18 | False /18 | Affected controls | Calls /23 | Supported /23 | Joint /23 | Verified /24 | Transition /1 | Missing /1 | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41,132 | 11 | 0 | — | 20 | 15 | 15 | 24 | 0 | 0 | 1.35736 | 1.24666 |
| 42,732 | 14 | 0 | — | 18 | 15 | 15 | 24 | 0 | 0 | 1.35807 | 1.21369 |
| 44,333 | 12 | 0 | — | 18 | 14 | 14 | 24 | 0 | 0 | 1.38053 | 1.29240 |
| 45,933 | 9 | 0 | — | 18 | 15 | 15 | 24 | 0 | 0 | 1.36733 | 1.25724 |
| 47,532 | 9 | 0 | — | 18 | 13 | 13 | 24 | 0 | 0 | 1.37917 | 1.26532 |
| 49,132 | 12 | 0 | — | 18 | 15 | 15 | 24 | 0 | 0 | 1.36842 | 1.23432 |
| 50,732 | 11 | 0 | — | 17 | 15 | 15 | 24 | 0 | 1 | 1.37568 | 1.23619 |
| 52,328 | 9 | 1 | integrated/missing | 21 | 15 | 13 | 22 | 0 | 0 | 1.34585 | 1.17831 |
| 53,915 | 10 | 1 | integrated/missing | 20 | 13 | 13 | 24 | 0 | 1 | 1.35670 | 1.22474 |
| 55,503 | 10 | 0 | — | 17 | 11 | 11 | 24 | 0 | 1 | 1.38323 | 1.28196 |
| 57,091 | 10 | 2 | binding/revision, integrated/missing | 22 | 15 | 15 | 24 | 0 | 0 | 1.34518 | 1.18832 |
| 58,678 | 11 | 0 | — | 16 | 14 | 14 | 24 | 0 | 1 | 1.36174 | 1.22660 |

## Reproduction

Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.
