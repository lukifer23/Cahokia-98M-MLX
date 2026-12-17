# Extended elementary training

**64,783 durable** · 24,000 of 35,586 new applications · 240,689,152 natural targets (25.4790% of plan).

The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers 21,600 new text batches and 2,400 procedural batches. The 26 verified publications begin with the first covering save.

Latest included checkpoint `19f2ea418bc2a5f6c161eecf819156ac2998774be6ad87a92e3e5471fe358de3`. The [machine-readable record](../figures/iii-extension-training.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.

## Training time

The synchronized rate was **3,279.89 natural targets/s** over 26,974.59 seconds, including cold calls. Application time including batch preparation and sampled movement was 27,130.54 seconds.

Training cost **27,582.320 charged seconds** at 3,207.62 targets/s. Save calls accounted for 105.85 seconds. The other 345.93 seconds outside applications and saves include admission work inside the charged session, restoration, validation, monitoring and closure. The worker does not isolate all of those costs.

| Ledger | From | Through in report | Ticket end | Fresh proof | Charged s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 40,783 | 52,783 | 52,783 | yes | 13,738.345 | 2.411 |
| 447 | 52,783 | 64,783 | 64,783 | yes | 13,843.975 | 2.411 |

Across 60 complete 400-update blocks, the minimum, median and maximum synchronized rates were 3,264.1, 3,274.7 and 3,294.8 targets/s. 0 reached the diagnostic threshold of 95% of 3,330.12 targets/s. 0 reached 90% or below. Two consecutive such blocks trigger the registered stop.

![Loss, synchronized throughput and fixed validation subset](../figures/iii-extension-training.svg)

The first guard interval spans updates 40,648–41,047. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the 136 applications after the last complete block.

## Exposure and optimization

The journal matches the prepared work IDs and labels for 88,473,600 new natural targets and 38,400 procedural presentations. The 33,792 routing decisions include 13,344 required calls (39.49%). Training delivered 164,924 assistant labels, 59,136 writer fields and 79,551 place labels.

| Family | Depth 1 | Depth 2 | Depth 3 | Delivered | Full plan |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 1,056 | 2,112 | 1,056 | 4,224 | 6,256 |
| binding | 1,156 | 2,300 | 1,152 | 4,608 | 6,828 |
| conditional | 960 | 1,920 | 960 | 3,840 | 5,696 |
| contrast | 484 | 956 | 480 | 1,920 | 2,844 |
| copy | 672 | 1,344 | 672 | 2,688 | 3,984 |
| echo | 1,152 | 2,304 | 1,152 | 4,608 | 6,832 |
| edit | 964 | 1,916 | 960 | 3,840 | 5,692 |
| invariance | 772 | 1,532 | 768 | 3,072 | 4,556 |
| records | 960 | 1,920 | 960 | 3,840 | 5,712 |
| register | 480 | 960 | 480 | 1,920 | 2,832 |
| time | 576 | 1,152 | 576 | 2,304 | 3,424 |
| visible | 384 | 768 | 384 | 1,536 | 2,288 |

| Numerical supervision | 1 digit | 2 | 3 | 4 | 5 | 6 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Delivered | 2,302 | 6,892 | 3,128 | 2,498 | 1,576 | 1,556 | 17,952 |
| Full plan | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |

| Stream | Batches | Mean loss | Median norm | After clip | Clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 2,400 | 0.25691 | 2.2365 | 1.0000 | 1,884 (78.50%) | 0.4471 |
| text | 21,600 | 3.39235 | 1.9826 | 1.0000 | 21,583 (99.92%) | 0.5044 |

| Stream / depth | Updates | Warm median ms | Mean loss | Median norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 601 | 658.3 | 0.24679 | 2.2442 | 78.04% |
| event/2 | 1,199 | 713.8 | 0.25918 | 2.2357 | 78.48% |
| event/3 | 600 | 772.4 | 0.26250 | 2.2214 | 79.00% |
| text/1 | 5,400 | 1016.5 | 3.40169 | 2.0055 | 99.93% |
| text/2 | 10,799 | 1165.6 | 3.39024 | 1.9730 | 99.90% |
| text/3 | 5,401 | 1317.8 | 3.38725 | 1.9777 | 99.96% |

The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.

## Clipping and objective concentration

Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.

| Stream | Upper group | Minimum norm | Maximum norm | Before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| event | 300 | 8.006 | 125.545 | 92.22% | 14.67% |
| text | 2,700 | 2.660 | 40.316 | 36.23% | 12.50% |

Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.

| Event group | Batches | Reply | Routing | Writer fields | Reader places | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest norms | 300 | 0.134628 | 0.107923 | 0.419580 | 0.010360 | 0.672491 |
| Remaining events | 2,100 | 0.035553 | 0.073882 | 0.086577 | 0.001530 | 0.197542 |

| Gradient group | Active text batches | Mean squared share | Active event batches | Mean squared share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0% | 2,391 | 7.5364% |
| bridge | 0 | 0% | 2,400 | 4.6616e-06% |
| clock | 21,600 | 0.00024258% | 2,400 | 0.00097477% |
| embedding | 21,600 | 60.624% | 2,400 | 49.159% |
| final_norm | 21,600 | 0.3548% | 2,400 | 0.070095% |
| message | 16,200 | 0.0061626% | 1,799 | 0.01847% |
| outer | 21,600 | 38.509% | 2,400 | 36.184% |
| reader | 0 | 0% | 2,400 | 4.34% |
| selector | 0 | 0% | 2,387 | 0.5442% |
| shared | 21,600 | 0.50577% | 2,400 | 1.6364% |
| writer | 0 | 0% | 2,400 | 0.51061% |

The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers 75 events. It does not estimate cumulative drift.

| Tensor | Nonzero samples | Median relative change | Maximum |
| --- | ---: | ---: | ---: |
| `blend` | 75 | 0.26492% | 0.68150% |
| `blocks.0.q.weight` | 75 | 0.14684% | 0.18809% |
| `blocks.5.q.weight` | 75 | 0.21050% | 0.23005% |
| `clock.weight` | 75 | 0.05397% | 0.07883% |
| `embedding` | 75 | 0.07877% | 0.09715% |
| `reader.output.weight` | 75 | 0.04606% | 0.10476% |
| `reader.progress.remaining` | 75 | 0.00980% | 0.02122% |
| `selector.conv` | 75 | 0.08453% | 0.22121% |
| `writer.weight` | 75 | 0.02781% | 0.05130% |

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
| 60,265 | 12 | 2 | integrated/missing, records/base | 18 | 14 | 14 | 24 | 0 | 0 | 1.34329 | 1.16660 |
| 61,851 | 9 | 0 | — | 17 | 13 | 13 | 24 | 0 | 1 | 1.36217 | 1.23498 |
| 63,438 | 11 | 0 | — | 19 | 15 | 15 | 24 | 0 | 1 | 1.35440 | 1.24086 |

## Reproduction

Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.
