# Extended elementary training

**52,783 durable** · 12,000 of 35,586 new applications · 196,452,352 natural targets (20.7962% of plan).

The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers 10,800 new text batches and 1,200 procedural batches. The 13 verified publications begin with the first covering save.

Latest included checkpoint `3c1ddb1f7ba2a136cb2c82e7f55c6e4f866195f1b239e2faf746928ff5b2374d`. The [machine-readable record](../figures/iii-extension-training.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.

## Training time

The synchronized rate was **3,290.83 natural targets/s** over 13,442.43 seconds, including cold calls. Application time including batch preparation and sampled movement was 13,513.52 seconds.

Training cost **13,738.345 charged seconds** at 3,219.95 targets/s. Save calls accounted for 52.24 seconds. The other 172.58 seconds outside applications and saves include admission work inside the charged session, restoration, validation, monitoring and closure. The worker does not isolate all of those costs.

| Ledger | From | Through in report | Ticket end | Fresh proof | Charged s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 40,783 | 52,783 | 52,783 | yes | 13,738.345 | 2.411 |

Across 30 complete 400-update blocks, the minimum, median and maximum synchronized rates were 3,264.5, 3,292.6 and 3,294.8 targets/s. 0 reached the diagnostic threshold of 95% of 3,330.12 targets/s. 0 reached 90% or below. Two consecutive such blocks trigger the registered stop.

![Loss, synchronized throughput and fixed validation subset](../figures/iii-extension-training.svg)

The first guard interval spans updates 40,648–41,047. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the 136 applications after the last complete block.

## Exposure and optimization

The journal matches the prepared work IDs and labels for 44,236,800 new natural targets and 19,200 procedural presentations. The 16,896 routing decisions include 6,672 required calls (39.49%). Training delivered 82,438 assistant labels, 29,568 writer fields and 39,799 place labels.

| Family | Depth 1 | Depth 2 | Depth 3 | Delivered | Full plan |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 528 | 1,056 | 528 | 2,112 | 6,256 |
| binding | 576 | 1,148 | 580 | 2,304 | 6,828 |
| conditional | 480 | 960 | 480 | 1,920 | 5,696 |
| contrast | 240 | 476 | 244 | 960 | 2,844 |
| copy | 336 | 672 | 336 | 1,344 | 3,984 |
| echo | 576 | 1,152 | 576 | 2,304 | 6,832 |
| edit | 480 | 956 | 484 | 1,920 | 5,692 |
| invariance | 384 | 764 | 388 | 1,536 | 4,556 |
| records | 480 | 960 | 480 | 1,920 | 5,712 |
| register | 240 | 480 | 240 | 960 | 2,832 |
| time | 288 | 576 | 288 | 1,152 | 3,424 |
| visible | 192 | 384 | 192 | 768 | 2,288 |

| Numerical supervision | 1 digit | 2 | 3 | 4 | 5 | 6 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Delivered | 1,136 | 3,418 | 1,607 | 1,240 | 793 | 782 | 8,976 |
| Full plan | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |

| Stream | Batches | Mean loss | Median norm | After clip | Clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 1,200 | 0.27001 | 2.2413 | 1.0000 | 962 (80.17%) | 0.4462 |
| text | 10,800 | 3.39366 | 1.8937 | 1.0000 | 10,786 (99.87%) | 0.5281 |

| Stream / depth | Updates | Warm median ms | Mean loss | Median norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 300 | 657.1 | 0.24504 | 2.0153 | 78.67% |
| event/2 | 599 | 713.0 | 0.27703 | 2.2509 | 81.64% |
| event/3 | 301 | 771.6 | 0.28090 | 2.4190 | 78.74% |
| text/1 | 2,700 | 1015.1 | 3.39904 | 1.9147 | 99.89% |
| text/2 | 5,399 | 1164.8 | 3.39557 | 1.8869 | 99.83% |
| text/3 | 2,701 | 1315.7 | 3.38446 | 1.8905 | 99.93% |

The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.

## Clipping and objective concentration

Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.

| Stream | Upper group | Minimum norm | Maximum norm | Before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| event | 150 | 7.977 | 90.244 | 89.15% | 14.36% |
| text | 1,350 | 2.549 | 40.316 | 36.09% | 12.50% |

Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.

| Event group | Batches | Reply | Routing | Writer fields | Reader places | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest norms | 150 | 0.115543 | 0.112251 | 0.491173 | 0.011031 | 0.729998 |
| Remaining events | 1,050 | 0.037684 | 0.076840 | 0.088142 | 0.001627 | 0.204293 |

| Gradient group | Active text batches | Mean squared share | Active event batches | Mean squared share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0% | 1,196 | 7.0629% |
| bridge | 0 | 0% | 1,200 | 4.8263e-06% |
| clock | 10,800 | 0.00022879% | 1,200 | 0.00072848% |
| embedding | 10,800 | 62.49% | 1,200 | 49.971% |
| final_norm | 10,800 | 0.29197% | 1,200 | 0.087583% |
| message | 8,100 | 0.0067558% | 900 | 0.019114% |
| outer | 10,800 | 36.687% | 1,200 | 35.897% |
| reader | 0 | 0% | 1,200 | 4.1239% |
| selector | 0 | 0% | 1,193 | 0.66285% |
| shared | 10,800 | 0.52392% | 1,200 | 1.6299% |
| writer | 0 | 0% | 1,200 | 0.54489% |

The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers 38 events. It does not estimate cumulative drift.

| Tensor | Nonzero samples | Median relative change | Maximum |
| --- | ---: | ---: | ---: |
| `blend` | 38 | 0.26411% | 0.68150% |
| `blocks.0.q.weight` | 38 | 0.14644% | 0.16419% |
| `blocks.5.q.weight` | 38 | 0.21065% | 0.22854% |
| `clock.weight` | 38 | 0.05519% | 0.07864% |
| `embedding` | 38 | 0.08006% | 0.09515% |
| `reader.output.weight` | 38 | 0.05033% | 0.10476% |
| `reader.progress.remaining` | 38 | 0.01088% | 0.02122% |
| `selector.conv` | 38 | 0.08046% | 0.22121% |
| `writer.weight` | 38 | 0.03027% | 0.05130% |

## Repeated health observations

Each row reuses one scenario per family, 14 document groups and two Python groups. A transition requires all three answers before, at and after the threshold. Missing time is scored separately. These observations cannot substitute for independent endpoint comparisons.

| Update | Clean /18 | False /18 | Calls /23 | Supported /23 | Joint /23 | Verified /24 | Transition /1 | Missing /1 | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41,132 | 11 | 0 | 20 | 15 | 15 | 24 | 0 | 0 | 1.35736 | 1.24666 |
| 42,732 | 14 | 0 | 18 | 15 | 15 | 24 | 0 | 0 | 1.35807 | 1.21369 |
| 44,333 | 12 | 0 | 18 | 14 | 14 | 24 | 0 | 0 | 1.38053 | 1.29240 |
| 45,933 | 9 | 0 | 18 | 15 | 15 | 24 | 0 | 0 | 1.36733 | 1.25724 |
| 47,532 | 9 | 0 | 18 | 13 | 13 | 24 | 0 | 0 | 1.37917 | 1.26532 |
| 49,132 | 12 | 0 | 18 | 15 | 15 | 24 | 0 | 0 | 1.36842 | 1.23432 |
| 50,732 | 11 | 0 | 17 | 15 | 15 | 24 | 0 | 1 | 1.37568 | 1.23619 |
| 52,328 | 9 | 1 | 21 | 15 | 13 | 22 | 0 | 0 | 1.34585 | 1.17831 |

## Reproduction

Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.
