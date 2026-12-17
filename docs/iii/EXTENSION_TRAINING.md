# Extended elementary training

**47,114 durable** · 6,331 of 35,586 new applications · 175,554,560 natural targets (18.5840% of plan).

The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers 5,698 new text batches and 633 procedural batches. The 7 verified publications begin with the first covering save.

Latest included checkpoint `0bb92bbbd8066344d693a1185d866e85c178c6633136499be66a3f2f9a1fbd6b`. The [machine-readable record](../figures/iii-extension-training.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.

## Training time

The synchronized rate was **3,293.03 natural targets/s** over 7,087.40 seconds, including cold calls. Application time including batch preparation and sampled movement was 7,124.58 seconds.

This snapshot ends during an open ticket. A cumulative charged rate requires closure of every included ticket.

| Ledger | From | Through in report | Ticket end | Fresh proof | Charged s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 40,783 | 47,114 | 52,783 | yes | open at cutoff | unreported |

Across 16 complete 400-update blocks, the minimum, median and maximum synchronized rates were 3,264.5, 3,293.0 and 3,294.8 targets/s. 0 reached the diagnostic threshold of 95% of 3,330.12 targets/s. 0 reached 90% or below. Two consecutive such blocks trigger the registered stop.

![Loss, synchronized throughput and fixed validation subset](../figures/iii-extension-training.svg)

The first guard interval spans updates 40,648–41,047. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the 67 applications after the last complete block.

## Exposure and optimization

The journal matches the prepared work IDs and labels for 23,339,008 new natural targets and 10,128 procedural presentations. The 8,912 routing decisions include 3,515 required calls (39.44%). Training delivered 43,425 assistant labels, 15,572 writer fields and 20,956 place labels.

| Family | Depth 1 | Depth 2 | Depth 3 | Delivered | Full plan |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 280 | 560 | 280 | 1,120 | 6,256 |
| binding | 308 | 608 | 304 | 1,220 | 6,828 |
| conditional | 252 | 504 | 252 | 1,008 | 5,696 |
| contrast | 128 | 252 | 128 | 508 | 2,844 |
| copy | 180 | 356 | 176 | 712 | 3,984 |
| echo | 304 | 608 | 304 | 1,216 | 6,832 |
| edit | 256 | 504 | 252 | 1,012 | 5,692 |
| invariance | 204 | 404 | 204 | 812 | 4,556 |
| records | 252 | 504 | 252 | 1,008 | 5,712 |
| register | 128 | 252 | 124 | 504 | 2,832 |
| time | 152 | 304 | 152 | 608 | 3,424 |
| visible | 100 | 200 | 100 | 400 | 2,288 |

| Numerical supervision | 1 digit | 2 | 3 | 4 | 5 | 6 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Delivered | 600 | 1,822 | 821 | 660 | 414 | 414 | 4,731 |
| Full plan | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |

| Stream | Batches | Mean loss | Median norm | After clip | Clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 633 | 0.28114 | 2.2509 | 1.0000 | 505 (79.78%) | 0.4443 |
| text | 5,698 | 3.40508 | 1.8374 | 1.0000 | 5,685 (99.77%) | 0.5443 |

| Stream / depth | Updates | Warm median ms | Mean loss | Median norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 159 | 657.1 | 0.25749 | 1.9433 | 77.36% |
| event/2 | 316 | 712.7 | 0.28743 | 2.2764 | 82.28% |
| event/3 | 158 | 771.0 | 0.29237 | 2.3174 | 77.22% |
| text/1 | 1,424 | 1015.0 | 3.42212 | 1.8505 | 99.79% |
| text/2 | 2,849 | 1164.8 | 3.39969 | 1.8349 | 99.68% |
| text/3 | 1,425 | 1315.5 | 3.39883 | 1.8311 | 99.93% |

The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.

## Clipping and objective concentration

Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.

| Stream | Upper group | Minimum norm | Maximum norm | Before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| event | 79 | 8.122 | 63.559 | 89.49% | 14.41% |
| text | 712 | 2.500 | 11.503 | 34.71% | 12.50% |

Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.

| Event group | Batches | Reply | Routing | Writer fields | Reader places | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest norms | 79 | 0.131289 | 0.112171 | 0.520560 | 0.014922 | 0.778941 |
| Remaining events | 554 | 0.037495 | 0.079262 | 0.090948 | 0.002450 | 0.210156 |

| Gradient group | Active text batches | Mean squared share | Active event batches | Mean squared share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0% | 633 | 5.8906% |
| bridge | 0 | 0% | 633 | 4.7472e-06% |
| clock | 5,698 | 0.00022302% | 633 | 0.00066085% |
| embedding | 5,698 | 64.537% | 633 | 49.374% |
| final_norm | 5,698 | 0.28417% | 633 | 0.10673% |
| message | 4,274 | 0.0072685% | 474 | 0.019449% |
| outer | 5,698 | 34.63% | 633 | 36.081% |
| reader | 0 | 0% | 633 | 5.6339% |
| selector | 0 | 0% | 633 | 0.65089% |
| shared | 5,698 | 0.54134% | 633 | 1.6131% |
| writer | 0 | 0% | 633 | 0.62981% |

The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers 20 events. It does not estimate cumulative drift.

| Tensor | Nonzero samples | Median relative change | Maximum |
| --- | ---: | ---: | ---: |
| `blend` | 20 | 0.24621% | 0.52899% |
| `blocks.0.q.weight` | 20 | 0.14268% | 0.16419% |
| `blocks.5.q.weight` | 20 | 0.20923% | 0.21940% |
| `clock.weight` | 20 | 0.05643% | 0.07864% |
| `embedding` | 20 | 0.08089% | 0.09515% |
| `reader.output.weight` | 20 | 0.04394% | 0.09080% |
| `reader.progress.remaining` | 20 | 0.01133% | 0.02122% |
| `selector.conv` | 20 | 0.08046% | 0.22121% |
| `writer.weight` | 20 | 0.02932% | 0.05130% |

## Repeated health observations

Each row reuses one scenario per family, 14 document groups and two Python groups. The clock column requires all three present-clock answers. These observations cannot substitute for independent endpoint comparisons.

| Update | Clean /18 | False /18 | Calls /23 | Supported /23 | Joint /23 | Verified /24 | Clock /1 | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41,132 | 11 | 0 | 20 | 15 | 15 | 24 | 0 | 1.35736 | 1.24666 |
| 42,732 | 14 | 0 | 18 | 15 | 15 | 24 | 0 | 1.35807 | 1.21369 |
| 44,333 | 12 | 0 | 18 | 14 | 14 | 24 | 0 | 1.38053 | 1.29240 |
| 45,933 | 9 | 0 | 18 | 15 | 15 | 24 | 0 | 1.36733 | 1.25724 |

## Reproduction

Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.
