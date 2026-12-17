# Extended elementary training

**41,838 durable** · 1,055 of 35,586 new applications · 156,102,656 natural targets (16.5248% of plan).

The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers 949 new text batches and 106 procedural batches. It covers 2 verified publications, beginning with the first covering save.

Latest included checkpoint `dd3e46c09e2cc7d6321d00bbe6a1f198a118e4b56345ca9d7d77e08a87cccc15`. The [machine-readable record](../figures/iii-extension-training.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.

## Training time

The synchronized rate was **3,291.38 natural targets/s** over 1,180.99 seconds, including cold calls. Application time including batch preparation and sampled movement was 1,187.30 seconds.

This snapshot ends during an open ticket. A cumulative charged rate requires closure of every included ticket.

| Ledger | From | Through in report | Ticket end | Fresh proof | Charged s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 40,783 | 41,838 | 52,783 | yes | open at cutoff | unreported |

Across 2 complete 400-update blocks, the minimum, median and maximum synchronized rates were 3,264.5, 3,278.1 and 3,291.7 targets/s. 0 reached the diagnostic threshold of 95% of 3,330.12 targets/s. 0 reached 90% or below. Two consecutive such blocks trigger the registered stop.

![Loss, synchronized throughput and fixed validation subset](../figures/iii-extension-training.svg)

The first guard interval spans updates 40,648–41,047. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the 391 applications after the last complete block.

## Exposure and optimization

The journal matches the prepared work IDs and labels for 3,887,104 new natural targets and 1,696 procedural presentations. The 1,492 routing decisions include 597 required calls (40.01%). Training delivered 7,316 assistant labels, 2,628 writer fields and 3,600 place labels.

| Family | Depth 1 | Depth 2 | Depth 3 | Delivered | Full plan |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 44 | 88 | 44 | 176 | 6,256 |
| binding | 52 | 100 | 52 | 204 | 6,828 |
| conditional | 44 | 84 | 44 | 172 | 5,696 |
| contrast | 24 | 44 | 24 | 92 | 2,844 |
| copy | 28 | 56 | 28 | 112 | 3,984 |
| echo | 52 | 100 | 52 | 204 | 6,832 |
| edit | 44 | 84 | 44 | 172 | 5,692 |
| invariance | 36 | 68 | 36 | 140 | 4,556 |
| records | 44 | 84 | 44 | 172 | 5,712 |
| register | 20 | 40 | 20 | 80 | 2,832 |
| time | 24 | 48 | 24 | 96 | 3,424 |
| visible | 20 | 36 | 20 | 76 | 2,288 |

| Numerical supervision | 1 digit | 2 | 3 | 4 | 5 | 6 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Delivered | 104 | 308 | 128 | 105 | 72 | 84 | 801 |
| Full plan | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |

| Stream | Batches | Mean loss | Median norm | After clip | Clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 106 | 0.26037 | 1.9568 | 1.0000 | 84 (79.25%) | 0.5111 |
| text | 949 | 3.45072 | 1.7177 | 1.0000 | 949 (100.00%) | 0.5822 |

| Stream / depth | Updates | Warm median ms | Mean loss | Median norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 27 | 656.9 | 0.22684 | 1.9370 | 77.78% |
| event/2 | 52 | 712.7 | 0.26036 | 2.0455 | 82.69% |
| event/3 | 27 | 770.6 | 0.29392 | 1.8842 | 74.07% |
| text/1 | 237 | 1015.4 | 3.46665 | 1.7420 | 100.00% |
| text/2 | 474 | 1164.9 | 3.43376 | 1.7085 | 100.00% |
| text/3 | 238 | 1315.9 | 3.46863 | 1.7159 | 100.00% |

The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.

| Gradient group | Active text batches | Mean squared share | Active event batches | Mean squared share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0% | 106 | 3.9679% |
| bridge | 0 | 0% | 106 | 7.769e-07% |
| clock | 949 | 0.00022233% | 106 | 0.0006935% |
| embedding | 949 | 64.859% | 106 | 53.771% |
| final_norm | 949 | 0.22888% | 106 | 0.11578% |
| message | 712 | 0.0080217% | 79 | 0.018955% |
| outer | 949 | 34.332% | 106 | 37.167% |
| reader | 0 | 0% | 106 | 2.297% |
| selector | 0 | 0% | 106 | 0.41425% |
| shared | 949 | 0.5724% | 106 | 1.654% |
| writer | 0 | 0% | 106 | 0.59251% |

The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers 3 events. It does not estimate cumulative drift.

| Tensor | Nonzero samples | Median relative change | Maximum |
| --- | ---: | ---: | ---: |
| `blend` | 3 | 0.05527% | 0.10122% |
| `blocks.0.q.weight` | 3 | 0.14220% | 0.16410% |
| `blocks.5.q.weight` | 3 | 0.21368% | 0.21769% |
| `clock.weight` | 3 | 0.05126% | 0.07858% |
| `embedding` | 3 | 0.08086% | 0.08368% |
| `reader.output.weight` | 3 | 0.04367% | 0.07341% |
| `reader.progress.remaining` | 3 | 0.01098% | 0.01518% |
| `selector.conv` | 3 | 0.05566% | 0.10985% |
| `writer.weight` | 3 | 0.00752% | 0.02809% |

## Repeated health observations

Each row reuses one scenario per family, 14 document groups and two Python groups. The clock column requires all three present-clock answers. These observations cannot substitute for independent endpoint comparisons.

| Update | Clean /18 | False /18 | Calls /23 | Supported /23 | Joint /23 | Verified /24 | Clock /1 | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41,132 | 11 | 0 | 20 | 15 | 15 | 24 | 0 | 1.35736 | 1.24666 |

## Reproduction

Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.
