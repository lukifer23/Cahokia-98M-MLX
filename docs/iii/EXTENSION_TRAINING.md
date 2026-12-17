# Extended elementary training

**71,055 durable** · 30,272 of 35,586 new applications · 263,811,072 natural targets (27.9267% of plan).

The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers 27,245 new text batches and 3,027 procedural batches. The 33 verified publications begin with the first covering save.

Latest included checkpoint `f0fe025e180d119a64e01d61f349db12e2dae589b7ccc829fb4d3a8bb0d457f0`. The [machine-readable record](../figures/iii-extension-training.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.

## Training time

The synchronized rate was **3,277.18 natural targets/s** over 34,052.34 seconds, including cold calls. Application time including batch preparation and sampled movement was 34,252.37 seconds.

This snapshot ends during an open ticket. A cumulative charged rate requires closure of every included ticket.

| Ledger | From | Through in report | Ticket end | Fresh proof | Charged s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 40,783 | 52,783 | 52,783 | yes | 13,738.345 | 2.411 |
| 447 | 52,783 | 64,783 | 64,783 | yes | 13,843.975 | 2.411 |
| 448 | 64,783 | 71,055 | 76,369 | yes | open at cutoff | unreported |

Across 76 complete 400-update blocks, the minimum, median and maximum synchronized rates were 3,257.7, 3,270.7 and 3,294.8 targets/s. 0 reached the diagnostic threshold of 95% of 3,330.12 targets/s. 0 reached 90% or below. Two consecutive such blocks trigger the registered stop.

![Loss, synchronized throughput and fixed validation subset](../figures/iii-extension-training.svg)

The first guard interval spans updates 40,648–41,047. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the 8 applications after the last complete block.

## Exposure and optimization

The journal matches the prepared work IDs and labels for 111,595,520 new natural targets and 48,432 procedural presentations. The 42,624 routing decisions include 16,827 required calls (39.48%). Training delivered 208,028 assistant labels, 74,556 writer fields and 100,261 place labels.

| Family | Depth 1 | Depth 2 | Depth 3 | Delivered | Full plan |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 1,332 | 2,664 | 1,332 | 5,328 | 6,256 |
| binding | 1,456 | 2,908 | 1,456 | 5,820 | 6,828 |
| conditional | 1,212 | 2,424 | 1,212 | 4,848 | 5,696 |
| contrast | 608 | 1,212 | 608 | 2,428 | 2,844 |
| copy | 848 | 1,696 | 848 | 3,392 | 3,984 |
| echo | 1,452 | 2,904 | 1,452 | 5,808 | 6,832 |
| edit | 1,212 | 2,420 | 1,212 | 4,844 | 5,692 |
| invariance | 972 | 1,940 | 972 | 3,884 | 4,556 |
| records | 1,208 | 2,416 | 1,208 | 4,832 | 5,712 |
| register | 604 | 1,208 | 604 | 2,416 | 2,832 |
| time | 724 | 1,448 | 724 | 2,896 | 3,424 |
| visible | 484 | 968 | 484 | 1,936 | 2,288 |

| Numerical supervision | 1 digit | 2 | 3 | 4 | 5 | 6 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Delivered | 2,911 | 8,714 | 3,923 | 3,135 | 1,990 | 1,962 | 22,635 |
| Full plan | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |

| Stream | Batches | Mean loss | Median norm | After clip | Clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 3,027 | 0.25418 | 2.2367 | 1.0000 | 2,372 (78.36%) | 0.4471 |
| text | 27,245 | 3.37836 | 2.0105 | 1.0000 | 27,228 (99.94%) | 0.4974 |

| Stream / depth | Updates | Warm median ms | Mean loss | Median norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 757 | 658.5 | 0.24960 | 2.2647 | 78.07% |
| event/2 | 1,513 | 714.4 | 0.25674 | 2.2348 | 78.32% |
| event/3 | 757 | 773.1 | 0.25366 | 2.2174 | 78.73% |
| text/1 | 6,811 | 1017.3 | 3.38730 | 2.0443 | 99.94% |
| text/2 | 13,622 | 1166.1 | 3.37664 | 2.0001 | 99.92% |
| text/3 | 6,812 | 1319.0 | 3.37285 | 2.0008 | 99.97% |

The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.

## Clipping and objective concentration

Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.

| Stream | Upper group | Minimum norm | Maximum norm | Before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| event | 378 | 8.213 | 134.327 | 92.25% | 14.72% |
| text | 3,405 | 2.708 | 40.316 | 34.96% | 12.50% |

Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.

| Event group | Batches | Reply | Routing | Writer fields | Reader places | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest norms | 378 | 0.133463 | 0.108184 | 0.403607 | 0.012279 | 0.657534 |
| Remaining events | 2,649 | 0.035605 | 0.072240 | 0.087121 | 0.001660 | 0.196625 |

| Gradient group | Active text batches | Mean squared share | Active event batches | Mean squared share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0% | 3,005 | 7.5802% |
| bridge | 0 | 0% | 3,027 | 5.7265e-06% |
| clock | 27,245 | 0.00024942% | 3,027 | 0.0010679% |
| embedding | 27,245 | 59.981% | 3,027 | 48.746% |
| final_norm | 27,245 | 0.38233% | 3,027 | 0.067144% |
| message | 20,434 | 0.005977% | 2,270 | 0.017791% |
| outer | 27,245 | 39.128% | 3,027 | 36.083% |
| reader | 0 | 0% | 3,027 | 4.8295% |
| selector | 0 | 0% | 2,995 | 0.59886% |
| shared | 27,245 | 0.50224% | 3,027 | 1.6162% |
| writer | 0 | 0% | 3,027 | 0.4606% |

The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers 95 events. It does not estimate cumulative drift.

| Tensor | Nonzero samples | Median relative change | Maximum |
| --- | ---: | ---: | ---: |
| `blend` | 95 | 0.25881% | 0.68150% |
| `blocks.0.q.weight` | 95 | 0.14780% | 0.18809% |
| `blocks.5.q.weight` | 95 | 0.20967% | 0.23005% |
| `clock.weight` | 95 | 0.05234% | 0.07883% |
| `embedding` | 95 | 0.07864% | 0.09715% |
| `reader.output.weight` | 95 | 0.04421% | 0.10476% |
| `reader.progress.remaining` | 95 | 0.00937% | 0.02122% |
| `selector.conv` | 95 | 0.07347% | 0.22121% |
| `writer.weight` | 95 | 0.02696% | 0.05130% |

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
| 65,025 | 9 | 0 | — | 18 | 12 | 12 | 24 | 0 | 1 | 1.34374 | 1.20148 |
| 66,611 | 10 | 0 | — | 17 | 16 | 16 | 24 | 0 | 0 | 1.34354 | 1.19931 |
| 68,196 | 11 | 0 | — | 18 | 15 | 15 | 24 | 0 | 1 | 1.37987 | 1.25697 |
| 69,782 | 6 | 5 | binding/0, binding/1, binding/2, binding/revision, integrated/missing | 23 | 15 | 15 | 24 | 0 | 1 | 1.35460 | 1.21017 |

### First-token routing

Each cell shows calls, mean call probability and mean logit margin over the strongest alternative. The model chose freely over its vocabulary. These are descriptive post hoc comparisons. Binding is separated here because all four questions on one shared scenario triggered calls at 69,782. The printed probabilities are rounded.

| Observation | Binding | Other direct | Required |
| --- | ---: | ---: | ---: |
| 41,132 | 0/4 · 0.0637 · -6.035 | 0/14 · 0.0193 · -8.684 | 20/23 · 0.9056 · +15.986 |
| 42,732 | 0/4 · 0.0000 · -12.949 | 0/14 · 0.0009 · -10.792 | 18/23 · 0.7808 · +16.355 |
| 44,333 | 0/4 · 0.0000 · -13.422 | 0/14 · 0.0001 · -12.973 | 18/23 · 0.7827 · +14.570 |
| 45,933 | 0/4 · 0.0003 · -8.490 | 0/14 · 0.0002 · -10.426 | 18/23 · 0.7815 · +17.659 |
| 47,532 | 0/4 · 0.0000 · -11.443 | 0/14 · 0.0000 · -12.019 | 18/23 · 0.7828 · +18.748 |
| 49,132 | 0/4 · 0.0000 · -15.739 | 0/14 · 0.0005 · -14.281 | 18/23 · 0.7828 · +11.354 |
| 50,732 | 0/4 · 0.0014 · -7.120 | 0/14 · 0.0010 · -9.554 | 17/23 · 0.7367 · +13.147 |
| 52,328 | 0/4 · 0.0001 · -11.365 | 1/14 · 0.0714 · -11.819 | 21/23 · 0.9210 · +22.584 |
| 53,915 | 0/4 · 0.0001 · -9.990 | 1/14 · 0.0713 · -9.869 | 20/23 · 0.8612 · +15.455 |
| 55,503 | 0/4 · 0.0003 · -9.486 | 0/14 · 0.0001 · -11.847 | 17/23 · 0.7420 · +16.656 |
| 57,091 | 1/4 · 0.1431 · -4.746 | 1/14 · 0.0711 · -10.669 | 22/23 · 0.9557 · +19.512 |
| 58,678 | 0/4 · 0.0000 · -16.343 | 0/14 · 0.0001 · -14.046 | 16/23 · 0.6977 · +11.568 |
| 60,265 | 0/4 · 0.0041 · -6.234 | 2/14 · 0.0744 · -10.925 | 18/23 · 0.7909 · +17.192 |
| 61,851 | 0/4 · 0.0000 · -16.165 | 0/14 · 0.0000 · -14.685 | 17/23 · 0.7285 · +13.109 |
| 63,438 | 0/4 · 0.0000 · -17.150 | 0/14 · 0.0002 · -15.210 | 19/23 · 0.8108 · +17.149 |
| 65,025 | 0/4 · 0.0002 · -12.297 | 0/14 · 0.0000 · -13.660 | 18/23 · 0.7914 · +19.127 |
| 66,611 | 0/4 · 0.0000 · -13.172 | 0/14 · 0.0000 · -12.950 | 17/23 · 0.7410 · +15.670 |
| 68,196 | 0/4 · 0.0000 · -18.628 | 0/14 · 0.0012 · -14.499 | 18/23 · 0.7890 · +14.467 |
| 69,782 | 4/4 · 1.0000 · +19.070 | 1/14 · 0.0714 · -12.029 | 23/23 · 1.0000 · +28.372 |

## Reproduction

Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.
