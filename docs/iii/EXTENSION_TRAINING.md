# Extended elementary training

**76,369 durable** · 35,586 of 35,586 new applications · 283,398,144 natural targets (30.0001% of plan).

The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers 32,027 new text batches and 3,559 procedural batches. The 39 verified publications begin with the first covering save.

Latest included checkpoint `9732218c5faacb46d799db8714581d724d1b36c92c7fd50ab549098ce0db1c95`. The [machine-readable record](../figures/iii-extension-training.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.

## Training time

The synchronized rate was **3,275.77 natural targets/s** over 40,046.31 seconds, including cold calls. Application time including batch preparation and sampled movement was 40,283.35 seconds.

Training cost **40,961.883 charged seconds** at 3,202.55 targets/s. Save calls accounted for 158.66 seconds. The other 519.87 seconds outside applications and saves include admission work inside the charged session, restoration, validation, monitoring and closure. The worker does not isolate all of those costs.

| Ledger | From | Through in report | Ticket end | Fresh proof | Charged s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 446 | 40,783 | 52,783 | 52,783 | yes | 13,738.345 | 2.411 |
| 447 | 52,783 | 64,783 | 64,783 | yes | 13,843.975 | 2.411 |
| 448 | 64,783 | 76,369 | 76,369 | yes | 13,379.562 | 2.411 |

Across 89 complete 400-update blocks, the minimum, median and maximum synchronized rates were 3,257.7, 3,269.6 and 3,294.8 targets/s. 0 reached the diagnostic threshold of 95% of 3,330.12 targets/s. 0 reached 90% or below. Two consecutive such blocks trigger the registered stop.

![Loss, synchronized throughput and fixed validation subset](../figures/iii-extension-training.svg)

The first guard interval spans updates 40,648–41,047. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the 122 applications after the last complete block.

## Exposure and optimization

The journal matches the prepared work IDs and labels for 131,182,592 new natural targets and 56,944 procedural presentations. The 50,112 routing decisions include 19,787 required calls (39.49%). Training delivered 244,547 assistant labels, 87,644 writer fields and 117,951 place labels.

| Family | Depth 1 | Depth 2 | Depth 3 | Delivered | Full plan |
| --- | ---: | ---: | ---: | ---: | ---: |
| action | 1,564 | 3,128 | 1,564 | 6,256 | 6,256 |
| binding | 1,708 | 3,412 | 1,708 | 6,828 | 6,828 |
| conditional | 1,424 | 2,848 | 1,424 | 5,696 | 5,696 |
| contrast | 712 | 1,420 | 712 | 2,844 | 2,844 |
| copy | 996 | 1,992 | 996 | 3,984 | 3,984 |
| echo | 1,708 | 3,416 | 1,708 | 6,832 | 6,832 |
| edit | 1,424 | 2,844 | 1,424 | 5,692 | 5,692 |
| invariance | 1,140 | 2,276 | 1,140 | 4,556 | 4,556 |
| records | 1,428 | 2,856 | 1,428 | 5,712 | 5,712 |
| register | 708 | 1,416 | 708 | 2,832 | 2,832 |
| time | 856 | 1,712 | 856 | 3,424 | 3,424 |
| visible | 572 | 1,144 | 572 | 2,288 | 2,288 |

| Numerical supervision | 1 digit | 2 | 3 | 4 | 5 | 6 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Delivered | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |
| Full plan | 3,390 | 10,284 | 4,604 | 3,688 | 2,339 | 2,314 | 26,619 |

| Stream | Batches | Mean loss | Median norm | After clip | Clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event | 3,559 | 0.25510 | 2.2509 | 1.0000 | 2,788 (78.34%) | 0.4443 |
| text | 32,027 | 3.37734 | 2.0366 | 1.0000 | 32,010 (99.95%) | 0.4910 |

| Stream / depth | Updates | Warm median ms | Mean loss | Median norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 890 | 658.8 | 0.25220 | 2.2745 | 77.75% |
| event/2 | 1,779 | 714.8 | 0.25790 | 2.2357 | 78.19% |
| event/3 | 890 | 773.4 | 0.25240 | 2.2833 | 79.21% |
| text/1 | 8,006 | 1018.0 | 3.38488 | 2.0650 | 99.95% |
| text/2 | 16,014 | 1166.4 | 3.37526 | 2.0254 | 99.93% |
| text/3 | 8,007 | 1320.0 | 3.37396 | 2.0281 | 99.98% |

The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.

## Clipping and objective concentration

Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.

| Stream | Upper group | Minimum norm | Maximum norm | Before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| event | 444 | 8.379 | 262.169 | 93.12% | 14.70% |
| text | 4,003 | 2.742 | 40.316 | 34.17% | 12.50% |

Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.

| Event group | Batches | Reply | Routing | Writer fields | Reader places | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest norms | 444 | 0.131912 | 0.111344 | 0.410300 | 0.010754 | 0.664310 |
| Remaining events | 3,115 | 0.036738 | 0.071258 | 0.087211 | 0.001566 | 0.196773 |

| Gradient group | Active text batches | Mean squared share | Active event batches | Mean squared share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0% | 3,535 | 7.9691% |
| bridge | 0 | 0% | 3,559 | 5.2278e-06% |
| clock | 32,027 | 0.00025585% | 3,559 | 0.0011755% |
| embedding | 32,027 | 59.674% | 3,559 | 48.644% |
| final_norm | 32,027 | 0.40281% | 3,559 | 0.064842% |
| message | 24,021 | 0.0058533% | 2,669 | 0.017504% |
| outer | 32,027 | 39.417% | 3,559 | 36.176% |
| reader | 0 | 0% | 3,559 | 4.4839% |
| selector | 0 | 0% | 3,523 | 0.59658% |
| shared | 32,027 | 0.50002% | 3,559 | 1.6127% |
| writer | 0 | 0% | 3,559 | 0.43471% |

The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers 111 events. It does not estimate cumulative drift.

| Tensor | Nonzero samples | Median relative change | Maximum |
| --- | ---: | ---: | ---: |
| `blend` | 111 | 0.26330% | 0.68150% |
| `blocks.0.q.weight` | 111 | 0.14807% | 0.18809% |
| `blocks.5.q.weight` | 111 | 0.20871% | 0.23005% |
| `clock.weight` | 111 | 0.05089% | 0.07883% |
| `embedding` | 111 | 0.07877% | 0.09715% |
| `reader.output.weight` | 111 | 0.04253% | 0.10476% |
| `reader.progress.remaining` | 111 | 0.00917% | 0.02122% |
| `selector.conv` | 111 | 0.07347% | 0.22121% |
| `writer.weight` | 111 | 0.02682% | 0.05130% |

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
| 71,368 | 10 | 1 | integrated/missing | 21 | 15 | 15 | 24 | 0 | 1 | 1.35264 | 1.23063 |
| 72,954 | 12 | 0 | — | 17 | 16 | 16 | 24 | 0 | 0 | 1.36625 | 1.23053 |
| 74,541 | 11 | 0 | — | 17 | 14 | 14 | 24 | 0 | 1 | 1.35182 | 1.23644 |
| 76,128 | 10 | 2 | binding/0, binding/2 | 17 | 15 | 15 | 24 | 0 | 0 | 1.39666 | 1.35382 |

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
| 71,368 | 0/4 · 0.0000 · -20.754 | 1/14 · 0.0714 · -14.578 | 21/23 · 0.9130 · +18.960 |
| 72,954 | 0/4 · 0.0000 · -15.354 | 0/14 · 0.0000 · -15.425 | 17/23 · 0.7392 · +16.231 |
| 74,541 | 0/4 · 0.0000 · -10.462 | 0/14 · 0.0000 · -12.678 | 17/23 · 0.7360 · +16.766 |
| 76,128 | 2/4 · 0.6154 · +2.172 | 0/14 · 0.0001 · -15.413 | 17/23 · 0.7392 · +17.152 |

## Reproduction

Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.
