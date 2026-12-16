# III.1 elementary training record

Through update **31,385** the corrected model completed 3,138 elementary updates, adding 11,571,200 natural targets and 5,008 procedural presentations. The absolute cursor reached 117,571,584 natural targets. [Transition](CONFLUENCE.md#elementary-transition) · [Measurements](../figures/iii-confluence-elementary-progress.json) · [Verified handoff](PROGRESS.md)

The chain starts at `921fcf3d77ae73eae30c6ba57dfdf27b63432f4c45f505684aa2ede47876aec4` and reaches `c340217d061c6396ffb5e3d9a05cebeb4e50b514720e4e8dedc6b62f3775aa88` on row 428. Counts cover all published applications, including the trailing 338 outside the full blocks. See [operations](OPERATIONS.md#elementary-admission-and-recovery) for live ownership and the latest durable head.

## Fixed health requests

The first row restricts the corrected foundation review to the same requests and documents as each later health observation. There are 23 required and 18 direct requests from 12 scenarios. The 24 supplied returns bypass program construction. Language uses 14 document groups, including two Python groups. Repeated checks share inputs. Their variation does not measure independent generalization.

![Autonomous calls, supported results and direct responses](../figures/iii-confluence-elementary-health.svg)

| Update | Called / valid | Supported / joint | Wrong / accidental | Clean / false | Verified exact | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,247 | 19 / 19 | 11 / 11 | 7 / 1 | 11 / 0 | 24 | 1.36603 | 1.24577 |
| 28,479 | 23 / 23 | 14 / 13 | 9 / 0 | 4 / 6 | 22 | 1.35554 | 1.21553 |
| 30,065 | 20 / 20 | 12 / 12 | 8 / 0 | 8 / 0 | 24 | 1.35793 | 1.23953 |

### False calls by family

Each column gives the number of false calls among the indicated direct requests. The corrected foundation made no false calls on these requests.

| Update | Action · 2 | Binding · 4 | Conditional · 4 | Copy · 1 | Integrated · 1 | Records · 2 | Time · 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,479 | 1 | 3 | 0 | 0 | 1 | 1 | 0 |
| 30,065 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Changes on identical requests

Each row compares two consecutive scheduled checks. The first three counts track the earlier false calls. A direct miss is an incorrect reply without a call. Gains and losses count requests. Several requests can share a scenario.

| From → to | False → clean | False → direct miss | False again | New false calls | Clean gained / lost | Joint gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,479 → 30,065 | 2 | 4 | 0 | 0 | 6 / 2 | 2 / 3 |

## Disjoint training blocks

Each block contains 360 text updates and 40 event updates. Across all 7 complete blocks the synchronized rate was **3,265.9 natural targets/s**. This includes cold starts. Training rate relative to the original control is a hardware check. The stage changed the task mix. The [control trajectory](PERFORMANCE.md#aligned-training-blocks) ended at 28,247.

![Natural and procedural training losses, throughput and clipping](../figures/iii-confluence-elementary-blocks.svg)

Text loss is mean negative log likelihood in nats per target. Event loss is the mean of the native combined objective. Preparation and optimization times are milliseconds per application. The diagnostic threshold is 95% of control and the two-block stop threshold is 90%.

| Block | Through | Targets/s | Of control | Text loss | Event loss | Prep ms | Optimizer ms | Threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28,647 | 3,195.8 | 95.97% | 3.4854 | 0.1384 | 2.41 | 273.8 | — |
| 2 | 29,047 | 3,274.5 | 98.33% | 3.3576 | 0.1492 | 2.18 | 267.5 | — |
| 3 | 29,447 | 3,279.8 | 98.49% | 3.5198 | 0.1230 | 2.22 | 266.9 | — |
| 4 | 29,847 | 3,278.8 | 98.46% | 3.5024 | 0.1054 | 2.25 | 266.9 | — |
| 5 | 30,247 | 3,278.5 | 98.45% | 3.4765 | 0.0964 | 2.46 | 266.9 | — |
| 6 | 30,647 | 3,280.6 | 98.51% | 3.4943 | 0.0977 | 2.55 | 266.9 | — |
| 7 | 31,047 | 3,275.1 | 98.35% | 3.4419 | 0.0899 | 2.29 | 267.0 | — |

## Gradient activity

Clipping applies to the full gradient at unit norm. Each pair of columns gives the count clipped and the median norm before clipping. The last columns count event updates with at least one supervised call, then updates with a nonzero writer, selector or blend gradient. A supplied echo alone has no writer loss.

| Block | Text clipped / 360 | Text norm | Event clipped / 40 | Event norm | Call batches | Writer | Selector | Blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 358 | 1.296 | 25 | 2.002 | 38 | 38 | 38 | 38 |
| 2 | 357 | 1.322 | 27 | 1.420 | 31 | 31 | 31 | 31 |
| 3 | 360 | 1.359 | 25 | 1.593 | 31 | 31 | 31 | 31 |
| 4 | 359 | 1.335 | 18 | 0.601 | 40 | 40 | 40 | 40 |
| 5 | 360 | 1.298 | 22 | 1.254 | 38 | 38 | 38 | 38 |
| 6 | 360 | 1.349 | 16 | 0.483 | 32 | 32 | 32 | 32 |
| 7 | 359 | 1.369 | 22 | 1.253 | 36 | 36 | 36 | 36 |

## Reproduction

The [metadata reader](../../scripts/confluence_analysis/elementary_progress.py) verifies journal links, fresh restore receipts, publication ancestry, material digests, per-stream label counts and scheduled health inputs. Full tensor and material checks run separately under exclusive ownership.

Run `uv run --frozen python -m scripts.confluence_analysis.elementary_progress` and `uv run --frozen python -m scripts.confluence_analysis.elementary_figure` to verify the published aggregate, figures and tables. The latter accepts `--write` to regenerate the presentation from the public counts.
