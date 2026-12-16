# III.1 elementary training record

Through update **40,783** the corrected model completed 12,536 elementary updates, adding 46,215,168 natural targets and 20,048 procedural presentations. The absolute cursor reached 152,215,552 natural targets. [Transition](CONFLUENCE.md#elementary-transition) · [Measurements](../figures/iii-confluence-elementary-progress.json) · [Verified handoff](PROGRESS.md)

The chain starts at `921fcf3d77ae73eae30c6ba57dfdf27b63432f4c45f505684aa2ede47876aec4` and reaches `d86e281ddfab4332655e39f3f555f8da8a1072d63625ab2ba32d3960d0a74177` on row 428. Counts cover all published applications, including the trailing 136 outside the full blocks. See [operations](OPERATIONS.md#elementary-admission-and-recovery) for live ownership and the latest durable head.

## Fixed health requests

The first row restricts the corrected foundation review to the same requests and documents as each later health observation. There are 23 required and 18 direct requests from 12 scenarios. The 24 supplied returns bypass program construction. Language uses 14 document groups, including two Python groups. Repeated checks share inputs. Their variation does not measure independent generalization.

![Autonomous calls, supported results and direct responses](../figures/iii-confluence-elementary-health.svg)

| Update | Called / valid | Supported / joint | Wrong / accidental | Clean / false | Verified exact | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,247 | 19 / 19 | 11 / 11 | 7 / 1 | 11 / 0 | 24 | 1.36603 | 1.24577 |
| 28,479 | 23 / 23 | 14 / 13 | 9 / 0 | 4 / 6 | 22 | 1.35554 | 1.21553 |
| 30,065 | 20 / 20 | 12 / 12 | 8 / 0 | 8 / 0 | 24 | 1.35793 | 1.23953 |
| 31,656 | 17 / 17 | 12 / 12 | 5 / 0 | 8 / 0 | 24 | 1.37335 | 1.24537 |
| 33,248 | 17 / 17 | 11 / 11 | 6 / 0 | 6 / 0 | 24 | 1.36794 | 1.27344 |
| 34,839 | 16 / 16 | 11 / 11 | 5 / 0 | 8 / 0 | 24 | 1.37592 | 1.25897 |
| 36,429 | 19 / 19 | 12 / 12 | 7 / 0 | 7 / 0 | 24 | 1.37720 | 1.26837 |
| 38,019 | 17 / 17 | 11 / 11 | 6 / 0 | 8 / 0 | 24 | 1.36906 | 1.25068 |
| 39,608 | 19 / 19 | 12 / 12 | 7 / 0 | 10 / 0 | 24 | 1.41139 | 1.35627 |

### False calls by family

Each column gives the number of false calls among the indicated direct requests. The corrected foundation made no false calls on these requests.

| Update | Action · 2 | Binding · 4 | Conditional · 4 | Copy · 1 | Integrated · 1 | Records · 2 | Time · 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,479 | 1 | 3 | 0 | 0 | 1 | 1 | 0 |
| 30,065 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 31,656 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 33,248 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 34,839 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 36,429 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 38,019 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 39,608 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Changes on identical requests

Each row compares two consecutive scheduled checks. The first three counts track the earlier false calls. A direct miss is an incorrect reply without a call. Gains and losses count requests. Several requests can share a scenario.

| From → to | False → clean | False → direct miss | False again | New false calls | Clean gained / lost | Joint gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,479 → 30,065 | 2 | 4 | 0 | 0 | 6 / 2 | 2 / 3 |
| 30,065 → 31,656 | 0 | 0 | 0 | 0 | 5 / 5 | 1 / 1 |
| 31,656 → 33,248 | 0 | 0 | 0 | 0 | 2 / 4 | 0 / 1 |
| 33,248 → 34,839 | 0 | 0 | 0 | 0 | 3 / 1 | 0 / 0 |
| 34,839 → 36,429 | 0 | 0 | 0 | 0 | 1 / 2 | 1 / 0 |
| 36,429 → 38,019 | 0 | 0 | 0 | 0 | 2 / 1 | 0 / 1 |
| 38,019 → 39,608 | 0 | 0 | 0 | 0 | 5 / 3 | 1 / 0 |

## Disjoint training blocks

Each block contains 360 text updates and 40 event updates. Across all 31 complete blocks the synchronized rate was **3,274.4 natural targets/s**. This includes cold starts. Training rate relative to the original control is a hardware check. The stage changed the task mix. The [control trajectory](PERFORMANCE.md#aligned-training-blocks) ended at 28,247.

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
| 8 | 31,447 | 3,277.2 | 98.41% | 3.4291 | 0.0936 | 2.66 | 266.8 | — |
| 9 | 31,847 | 3,282.4 | 98.57% | 3.2737 | 0.1332 | 2.17 | 266.8 | — |
| 10 | 32,247 | 3,279.9 | 98.49% | 3.4469 | 0.1144 | 2.16 | 266.8 | — |
| 11 | 32,647 | 3,278.5 | 98.45% | 3.2816 | 0.1397 | 2.17 | 266.9 | — |
| 12 | 33,047 | 3,280.2 | 98.50% | 3.2706 | 0.0818 | 2.45 | 266.9 | — |
| 13 | 33,447 | 3,276.1 | 98.38% | 3.4819 | 0.0743 | 2.25 | 266.9 | — |
| 14 | 33,847 | 3,280.8 | 98.52% | 3.4598 | 0.1271 | 2.07 | 266.8 | — |
| 15 | 34,247 | 3,278.4 | 98.45% | 3.3616 | 0.0769 | 2.24 | 266.8 | — |
| 16 | 34,647 | 3,279.0 | 98.47% | 3.3407 | 0.1043 | 2.26 | 266.9 | — |
| 17 | 35,047 | 3,278.8 | 98.46% | 3.3432 | 0.0948 | 2.37 | 266.9 | — |
| 18 | 35,447 | 3,273.9 | 98.31% | 3.3098 | 0.1107 | 2.24 | 267.2 | — |
| 19 | 35,847 | 3,278.4 | 98.45% | 3.2587 | 0.0958 | 2.48 | 267.0 | — |
| 20 | 36,247 | 3,275.0 | 98.34% | 3.4798 | 0.1927 | 2.18 | 266.8 | — |
| 21 | 36,647 | 3,275.2 | 98.35% | 3.4588 | 0.0954 | 2.35 | 266.8 | — |
| 22 | 37,047 | 3,279.7 | 98.49% | 3.4327 | 0.1368 | 2.28 | 266.9 | — |
| 23 | 37,447 | 3,274.1 | 98.32% | 3.3422 | 0.0788 | 2.69 | 266.8 | — |
| 24 | 37,847 | 3,274.8 | 98.34% | 3.4784 | 0.0759 | 2.36 | 266.9 | — |
| 25 | 38,247 | 3,275.4 | 98.36% | 3.5064 | 0.1158 | 2.26 | 266.9 | — |
| 26 | 38,647 | 3,272.6 | 98.27% | 3.2771 | 0.1305 | 2.82 | 267.0 | — |
| 27 | 39,047 | 3,276.2 | 98.38% | 3.3648 | 0.1505 | 2.30 | 266.8 | — |
| 28 | 39,447 | 3,272.9 | 98.28% | 3.3670 | 0.2674 | 2.53 | 266.8 | — |
| 29 | 39,847 | 3,273.3 | 98.29% | 3.4664 | 0.0888 | 2.29 | 266.9 | — |
| 30 | 40,247 | 3,278.6 | 98.45% | 3.5190 | 0.1337 | 2.39 | 266.9 | — |
| 31 | 40,647 | 3,274.6 | 98.33% | 3.4446 | 0.0883 | 2.23 | 266.8 | — |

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
| 8 | 360 | 1.383 | 19 | 0.937 | 33 | 33 | 33 | 33 |
| 9 | 360 | 1.420 | 21 | 1.041 | 36 | 36 | 34 | 36 |
| 10 | 360 | 1.446 | 22 | 1.449 | 39 | 39 | 38 | 39 |
| 11 | 360 | 1.461 | 24 | 1.380 | 40 | 40 | 40 | 40 |
| 12 | 360 | 1.459 | 18 | 0.863 | 39 | 39 | 39 | 39 |
| 13 | 360 | 1.428 | 21 | 1.053 | 40 | 40 | 40 | 40 |
| 14 | 360 | 1.532 | 21 | 1.025 | 39 | 39 | 35 | 38 |
| 15 | 360 | 1.443 | 20 | 1.075 | 39 | 39 | 36 | 37 |
| 16 | 360 | 1.475 | 22 | 1.306 | 39 | 39 | 39 | 39 |
| 17 | 360 | 1.515 | 20 | 0.799 | 34 | 34 | 34 | 34 |
| 18 | 360 | 1.558 | 29 | 1.693 | 36 | 36 | 31 | 31 |
| 19 | 360 | 1.550 | 23 | 1.382 | 32 | 32 | 27 | 27 |
| 20 | 360 | 1.569 | 21 | 1.262 | 40 | 40 | 30 | 33 |
| 21 | 360 | 1.583 | 18 | 0.743 | 38 | 38 | 32 | 36 |
| 22 | 360 | 1.585 | 28 | 1.700 | 38 | 38 | 33 | 33 |
| 23 | 360 | 1.621 | 21 | 1.162 | 40 | 40 | 31 | 33 |
| 24 | 360 | 1.637 | 23 | 1.325 | 36 | 36 | 34 | 34 |
| 25 | 360 | 1.583 | 20 | 1.071 | 36 | 36 | 35 | 35 |
| 26 | 360 | 1.692 | 20 | 0.993 | 36 | 36 | 33 | 34 |
| 27 | 360 | 1.688 | 24 | 1.655 | 39 | 39 | 38 | 38 |
| 28 | 360 | 1.692 | 29 | 1.824 | 36 | 36 | 29 | 29 |
| 29 | 360 | 1.743 | 23 | 1.547 | 34 | 34 | 33 | 33 |
| 30 | 360 | 1.694 | 15 | 0.372 | 40 | 40 | 32 | 32 |
| 31 | 360 | 1.689 | 19 | 0.748 | 28 | 28 | 24 | 24 |

## Reproduction

The [metadata reader](../../scripts/confluence_analysis/elementary_progress.py) verifies journal links, fresh restore receipts, publication ancestry, material digests, per-stream label counts and scheduled health inputs. Full tensor and material checks run separately under exclusive ownership.

Run `uv run --frozen python -m scripts.confluence_analysis.elementary_progress` and `uv run --frozen python -m scripts.confluence_analysis.elementary_figure` to verify the published aggregate, figures and tables. The latter accepts `--write` to regenerate the presentation from the public counts.
