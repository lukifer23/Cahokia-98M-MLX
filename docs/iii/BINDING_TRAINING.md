# Binding and State Correction training

**49,161 applied and durable** · 8,378 of 35,586 updates · 183,099,392 cumulative natural targets.

**Deliberate conclusion during the first segment.** Row 453 closed this comparison by operator direction. The 76,369 Binding endpoint was never measured. No pass or failure was assigned. The final checkpoint supplies the [Deliberation transition](DELIBERATION.md).

The [independent fork](BINDING.md) has consumed 7,540 text and 838 event batches since revised 40,783. The text batches, stream positions and depths match the corresponding prefix of the [historical extension](EXTENSION_TRAINING.md). The intervention changed 763 of these event batches, retaining the other 75.

The [aggregate](../figures/iii-binding-training.json) binds checkpoint `65e14774a1ab1053bb1b5f008d6b0cf15d283a39007796e0b8843d077535943f` to 14 confirmed publications, the [two qualification tickets](../figures/iii-binding-qualification.json) and every later training decision through ledger row 453. The journal contains 30,883,840 additional natural targets.

![Matched training losses, clipping and throughput](../figures/iii-binding-training.svg)

## Cost on the M3 Pro

Including qualification, 9,762.074 synchronized seconds yielded **3,163.66 natural targets/s**. The training ledger charged **10,060.230 seconds** or 3,069.89 targets/s. Both rates include procedural work. The separate material seal and all post-training assessment time are excluded.

Peak MLX allocation reached 2.411 GiB. Applications used 9,808.188 seconds. The worker spent 69.483 seconds (0.69% of training charges) on covering, rolling and closing saves. The remaining 182.558 seconds include restoration, monitoring, periodic validation and closure. The cost breakdown below separates measured portions of these checks.

| Row | Job | From | Through | Charged s | Save s | Peak GiB | Cache at close GiB | Free GiB | Swap MiB | AC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 451 | qualify | 40,783 | 40,804 | 51.246 | 7.333 | 2.410 | 2.001 | 131.51 | 0.25 | yes |
| 452 | qualify | 40,804 | 40,847 | 83.278 | 10.018 | 2.410 | 2.001 | 132.29 | 352.50 | yes |
| 453 | train | 40,847 | 49,161 | 9,925.705 | 52.132 | 2.411 | 2.001 | 150.03 | 806.56 | yes |

Each ticket restored an exact saved model, optimizer and next-work proof. The first new application received a covering save. Resource columns other than peak are closing observations.

### Resource observations

The [sample ledger](../figures/iii-binding-telemetry.json) covers distinct archived training statuses checked against the closed journal and durable saves. Counts reflect irregular sampling after observation began. The worker polls its own guards more often. Each sampled value uses the latest guard reading available at that update. Ranges describe these observations only.

| Row | Samples | Applied range | AC | Thermal warnings | Free memory % | Swap MiB | Free disk GiB | MLX active GiB | Cache GiB | GPU use % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 453 | 50 | 42,297–49,097 | 50 | 0 | 38–63 | 806.56–855.31 | 117.67–149.92 | 0.65–0.65 | 2.00–2.05 | 96–98 |

Swap and free space are system-wide. MLX memory and cache are process readings. The closing observations above and the campaign inventory cover separate times.

| Stream / depth | Batches | Prep s | Forward + backward s | Reduction s | Optimizer s | Sync s | Application s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event/1 cold | 3 | 0.019 | 1.184 | 0.044 | 0.806 | 2.043 | 2.072 |
| event/1 warm | 207 | 1.503 | 80.488 | 2.876 | 56.600 | 140.474 | 142.771 |
| event/2 cold | 3 | 0.057 | 1.447 | 0.040 | 0.824 | 2.318 | 2.389 |
| event/2 warm | 416 | 3.112 | 186.275 | 5.962 | 113.894 | 307.150 | 311.730 |
| event/3 cold | 2 | 0.107 | 1.147 | 0.029 | 0.581 | 1.761 | 1.872 |
| event/3 warm | 207 | 1.471 | 105.064 | 2.933 | 56.685 | 165.178 | 167.399 |
| text/1 cold | 3 | 0.004 | 2.437 | 0.124 | 0.989 | 3.559 | 3.575 |
| text/1 warm | 1,881 | 2.751 | 1,431.026 | 29.558 | 517.028 | 1,982.141 | 1,991.467 |
| text/2 cold | 3 | 0.002 | 3.077 | 0.107 | 1.046 | 4.236 | 4.250 |
| text/2 warm | 3,767 | 5.530 | 3,462.718 | 59.715 | 1,037.351 | 4,568.661 | 4,587.143 |
| text/3 cold | 3 | 0.003 | 3.613 | 0.064 | 0.870 | 4.553 | 4.571 |
| text/3 warm | 1,883 | 2.845 | 2,025.538 | 30.839 | 519.145 | 2,579.997 | 2,588.951 |
| event total | 838 | 6.268 | 375.606 | 11.884 | 229.390 | 618.926 | 628.232 |
| text total | 7,540 | 11.135 | 6,928.411 | 120.408 | 2,076.428 | 9,143.148 | 9,179.956 |

Repeated calls after the first stream and depth combination within a process are warm. The synchronized and application clocks overlap. The latter includes preparation, sampled displacement and host work. Component clocks need not sum exactly to either total.

## Matched speed

The 21 complete 400-update blocks ranged from 3,072.95 to 3,239.54 targets/s, with median 3,160.93. The reference was 3,330.123. The 95% diagnostic threshold flagged 11 blocks and 0 reached the 90% threshold. Two consecutive blocks at or below 90% force a stop.

The first interval starts at 40,648 with 136 inherited applications. Its loss and clipping summaries use only new batches. The overall throughput and exposure figures include the last 114 updates after the final complete block.

| Window | Blocks | Min/s | Median/s | Latest/s | ≤95% | ≤90% | Cold text | Cold event | Median vs control | Below control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete | 21 | 3,072.95 | 3,160.93 | 3,141.27 | 11 | 0 | 9 | 8 | 96.15% | 21 |
| Includes parent | 1 | 3,155.40 | 3,155.40 | 3,155.40 | 1 | 0 | 9 | 8 | 96.66% | 1 |
| One ticket | 20 | 3,072.95 | 3,163.01 | 3,141.27 | 10 | 0 | 0 | 0 | 96.08% | 20 |
| One ticket, all warm | 20 | 3,072.95 | 3,163.01 | 3,141.27 | 10 | 0 | 0 | 0 | 96.08% | 20 |
| Warm first half | 10 | 3,072.95 | 3,146.72 | 3,203.96 | 7 | 0 | 0 | 0 | 95.53% | 10 |
| Warm second half | 10 | 3,141.27 | 3,180.37 | 3,141.27 | 3 | 0 | 0 | 0 | 96.58% | 10 |

The [compact speed ledger](../figures/iii-binding-speed.json) lists every complete block with its contributing Binding tickets. The first block spans the parent, both qualifications and the first training ticket. Later ticket changes exclude that block. The one-ticket rows overlap. The two warm halves split chronologically, assigning any extra block to the second half.

The last two columns compare each block with the identical interval in the completed extension. The 95% and 90% counts use the fixed registered reference. Cold calls are first uses of a stream and depth in that process. All calls still count toward the guard.

The operator ended Binding at this point. The nominal unused balance of 54,667 charged and 72,775 elapsed seconds cannot fund more Binding work. At the measured charged rate, the same text distance to the 30% milestone would take 9.08 training hours. The III.2 architecture, assessments and idle time can change the actual duration.

The two columns of synchronized time cover the same updates. A cold pair includes a first call to that stream and depth in at least one arm. The remaining rows are warm in both. Positive differences mean Binding took longer.

| Paired updates | N | Control s | Binding s | Δ gradient s | Δ optimizer s | Δ sync s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event cold in either | 8 | 5.696 | 6.123 | +0.323 | +0.089 | +0.426 |
| event warm in both | 830 | 592.579 | 612.803 | +12.571 | +6.480 | +20.224 |
| text cold in either | 9 | 10.633 | 12.348 | +1.100 | +0.464 | +1.716 |
| text warm in both | 7,531 | 8,771.291 | 9,130.799 | +276.053 | +65.382 | +359.509 |

### Speed flags

The table partitions the synchronized time difference from the matched control over each flagged block. The 95% test uses the higher historical reference. The warm and cold partitions describe elapsed cost. They do not identify the cause of a slowdown.

| Through | Targets/s | Reference | Δ cold s | Δ warm s | Δ text s | Δ event s | Total Δ s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41,047 | 3,155.40 | 94.75% | +2.142 | +13.479 | +14.683 | +0.937 | +15.621 |
| 41,847 | 3,095.61 | 92.96% | +0.000 | +28.606 | +27.307 | +1.299 | +28.606 |
| 42,247 | 3,155.97 | 94.77% | +0.000 | +19.593 | +18.468 | +1.125 | +19.593 |
| 42,647 | 3,160.70 | 94.91% | +0.000 | +18.961 | +17.937 | +1.024 | +18.961 |
| 43,047 | 3,111.00 | 93.42% | +0.000 | +26.246 | +24.608 | +1.638 | +26.246 |
| 43,447 | 3,137.47 | 94.21% | +0.000 | +22.300 | +21.098 | +1.202 | +22.300 |
| 43,847 | 3,072.95 | 92.28% | +0.000 | +32.277 | +30.351 | +1.926 | +32.277 |
| 44,247 | 3,106.66 | 93.29% | +0.000 | +27.107 | +25.472 | +1.635 | +27.107 |
| 45,447 | 3,153.67 | 94.70% | +0.000 | +19.765 | +18.817 | +0.948 | +19.765 |
| 45,847 | 3,160.93 | 94.92% | +0.000 | +18.615 | +17.653 | +0.962 | +18.615 |
| 49,047 | 3,141.27 | 94.33% | +0.000 | +21.565 | +20.317 | +1.248 | +21.565 |

Cold plus warm and text plus event give the same total separately. The first interval includes identical inherited time, which cancels in this difference.

### Warm timing by depth

Each entry is the median difference in milliseconds per matched application, Binding minus control. Each pair is warm in both processes. The final column counts strictly longer synchronized steps. Text pairs share inputs. Event pairs share positions and depths but may differ in content and length.

| Stream / depth | N | Δ prep | Δ fwd + bwd | Δ reduction | Δ optimizer | Δ sync | Δ application | Slower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| event/1 | 207 | +0.448 | +8.168 | +1.876 | +3.712 | +12.784 | +14.961 | 95.7% |
| event/2 | 416 | +0.682 | +11.846 | +2.178 | +4.079 | +18.231 | +19.788 | 95.2% |
| event/3 | 207 | +0.061 | +12.289 | +2.066 | +4.528 | +19.426 | +20.458 | 95.2% |
| text/1 | 1,881 | +0.072 | +24.673 | +2.366 | +4.852 | +33.111 | +33.014 | 92.6% |
| text/2 | 3,767 | +0.076 | +30.005 | +2.155 | +4.405 | +37.780 | +37.901 | 92.6% |
| text/3 | 1,883 | +0.097 | +35.542 | +2.286 | +4.800 | +43.366 | +43.365 | 94.7% |

### Costs outside applications

| Arm | Tickets | Charged s | Applications s | Saves | Save s | Median save s | Checks | Documents s | Decoding s | Other s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 1 | — | 9,429.144 | 8 | 31.064 | 4.186 | 6 | 14.953 | 17.934 | — |
| Binding | 3 | 10,060.230 | 9,808.188 | 14 | 69.483 | 4.898 | 6 | 15.833 | 19.843 | 146.882 |

The control ticket continued beyond the cut. Count its applications, actual saves and health checks up to the same update. Its partial charge and remainder are unknown. Documents and decoding sum the recorded portions of periodic health checks. Other time includes restoration, health setup, untimed checks, journal and resource work, and closure. The receipts do not isolate every component. The extra qualification and pause boundaries add overhead to the Binding arm.

## Exposure and gradients

The matched schedule delivered 30,883,840 additional natural targets and 13,408 procedural presentations. Of 11,796 route labels, 4,659 required computation. The journal contains 57,796 assistant labels, 20,652 program fields and 27,825 numerical place labels.

| Stream / depth | Applications | Warm median ms | Loss | Median preclip norm | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| event/1 | 210 | 670.67 | 0.30736 | 2.1112 | 174 (82.86%) |
| event/2 | 419 | 730.92 | 0.24655 | 1.8590 | 319 (76.13%) |
| event/3 | 209 | 790.86 | 0.26330 | 1.9135 | 166 (79.43%) |
| text/1 | 1,884 | 1047.59 | 3.41110 | 1.8820 | 1,882 (99.89%) |
| text/2 | 3,770 | 1202.46 | 3.39567 | 1.8464 | 3,761 (99.76%) |
| text/3 | 1,886 | 1359.46 | 3.39397 | 1.8607 | 1,884 (99.89%) |

Training assigns different batches to different depths. Compare inference at fixed inputs to assess the effect of additional recurrent passes.

## Clipping and objective concentration

Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.

| Stream | Upper group | Minimum norm | Maximum norm | Before clip | After clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| event | 104 | 6.134 | 70.872 | 91.31% | 14.54% |
| text | 942 | 2.516 | 9.998 | 33.36% | 12.50% |

Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.

| Event group | Batches | Reply | Routing | Writer fields | Reader places | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest norms | 104 | 0.074844 | 0.117409 | 0.479484 | 0.008567 | 0.680304 |
| Remaining events | 734 | 0.038723 | 0.079728 | 0.087401 | 0.001404 | 0.207257 |

### Parameter groups

Each share averages the fraction of squared preclip norm attributable to a parameter group on each step. Different sizes, normalization and optimizer rules limit comparisons across groups.

| Group | Text nonzero | Text share | Event nonzero | Event share |
| --- | ---: | ---: | ---: | ---: |
| blend | 0 | 0.000000% | 837 | 5.899445% |
| bridge | 0 | 0.000000% | 838 | 0.000007% |
| clock | 7,540 | 0.000226% | 838 | 0.000656% |
| embedding | 7,540 | 63.485151% | 838 | 54.055925% |
| final_norm | 7,540 | 0.273338% | 838 | 0.130672% |
| message | 5,656 | 0.007058% | 628 | 0.018160% |
| outer | 7,540 | 35.700322% | 838 | 32.326694% |
| reader | 0 | 0.000000% | 838 | 4.493662% |
| selector | 0 | 0.000000% | 835 | 0.766429% |
| shared | 7,540 | 0.533904% | 838 | 1.502679% |
| writer | 0 | 0.000000% | 838 | 0.805672% |

The worker measured 26 procedural applications at the prescribed 32-event cadence. Each value divides the norm of the change by the incoming parameter norm for the same tensor. These samples do not give the total path length.

| Sampled tensor | Nonzero | Median relative step | Maximum relative step |
| --- | ---: | ---: | ---: |
| blend | 26 | 0.0020836 | 0.0064753 |
| blocks.0.q.weight | 26 | 0.0014059 | 0.0016910 |
| blocks.5.q.weight | 26 | 0.0020788 | 0.0022462 |
| clock.weight | 26 | 0.0005955 | 0.0009623 |
| embedding | 26 | 0.0008137 | 0.0009409 |
| reader.output.weight | 26 | 0.0004127 | 0.0009934 |
| reader.progress.remaining | 26 | 0.0001010 | 0.0001798 |
| selector.conv | 26 | 0.0008146 | 0.0020387 |
| writer.weight | 26 | 0.0002849 | 0.0005058 |

## Repeated health checks

These fixed 14 document groups and 12 procedural roots monitor the same small samples throughout training. They cannot select the endpoint. The time and record measurements each use a single root per check.

| Update | Pooled BPB | Python BPB | Clean /18 | False calls | Required calls /23 | Supported exact /23 | Verified /24 | Clock transition | Both record reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41,116 | 1.35627 | 1.24005 | 9 | 0 | 17 | 14 | 24 | 0 | 1 |
| 42,649 | 1.37182 | 1.21404 | 10 | 1 | 22 | 17 | 24 | 0 | 1 |
| 44,159 | 1.41422 | 1.32483 | 11 | 1 | 20 | 15 | 24 | 0 | 1 |
| 45,706 | 1.39892 | 1.32262 | 10 | 0 | 18 | 14 | 21 | 0 | 0 |
| 47,256 | 1.38716 | 1.30081 | 12 | 0 | 18 | 16 | 24 | 0 | 1 |
| 48,815 | 1.35410 | 1.22072 | 8 | 1 | 19 | 12 | 24 | 0 | 0 |

### Routing on the same health roots

Each cell reports calls, mean marker probability and mean margin against the strongest alternative.

| Observation | Binding | Other direct | Required |
| --- | ---: | ---: | ---: |
| 41,116 | 0/4 · 0.0019 · -8.621 | 0/14 · 0.0002 · -13.175 | 17/23 · 0.7351 · +11.548 |
| 42,649 | 0/4 · 0.0001 · -10.732 | 1/14 · 0.0433 · -11.003 | 22/23 · 0.8970 · +21.617 |
| 44,159 | 0/4 · 0.0000 · -10.627 | 1/14 · 0.0538 · -9.963 | 20/23 · 0.8320 · +15.749 |
| 45,706 | 0/4 · 0.0000 · -15.066 | 0/14 · 0.0011 · -12.267 | 18/23 · 0.7844 · +21.508 |
| 47,256 | 0/4 · 0.0011 · -8.270 | 0/14 · 0.0003 · -10.750 | 18/23 · 0.7961 · +13.942 |
| 48,815 | 1/4 · 0.2781 · -2.453 | 0/14 · 0.0029 · -11.271 | 19/23 · 0.8235 · +18.980 |

[Replay instructions](OPERATIONS.md#binding-and-state-correction) · [Performance record](PERFORMANCE.md#binding-qualification) · [Qualification evidence](../figures/iii-binding-qualification.json)
