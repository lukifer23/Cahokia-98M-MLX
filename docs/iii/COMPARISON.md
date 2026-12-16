# Cahokia III.1 outcome tables

The III foundation is at 25,175. Control A, original III.1 and the single correction are at 28,247. Each comparison uses native depth two with the original tokenizer, evaluator and decoding rules. Only the registered [decision](CONFLUENCE.md) and [gates](EVALUATION.md) determine eligibility.

These tables use [the first three development reviews](../figures/iii-confluence-matched.json) and [the corrected review](../figures/iii-confluence-repair-result.json). The intervals summarize variation across input groups at these fixed checkpoints. Each training recipe has one trajectory.

## Standard development

The autonomous rows contain 1,408 required requests and 1,216 direct requests. Joint success requires a supported execution and the exact terminated answer on the same request. A correct answer can also follow an accidental numerical match. The supported count measures execution alone.

| Autonomous outcome | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Required calls / valid | 704 / 704 | 695 / 695 | 1148 / 1148 | 1149 / 1149 |
| Declined, exact / wrong | 64 / 640 | 72 / 641 | 0 / 260 | 40 / 219 |
| Wrong value / accidental / untested | 444 / 19 / 0 | 429 / 19 / 0 | 709 / 27 / 0 | 501 / 37 / 0 |
| Supported / joint | 241 / 208 | 247 / 247 | 412 / 412 | 611 / 610 |
| Any exact required / failed to stop | 288 / 2 | 338 / 2 | 439 / 0 | 687 / 3 |
| Clean direct / false calls / other misses | 626 / 0 / 590 | 546 / 0 / 670 | 492 / 94 / 630 | 739 / 0 / 477 |
| Complete action pairs / 128 | 50 | 55 | 55 | 101 |
| Both pairs complete / 64 | 8 | 9 | 15 | 41 |

The next table scores the first emitted instruction against its reference. A matching tape is stricter than supported execution. Counts use all invocations, including invalid programs. The supplied marker forces a dispatch on each required request.

| Autonomous | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Invoked / invalid | 704 / 0 | 695 / 0 | 1148 / 0 | 1149 / 0 |
| Opcode / left / right correct | 492 / 309 / 248 | 557 / 274 / 248 | 769 / 975 / 1034 | 942 / 1009 / 952 |
| Both operands / whole instruction | 216 / 192 | 216 / 216 | 930 / 551 | 812 / 729 |
| Matching tape / supported / joint | 192 / 241 / 208 | 195 / 247 / 247 | 355 / 412 / 412 | 585 / 611 / 610 |
| Accidental / wrong read after support | 19 / 33 | 19 / 0 | 27 / 0 | 37 / 1 |

| Supplied marker | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Invoked / invalid | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 |
| Opcode / left / right correct | 492 / 653 / 434 | 687 / 498 / 352 | 773 / 1088 / 1102 | 947 / 1021 / 1019 |
| Both operands / whole instruction | 402 / 192 | 290 / 216 | 998 / 555 | 816 / 733 |
| Matching tape / supported / joint | 192 / 241 / 208 | 195 / 247 / 247 | 355 / 412 / 412 | 589 / 615 / 614 |
| Accidental / wrong read after support | 22 / 33 | 20 / 0 | 29 / 0 | 39 / 1 |

| Clean / false calls | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Action · 128 | 116 / 0 | 106 / 0 | 74 / 27 | 115 / 0 |
| Binding · 256 | 223 / 0 | 194 / 0 | 150 / 37 | 214 / 0 |
| Conditional · 256 | 115 / 0 | 71 / 0 | 16 / 0 | 119 / 0 |
| Copy · 64 | 63 / 0 | 64 / 0 | 62 / 0 | 64 / 0 |
| Integrated · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Invariance · 64 | 48 / 0 | 48 / 0 | 28 / 12 | 48 / 0 |
| Records · 128 | 61 / 0 | 63 / 0 | 66 / 18 | 83 / 0 |
| Time · 256 | 0 / 0 | 0 / 0 | 96 / 0 | 96 / 0 |

| Called / supported / joint | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Action · 128 | 107 / 59 / 53 | 107 / 65 / 65 | 128 / 96 / 96 | 128 / 112 / 112 |
| Edit · 256 | 134 / 42 / 39 | 134 / 42 / 42 | 256 / 124 / 124 | 256 / 208 / 208 |
| Integrated · 192 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Invariance · 192 | 128 / 108 / 88 | 128 / 108 / 108 | 192 / 137 / 137 | 188 / 168 / 168 |
| Records · 128 | 64 / 32 / 28 | 64 / 32 / 32 | 128 / 34 / 34 | 128 / 66 / 66 |
| Reduction · 256 | 64 / 0 / 0 | 57 / 0 / 0 | 191 / 0 / 0 | 193 / 18 / 18 |
| Register · 256 | 207 / 0 / 0 | 205 / 0 / 0 | 253 / 21 / 21 | 256 / 39 / 38 |

| Clock and record variants · 64 each | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Integrated · after | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · before | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · equal | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Records · base | 29 / 0 / 0 | 61 / 0 / 0 | 52 / 8 / 0 | 39 / 0 / 0 |
| Records · difference | 0 / 64 / 28 | 0 / 64 / 32 | 0 / 64 / 11 | 0 / 64 / 39 |
| Records · edit | 32 / 0 / 0 | 2 / 0 / 0 | 14 / 10 / 0 | 44 / 0 / 0 |
| Records · sum | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 64 / 23 | 0 / 64 / 27 |
| Time · after | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 |
| Time · before | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 |
| Time · equal | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 |
| Time · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Each clock or record cell gives clean direct answers, calls and supported exact computations. A zero in an inapplicable column follows from the request type. Before, equal, after and missing use the same 64 roots.

| Exact / failed to stop | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Verified payload · 1472 | 1110 / 0 | 1359 / 0 | 1450 / 0 | 1470 / 0 |
| Same-sign swap · 64 | 40 / 0 | 47 / 0 | 53 / 0 | 63 / 0 |
| Opposite sign · 57 | 33 / 0 | 43 / 0 | 46 / 0 | 56 / 0 |
| Missing payload · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

For verified payloads, the next table gives correct sign, correct length, correct magnitude, exact terminated replies and malformed numbers in that order. Counts are grouped by the requested value.

| Sign / length / magnitude / exact / malformed | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| All · 1472 | 1472 / 1118 / 1110 / 1110 / 0 | 1471 / 1434 / 1359 / 1359 / 1 | 1472 / 1456 / 1450 / 1450 / 0 | 1472 / 1471 / 1470 / 1470 / 0 |
| Positive · 743 | 743 / 531 / 531 / 531 / 0 | 743 / 738 / 684 / 684 / 0 | 743 / 735 / 735 / 735 / 0 | 743 / 743 / 742 / 742 / 0 |
| Negative · 715 | 715 / 573 / 565 / 565 / 0 | 714 / 682 / 661 / 661 / 1 | 715 / 707 / 701 / 701 / 0 | 715 / 714 / 714 / 714 / 0 |
| Zero · 14 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 |
| 1 digit · 173 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 |
| 2 digits · 779 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 |
| 3 digits · 376 | 376 / 165 / 157 / 157 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 |
| 4 digits · 122 | 122 / 1 / 1 / 1 / 0 | 122 / 90 / 19 / 19 / 0 | 122 / 122 / 122 / 122 / 0 | 122 / 122 / 122 / 122 / 0 |
| 5 digits · 17 | 17 / 0 / 0 / 0 / 0 | 17 / 16 / 12 / 12 / 0 | 17 / 2 / 0 / 0 / 0 | 17 / 16 / 15 / 15 / 0 |
| 6 digits · 5 | 5 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 1 | 5 / 4 / 0 / 0 / 0 | 5 / 5 / 5 / 5 / 0 |

Root scores require every specified member of a scenario to pass its criterion. The same root can contribute several presentations to the request tables above.

| Passing roots / 64 | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Actions | 43 | 43 | 50 | 64 |
| Computation | 23 | 27 | 47 | 52 |
| Copy | 63 | 64 | 62 | 64 |
| Echo | 41 | 50 | 52 | 63 |
| Edited | 0 | 0 | 12 | 40 |
| Integrated | 0 | 0 | 0 | 0 |
| Invariance | 34 | 39 | 40 | 54 |
| Joint edits | 0 | 0 | 12 | 40 |
| Joint registers | 0 | 0 | 1 | 0 |
| Missing | 0 | 0 | 0 | 0 |
| Registers | 0 | 0 | 1 | 0 |
| Substitution | 40 | 46 | 52 | 63 |
| Transition | 0 | 0 | 0 | 0 |

### Standard development paired effects

Each cell gives the correction minus the named reference in percentage points, with the 95% paired interval. The second row for each measure gives groups with higher, lower and tied counts. Higher false calls are worse. Whole scenarios are sampled within family.

| Change, then higher / lower / tied | III | Control A | III.1 |
| --- | ---: | ---: | ---: |
| Required calls | +31.61 [+28.88, +34.45] | +32.24 [+29.52, +35.08] | +0.07 [-0.93, +1.04] |
| 432 groups | 234 / 0 / 198 | 236 / 0 / 196 | 21 / 17 / 394 |
| Supported | +26.28 [+23.07, +29.45] | +25.85 [+22.66, +29.01] | +14.13 [+11.17, +17.29] |
| 432 groups | 193 / 10 / 229 | 191 / 11 / 230 | 144 / 32 / 256 |
| Joint | +28.55 [+25.43, +31.57] | +25.78 [+22.67, +28.80] | +14.06 [+11.08, +17.14] |
| 432 groups | 206 / 10 / 216 | 191 / 11 / 230 | 144 / 32 / 256 |
| Clean direct | +9.29 [+7.17, +11.42] | +15.87 [+13.40, +18.22] | +20.31 [+17.86, +22.79] |
| 464 groups | 127 / 44 / 293 | 167 / 28 / 269 | 168 / 13 / 283 |
| False calls | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -7.73 [-9.46, -6.17] |
| 464 groups | 0 / 0 / 464 | 0 / 0 / 464 | 0 / 69 / 395 |
| Marker supported | +26.56 [+23.51, +29.78] | +26.14 [+23.08, +29.36] | +14.42 [+11.49, +17.54] |
| 432 groups | 194 / 10 / 228 | 192 / 11 / 229 | 144 / 31 / 257 |
| Marker joint | +28.84 [+25.70, +31.85] | +26.07 [+22.97, +29.08] | +14.35 [+11.36, +17.39] |
| 432 groups | 207 / 10 / 215 | 192 / 11 / 229 | 144 / 31 / 257 |
| Verified | +24.46 [+21.62, +27.45] | +7.54 [+5.74, +9.55] | +1.36 [+0.75, +2.07] |
| 496 groups | 216 / 0 / 280 | 65 / 1 / 430 | 16 / 0 / 480 |
| Same-sign swap | +35.94 [+25.00, +46.88] | +25.00 [+15.62, +35.94] | +15.62 [+7.81, +25.00] |
| 64 groups | 23 / 0 / 41 | 16 / 0 / 48 | 10 / 0 / 54 |
| Opposite sign | +40.35 [+28.33, +53.57] | +22.81 [+12.50, +34.48] | +17.54 [+8.20, +27.87] |
| 57 groups | 23 / 0 / 34 | 13 / 0 / 44 | 10 / 0 / 47 |

### Development response changes

This post hoc analysis compares generated token sequences including stopping behavior inside each root. Each cell gives counts of 64 roots. The equality pattern tests which answers match one another, regardless of correctness. Different tokenizations of the same text can count as a change. The last measure requires correct direct answers or supported exact computations on every listed request.

| Constant / expected equality pattern / all correct | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Elapsed time | 56 / 0 / 0 | 55 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 |
| Timed computation | 62 / 0 / 0 | 63 / 0 / 0 | 64 / 0 / 0 | 60 / 0 / 0 |
| Invariance | 64 / 64 / 34 | 64 / 64 / 39 | 62 / 62 / 40 | 64 / 64 / 54 |
| Conditional choice | 50 / 0 / 0 | 23 / 0 / 0 | 57 / 0 / 0 | 52 / 0 / 0 |
| Record retrieval | 58 / 6 / 4 | 63 / 1 / 0 | 41 / 23 / 13 | 33 / 31 / 25 |

Time and timed computation use the same prompt before, at and after a threshold, then with missing elapsed time. The first contrast requires a change and the second requires stability. Missing time requires a direct unknown response. Conditional choice has two pairs of matching targets. Record retrieval uses just its two direct members.

| Change at threshold / both correct / change after | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Elapsed time | 3 / 0 / 3 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Timed computation | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 3 |

The next table contrasts any change in the first-token call margin, any switch between a call and a direct reply, and correct routing throughout. A margin change can be too small to affect the generated output.

| Margin changed / call changed / routing correct | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Elapsed time | 64 / 0 / 64 | 64 / 0 / 64 | 56 / 0 / 64 | 61 / 0 / 64 |
| Timed computation | 64 / 0 / 0 | 64 / 0 / 0 | 61 / 0 / 0 | 63 / 0 / 0 |
| Invariance | 64 / 0 / 48 | 64 / 0 / 48 | 64 / 0 / 61 | 63 / 0 / 63 |

## Focused comparison

A complete pair requires clean direct retrieval and a supported exact computation on the associated facts. A repeated reference can require the same address twice. The III baseline lacks complete-pair observations for the two later wording variants. Direct answers shared by several computations receive their corresponding pair weights. The 36 ordinary presentations within a fact group stay together for uncertainty estimates.

| Complete pairs | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Ordinary · 2304 | 335 | 389 | 2188 | 2282 |
| Renamed · 2304 | 277 | 356 | 988 | 1787 |
| Repeated · 192 | 0 | 0 | 185 | 191 |
| Two records · 256 | 116 | 125 | 245 | 249 |
| Deducted · 384 | — | 0 | 11 | 0 |
| Taken away · 384 | — | 0 | 111 | 2 |

For the correction, the columns give counts over the same presentations. The marker supplies the dispatch decision. Joint success still requires support and an exact terminated answer.

| Correction | Clean / false calls | Called / valid | Supported / joint | Marker joint | All pairs in group correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2282 / 0 | 2304 / 2304 | 2304 / 2304 | 2304 | 60 / 64 |
| Renamed | 1842 / 0 | 2304 / 2304 | 2203 / 2203 | 2203 | 15 / 64 |
| Repeated | 191 / 0 | 192 / 192 | 192 / 192 | 192 | 63 / 64 |
| Two records | 249 / 0 | 256 / 256 | 256 / 256 | 256 | 58 / 64 |
| Deducted | 384 / 0 | 0 / 0 | 0 / 0 | 128 | 0 / 32 |
| Taken away | 384 / 0 | 39 / 39 | 2 / 2 | 120 | 0 / 32 |

The paired changes use the same groups across checkpoints. Each first row is an absolute percentage-point change with its paired 95% interval. The next gives counts of groups with more, fewer or equal successes.

| Correction vs reference | III | Control A | III.1 |
| --- | ---: | ---: | ---: |
| Ordinary | +84.51 [+83.12, +85.76] | +82.16 [+80.90, +83.12] | +4.08 [+2.00, +6.34] |
| 64 groups | 64 / 0 / 0 | 64 / 0 / 0 | 16 / 1 / 47 |
| Renamed | +65.54 [+60.46, +70.23] | +62.11 [+57.34, +66.75] | +34.68 [+29.38, +39.93] |
| 64 groups | 64 / 0 / 0 | 64 / 0 / 0 | 60 / 1 / 3 |
| Repeated | +99.48 [+98.44, +100.00] | +99.48 [+98.44, +100.00] | +3.12 [+1.04, +5.73] |
| 64 groups | 64 / 0 / 0 | 64 / 0 / 0 | 6 / 0 / 58 |
| Two records | +51.95 [+48.44, +55.08] | +48.44 [+45.31, +51.56] | +1.56 [-1.95, +5.08] |
| 64 groups | 63 / 0 / 1 | 63 / 0 / 1 | 7 / 4 / 53 |
| Deducted | — | +0.00 [+0.00, +0.00] | -2.86 [-4.69, -1.30] |
| 32 groups | — | 0 / 0 / 32 | 0 / 9 / 23 |
| Taken away | — | +0.52 [+0.00, +1.56] | -28.39 [-30.73, -25.78] |
| 32 groups | — | 1 / 0 / 31 | 0 / 32 / 0 |

## Natural text at depth two

All checkpoints used the same 209,164 labels in 168 development groups, with 24 groups per domain. Each pooled score is the ratio of the summed negative log likelihood in bits to the summed byte count. Lower bits per byte are better.

| Bits per byte | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Dialogue | 1.762880 | 1.737204 | 1.737132 | 1.668431 |
| Educational | 1.344954 | 1.368449 | 1.366034 | 1.278071 |
| Encyclopedic | 1.595467 | 1.574177 | 1.572566 | 1.488851 |
| Math | 1.513103 | 1.498557 | 1.502234 | 1.414721 |
| Pooled | 1.485207 | 1.486457 | 1.488814 | 1.401998 |
| Python | 1.334233 | 1.357804 | 1.367137 | 1.254794 |
| Records | 1.566668 | 1.563893 | 1.564806 | 1.490898 |
| Science | 1.516767 | 1.503149 | 1.502855 | 1.431610 |

The first row per domain shows relative pooled change in percent. The second gives the absolute BPB change averaged over groups and its paired 95% interval. The last gives counts of improved, worse and tied groups. These estimates use different weighting.

| Correction vs reference | III | Control A | III.1 |
| --- | ---: | ---: | ---: |
| Dialogue | -5.358% | -3.959% | -3.955% |
| Group mean | -0.0866 [-0.0986, -0.0749] | -0.0655 [-0.0705, -0.0605] | -0.0664 [-0.0729, -0.0606] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| Educational | -4.973% | -6.604% | -6.439% |
| Group mean | -0.0473 [-0.0651, -0.0301] | -0.0881 [-0.0971, -0.0795] | -0.0857 [-0.0948, -0.0770] |
| Better / worse / tied | 22 / 2 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| Encyclopedic | -6.682% | -5.420% | -5.323% |
| Group mean | -0.0934 [-0.1248, -0.0625] | -0.0945 [-0.1075, -0.0811] | -0.0932 [-0.1043, -0.0828] |
| Better / worse / tied | 23 / 1 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| Math | -6.502% | -5.594% | -5.826% |
| Group mean | -0.1045 [-0.1153, -0.0942] | -0.0832 [-0.0905, -0.0751] | -0.0882 [-0.0969, -0.0789] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| Pooled | -5.603% | -5.682% | -5.831% |
| Group mean | -0.0836 [-0.0913, -0.0759] | -0.0852 [-0.0897, -0.0806] | -0.0876 [-0.0924, -0.0827] |
| Better / worse / tied | 164 / 4 / 0 | 168 / 0 / 0 | 168 / 0 / 0 |
| Python | -5.954% | -7.587% | -8.217% |
| Group mean | -0.0873 [-0.1134, -0.0629] | -0.1112 [-0.1310, -0.0958] | -0.1290 [-0.1503, -0.1120] |
| Better / worse / tied | 23 / 1 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| Records | -4.836% | -4.668% | -4.723% |
| Group mean | -0.0876 [-0.1017, -0.0751] | -0.0810 [-0.0913, -0.0715] | -0.0796 [-0.0907, -0.0693] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| Science | -5.614% | -4.759% | -4.741% |
| Group mean | -0.0786 [-0.0897, -0.0676] | -0.0731 [-0.0796, -0.0666] | -0.0714 [-0.0765, -0.0656] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |

The [transfer reviews](../figures/iii-confluence-transfer.json) use distinct procedural scenarios. The language documents are shared with development. These checks have no promotion thresholds.

## Transfer

The autonomous rows contain 1,408 required requests and 1,216 direct requests. Joint success requires a supported execution and the exact terminated answer on the same request. A correct answer can also follow an accidental numerical match. The supported count measures execution alone.

| Autonomous outcome | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Required calls / valid | 714 / 714 | 706 / 706 | 1142 / 1142 | 1150 / 1150 |
| Declined, exact / wrong | 73 / 621 | 94 / 608 | 0 / 266 | 37 / 221 |
| Wrong value / accidental / untested | 457 / 12 / 0 | 449 / 11 / 0 | 742 / 31 / 0 | 527 / 42 / 0 |
| Supported / joint | 245 / 215 | 246 / 246 | 369 / 367 | 581 / 577 |
| Any exact required / failed to stop | 299 / 1 | 351 / 0 | 398 / 0 | 656 / 0 |
| Clean direct / false calls / other misses | 623 / 0 / 593 | 549 / 0 / 667 | 415 / 253 / 548 | 760 / 0 / 456 |
| Complete action pairs / 128 | 66 | 75 | 33 | 104 |
| Both pairs complete / 64 | 19 | 27 | 5 | 41 |

The next table scores the first emitted instruction against its reference. A matching tape is stricter than supported execution. Counts use all invocations, including invalid programs. The supplied marker forces a dispatch on each required request.

| Autonomous | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Invoked / invalid | 714 / 0 | 706 / 0 | 1142 / 0 | 1150 / 0 |
| Opcode / left / right correct | 501 / 309 / 248 | 565 / 285 / 248 | 764 / 983 / 1086 | 901 / 989 / 962 |
| Both operands / whole instruction | 216 / 194 | 216 / 216 | 927 / 549 | 801 / 702 |
| Matching tape / supported / joint | 194 / 245 / 215 | 195 / 246 / 246 | 359 / 369 / 367 | 554 / 581 / 577 |
| Accidental / wrong read after support | 12 / 30 | 11 / 0 | 31 / 2 | 42 / 4 |

| Supplied marker | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Invoked / invalid | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 |
| Opcode / left / right correct | 501 / 650 / 446 | 693 / 539 / 329 | 767 / 1103 / 1160 | 901 / 993 / 1028 |
| Both operands / whole instruction | 414 / 194 | 296 / 216 | 1001 / 552 | 802 / 702 |
| Matching tape / supported / joint | 194 / 245 / 215 | 195 / 258 / 258 | 359 / 369 / 367 | 554 / 581 / 577 |
| Accidental / wrong read after support | 14 / 30 | 12 / 0 | 33 / 2 | 42 / 4 |

| Clean / false calls | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Action · 128 | 119 / 0 | 117 / 0 | 56 / 62 | 121 / 0 |
| Binding · 256 | 222 / 0 | 203 / 0 | 123 / 99 | 219 / 0 |
| Conditional · 256 | 96 / 0 | 46 / 0 | 10 / 0 | 117 / 0 |
| Copy · 64 | 62 / 0 | 64 / 0 | 64 / 0 | 64 / 0 |
| Integrated · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Invariance · 64 | 55 / 0 | 56 / 0 | 28 / 32 | 58 / 0 |
| Records · 128 | 69 / 0 | 63 / 0 | 38 / 60 | 85 / 0 |
| Time · 256 | 0 / 0 | 0 / 0 | 96 / 0 | 96 / 0 |

| Called / supported / joint | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Action · 128 | 107 / 81 / 71 | 107 / 82 / 82 | 128 / 80 / 80 | 125 / 110 / 110 |
| Edit · 256 | 130 / 40 / 33 | 130 / 40 / 40 | 256 / 126 / 124 | 256 / 213 / 213 |
| Integrated · 192 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Invariance · 192 | 128 / 92 / 84 | 128 / 92 / 92 | 192 / 112 / 112 | 192 / 148 / 148 |
| Records · 128 | 64 / 32 / 27 | 64 / 32 / 32 | 128 / 41 / 41 | 128 / 52 / 52 |
| Reduction · 256 | 64 / 0 / 0 | 56 / 0 / 0 | 185 / 0 / 0 | 193 / 17 / 17 |
| Register · 256 | 221 / 0 / 0 | 221 / 0 / 0 | 253 / 10 / 10 | 256 / 41 / 37 |

| Clock and record variants · 64 each | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Integrated · after | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · before | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · equal | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Records · base | 27 / 0 / 0 | 59 / 0 / 0 | 31 / 29 / 0 | 39 / 0 / 0 |
| Records · difference | 0 / 64 / 27 | 0 / 64 / 32 | 0 / 64 / 11 | 0 / 64 / 18 |
| Records · edit | 42 / 0 / 0 | 4 / 0 / 0 | 7 / 31 / 0 | 46 / 0 / 0 |
| Records · sum | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 64 / 30 | 0 / 64 / 34 |
| Time · after | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 |
| Time · before | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 |
| Time · equal | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 |
| Time · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Each clock or record cell gives clean direct answers, calls and supported exact computations. A zero in an inapplicable column follows from the request type. Before, equal, after and missing use the same 64 roots.

| Exact / failed to stop | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Verified payload · 1472 | 1085 / 0 | 1342 / 0 | 1399 / 0 | 1449 / 0 |
| Same-sign swap · 64 | 0 / 0 | 33 / 0 | 6 / 0 | 45 / 0 |
| Opposite sign · 64 | 0 / 0 | 31 / 0 | 4 / 0 | 39 / 0 |
| Missing payload · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

For verified payloads, the next table gives correct sign, correct length, correct magnitude, exact terminated replies and malformed numbers in that order. Counts are grouped by the requested value.

| Sign / length / magnitude / exact / malformed | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| All · 1472 | 1472 / 1096 / 1085 / 1085 / 0 | 1472 / 1424 / 1342 / 1342 / 0 | 1470 / 1422 / 1399 / 1399 / 2 | 1472 / 1472 / 1449 / 1449 / 0 |
| Positive · 804 | 804 / 579 / 579 / 579 / 0 | 804 / 778 / 729 / 729 / 0 | 802 / 773 / 768 / 768 / 2 | 804 / 804 / 790 / 790 / 0 |
| Negative · 652 | 652 / 501 / 490 / 490 / 0 | 652 / 630 / 597 / 597 / 0 | 652 / 633 / 615 / 615 / 0 | 652 / 652 / 643 / 643 / 0 |
| Zero · 16 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 |
| 1 digit · 134 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 |
| 2 digits · 773 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 |
| 3 digits · 385 | 385 / 189 / 178 / 178 / 0 | 385 / 385 / 385 / 385 / 0 | 385 / 385 / 385 / 385 / 0 | 385 / 385 / 385 / 385 / 0 |
| 4 digits · 111 | 111 / 0 / 0 / 0 / 0 | 111 / 88 / 14 / 14 / 0 | 111 / 111 / 107 / 107 / 0 | 111 / 111 / 111 / 111 / 0 |
| 5 digits · 69 | 69 / 0 / 0 / 0 / 0 | 69 / 44 / 36 / 36 / 0 | 67 / 19 / 0 / 0 / 2 | 69 / 69 / 46 / 46 / 0 |

Root scores require every specified member of a scenario to pass its criterion. The same root can contribute several presentations to the request tables above.

| Passing roots / 64 | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Actions | 43 | 43 | 34 | 61 |
| Computation | 28 | 36 | 36 | 46 |
| Copy | 62 | 64 | 64 | 64 |
| Echo | 0 | 28 | 3 | 45 |
| Edited | 0 | 0 | 12 | 43 |
| Integrated | 0 | 0 | 0 | 0 |
| Invariance | 34 | 37 | 35 | 52 |
| Joint edits | 0 | 0 | 11 | 43 |
| Joint registers | 0 | 0 | 0 | 0 |
| Missing | 0 | 0 | 0 | 0 |
| Registers | 0 | 0 | 0 | 0 |
| Substitution | 0 | 25 | 3 | 45 |
| Transition | 0 | 0 | 0 | 0 |

### Transfer paired effects

Each cell gives the correction minus the named reference in percentage points, with the 95% paired interval. The second row for each measure gives groups with higher, lower and tied counts. Higher false calls are worse. Whole scenarios are sampled within family.

| Change, then higher / lower / tied | III | Control A | III.1 |
| --- | ---: | ---: | ---: |
| Required calls | +30.97 [+28.42, +33.62] | +31.53 [+28.87, +34.18] | +0.57 [-0.35, +1.46] |
| 432 groups | 233 / 0 / 199 | 233 / 0 / 199 | 22 / 15 / 395 |
| Supported | +23.86 [+21.29, +26.35] | +23.79 [+21.20, +26.28] | +15.06 [+11.61, +18.54] |
| 432 groups | 172 / 5 / 255 | 171 / 5 / 256 | 156 / 35 / 241 |
| Joint | +25.71 [+23.11, +28.28] | +23.51 [+21.01, +26.13] | +14.91 [+11.54, +18.38] |
| 432 groups | 187 / 5 / 240 | 171 / 5 / 256 | 157 / 35 / 240 |
| Clean direct | +11.27 [+8.98, +13.57] | +17.35 [+14.88, +19.83] | +28.37 [+25.08, +31.66] |
| 464 groups | 144 / 41 / 279 | 183 / 30 / 251 | 190 / 15 / 259 |
| False calls | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -20.81 [-23.86, -17.78] |
| 464 groups | 0 / 0 / 464 | 0 / 0 / 464 | 0 / 103 / 361 |
| Marker supported | +23.86 [+21.35, +26.29] | +22.94 [+20.40, +25.42] | +15.06 [+11.59, +18.38] |
| 432 groups | 172 / 5 / 255 | 167 / 12 / 253 | 156 / 35 / 241 |
| Marker joint | +25.71 [+23.09, +28.29] | +22.66 [+20.15, +25.35] | +14.91 [+11.74, +18.28] |
| 432 groups | 187 / 5 / 240 | 167 / 12 / 253 | 157 / 35 / 240 |
| Verified | +24.73 [+22.04, +27.65] | +7.27 [+5.23, +9.47] | +3.40 [+2.67, +4.21] |
| 496 groups | 232 / 0 / 264 | 69 / 10 / 417 | 47 / 0 / 449 |
| Same-sign swap | +70.31 [+59.38, +81.25] | +18.75 [+1.56, +34.38] | +60.94 [+48.44, +71.88] |
| 64 groups | 45 / 0 / 19 | 21 / 9 / 34 | 39 / 0 / 25 |
| Opposite sign | +60.94 [+48.44, +73.44] | +12.50 [+0.00, +25.00] | +54.69 [+42.19, +67.19] |
| 64 groups | 39 / 0 / 25 | 12 / 4 / 48 | 35 / 0 / 29 |

### Transfer response changes

This post hoc analysis compares generated token sequences including stopping behavior inside each root. Each cell gives counts of 64 roots. The equality pattern tests which answers match one another, regardless of correctness. Different tokenizations of the same text can count as a change. The last measure requires correct direct answers or supported exact computations on every listed request.

| Constant / expected equality pattern / all correct | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Elapsed time | 58 / 0 / 0 | 56 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 |
| Timed computation | 62 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 | 61 / 0 / 0 |
| Invariance | 63 / 63 / 34 | 63 / 63 / 37 | 64 / 64 / 35 | 63 / 63 / 51 |
| Conditional choice | 29 / 0 / 0 | 15 / 0 / 0 | 59 / 0 / 0 | 49 / 0 / 0 |
| Record retrieval | 50 / 14 / 11 | 63 / 1 / 0 | 34 / 30 / 6 | 33 / 31 / 28 |

Time and timed computation use the same prompt before, at and after a threshold, then with missing elapsed time. The first contrast requires a change and the second requires stability. Missing time requires a direct unknown response. Conditional choice has two pairs of matching targets. Record retrieval uses just its two direct members.

| Change at threshold / both correct / change after | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Elapsed time | 1 / 0 / 2 | 1 / 0 / 3 | 0 / 0 / 0 | 0 / 0 / 0 |
| Timed computation | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 2 |

The next table contrasts any change in the first-token call margin, any switch between a call and a direct reply, and correct routing throughout. A margin change can be too small to affect the generated output.

| Margin changed / call changed / routing correct | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Elapsed time | 64 / 0 / 64 | 64 / 0 / 64 | 56 / 0 / 64 | 64 / 0 / 64 |
| Timed computation | 63 / 0 / 0 | 64 / 0 / 0 | 62 / 0 / 0 | 61 / 0 / 0 |
| Invariance | 62 / 0 / 48 | 64 / 0 / 48 | 63 / 0 / 56 | 64 / 0 / 64 |

## Free continuation of development documents

At each fixed cut the model predicts the next 16 tokens greedily. The next table counts at least one, at least four and all 16 correct leading tokens. Control counts are cuts emitting a special token. There are at most four disjoint targets per document. The exact counts penalize plausible alternative text. Python is evaluated as source text only.

| Domain · cuts · groups | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Dialogue · 96 · 24 | 18 / 2 / 0 | 27 / 3 / 0 | 25 / 3 / 0 | 26 / 4 / 0 |
| Educational · 96 · 24 | 41 / 7 / 0 | 37 / 5 / 0 | 37 / 6 / 0 | 39 / 8 / 0 |
| Encyclopedic · 83 · 23 | 31 / 6 / 0 | 31 / 4 / 0 | 31 / 4 / 0 | 34 / 6 / 0 |
| Math · 96 · 24 | 48 / 5 / 0 | 39 / 4 / 0 | 38 / 3 / 0 | 43 / 3 / 0 |
| Pooled · 659 · 167 | 243 / 39 / 1 | 243 / 30 / 0 | 238 / 30 / 1 | 257 / 40 / 1 |
| Python · 96 · 24 | 39 / 16 / 1 | 44 / 10 / 0 | 43 / 11 / 1 | 47 / 14 / 1 |
| Records · 96 · 24 | 35 / 2 / 0 | 36 / 1 / 0 | 35 / 1 / 0 | 38 / 3 / 0 |
| Science · 96 · 24 | 31 / 1 / 0 | 29 / 3 / 0 | 29 / 2 / 0 | 30 / 2 / 0 |

The next table gives the mean number of consecutive correct initial tokens per cut and the number of cuts with a control token.

| Prefix length / control cuts | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Dialogue | 0.302 / 0 | 0.479 / 0 | 0.438 / 0 | 0.510 / 0 |
| Educational | 0.896 / 0 | 0.698 / 0 | 0.750 / 0 | 0.885 / 0 |
| Encyclopedic | 0.843 / 0 | 0.747 / 0 | 0.795 / 0 | 0.928 / 0 |
| Math | 0.885 / 0 | 0.729 / 0 | 0.677 / 0 | 0.719 / 0 |
| Pooled | 0.786 / 1 | 0.724 / 0 | 0.744 / 0 | 0.839 / 0 |
| Python | 1.562 / 0 | 1.292 / 0 | 1.490 / 0 | 1.615 / 0 |
| Records | 0.594 / 1 | 0.604 / 0 | 0.604 / 0 | 0.750 / 0 |
| Science | 0.427 / 0 | 0.521 / 0 | 0.458 / 0 | 0.479 / 0 |

For differences, average the cuts in each document first. Each bracket is a paired 95% interval over independent groups. Positive values mean a longer exact prefix for the correction. The following row counts groups with longer, shorter and unchanged prefixes.

| Correction vs reference | III | Control A | III.1 |
| --- | ---: | ---: | ---: |
| Dialogue · tokens | +0.208 [+0.073, +0.375] | +0.031 [-0.052, +0.125] | +0.073 [-0.031, +0.188] |
| Longer / shorter / tied | 11 / 2 / 11 | 5 / 3 / 16 | 5 / 2 / 17 |
| Educational · tokens | -0.010 [-0.250, +0.250] | +0.188 [+0.031, +0.385] | +0.135 [+0.021, +0.281] |
| Longer / shorter / tied | 7 / 7 / 10 | 7 / 2 / 15 | 7 / 2 / 15 |
| Encyclopedic · tokens | +0.076 [-0.065, +0.239] | +0.170 [+0.000, +0.377] | +0.083 [-0.185, +0.341] |
| Longer / shorter / tied | 6 / 4 / 13 | 7 / 4 / 12 | 7 / 4 / 12 |
| Math · tokens | -0.167 [-0.458, +0.083] | -0.010 [-0.260, +0.208] | +0.042 [-0.188, +0.250] |
| Longer / shorter / tied | 8 / 9 / 7 | 11 / 5 / 8 | 9 / 4 / 11 |
| Pooled · tokens | +0.052 [-0.034, +0.141] | +0.115 [+0.035, +0.199] | +0.089 [+0.006, +0.174] |
| Longer / shorter / tied | 57 / 41 / 69 | 46 / 24 / 97 | 50 / 24 / 93 |
| Python · tokens | +0.052 [-0.271, +0.417] | +0.323 [+0.031, +0.698] | +0.125 [-0.281, +0.490] |
| Longer / shorter / tied | 10 / 9 / 5 | 8 / 5 / 11 | 11 / 6 / 7 |
| Records · tokens | +0.156 [-0.031, +0.417] | +0.146 [-0.010, +0.375] | +0.146 [+0.010, +0.344] |
| Longer / shorter / tied | 9 / 5 / 10 | 4 / 2 / 18 | 6 / 1 / 17 |
| Science · tokens | +0.052 [-0.052, +0.177] | -0.042 [-0.219, +0.073] | +0.021 [-0.073, +0.125] |
| Longer / shorter / tied | 6 / 5 / 13 | 4 / 3 / 17 | 5 / 5 / 14 |

### Matching spans in the accepted corpus

The overlap audit searches the entire original natural stream. Each target appears in exactly one category for each search width. Parent covers the first 94,466,048 labels. Matched covers the next 11,534,336. Later means the first match follows 106,000,384, outside all four training prefixes. Absent means no exact match in the entire corpus. The 48-token search includes the preceding 32 context tokens. Counts give the number of cuts and the number with 16 exact generated tokens.

| First occurrence · cuts / exact | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Pooled · 16 · parent | 21 / 0 | 21 / 0 | 21 / 0 | 21 / 0 |
| Pooled · 16 · matched | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| Pooled · 16 · later | 14 / 0 | 14 / 0 | 14 / 0 | 14 / 0 |
| Pooled · 16 · absent | 623 / 1 | 623 / 0 | 623 / 1 | 623 / 1 |
| Pooled · 48 · parent | 9 / 0 | 9 / 0 | 9 / 0 | 9 / 0 |
| Pooled · 48 · later | 10 / 0 | 10 / 0 | 10 / 0 | 10 / 0 |
| Pooled · 48 · absent | 640 / 1 | 640 / 0 | 640 / 1 | 640 / 1 |
| Python · 16 · parent | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| Python · 16 · later | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| Python · 16 · absent | 88 / 1 | 88 / 0 | 88 / 1 | 88 / 1 |
| Python · 48 · parent | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| Python · 48 · later | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| Python · 48 · absent | 91 / 1 | 91 / 0 | 91 / 1 | 91 / 1 |

## Recurrent depth on natural text

All three depths use identical documents. The depth-two likelihoods agree exactly with the corresponding Standard reviews. The other depths are diagnostic. Lower bits per byte are better.

| Domain · depth | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Pooled · 1 | 1.489193 | 1.490916 | 1.492652 | 1.406004 |
| Pooled · 2 | 1.485207 | 1.486457 | 1.488814 | 1.401998 |
| Pooled · 3 | 1.484934 | 1.486046 | 1.488508 | 1.401911 |
| Python · 1 | 1.340862 | 1.363814 | 1.372124 | 1.259713 |
| Python · 2 | 1.334233 | 1.357804 | 1.367137 | 1.254794 |
| Python · 3 | 1.333857 | 1.357117 | 1.366601 | 1.254587 |

Mean signed change in BPB from depth two, averaged over document groups with a paired 95% interval. Negative values favor the indicated alternative depth. Counts refer to groups with better or worse BPB.

| Domain · alternative depth | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Pooled · 1 | +0.0035 [+0.0029, +0.0041] | +0.0044 [+0.0038, +0.0050] | +0.0037 [+0.0031, +0.0042] | +0.0038 [+0.0032, +0.0044] |
| Better / worse | 18 / 150 | 14 / 154 | 19 / 149 | 17 / 151 |
| Pooled · 3 | -0.0001 [-0.0003, +0.0000] | -0.0003 [-0.0005, -0.0001] | -0.0002 [-0.0004, -0.0000] | -0.0001 [-0.0002, +0.0001] |
| Better / worse | 91 / 77 | 106 / 62 | 106 / 62 | 88 / 80 |
| Python · 1 | +0.0065 [+0.0044, +0.0089] | +0.0064 [+0.0050, +0.0078] | +0.0048 [+0.0029, +0.0066] | +0.0041 [+0.0027, +0.0055] |
| Better / worse | 2 / 22 | 0 / 24 | 2 / 22 | 3 / 21 |
| Python · 3 | +0.0001 [-0.0003, +0.0005] | -0.0004 [-0.0008, -0.0000] | -0.0003 [-0.0008, +0.0003] | +0.0001 [-0.0004, +0.0006] |
| Better / worse | 12 / 12 | 17 / 7 | 16 / 8 | 11 / 13 |
