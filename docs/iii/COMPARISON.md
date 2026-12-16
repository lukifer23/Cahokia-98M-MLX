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
