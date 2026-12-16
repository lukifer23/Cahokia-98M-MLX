# III.1 elementary review

Elementary review at 40,783 on the corrected lineage. The table uses the same 768 scenarios and 168 development documents at depth two as the [earlier reviews](COMPARISON.md). The III parent is at 25,175. Control A, first III.1 and the correction are matched at 28,247. Added exposure, training time and the change of curriculum are confounded in the final column. [Checked aggregates](../figures/iii-confluence-elementary-result.json) · [Training record](ELEMENTARY_RESULTS.md)

![Five development checkpoints on the same inputs](../figures/iii-confluence-elementary-standard.svg)

## Registered decisions

The checkpoint passed 14/14 [native elementary checks](../../src/cahokia/iii/protocol.py) and 10/10 foundation checks. The [companion review](CONFLUENCE.md#correction-decision), including the foundation requirement, passed 11/13 checks.

Training reached 152,215,552 of 944,656,384 natural targets (16.11%). The next transition requires at least 30% exposure. No composition promotion was allowed.

| Independent roots | Hits / 64 | Foundation minimum | Elementary minimum |
| --- | ---: | ---: | ---: |
| Actions | 64 | — | 48 |
| Computation | 56 | — | 32 |
| Copy | 59 | 48 | 48 |
| Echo | 56 | 16 | 16 |
| Substitution | 54 | 4 | 12 |

The elementary retention comparisons use the preceding corrected checkpoint. The foundation companion checks use the original III parent. The same development groups stay paired in both analyses.

| Predicate | Passed | Failed |
| --- | ---: | ---: |
| Elementary | actions, both signs, computation, copy, echo, foundational copy, foundational echo, independent groups, pooled retention, python retention, several lengths, substitution, substitution lengths, substitution signs | — |
| Foundation | both signs, copy, echo, foundational copy, foundational echo, independent groups, several lengths, substitution, substitution lengths, substitution signs | — |
| Companion | computation, directional, edits, false calls, language, official, ordinary, renamed, repeats, short, visible | records, retrieval |

The original three-digit failure subset had 264/264 exact verified returns under the elementary model. The registered minimum was 66.

![Paired changes during elementary training](../figures/iii-confluence-elementary-paired.svg)

## Standard development

The autonomous rows contain 1,408 required requests and 1,216 direct requests. Joint success requires a supported execution and the exact terminated answer on the same request. A correct answer can also follow an accidental numerical match. The supported count measures execution alone.

| Autonomous outcome | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Required calls / valid | 704 / 704 | 695 / 695 | 1148 / 1148 | 1149 / 1149 | 1003 / 1003 |
| Declined, exact / wrong | 64 / 640 | 72 / 641 | 0 / 260 | 40 / 219 | 30 / 375 |
| Wrong value / accidental / untested | 444 / 19 / 0 | 429 / 19 / 0 | 709 / 27 / 0 | 501 / 37 / 0 | 435 / 23 / 0 |
| Supported / joint | 241 / 208 | 247 / 247 | 412 / 412 | 611 / 610 | 545 / 545 |
| Any exact required / failed to stop | 288 / 2 | 338 / 2 | 439 / 0 | 687 / 3 | 598 / 0 |
| Clean direct / false calls / other misses | 626 / 0 / 590 | 546 / 0 / 670 | 492 / 94 / 630 | 739 / 0 / 477 | 524 / 0 / 692 |
| Complete action pairs / 128 | 50 | 55 | 55 | 101 | 81 |
| Both pairs complete / 64 | 8 | 9 | 15 | 41 | 27 |

The next table scores the first emitted instruction against its reference. A matching tape is stricter than supported execution. Counts use all invocations, including invalid programs. The supplied marker forces a dispatch on each required request.

| Autonomous | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Invoked / invalid | 704 / 0 | 695 / 0 | 1148 / 0 | 1149 / 0 | 1003 / 0 |
| Opcode / left / right correct | 492 / 309 / 248 | 557 / 274 / 248 | 769 / 975 / 1034 | 942 / 1009 / 952 | 867 / 951 / 885 |
| Both operands / whole instruction | 216 / 192 | 216 / 216 | 930 / 551 | 812 / 729 | 872 / 737 |
| Matching tape / supported / joint | 192 / 241 / 208 | 195 / 247 / 247 | 355 / 412 / 412 | 585 / 611 / 610 | 510 / 545 / 545 |
| Accidental / wrong read after support | 19 / 33 | 19 / 0 | 27 / 0 | 37 / 1 | 23 / 0 |

| Supplied marker | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Invoked / invalid | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 |
| Opcode / left / right correct | 492 / 653 / 434 | 687 / 498 / 352 | 773 / 1088 / 1102 | 947 / 1021 / 1019 | 1168 / 1147 / 1067 |
| Both operands / whole instruction | 402 / 192 | 290 / 216 | 998 / 555 | 816 / 733 | 1022 / 843 |
| Matching tape / supported / joint | 192 / 241 / 208 | 195 / 247 / 247 | 355 / 412 / 412 | 589 / 615 / 614 | 510 / 569 / 569 |
| Accidental / wrong read after support | 22 / 33 | 20 / 0 | 29 / 0 | 39 / 1 | 51 / 0 |

| Clean / false calls | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Action · 128 | 116 / 0 | 106 / 0 | 74 / 27 | 115 / 0 | 93 / 0 |
| Binding · 256 | 223 / 0 | 194 / 0 | 150 / 37 | 214 / 0 | 176 / 0 |
| Conditional · 256 | 115 / 0 | 71 / 0 | 16 / 0 | 119 / 0 | 104 / 0 |
| Copy · 64 | 63 / 0 | 64 / 0 | 62 / 0 | 64 / 0 | 59 / 0 |
| Integrated · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Invariance · 64 | 48 / 0 | 48 / 0 | 28 / 12 | 48 / 0 | 36 / 0 |
| Records · 128 | 61 / 0 | 63 / 0 | 66 / 18 | 83 / 0 | 56 / 0 |
| Time · 256 | 0 / 0 | 0 / 0 | 96 / 0 | 96 / 0 | 0 / 0 |

| Called / supported / joint | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Action · 128 | 107 / 59 / 53 | 107 / 65 / 65 | 128 / 96 / 96 | 128 / 112 / 112 | 128 / 109 / 109 |
| Edit · 256 | 134 / 42 / 39 | 134 / 42 / 42 | 256 / 124 / 124 | 256 / 208 / 208 | 256 / 256 / 256 |
| Integrated · 192 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Invariance · 192 | 128 / 108 / 88 | 128 / 108 / 108 | 192 / 137 / 137 | 188 / 168 / 168 | 192 / 142 / 142 |
| Records · 128 | 64 / 32 / 28 | 64 / 32 / 32 | 128 / 34 / 34 | 128 / 66 / 66 | 65 / 3 / 3 |
| Reduction · 256 | 64 / 0 / 0 | 57 / 0 / 0 | 191 / 0 / 0 | 193 / 18 / 18 | 106 / 15 / 15 |
| Register · 256 | 207 / 0 / 0 | 205 / 0 / 0 | 253 / 21 / 21 | 256 / 39 / 38 | 256 / 20 / 20 |

| Clock and record variants · 64 each | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Integrated · after | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · before | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · equal | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Records · base | 29 / 0 / 0 | 61 / 0 / 0 | 52 / 8 / 0 | 39 / 0 / 0 | 48 / 0 / 0 |
| Records · difference | 0 / 64 / 28 | 0 / 64 / 32 | 0 / 64 / 11 | 0 / 64 / 39 | 0 / 64 / 3 |
| Records · edit | 32 / 0 / 0 | 2 / 0 / 0 | 14 / 10 / 0 | 44 / 0 / 0 | 8 / 0 / 0 |
| Records · sum | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 64 / 23 | 0 / 64 / 27 | 0 / 1 / 0 |
| Time · after | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 |
| Time · before | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 |
| Time · equal | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 |
| Time · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Each clock or record cell gives clean direct answers, calls and supported exact computations. A zero in an inapplicable column follows from the request type. Before, equal, after and missing use the same 64 roots.

| Exact / failed to stop | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified payload · 1472 | 1110 / 0 | 1359 / 0 | 1450 / 0 | 1470 / 0 | 1452 / 0 |
| Same-sign swap · 64 | 40 / 0 | 47 / 0 | 53 / 0 | 63 / 0 | 55 / 0 |
| Opposite sign · 57 | 33 / 0 | 43 / 0 | 46 / 0 | 56 / 0 | 49 / 0 |
| Missing payload · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 64 |

For verified payloads, the next table gives correct sign, correct length, correct magnitude, exact terminated replies and malformed numbers in that order. Counts are grouped by the requested value.

| Sign / length / magnitude / exact / malformed | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| All · 1472 | 1472 / 1118 / 1110 / 1110 / 0 | 1471 / 1434 / 1359 / 1359 / 1 | 1472 / 1456 / 1450 / 1450 / 0 | 1472 / 1471 / 1470 / 1470 / 0 | 1472 / 1465 / 1452 / 1452 / 0 |
| Positive · 743 | 743 / 531 / 531 / 531 / 0 | 743 / 738 / 684 / 684 / 0 | 743 / 735 / 735 / 735 / 0 | 743 / 743 / 742 / 742 / 0 | 743 / 741 / 735 / 735 / 0 |
| Negative · 715 | 715 / 573 / 565 / 565 / 0 | 714 / 682 / 661 / 661 / 1 | 715 / 707 / 701 / 701 / 0 | 715 / 714 / 714 / 714 / 0 | 715 / 710 / 703 / 703 / 0 |
| Zero · 14 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 |
| 1 digit · 173 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 |
| 2 digits · 779 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 777 / 776 / 776 / 0 |
| 3 digits · 376 | 376 / 165 / 157 / 157 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 |
| 4 digits · 122 | 122 / 1 / 1 / 1 / 0 | 122 / 90 / 19 / 19 / 0 | 122 / 122 / 122 / 122 / 0 | 122 / 122 / 122 / 122 / 0 | 122 / 122 / 122 / 122 / 0 |
| 5 digits · 17 | 17 / 0 / 0 / 0 / 0 | 17 / 16 / 12 / 12 / 0 | 17 / 2 / 0 / 0 / 0 | 17 / 16 / 15 / 15 / 0 | 17 / 17 / 5 / 5 / 0 |
| 6 digits · 5 | 5 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 1 | 5 / 4 / 0 / 0 / 0 | 5 / 5 / 5 / 5 / 0 | 5 / 0 / 0 / 0 / 0 |

Root scores require every specified member of a scenario to pass its criterion. The same root can contribute several presentations to the request tables above.

| Passing roots / 64 | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actions | 43 | 43 | 50 | 64 | 64 |
| Computation | 23 | 27 | 47 | 52 | 56 |
| Copy | 63 | 64 | 62 | 64 | 59 |
| Echo | 41 | 50 | 52 | 63 | 56 |
| Edited | 0 | 0 | 12 | 40 | 64 |
| Integrated | 0 | 0 | 0 | 0 | 0 |
| Invariance | 34 | 39 | 40 | 54 | 44 |
| Joint edits | 0 | 0 | 12 | 40 | 64 |
| Joint registers | 0 | 0 | 1 | 0 | 2 |
| Missing | 0 | 0 | 0 | 0 | 0 |
| Registers | 0 | 0 | 1 | 0 | 2 |
| Substitution | 40 | 46 | 52 | 63 | 54 |
| Transition | 0 | 0 | 0 | 0 | 0 |

### Standard development paired effects

Each cell gives the elementary checkpoint minus the named reference in percentage points, with the 95% paired interval. The second row for each measure gives groups with higher, lower and tied counts. Higher false calls are worse. Whole scenarios are sampled within family.

| Change, then higher / lower / tied | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Required calls | +21.24 [+18.29, +24.15] | +21.88 [+18.99, +24.86] | -10.30 [-11.25, -9.32] | -10.37 [-11.35, -9.24] |
| 432 groups | 141 / 0 / 291 | 148 / 0 / 284 | 3 / 117 / 312 | 3 / 120 / 309 |
| Supported | +21.59 [+18.26, +24.72] | +21.16 [+17.84, +24.36] | +9.45 [+6.70, +12.29] | -4.69 [-7.32, -2.07] |
| 432 groups | 154 / 46 / 232 | 152 / 47 / 233 | 109 / 53 / 270 | 52 / 96 / 284 |
| Joint | +23.93 [+20.73, +27.20] | +21.16 [+17.98, +24.36] | +9.45 [+6.73, +12.18] | -4.62 [-7.21, -2.20] |
| 432 groups | 159 / 38 / 235 | 152 / 47 / 233 | 109 / 53 / 270 | 52 / 96 / 284 |
| Clean direct | -8.39 [-10.80, -5.73] | -1.81 [-4.33, +0.76] | +2.63 [-0.42, +5.78] | -17.68 [-20.27, -15.07] |
| 464 groups | 25 / 98 / 341 | 48 / 66 / 350 | 117 / 111 / 236 | 25 / 178 / 261 |
| False calls | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -7.73 [-9.46, -6.17] | +0.00 [+0.00, +0.00] |
| 464 groups | 0 / 0 / 464 | 0 / 0 / 464 | 0 / 69 / 395 | 0 / 0 / 464 |
| Marker supported | +23.30 [+20.10, +26.63] | +22.87 [+19.65, +26.21] | +11.15 [+8.26, +13.92] | -3.27 [-5.88, -0.78] |
| 432 groups | 178 / 46 / 208 | 176 / 47 / 209 | 133 / 53 / 246 | 68 / 89 / 275 |
| Marker joint | +25.64 [+22.36, +28.93] | +22.87 [+19.67, +26.13] | +11.15 [+8.40, +14.02] | -3.20 [-5.67, -0.71] |
| 432 groups | 183 / 38 / 211 | 176 / 47 / 209 | 133 / 53 / 246 | 68 / 89 / 275 |
| Verified | +23.23 [+20.42, +26.22] | +6.32 [+4.44, +8.33] | +0.14 [-0.20, +0.49] | -1.22 [-1.90, -0.61] |
| 496 groups | 209 / 3 / 284 | 58 / 8 / 430 | 5 / 3 / 488 | 0 / 14 / 482 |
| Same-sign swap | +23.44 [+14.06, +32.81] | +12.50 [+3.12, +23.44] | +3.12 [+0.00, +7.81] | -12.50 [-20.31, -4.69] |
| 64 groups | 15 / 0 / 49 | 10 / 2 / 52 | 2 / 0 / 62 | 0 / 8 / 56 |
| Opposite sign | +28.07 [+16.95, +40.35] | +10.53 [-3.51, +24.14] | +5.26 [+0.00, +11.67] | -12.28 [-21.15, -3.77] |
| 57 groups | 16 / 0 / 41 | 11 / 5 / 41 | 3 / 0 / 54 | 0 / 7 / 50 |

### Development response changes

This post hoc analysis compares generated token sequences including stopping behavior inside each root. Each cell gives counts of 64 roots. The equality pattern tests which answers match one another, regardless of correctness. Different tokenizations of the same text can count as a change. The last measure requires correct direct answers or supported exact computations on every listed request.

| Constant / expected equality pattern / all correct | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 56 / 0 / 0 | 55 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 | 45 / 0 / 0 |
| Timed computation | 62 / 0 / 0 | 63 / 0 / 0 | 64 / 0 / 0 | 60 / 0 / 0 | 62 / 0 / 0 |
| Invariance | 64 / 64 / 34 | 64 / 64 / 39 | 62 / 62 / 40 | 64 / 64 / 54 | 63 / 63 / 44 |
| Conditional choice | 50 / 0 / 0 | 23 / 0 / 0 | 57 / 0 / 0 | 52 / 0 / 0 | 58 / 0 / 0 |
| Record retrieval | 58 / 6 / 4 | 63 / 1 / 0 | 41 / 23 / 13 | 33 / 31 / 25 | 61 / 3 / 0 |

Time and timed computation use the same prompt before, at and after a threshold, then with missing elapsed time. The first contrast requires a change and the second requires stability. Missing time requires a direct unknown response. Conditional choice has two pairs of matching targets. Record retrieval uses just its two direct members.

| Change at threshold / both correct / change after | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 3 / 0 / 3 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 2 |
| Timed computation | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 3 | 1 / 0 / 1 |

The next table contrasts any change in the first-token call margin, any switch between a call and a direct reply, and correct routing throughout. A margin change can be too small to affect the generated output.

| Margin changed / call changed / routing correct | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 64 / 0 / 64 | 64 / 0 / 64 | 56 / 0 / 64 | 61 / 0 / 64 | 64 / 0 / 64 |
| Timed computation | 64 / 0 / 0 | 64 / 0 / 0 | 61 / 0 / 0 | 63 / 0 / 0 | 64 / 0 / 0 |
| Invariance | 64 / 0 / 48 | 64 / 0 / 48 | 64 / 0 / 61 | 63 / 0 / 63 | 64 / 0 / 64 |

### Reply format and termination

Each entry gives replies without a normal turn end, then malformed decimal replies. The first count uses every request, the second only requests with a numerical target. A missing payload has no numerical assessment here. A canonical number can still be incorrect or unterminated.

| Condition · requests / numeric | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Required · 1408 / 1408 | 2 / 64 | 2 / 66 | 0 / 192 | 3 / 0 | 0 / 6 |
| Direct · 1216 / 896 | 81 / 0 | 92 / 0 | 0 / 0 | 1 / 0 | 22 / 0 |
| Supplied marker · 1408 / 1408 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Verified · 1472 / 1472 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| Same-sign swap · 64 / 64 | 0 / 1 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 1 |
| Opposite sign · 57 / 57 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 1 |
| Missing payload · 64 / 0 | 0 / — | 0 / — | 0 / — | 0 / — | 64 / — |

## Changes on identical autonomous requests

Rows show the outcome at the qualified correction. Columns show the outcome after elementary training. Each request appears once. Direct misses exclude false calls. Unsupported includes invalid calls, incorrect values and accidental agreements. Read errors are supported executions without the exact terminated answer. Repeated requests share scenarios.

| Direct · before → after | Clean | Direct miss | False call |
| --- | ---: | ---: | ---: |
| Clean | 381 | 358 | 0 |
| Direct miss | 143 | 334 | 0 |
| False call | 0 | 0 | 0 |

| Required · before → after | Declined | Unsupported | Read error | Joint exact |
| --- | ---: | ---: | ---: | ---: |
| Declined | 253 | 1 | 0 | 5 |
| Unsupported | 118 | 336 | 0 | 84 |
| Read error | 0 | 1 | 0 | 0 |
| Joint exact | 34 | 120 | 0 | 456 |

### Updating a record

Each row uses 64 paired scenarios. The first two requests ask for the latest value of the same key. In one, that key changed. In the other, its neighbor changed. Repeating the newly displayed value or the original value cannot solve both. Output equality includes stopping behavior.

To inspect the program, match the recorded tape digest against the 54 single-instruction combinations of six binary operations and three visible literal addresses for each operand. Every forced dispatch matched one such program. Whenever the model called autonomously, its program matched the forced dispatch. The updated value is at address 2. Ordered operands require both correct addresses in their reference roles.

This analysis follows the decision. Each interval resamples the same 64 roots. Changes are in percentage points. An increase in duplicated operands or inappropriate multiplication indicates more errors.

| Outcome | At 28,247 | At 40,783 | Change [95% interval] | Gained / lost / tied |
| --- | ---: | ---: | ---: | ---: |
| Same direct reply twice | 33 | 61 | +43.75 [+31.25, +56.25] | 29 / 1 / 34 |
| Repeated new literal | 8 | 48 | +62.50 [+50.00, +75.00] | 41 / 1 / 22 |
| Repeated original value | 19 | 8 | -17.19 [-31.25, -3.12] | 5 / 16 / 43 |
| Both direct replies clean | 25 | 0 | -39.06 [-51.56, -26.56] | 0 / 25 / 39 |
| Sum · autonomous call | 64 | 1 | -98.44 [-100.00, -95.31] | 0 / 63 / 1 |
| Sum · autonomous joint | 27 | 0 | -42.19 [-54.69, -29.69] | 0 / 27 / 37 |
| Sum · forced correct opcode | 64 | 3 | -95.31 [-100.00, -89.06] | 0 / 61 / 3 |
| Sum · forced multiplication | 0 | 61 | +95.31 [+89.06, +100.00] | 61 / 0 / 3 |
| Sum · forced duplicate | 4 | 8 | +6.25 [-4.69, +17.19] | 8 / 4 / 52 |
| Sum · forced use of update | 64 | 1 | -98.44 [-100.00, -95.31] | 0 / 63 / 1 |
| Sum · forced ordered operands | 27 | 0 | -42.19 [-54.69, -29.69] | 0 / 27 / 37 |
| Sum · forced joint | 27 | 0 | -42.19 [-54.69, -29.69] | 0 / 27 / 37 |
| Sum · verified exact | 64 | 61 | -4.69 [-10.94, +0.00] | 0 / 3 / 61 |
| Difference · autonomous call | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Difference · autonomous joint | 39 | 3 | -56.25 [-68.75, -42.19] | 1 / 37 / 26 |
| Difference · forced correct opcode | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Difference · forced multiplication | 0 | 0 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Difference · forced duplicate | 0 | 4 | +6.25 [+1.56, +12.50] | 4 / 0 / 60 |
| Difference · forced use of update | 39 | 4 | -54.69 [-67.19, -42.19] | 1 / 36 / 27 |
| Difference · forced ordered operands | 39 | 3 | -56.25 [-68.75, -42.19] | 1 / 37 / 26 |
| Difference · forced joint | 39 | 3 | -56.25 [-68.75, -43.75] | 1 / 37 / 26 |
| Difference · verified exact | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |

## Focused operand contrasts

Each complete pair requires a clean direct reply and a supported exact autonomous answer. The difference is elementary minus the correction at 28,247 in percentage points. The interval uses paired fact groups. Repeated references can require both operands to use the same address.

| Task | Requests | Prior pairs | Stage pairs | Difference [95% interval] | More / fewer / tied groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2304 | 2282 | 2136 | -6.34 [-9.64, -3.12] | 2 / 19 / 43 |
| Renamed | 2304 | 1787 | 1396 | -16.97 [-21.61, -11.98] | 11 / 48 / 5 |
| Repeated | 192 | 191 | 177 | -7.29 [-11.46, -3.65] | 1 / 14 / 49 |
| Two-record | 256 | 249 | 244 | -1.95 [-6.25, +1.56] | 5 / 7 / 52 |
| Deducted | 384 | 0 | 0 | +0.00 [+0.00, +0.00] | 0 / 0 / 32 |
| Taken away | 384 | 2 | 0 | -0.52 [-1.56, +0.00] | 0 / 1 / 31 |

All following counts are for the elementary checkpoint. Operand scores count correct addresses among attempted calls. The marker column scores the separate forced dispatch.

| Task | Direct clean / false | Calls / valid | Left / right / duplicates | Supported / joint | Marker joint | Forward / reverse pairs | Perfect groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2136 / 0 | 2304 / 2304 | 2304 / 2304 / 0 | 2304 / 2304 | 2304 | 1087 / 1049 | 45 / 64 |
| Renamed | 1462 / 0 | 2304 / 2304 | 2238 / 2227 / 63 | 2167 / 2167 | 2167 | 782 / 614 | 1 / 64 |
| Repeated | 177 / 0 | 192 / 192 | 192 / 192 / 192 | 192 / 192 | 192 | 0 / 177 | 50 / 64 |
| Two-record | 244 / 0 | 256 / 256 | 256 / 256 / 0 | 256 / 256 | 256 | 122 / 122 | 56 / 64 |
| Deducted | 366 / 0 | 0 / 0 | 0 / 0 / 0 | 0 / 0 | 0 | 0 / 0 | 0 / 32 |
| Taken away | 366 / 0 | 0 / 0 | 0 / 0 / 0 | 0 / 0 | 0 | 0 / 0 | 0 / 32 |

## Natural text at depth two

All checkpoints used the same 209,164 labels in 168 development groups, with 24 groups per domain. Each pooled score is the ratio of the summed negative log likelihood in bits to the summed byte count. Lower bits per byte are better.

| Bits per byte | III | Control A | III.1 | Correction | Elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dialogue | 1.762880 | 1.737204 | 1.737132 | 1.668431 | 1.671240 |
| Educational | 1.344954 | 1.368449 | 1.366034 | 1.278071 | 1.302254 |
| Encyclopedic | 1.595467 | 1.574177 | 1.572566 | 1.488851 | 1.484366 |
| Math | 1.513103 | 1.498557 | 1.502234 | 1.414721 | 1.371790 |
| Pooled | 1.485207 | 1.486457 | 1.488814 | 1.401998 | 1.394477 |
| Python | 1.334233 | 1.357804 | 1.367137 | 1.254794 | 1.254954 |
| Records | 1.566668 | 1.563893 | 1.564806 | 1.490898 | 1.468780 |
| Science | 1.516767 | 1.503149 | 1.502855 | 1.431610 | 1.413083 |

The first row per domain shows relative pooled change in percent. The second gives the absolute BPB change averaged over groups and its paired 95% interval. The last gives counts of improved, worse and tied groups. These estimates use different weighting.

| Elementary vs reference | III | Control A | III.1 | Correction |
| --- | ---: | ---: | ---: | ---: |
| Dialogue | -5.198% | -3.797% | -3.793% | +0.168% |
| Group mean | -0.0904 [-0.1051, -0.0754] | -0.0693 [-0.0853, -0.0535] | -0.0702 [-0.0876, -0.0524] | -0.0038 [-0.0192, +0.0128] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 23 / 1 / 0 | 14 / 10 / 0 |
| Educational | -3.175% | -4.837% | -4.669% | +1.892% |
| Group mean | -0.0353 [-0.0604, -0.0102] | -0.0761 [-0.0930, -0.0611] | -0.0737 [-0.0917, -0.0578] | +0.0120 [-0.0012, +0.0252] |
| Better / worse / tied | 19 / 5 / 0 | 24 / 0 / 0 | 23 / 1 / 0 | 9 / 15 / 0 |
| Encyclopedic | -6.964% | -5.705% | -5.609% | -0.301% |
| Group mean | -0.1144 [-0.1442, -0.0879] | -0.1155 [-0.1484, -0.0851] | -0.1142 [-0.1421, -0.0873] | -0.0210 [-0.0491, +0.0060] |
| Better / worse / tied | 24 / 0 / 0 | 23 / 1 / 0 | 24 / 0 / 0 | 15 / 9 / 0 |
| Math | -9.339% | -8.459% | -8.683% | -3.035% |
| Group mean | -0.1419 [-0.1570, -0.1283] | -0.1206 [-0.1372, -0.1047] | -0.1257 [-0.1422, -0.1090] | -0.0374 [-0.0504, -0.0257] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 21 / 3 / 0 |
| Pooled | -6.109% | -6.188% | -6.336% | -0.536% |
| Group mean | -0.0997 [-0.1099, -0.0894] | -0.1013 [-0.1102, -0.0926] | -0.1038 [-0.1129, -0.0950] | -0.0161 [-0.0232, -0.0090] |
| Better / worse / tied | 161 / 7 / 0 | 167 / 1 / 0 | 166 / 2 / 0 | 106 / 62 / 0 |
| Python | -5.942% | -7.575% | -8.206% | +0.013% |
| Group mean | -0.0916 [-0.1357, -0.0550] | -0.1155 [-0.1539, -0.0871] | -0.1333 [-0.1705, -0.1049] | -0.0043 [-0.0290, +0.0167] |
| Better / worse / tied | 22 / 2 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 9 / 15 / 0 |
| Records | -6.248% | -6.082% | -6.137% | -1.484% |
| Group mean | -0.1248 [-0.1460, -0.1053] | -0.1182 [-0.1399, -0.0987] | -0.1167 [-0.1402, -0.0960] | -0.0372 [-0.0537, -0.0224] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 20 / 4 / 0 |
| Science | -6.836% | -5.992% | -5.973% | -1.294% |
| Group mean | -0.0996 [-0.1136, -0.0879] | -0.0941 [-0.1085, -0.0819] | -0.0924 [-0.1052, -0.0817] | -0.0210 [-0.0315, -0.0115] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 18 / 6 / 0 |

## Consumed training material

The independently reconstructed elementary prefix contains 46,215,168 natural targets, bringing the cumulative total to 152,215,552. The packed stream has 792,440,832 targets left. Gaps count consecutive targets outside a domain, including runs at either end of the consumed interval. The top five share counts the five largest groups within that domain during elementary training.

| Domain | Stage targets | Share | Documents | Groups | Top five share | Longest gap | Remaining targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dialogue | 791,211 | 1.71% | 872 | 872 | 4.16% | 421,988 | 15,846,212 |
| Educational | 24,438,847 | 52.88% | 10,017 | 317 | 12.24% | 67,144 | 396,231,407 |
| Encyclopedic | 7,263,955 | 15.72% | 8,883 | 8,883 | 2.01% | 216,777 | 118,870,400 |
| Math | 3,956,180 | 8.56% | 3,735 | 3,735 | 1.53% | 173,717 | 79,236,055 |
| Python | 5,413,362 | 11.71% | 1,787 | 1,230 | 12.76% | 484,458 | 95,101,288 |
| Records | 1,583,330 | 3.43% | 1,585 | 1,585 | 3.73% | 555,796 | 31,692,045 |
| Science | 2,768,283 | 5.99% | 2,347 | 2,347 | 1.81% | 177,879 | 55,463,425 |

### Signed arithmetic exposure

The 20,048 procedural presentations include 6,212 programs with writer supervision and 3,752 supplied echoes. Echo masks the routing and program labels. All 9,964 returns have numerical supervision. The counts below refer to accepted presentations after filtering. Several presentations can use the same underlying facts.

| Family | Operation | Positive | Zero | Negative | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Action | Add | 296 | 6 | 330 | 632 |
| Action | Subtract | 343 | 0 | 285 | 628 |
| Action | Multiply | 330 | 6 | 292 | 628 |
| Echo | Add | 834 | 52 | 886 | 1772 |
| Echo | Subtract | 929 | 61 | 990 | 1980 |
| Edit | Add | 226 | 4 | 216 | 446 |
| Edit | Subtract | 203 | 18 | 207 | 428 |
| Edit | Multiply | 195 | 12 | 185 | 392 |
| Edit | Compare | 178 | 69 | 153 | 400 |
| Edit | Minimum | 100 | 12 | 314 | 426 |
| Edit | Maximum | 299 | 3 | 102 | 404 |
| Invariance | Add | 328 | 4 | 292 | 624 |
| Invariance | Subtract | 288 | 0 | 324 | 612 |
| Invariance | Multiply | 280 | 0 | 312 | 592 |

The elementary sampler does not use the matched visible-arithmetic generator. Comparison produces a sign indicator, while minimum and maximum select extrema. Their result frequencies depend on the operation and operand distribution. These counts alone cannot establish a learned shortcut.

## Optimization on the consumed prefix

The full journal includes the partial final block. Medians apply to individual updates within each stream. The multiplier scales the full gradient before the optimizer step. Parameter groups share the same unit norm bound.

| Stream | Updates clipped | Norm before | Norm after | Multiplier |
| --- | ---: | ---: | ---: | ---: |
| Correction · text | 2,604 / 2,816 | 1.1961 | 1.0000 | 0.8361 |
| Correction · event | 247 / 256 | 3.6220 | 1.0000 | 0.2761 |
| Elementary · text | 11,276 / 11,283 | 1.5206 | 1.0000 | 0.6576 |
| Elementary · event | 682 / 1,253 | 1.2609 | 1.0000 | 0.7931 |

Each share averages a group’s fraction of squared gradient norm across updates. Activity counts use all elementary events. The two windows have different material and different event frequencies.

| Group | Correction text | Stage text | Correction event | Stage event | Stage events with nonzero norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| blend | 0.0000% | 0.0000% | 1.7678% | 0.0443% | 1085 |
| bridge | 0.0000% | 0.0000% | 0.0000% | 0.0000% | 1226 |
| clock | 0.0001% | 0.0002% | 0.0001% | 0.0004% | 1253 |
| embedding | 73.3746% | 68.6928% | 24.8481% | 59.8348% | 1253 |
| final_norm | 0.5645% | 0.3037% | 0.2326% | 0.2132% | 1253 |
| message | 0.0148% | 0.0106% | 0.0694% | 0.0351% | 940 |
| outer | 25.5323% | 30.3919% | 24.3340% | 25.6807% | 1253 |
| reader | 0.0000% | 0.0000% | 32.6292% | 11.7196% | 1226 |
| selector | 0.0000% | 0.0000% | 0.4733% | 0.1031% | 1068 |
| shared | 0.5136% | 0.6008% | 2.4131% | 1.8572% | 1253 |
| writer | 0.0000% | 0.0000% | 13.2324% | 0.5116% | 1145 |

### Updates with the largest gradients

Within each stream, rank updates by descending norm and take the largest eighth, rounding the count down. Before and after are the shares of total squared norm in those same updates on either side of clipping. These are gradients before Muon or AdamW. Losses use each stream’s own objective.

| Stream | Upper count | Peak norm | Before | After | Mean loss in upper group | Mean loss elsewhere |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correction · text | 352 | 6.071 | 26.27% | 12.58% | 3.19777 | 3.52811 |
| Correction · event | 32 | 21.926 | 53.83% | 12.75% | 1.42975 | 0.58026 |
| Elementary · text | 1410 | 25.805 | 30.92% | 12.50% | 3.17209 | 3.44411 |
| Elementary · event | 156 | 48.896 | 89.76% | 20.78% | 0.42014 | 0.07218 |

The model received program supervision on 1,145 batches and return supervision on 1,226. The selector norm read zero on 77 batches with program supervision. Of these, 77 had zero recorded losses for both operands and 77 retained a nonzero native writer norm. The largest blend norm on these batches was 1.28e-15. These measurements have finite precision.

The mean event loss of 0.115498 comprises routing (0.056195), remaining assistant targets (0.040692), program fields (0.014658) and weighted numerical places (0.003954). Gradient cancellation cannot be inferred from these additive loss terms.

### Relative movement on sampled event updates

Each entry shows the median update-to-weight ratio and sample count. Each sample divides the norm of the update by the norm of the previous weights. The correction omits ratios with a zero denominator at initialization. The elementary journal measures one event in every 32 on the cumulative event clock. Individual weight matrices represent part of each mechanism.

| Tensor | Correction median | Samples | Elementary median | Samples |
| --- | ---: | ---: | ---: | ---: |
| `blend` | 0.00486942 | 12 | 0.000208828 | 39 |
| `blocks.0.q.weight` | 0.0013295 | 13 | 0.00137215 | 39 |
| `blocks.5.q.weight` | 0.00161969 | 13 | 0.00194969 | 39 |
| `clock.weight` | 0.000777407 | 13 | 0.000571621 | 39 |
| `embedding` | 0.000839491 | 13 | 0.000835575 | 39 |
| `reader.output.weight` | 0.000629545 | 13 | 0.000595412 | 39 |
| `reader.progress.remaining` | 0.00259158 | 12 | 0.000214538 | 39 |
| `selector.conv` | 0.00162105 | 13 | 0.000283079 | 39 |
| `writer.weight` | 0.000400419 | 13 | 0.000106697 | 39 |
