# III.1 retention at update 40,783

The [protocol](RETENTION.md) fixes the evaluation depth at two. Every arm used the same 768 independent Standard scenarios and 168 document groups. The III foundation is at 25,175. Control A, first III.1 and the correction are at 28,247. Only the last two columns compare equal elementary exposure from that correction. Intervals use 2,000 paired root resamples. They describe uncertainty over these tasks under one training trajectory per arm.

The candidate checkpoint is `8e11146d6f1d159a5c7eb3b69e0008fc468084b2467fb4045579d18ea5507d14` and its Standard review is `9b8797c9ff2b844420c647b63aaaf2179f56a6ad633fb0760348b69447999bf8`. [Training record](RETENTION_TRAINING.md) · [Checked counts and decisions](../figures/iii-retention-development.json) · [Evaluation methods](EVALUATION.md#matched-curriculum-diagnostics)

![Corrected foundation and matched elementary arms](../figures/iii-retention-standard.svg)

![Root-level paired effects against old elementary](../figures/iii-retention-effects.svg)

## Historical predicates

These are the original predicates. Their references and limits remain fixed. The prospective retention targets and safeguards also require separate measurements.

| Native condition | Foundation | Elementary |
| --- | ---: | ---: |
| actions | — | Pass |
| both signs | Pass | Pass |
| computation | — | Pass |
| copy | Pass | Pass |
| echo | Pass | Pass |
| foundational copy | Pass | Pass |
| foundational echo | Pass | Pass |
| independent groups | Pass | Pass |
| pooled retention | — | Pass |
| python retention | — | Pass |
| several lengths | Pass | Pass |
| substitution | Pass | Pass |
| substitution lengths | Pass | Pass |
| substitution signs | Pass | Pass |

| Companion condition | Result |
| --- | ---: |
| computation | Pass |
| directional | Pass |
| edits | Pass |
| false calls | Pass |
| language | Pass |
| official | Pass |
| ordinary | Pass |
| records | Pass |
| renamed | Pass |
| repeats | Pass |
| retrieval | Pass |
| short | Pass |
| visible | Pass |

## Changes on the same requests

Rows give the old elementary outcome, columns the revised outcome. Each request appears once. A clean answer is exact and has no tool call. Unsupported includes invalid programs, wrong values and accidental agreement. A read error follows a supported execution. Joint requires supported execution and the exact terminated answer.

| Direct · old to revised | Clean | Direct miss | False call |
| --- | ---: | ---: | ---: |
| Clean | 409 | 115 | 0 |
| Direct miss | 338 | 354 | 0 |
| False call | 0 | 0 | 0 |

| Required · old to revised | Declined | Unsupported | Read error | Joint |
| --- | ---: | ---: | ---: | ---: |
| Declined | 250 | 115 | 0 | 40 |
| Unsupported | 1 | 124 | 1 | 332 |
| Read error | 0 | 0 | 0 | 0 |
| Joint | 0 | 17 | 0 | 528 |

## State binding on 64 independent record roots

The direct questions ask for the same key when it changed and when its neighbor changed. Repetition compares complete output sequences. Each calculation contrasts the old and revised curricula on the same 64 facts. Intervals are paired percentage points.

Under supplied dispatch, tape hashes classify single binary instructions over the three visible literals. The table reports the number that could be classified. Updated and duplicate count classified programs. Ordered requires both reference addresses in their semantic roles. An autonomous call must agree with the supplied program.

| Outcome | Correction | Old | Revised | Revised − old [95% interval] | Higher / lower / tied |
| --- | ---: | ---: | ---: | ---: | ---: |
| Changed key clean | 39 | 48 | 47 | -1.56 [-17.19, +14.06] | 12 / 13 / 39 |
| Unchanged key clean | 44 | 8 | 44 | +56.25 [+42.19, +68.75] | 37 / 1 / 26 |
| Both clean | 25 | 0 | 31 | +48.44 [+35.94, +60.94] | 31 / 0 / 33 |
| Repeated reply | 33 | 61 | 13 | -75.00 [-84.38, -64.06] | 0 / 48 / 16 |
| Repeated newest | 8 | 48 | 12 | -56.25 [-68.75, -42.19] | 2 / 38 / 24 |
| Repeated original | 19 | 8 | 0 | -12.50 [-20.31, -4.69] | 0 / 8 / 56 |
| Sum · called | 64 | 1 | 64 | +98.44 [+95.31, +100.00] | 63 / 0 / 1 |
| Sum · joint | 27 | 0 | 32 | +50.00 [+39.06, +62.50] | 32 / 0 / 32 |
| Sum · classified | 64 | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Sum · right opcode | 64 | 3 | 64 | +95.31 [+89.06, +100.00] | 61 / 0 / 3 |
| Sum · multiply | 0 | 61 | 0 | -95.31 [-100.00, -89.06] | 0 / 61 / 3 |
| Sum · duplicate | 4 | 8 | 0 | -12.50 [-20.31, -4.69] | 0 / 8 / 56 |
| Sum · used revision | 64 | 1 | 64 | +98.44 [+95.31, +100.00] | 63 / 0 / 1 |
| Sum · ordered operands | 27 | 0 | 0 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Sum · marker joint | 27 | 0 | 32 | +50.00 [+37.50, +62.50] | 32 / 0 / 32 |
| Sum · verified exact | 64 | 61 | 64 | +4.69 [+0.00, +9.38] | 3 / 0 / 61 |
| Difference · called | 64 | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Difference · joint | 39 | 3 | 58 | +85.94 [+78.12, +93.75] | 55 / 0 / 9 |
| Difference · classified | 64 | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Difference · right opcode | 64 | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Difference · multiply | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Difference · duplicate | 0 | 4 | 6 | +3.12 [-6.25, +10.94] | 5 / 3 / 56 |
| Difference · used revision | 39 | 4 | 64 | +93.75 [+87.50, +98.44] | 60 / 0 / 4 |
| Difference · ordered operands | 39 | 3 | 58 | +85.94 [+76.56, +93.75] | 55 / 0 / 9 |
| Difference · marker joint | 39 | 3 | 58 | +85.94 [+76.56, +93.75] | 55 / 0 / 9 |
| Difference · verified exact | 64 | 64 | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |

### Display order and obsolete values

This post hoc check matches each measured record root to its original scenario digest and decodes the selected literal positions from the program digest. For a sum, the named key changes. For a difference, its neighbor changes. Stale counts any use of the overwritten value. The first and third slots count those two addresses in that order. Exchanged counts reversed reference addresses with the correct opcode. All counts use autonomous programs.

| Request | Named key displayed | Called | Classified | First and third | Stale | Exchanged | Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sum | first | 32 | 32 | 32 | 32 | 0 | 0 |
| sum | second | 32 | 32 | 32 | 0 | 32 | 32 |
| difference | first | 32 | 32 | 26 | 0 | 0 | 26 |
| difference | second | 32 | 32 | 0 | 0 | 0 | 32 |

On every current sum the model combined the first and third literals. When the named key appeared first, the first literal was its own obsolete value. When it appeared second, the first literal was the unchanged neighbor. Addition permits this exchanged order. The result is 0/32 versus 32/32 despite 64/64 correct operation choices. A passing aggregate therefore coexists with a positional failure.

## Standard development

The autonomous rows contain 1,408 required requests and 1,216 direct requests. Joint success requires a supported execution and the exact terminated answer on the same request. A correct answer can also follow an accidental numerical match. The supported count measures execution alone.

| Autonomous outcome | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Required calls / valid | 704 / 704 | 695 / 695 | 1148 / 1148 | 1149 / 1149 | 1003 / 1003 | 1157 / 1157 |
| Declined, exact / wrong | 64 / 640 | 72 / 641 | 0 / 260 | 40 / 219 | 30 / 375 | 22 / 229 |
| Wrong value / accidental / untested | 444 / 19 / 0 | 429 / 19 / 0 | 709 / 27 / 0 | 501 / 37 / 0 | 435 / 23 / 0 | 239 / 17 / 0 |
| Supported / joint | 241 / 208 | 247 / 247 | 412 / 412 | 611 / 610 | 545 / 545 | 901 / 900 |
| Any exact required / failed to stop | 288 / 2 | 338 / 2 | 439 / 0 | 687 / 3 | 598 / 0 | 939 / 12 |
| Clean direct / false calls / other misses | 626 / 0 / 590 | 546 / 0 / 670 | 492 / 94 / 630 | 739 / 0 / 477 | 524 / 0 / 692 | 747 / 0 / 469 |
| Complete action pairs / 128 | 50 | 55 | 55 | 101 | 81 | 111 |
| Both pairs complete / 64 | 8 | 9 | 15 | 41 | 27 | 52 |

The next table scores the first emitted instruction against its reference. A matching tape is stricter than supported execution. Counts use all invocations, including invalid programs. The supplied marker forces a dispatch on each required request.

| Autonomous | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Invoked / invalid | 704 / 0 | 695 / 0 | 1148 / 0 | 1149 / 0 | 1003 / 0 | 1157 / 0 |
| Opcode / left / right correct | 492 / 309 / 248 | 557 / 274 / 248 | 769 / 975 / 1034 | 942 / 1009 / 952 | 867 / 951 / 885 | 1090 / 898 / 887 |
| Both operands / whole instruction | 216 / 192 | 216 / 216 | 930 / 551 | 812 / 729 | 872 / 737 | 856 / 852 |
| Matching tape / supported / joint | 192 / 241 / 208 | 195 / 247 / 247 | 355 / 412 / 412 | 585 / 611 / 610 | 510 / 545 / 545 | 852 / 901 / 900 |
| Accidental / wrong read after support | 19 / 33 | 19 / 0 | 27 / 0 | 37 / 1 | 23 / 0 | 17 / 1 |

| Supplied marker | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Invoked / invalid | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 |
| Opcode / left / right correct | 492 / 653 / 434 | 687 / 498 / 352 | 773 / 1088 / 1102 | 947 / 1021 / 1019 | 1168 / 1147 / 1067 | 1149 / 946 / 927 |
| Both operands / whole instruction | 402 / 192 | 290 / 216 | 998 / 555 | 816 / 733 | 1022 / 843 | 858 / 854 |
| Matching tape / supported / joint | 192 / 241 / 208 | 195 / 247 / 247 | 355 / 412 / 412 | 589 / 615 / 614 | 510 / 569 / 569 | 852 / 915 / 914 |
| Accidental / wrong read after support | 22 / 33 | 20 / 0 | 29 / 0 | 39 / 1 | 51 / 0 | 31 / 1 |

| Clean / false calls | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Action · 128 | 116 / 0 | 106 / 0 | 74 / 27 | 115 / 0 | 93 / 0 | 119 / 0 |
| Binding · 256 | 223 / 0 | 194 / 0 | 150 / 37 | 214 / 0 | 176 / 0 | 203 / 0 |
| Conditional · 256 | 115 / 0 | 71 / 0 | 16 / 0 | 119 / 0 | 104 / 0 | 126 / 0 |
| Copy · 64 | 63 / 0 | 64 / 0 | 62 / 0 | 64 / 0 | 59 / 0 | 61 / 0 |
| Integrated · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Invariance · 64 | 48 / 0 | 48 / 0 | 28 / 12 | 48 / 0 | 36 / 0 | 51 / 0 |
| Records · 128 | 61 / 0 | 63 / 0 | 66 / 18 | 83 / 0 | 56 / 0 | 91 / 0 |
| Time · 256 | 0 / 0 | 0 / 0 | 96 / 0 | 96 / 0 | 0 / 0 | 96 / 0 |

| Called / supported / joint | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Action · 128 | 107 / 59 / 53 | 107 / 65 / 65 | 128 / 96 / 96 | 128 / 112 / 112 | 128 / 109 / 109 | 128 / 114 / 114 |
| Edit · 256 | 134 / 42 / 39 | 134 / 42 / 42 | 256 / 124 / 124 | 256 / 208 / 208 | 256 / 256 / 256 | 256 / 256 / 256 |
| Integrated · 192 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Invariance · 192 | 128 / 108 / 88 | 128 / 108 / 108 | 192 / 137 / 137 | 188 / 168 / 168 | 192 / 142 / 142 | 192 / 172 / 172 |
| Records · 128 | 64 / 32 / 28 | 64 / 32 / 32 | 128 / 34 / 34 | 128 / 66 / 66 | 65 / 3 / 3 | 128 / 90 / 90 |
| Reduction · 256 | 64 / 0 / 0 | 57 / 0 / 0 | 191 / 0 / 0 | 193 / 18 / 18 | 106 / 15 / 15 | 197 / 16 / 16 |
| Register · 256 | 207 / 0 / 0 | 205 / 0 / 0 | 253 / 21 / 21 | 256 / 39 / 38 | 256 / 20 / 20 | 256 / 253 / 252 |

| Clock and record variants · 64 each | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Integrated · after | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · before | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · equal | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Records · base | 29 / 0 / 0 | 61 / 0 / 0 | 52 / 8 / 0 | 39 / 0 / 0 | 48 / 0 / 0 | 47 / 0 / 0 |
| Records · difference | 0 / 64 / 28 | 0 / 64 / 32 | 0 / 64 / 11 | 0 / 64 / 39 | 0 / 64 / 3 | 0 / 64 / 58 |
| Records · edit | 32 / 0 / 0 | 2 / 0 / 0 | 14 / 10 / 0 | 44 / 0 / 0 | 8 / 0 / 0 | 44 / 0 / 0 |
| Records · sum | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 64 / 23 | 0 / 64 / 27 | 0 / 1 / 0 | 0 / 64 / 32 |
| Time · after | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 |
| Time · before | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 |
| Time · equal | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 |
| Time · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Each clock or record cell gives clean direct answers, calls and supported exact computations. A zero in an inapplicable column follows from the request type. Before, equal, after and missing use the same 64 roots.

| Exact / failed to stop | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified payload · 1472 | 1110 / 0 | 1359 / 0 | 1450 / 0 | 1470 / 0 | 1452 / 0 | 1471 / 1 |
| Same-sign swap · 64 | 40 / 0 | 47 / 0 | 53 / 0 | 63 / 0 | 55 / 0 | 64 / 0 |
| Opposite sign · 57 | 33 / 0 | 43 / 0 | 46 / 0 | 56 / 0 | 49 / 0 | 57 / 0 |
| Missing payload · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 64 | 0 / 64 |

For verified payloads, the next table gives correct sign, correct length, correct magnitude, exact terminated replies and malformed numbers in that order. Counts are grouped by the requested value.

| Sign / length / magnitude / exact / malformed | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All · 1472 | 1472 / 1118 / 1110 / 1110 / 0 | 1471 / 1434 / 1359 / 1359 / 1 | 1472 / 1456 / 1450 / 1450 / 0 | 1472 / 1471 / 1470 / 1470 / 0 | 1472 / 1465 / 1452 / 1452 / 0 | 1471 / 1471 / 1471 / 1471 / 1 |
| Positive · 743 | 743 / 531 / 531 / 531 / 0 | 743 / 738 / 684 / 684 / 0 | 743 / 735 / 735 / 735 / 0 | 743 / 743 / 742 / 742 / 0 | 743 / 741 / 735 / 735 / 0 | 743 / 743 / 743 / 743 / 0 |
| Negative · 715 | 715 / 573 / 565 / 565 / 0 | 714 / 682 / 661 / 661 / 1 | 715 / 707 / 701 / 701 / 0 | 715 / 714 / 714 / 714 / 0 | 715 / 710 / 703 / 703 / 0 | 714 / 714 / 714 / 714 / 1 |
| Zero · 14 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 | 14 / 14 / 14 / 14 / 0 |
| 1 digit · 173 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 | 173 / 173 / 173 / 173 / 0 |
| 2 digits · 779 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 779 / 779 / 779 / 0 | 779 / 777 / 776 / 776 / 0 | 779 / 779 / 779 / 779 / 0 |
| 3 digits · 376 | 376 / 165 / 157 / 157 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 | 376 / 376 / 376 / 376 / 0 |
| 4 digits · 122 | 122 / 1 / 1 / 1 / 0 | 122 / 90 / 19 / 19 / 0 | 122 / 122 / 122 / 122 / 0 | 122 / 122 / 122 / 122 / 0 | 122 / 122 / 122 / 122 / 0 | 122 / 122 / 122 / 122 / 0 |
| 5 digits · 17 | 17 / 0 / 0 / 0 / 0 | 17 / 16 / 12 / 12 / 0 | 17 / 2 / 0 / 0 / 0 | 17 / 16 / 15 / 15 / 0 | 17 / 17 / 5 / 5 / 0 | 17 / 17 / 17 / 17 / 0 |
| 6 digits · 5 | 5 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 1 | 5 / 4 / 0 / 0 / 0 | 5 / 5 / 5 / 5 / 0 | 5 / 0 / 0 / 0 / 0 | 4 / 4 / 4 / 4 / 1 |

Root scores require every specified member of a scenario to pass its criterion. The same root can contribute several presentations to the request tables above.

| Passing roots / 64 | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Actions | 43 | 43 | 50 | 64 | 64 | 64 |
| Computation | 23 | 27 | 47 | 52 | 56 | 55 |
| Copy | 63 | 64 | 62 | 64 | 59 | 61 |
| Echo | 41 | 50 | 52 | 63 | 56 | 64 |
| Edited | 0 | 0 | 12 | 40 | 64 | 64 |
| Integrated | 0 | 0 | 0 | 0 | 0 | 0 |
| Invariance | 34 | 39 | 40 | 54 | 44 | 55 |
| Joint edits | 0 | 0 | 12 | 40 | 64 | 64 |
| Joint registers | 0 | 0 | 1 | 0 | 2 | 62 |
| Missing | 0 | 0 | 0 | 0 | 0 | 0 |
| Registers | 0 | 0 | 1 | 0 | 2 | 63 |
| Substitution | 40 | 46 | 52 | 63 | 54 | 64 |
| Transition | 0 | 0 | 0 | 0 | 0 | 0 |

### Standard development paired effects

Each cell gives the retention candidate minus the named reference in percentage points, with the 95% paired interval. The second row for each measure gives groups with higher, lower and tied counts. Higher false calls are worse. Whole scenarios are sampled within family.

| Change, then higher / lower / tied | III | Control A | III.1 | Correction | Old elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Required calls | +32.17 [+29.30, +35.06] | +32.81 [+30.01, +35.65] | +0.64 [-0.21, +1.48] | +0.57 [+0.07, +1.35] | +10.94 [+10.04, +11.79] |
| 432 groups | 235 / 0 / 197 | 237 / 0 / 195 | 23 / 14 / 395 | 6 / 1 / 425 | 121 / 1 / 310 |
| Supported | +46.88 [+44.08, +49.64] | +46.45 [+43.68, +49.22] | +34.73 [+31.78, +37.89] | +20.60 [+18.32, +22.93] | +25.28 [+23.42, +27.25] |
| 432 groups | 267 / 7 / 158 | 265 / 8 / 159 | 210 / 14 / 208 | 139 / 31 / 262 | 152 / 16 / 264 |
| Joint | +49.15 [+46.34, +51.86] | +46.38 [+43.61, +49.14] | +34.66 [+31.79, +37.54] | +20.60 [+18.45, +22.87] | +25.21 [+23.38, +27.32] |
| 432 groups | 276 / 7 / 149 | 265 / 8 / 159 | 210 / 14 / 208 | 138 / 31 / 263 | 152 / 16 / 264 |
| Clean direct | +9.95 [+7.22, +12.54] | +16.53 [+14.20, +18.73] | +20.97 [+18.17, +23.75] | +0.66 [-1.45, +2.94] | +18.34 [+15.68, +20.98] |
| 464 groups | 131 / 44 / 289 | 176 / 27 / 261 | 174 / 25 / 265 | 54 / 49 / 361 | 179 / 23 / 262 |
| False calls | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -7.73 [-9.46, -6.17] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| 464 groups | 0 / 0 / 464 | 0 / 0 / 464 | 0 / 69 / 395 | 0 / 0 / 464 | 0 / 0 / 464 |
| Marker supported | +47.87 [+45.01, +50.65] | +47.44 [+44.58, +50.28] | +35.72 [+32.60, +38.88] | +21.31 [+19.03, +23.58] | +24.57 [+22.68, +26.43] |
| 432 groups | 281 / 7 / 144 | 279 / 8 / 145 | 224 / 14 / 194 | 151 / 30 / 251 | 143 / 17 / 272 |
| Marker joint | +50.14 [+47.33, +52.92] | +47.37 [+44.56, +50.21] | +35.65 [+32.61, +38.67] | +21.31 [+19.03, +23.43] | +24.50 [+22.59, +26.59] |
| 432 groups | 290 / 7 / 135 | 279 / 8 / 145 | 224 / 14 / 194 | 150 / 30 / 252 | 143 / 17 / 272 |
| Verified | +24.52 [+21.64, +27.53] | +7.61 [+5.80, +9.60] | +1.43 [+0.82, +2.16] | +0.07 [-0.14, +0.34] | +1.29 [+0.67, +2.04] |
| 496 groups | 217 / 0 / 279 | 65 / 0 / 431 | 17 / 0 / 479 | 2 / 1 / 493 | 15 / 0 / 481 |
| Same-sign swap | +37.50 [+25.00, +50.00] | +26.56 [+15.62, +37.50] | +17.19 [+9.38, +26.56] | +1.56 [+0.00, +4.69] | +14.06 [+6.25, +21.88] |
| 64 groups | 24 / 0 / 40 | 17 / 0 / 47 | 11 / 0 / 53 | 1 / 0 / 63 | 9 / 0 / 55 |
| Opposite sign | +42.11 [+30.00, +55.17] | +24.56 [+14.04, +36.54] | +19.30 [+10.00, +29.82] | +1.75 [+0.00, +5.66] | +14.04 [+5.26, +23.33] |
| 57 groups | 24 / 0 / 33 | 14 / 0 / 43 | 11 / 0 / 46 | 1 / 0 / 56 | 8 / 0 / 49 |

### Development response changes

This analysis compares generated token sequences including stopping behavior inside each root. Each cell gives counts of 64 roots. The equality pattern tests which answers match one another, regardless of correctness. Different tokenizations of the same text can count as a change. The last measure requires correct direct answers or supported exact computations on every listed request.

| Constant / expected equality pattern / all correct | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 56 / 0 / 0 | 55 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 | 45 / 0 / 0 | 64 / 0 / 0 |
| Timed computation | 62 / 0 / 0 | 63 / 0 / 0 | 64 / 0 / 0 | 60 / 0 / 0 | 62 / 0 / 0 | 59 / 0 / 0 |
| Invariance | 64 / 64 / 34 | 64 / 64 / 39 | 62 / 62 / 40 | 64 / 64 / 54 | 63 / 63 / 44 | 63 / 63 / 55 |
| Conditional choice | 50 / 0 / 0 | 23 / 0 / 0 | 57 / 0 / 0 | 52 / 0 / 0 | 58 / 0 / 0 | 64 / 0 / 0 |
| Record retrieval | 58 / 6 / 4 | 63 / 1 / 0 | 41 / 23 / 13 | 33 / 31 / 25 | 61 / 3 / 0 | 13 / 51 / 31 |

Time and timed computation use the same prompt before, at and after a threshold, then with missing elapsed time. The first contrast requires a change and the second requires stability. Missing time requires a direct unknown response. Conditional choice has two pairs of matching targets. Record retrieval uses just its two direct members.

| Change at threshold / both correct / change after | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 3 / 0 / 3 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 2 | 0 / 0 / 0 |
| Timed computation | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 3 | 1 / 0 / 1 | 0 / 0 / 1 |

The next table contrasts any change in the first-token call margin, any switch between a call and a direct reply, and correct routing throughout. A margin change can be too small to affect the generated output.

| Margin changed / call changed / routing correct | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 64 / 0 / 64 | 64 / 0 / 64 | 56 / 0 / 64 | 61 / 0 / 64 | 64 / 0 / 64 | 62 / 0 / 64 |
| Timed computation | 64 / 0 / 0 | 64 / 0 / 0 | 61 / 0 / 0 | 63 / 0 / 0 | 64 / 0 / 0 | 63 / 0 / 0 |
| Invariance | 64 / 0 / 48 | 64 / 0 / 48 | 64 / 0 / 61 | 63 / 0 / 63 | 64 / 0 / 64 | 63 / 0 / 64 |

### Termination and numerical format

Cells give unterminated replies and malformed numerical replies. The first uses all requests. The second only uses numerical targets. The unavailable-return control has no numerical target.

| Condition · all / numerical | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| direct · 1216 / 896 | 81 / 0 | 92 / 0 | 0 / 0 | 1 / 0 | 22 / 0 | 22 / 24 |
| required · 1408 / 1408 | 2 / 64 | 2 / 66 | 0 / 192 | 3 / 0 | 0 / 6 | 12 / 136 |
| marker · 1408 / 1408 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 |
| verified · 1472 / 1472 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 |
| swapped · 64 / 64 | 0 / 1 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| opposite · 57 / 57 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| missing · 64 / 0 | 0 / — | 0 / — | 0 / — | 0 / — | 64 / — | 64 / — |

## Focused contrasts

Pairs require both members, a clean direct answer and a supported exact computation. Forward and reverse split the pair count by semantic order. The final columns compare whole roots with the previous elementary endpoint. Operand counts use autonomous calls only. A dash means there were no calls. Repeated references legitimately reuse an address. The repeated-reference safeguard scores the computation itself. The same holds for the two held grammar challenges.

| Pairs | Requests per route | Roots | Correction | Old | Revised | Change [95% interval] | Higher / lower / tied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2304 | 64 | 2282 | 2136 | 2290 | +6.68 [+3.65, +9.81] | 18 / 3 / 43 |
| Renamed | 2304 | 64 | 1787 | 1396 | 1988 | +25.69 [+21.40, +29.64] | 59 / 1 / 4 |
| Repeated | 192 | 64 | 191 | 177 | 190 | +6.77 [+3.12, +10.94] | 13 / 1 / 50 |
| Two-record | 256 | 64 | 249 | 244 | 247 | +1.17 [-2.73, +5.08] | 7 / 5 / 52 |
| Deducted | 384 | 32 | 0 | 0 | 27 | +7.03 [+4.17, +10.16] | 16 / 0 / 16 |
| Taken away | 384 | 32 | 2 | 0 | 110 | +28.65 [+26.30, +30.73] | 32 / 0 / 0 |

| Revised | Clean | False | Called | Joint | Forward / reverse | Left / right | Duplicate | Marker supported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2290 | 0 | 2304 | 2304 | 1142 / 1148 | 2304 / 2304 | 0 | 2304 |
| Renamed | 2058 | 0 | 2304 | 2195 | 937 / 1051 | 2251 / 2245 | 52 | 2195 |
| Repeated | 190 | 0 | 192 | 192 | 0 / 190 | 192 / 192 | 192 | 192 |
| Two-record | 247 | 0 | 256 | 256 | 123 / 124 | 256 / 256 | 0 | 256 |
| Deducted | 376 | 0 | 75 | 28 | 12 / 15 | 75 / 28 | 22 | 119 |
| Taken away | 376 | 0 | 377 | 111 | 54 / 56 | 357 / 126 | 143 | 114 |

![Paired document differences and pooled BPB changes](../figures/iii-retention-language.svg)

## Natural text at depth two

All checkpoints used the same 209,164 labels in 168 development groups, with 24 groups per domain. Each pooled score is the ratio of the summed negative log likelihood in bits to the summed byte count. Lower bits per byte are better.

| Bits per byte | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dialogue | 1.762880 | 1.737204 | 1.737132 | 1.668431 | 1.671240 | 1.673174 |
| Educational | 1.344954 | 1.368449 | 1.366034 | 1.278071 | 1.302254 | 1.296104 |
| Encyclopedic | 1.595467 | 1.574177 | 1.572566 | 1.488851 | 1.484366 | 1.489421 |
| Math | 1.513103 | 1.498557 | 1.502234 | 1.414721 | 1.371790 | 1.374781 |
| Pooled | 1.485207 | 1.486457 | 1.488814 | 1.401998 | 1.394477 | 1.394702 |
| Python | 1.334233 | 1.357804 | 1.367137 | 1.254794 | 1.254954 | 1.255907 |
| Records | 1.566668 | 1.563893 | 1.564806 | 1.490898 | 1.468780 | 1.468821 |
| Science | 1.516767 | 1.503149 | 1.502855 | 1.431610 | 1.413083 | 1.413456 |

The first row per domain shows relative pooled change in percent. The second gives the absolute BPB change averaged over groups and its paired 95% interval. The last gives counts of improved, worse and tied groups. These estimates use different weighting.

| Retention vs reference | III | Control A | III.1 | Correction | Old elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dialogue | -5.089% | -3.686% | -3.682% | +0.284% | +0.116% |
| Group mean | -0.0896 [-0.1056, -0.0742] | -0.0685 [-0.0858, -0.0520] | -0.0694 [-0.0877, -0.0506] | -0.0030 [-0.0194, +0.0142] | +0.0008 [-0.0060, +0.0071] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 23 / 1 / 0 | 12 / 12 / 0 | 11 / 13 / 0 |
| Educational | -3.632% | -5.287% | -5.119% | +1.411% | -0.472% |
| Group mean | -0.0398 [-0.0670, -0.0126] | -0.0806 [-0.0998, -0.0634] | -0.0782 [-0.0988, -0.0599] | +0.0075 [-0.0082, +0.0223] | -0.0045 [-0.0094, +0.0003] |
| Better / worse / tied | 19 / 5 / 0 | 24 / 0 / 0 | 23 / 1 / 0 | 10 / 14 / 0 | 16 / 8 / 0 |
| Encyclopedic | -6.647% | -5.384% | -5.287% | +0.038% | +0.341% |
| Group mean | -0.1053 [-0.1331, -0.0808] | -0.1063 [-0.1324, -0.0806] | -0.1051 [-0.1308, -0.0805] | -0.0118 [-0.0374, +0.0129] | +0.0092 [-0.0008, +0.0214] |
| Better / worse / tied | 24 / 0 / 0 | 23 / 1 / 0 | 23 / 1 / 0 | 15 / 9 / 0 | 8 / 16 / 0 |
| Math | -9.142% | -8.260% | -8.484% | -2.823% | +0.218% |
| Group mean | -0.1394 [-0.1550, -0.1252] | -0.1181 [-0.1363, -0.1002] | -0.1232 [-0.1418, -0.1054] | -0.0350 [-0.0492, -0.0206] | +0.0025 [-0.0037, +0.0088] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 20 / 4 / 0 | 11 / 13 / 0 |
| Pooled | -6.094% | -6.173% | -6.321% | -0.520% | +0.016% |
| Group mean | -0.0980 [-0.1079, -0.0877] | -0.0996 [-0.1081, -0.0910] | -0.1020 [-0.1109, -0.0930] | -0.0144 [-0.0214, -0.0072] | +0.0018 [-0.0008, +0.0045] |
| Better / worse / tied | 161 / 7 / 0 | 167 / 1 / 0 | 165 / 3 / 0 | 107 / 61 / 0 | 84 / 84 / 0 |
| Python | -5.870% | -7.505% | -8.136% | +0.089% | +0.076% |
| Group mean | -0.0900 [-0.1326, -0.0548] | -0.1138 [-0.1507, -0.0844] | -0.1316 [-0.1676, -0.1032] | -0.0026 [-0.0273, +0.0188] | +0.0017 [-0.0060, +0.0104] |
| Better / worse / tied | 22 / 2 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 11 / 13 / 0 | 14 / 10 / 0 |
| Records | -6.246% | -6.079% | -6.134% | -1.481% | +0.003% |
| Group mean | -0.1230 [-0.1419, -0.1050] | -0.1164 [-0.1360, -0.0984] | -0.1150 [-0.1363, -0.0956] | -0.0354 [-0.0496, -0.0219] | +0.0018 [-0.0039, +0.0075] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 21 / 3 / 0 | 11 / 13 / 0 |
| Science | -6.811% | -5.967% | -5.949% | -1.268% | +0.026% |
| Group mean | -0.0988 [-0.1130, -0.0860] | -0.0932 [-0.1095, -0.0800] | -0.0915 [-0.1061, -0.0795] | -0.0201 [-0.0331, -0.0084] | +0.0009 [-0.0043, +0.0066] |
| Better / worse / tied | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 18 / 6 / 0 | 13 / 11 / 0 |

Rebuild this report and its three figures with `uv run --frozen python -m scripts.retention.review_tables`.
