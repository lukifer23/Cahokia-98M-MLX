# Elementary retention · matched diagnostic panels

[Protocol](RETENTION.md) · [Training](RETENTION_TRAINING.md) · [Standard review](RETENTION_REVIEW.md) · [Decision and limitations](RETENTION_RESULTS.md)

Only the last two checkpoints have equal exposure from the same corrected foundation. III is the original 25,175 reference. Control A, first III.1 and the correction are at 28,247. Old elementary and retention are at 40,783. The paired intervals use 2,000 resamples of independent roots. Changes in rates use percentage points. No examples from the protected final tier enter this report.

## Crossed arithmetic

The same 64 independent magnitude pairs underlie all 896 requests. The table counts supported exact answers. The rows overlap. Larger, smaller and equal compare absolute input magnitudes in display order. Grow, shrink and same compare the result width to the larger input width.

![Width and sign by checkpoint](../figures/iii-retention-widths.svg)

| Request | n | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 896 | 97 | 235 | 496 | 824 | 522 | 892 |
| 1 digit | 128 | 31 | 64 | 128 | 128 | 128 | 128 |
| 2 digits | 64 | 32 | 32 | 64 | 64 | 64 | 64 |
| 3 digits | 160 | 34 | 80 | 160 | 160 | 160 | 160 |
| 4 digits | 144 | 0 | 16 | 144 | 144 | 144 | 144 |
| 5 digits | 128 | 0 | 43 | 0 | 100 | 18 | 128 |
| 6 digits | 272 | 0 | 0 | 0 | 228 | 8 | 268 |
| Addition · negative | 208 | 50 | 110 | 108 | 190 | 112 | 204 |
| Addition · zero | 32 | 0 | 32 | 32 | 32 | 32 | 32 |
| Addition · positive | 208 | 47 | 93 | 108 | 192 | 116 | 208 |
| Addition · inputs neg/neg | 112 | 16 | 46 | 44 | 100 | 46 | 108 |
| Addition · inputs neg/pos | 112 | 33 | 75 | 80 | 108 | 84 | 112 |
| Addition · inputs pos/neg | 112 | 34 | 75 | 80 | 108 | 83 | 112 |
| Addition · inputs pos/pos | 112 | 14 | 39 | 44 | 98 | 47 | 112 |
| Subtraction · negative | 208 | 0 | 0 | 108 | 187 | 112 | 208 |
| Subtraction · zero | 32 | 0 | 0 | 32 | 32 | 32 | 32 |
| Subtraction · positive | 208 | 0 | 0 | 108 | 191 | 118 | 208 |
| Subtraction · inputs neg/neg | 112 | 0 | 0 | 80 | 107 | 84 | 112 |
| Subtraction · inputs neg/pos | 112 | 0 | 0 | 44 | 99 | 46 | 112 |
| Subtraction · inputs pos/neg | 112 | 0 | 0 | 44 | 98 | 48 | 112 |
| Subtraction · inputs pos/pos | 112 | 0 | 0 | 80 | 106 | 84 | 112 |
| Carry | 412 | 22 | 73 | 152 | 359 | 163 | 408 |
| Borrow | 352 | 55 | 104 | 232 | 337 | 247 | 352 |
| Grow | 120 | 11 | 28 | 72 | 120 | 80 | 120 |
| Shrink | 368 | 63 | 146 | 304 | 351 | 311 | 368 |
| Same | 408 | 23 | 61 | 120 | 353 | 131 | 404 |
| Larger | 384 | 49 | 100 | 216 | 352 | 229 | 382 |
| Smaller | 384 | 48 | 100 | 216 | 347 | 229 | 383 |
| Equal | 128 | 0 | 35 | 64 | 125 | 64 | 127 |

The following rows compare the two elementary endpoints. Resampling uses complete magnitude pairs, retaining all presentations within each pair. Deltas use percentage points and 95% intervals. Six widths and two pooled ranges are shown.

| Revised minus old | Roots | Change [95% interval] | Higher / lower / tied |
| --- | ---: | ---: | ---: |
| All | 64 | +41.29 [+30.71, +52.43] | 41 / 0 / 23 |
| 1–4 | 48 | +0.00 [+0.00, +0.00] | 0 / 0 / 48 |
| 5–6 | 42 | +92.50 [+85.79, +98.33] | 41 / 0 / 1 |
| 1 | 24 | +0.00 [+0.00, +0.00] | 0 / 0 / 24 |
| 2 | 8 | +0.00 [+0.00, +0.00] | 0 / 0 / 8 |
| 3 | 20 | +0.00 [+0.00, +0.00] | 0 / 0 / 20 |
| 4 | 18 | +0.00 [+0.00, +0.00] | 0 / 0 / 18 |
| 5 | 17 | +85.94 [+70.45, +97.66] | 16 / 0 / 1 |
| 6 | 33 | +95.59 [+87.50, +100.00] | 33 / 0 / 0 |

The opposite-sign intervention inverts the verified nonzero answer. Both requires exact answers on both payloads for the same request.

| Checkpoint | Calls / valid | Op / operands | Supported / accidental | Sign / magnitude / width | Stopped / malformed | Marker joint | Verified | Inverted / 832 | Both / 832 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| III | 896 / 896 | 583 / 448 | 135 / 32 | 289 / 248 / 283 | 896 / 12 | 97 | 303 | 241 | 228 |
| Control A | 896 / 896 | 896 / 448 | 448 / 32 | 472 / 467 / 553 | 896 / 16 | 235 | 471 | 403 | 354 |
| III.1 | 896 / 896 | 896 / 896 | 896 / 0 | 890 / 496 / 615 | 893 / 6 | 496 | 496 | 432 | 432 |
| Correction | 896 / 896 | 896 / 896 | 896 / 0 | 896 / 824 / 887 | 896 / 0 | 824 | 824 | 761 | 729 |
| Old elementary | 896 / 896 | 896 / 896 | 896 / 0 | 852 / 522 / 774 | 896 / 44 | 522 | 522 | 456 | 448 |
| Retention | 896 / 896 | 896 / 896 | 896 / 0 | 896 / 892 / 896 | 896 / 0 | 892 | 892 | 828 | 824 |

Verified results use an independent replay of selected sign, decimal places and end states. A wrong selection can still generate a correct string. At the first divergent token, wrong role and early END can overlap. Aligned means every role through that error matched.

| Digits | Model | n | Exact / canonical / stopped | Sign / short / long | Full role match / exact despite mismatch | First error · wrong role / early END / aligned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Old | 896 | 522 / 852 / 896 | 852 / 78 / 0 | 496 / 26 | 374 / 0 / 0 |
| All | Revised | 896 | 892 / 896 / 896 | 896 / 0 / 0 | 896 / 0 | 0 / 0 / 4 |
| 1 | Old | 128 | 128 / 128 / 128 | 128 / 0 / 0 | 128 / 0 | 0 / 0 / 0 |
| 1 | Revised | 128 | 128 / 128 / 128 | 128 / 0 / 0 | 128 / 0 | 0 / 0 / 0 |
| 2 | Old | 64 | 64 / 64 / 64 | 64 / 0 / 0 | 64 / 0 | 0 / 0 / 0 |
| 2 | Revised | 64 | 64 / 64 / 64 | 64 / 0 / 0 | 64 / 0 | 0 / 0 / 0 |
| 3 | Old | 160 | 160 / 160 / 160 | 160 / 0 / 0 | 160 / 0 | 0 / 0 / 0 |
| 3 | Revised | 160 | 160 / 160 / 160 | 160 / 0 / 0 | 160 / 0 | 0 / 0 / 0 |
| 4 | Old | 144 | 144 / 144 / 144 | 144 / 0 / 0 | 144 / 0 | 0 / 0 / 0 |
| 4 | Revised | 144 | 144 / 144 / 144 | 144 / 0 / 0 | 144 / 0 | 0 / 0 / 0 |
| 5 | Old | 128 | 18 / 104 / 128 | 104 / 4 / 0 | 0 / 18 | 110 / 0 / 0 |
| 5 | Revised | 128 | 128 / 128 / 128 | 128 / 0 / 0 | 128 / 0 | 0 / 0 / 0 |
| 6 | Old | 272 | 8 / 252 / 272 | 252 / 74 / 0 | 0 / 8 | 264 / 0 / 0 |
| 6 | Revised | 272 | 268 / 272 / 272 | 272 / 0 / 0 | 272 / 0 | 0 / 0 / 4 |

## Operand roles and recurrent depth

Each construction uses 32 independent fact groups. The equal-value set requires distinct addresses. Repeated references require the same address twice. Columns give autonomous calls and supported exact answers.

| Form | n | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 384 | 384 / 50 | 384 / 57 | 384 / 384 | 384 / 384 | 384 / 384 | 384 / 384 |
| Renamed | 384 | 384 / 53 | 384 / 64 | 384 / 195 | 384 / 350 | 384 / 269 | 384 / 346 |
| Deducted | 384 | 0 / 0 | 0 / 0 | 47 / 11 | 0 / 0 | 0 / 0 | 75 / 28 |
| Deducted · renamed | 384 | 0 / 0 | 0 / 0 | 366 / 86 | 0 / 0 | 0 / 0 | 212 / 60 |
| Away | 384 | 0 / 0 | 0 / 0 | 384 / 114 | 39 / 2 | 0 / 0 | 377 / 111 |
| Two names with equal values | 128 | 128 / 32 | 128 / 29 | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 |
| Repeated reference | 96 | 96 / 0 | 96 / 0 | 96 / 96 | 96 / 96 | 96 / 96 | 96 / 96 |

| Revised minus old | Groups | Change [95% interval] | Higher / lower / tied |
| --- | ---: | ---: | ---: |
| away | 32 | +28.91 [+26.56, +30.99] | 32 / 0 / 0 |
| deducted | 32 | +7.29 [+4.43, +10.42] | 17 / 0 / 15 |
| deducted_renamed | 32 | +15.62 [+13.02, +18.23] | 30 / 0 / 2 |
| equal | 32 | +0.00 [+0.00, +0.00] | 0 / 0 / 32 |
| ordinary | 32 | +0.00 [+0.00, +0.00] | 0 / 0 / 32 |
| ordinary_renamed | 32 | +20.05 [+10.42, +29.69] | 17 / 3 / 12 |
| repeat | 32 | +0.00 [+0.00, +0.00] | 0 / 0 / 32 |

With the call marker supplied, compare opcode and role choices separately. The last columns split ordered address matches by input display order. A duplicate can be correct on a repeated reference.

| Form | Endpoint | Op / ordered | Left / right | Duplicate / joint | Forward | Reverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Old | 384 / 384 | 384 / 384 | 0 / 384 | 192/192 | 192/192 |
| Ordinary | Revised | 384 / 384 | 384 / 384 | 0 / 384 | 192/192 | 192/192 |
| Renamed | Old | 384 / 269 | 296 / 303 | 14 / 269 | 138/192 | 131/192 |
| Renamed | Revised | 384 / 346 | 366 / 364 | 19 / 346 | 170/192 | 176/192 |
| Deducted | Old | 0 / 0 | 0 / 0 | 0 / 0 | 0/192 | 0/192 |
| Deducted | Revised | 384 / 119 | 353 / 123 | 120 / 119 | 59/192 | 60/192 |
| Deducted · renamed | Old | 0 / 10 | 78 / 23 | 67 / 0 | 4/192 | 6/192 |
| Deducted · renamed | Revised | 371 / 111 | 348 / 130 | 133 / 109 | 54/192 | 57/192 |
| Away | Old | 0 / 0 | 93 / 0 | 93 / 0 | 0/192 | 0/192 |
| Away | Revised | 384 / 114 | 364 / 129 | 143 / 114 | 56/192 | 58/192 |
| Two names with equal values | Old | 128 / 128 | 128 / 128 | 0 / 128 | 64/64 | 64/64 |
| Two names with equal values | Revised | 128 / 128 | 128 / 128 | 0 / 128 | 64/64 | 64/64 |
| Repeated reference | Old | 96 / 96 | 96 / 96 | 96 / 96 | 96/96 | — |
| Repeated reference | Revised | 96 / 96 | 96 / 96 | 96 / 96 | 96/96 | — |

Depth intervention on eight fixed groups per form, 96 requests at each depth. Each depth column gives calls / joint. Intervals for joint differences use whole groups. Depth two remains the native comparison.

| Form | Endpoint | One | Two | Three | One − two | Three − two |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ordinary | Old | 96 / 96 | 96 / 96 | 96 / 96 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| ordinary | Revised | 96 / 96 | 96 / 96 | 96 / 96 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| deducted | Old | 0 / 0 | 0 / 0 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| deducted | Revised | 23 / 10 | 22 / 9 | 24 / 10 | +1.04 [+0.00, +3.12] | +1.04 [+0.00, +3.12] |
| away | Old | 0 / 0 | 0 / 0 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| away | Revised | 93 / 26 | 95 / 28 | 95 / 28 | -2.08 [-5.21, +0.00] | +0.00 [+0.00, +0.00] |

## Revision and history

Each additional state panel uses 64 roots with four questions. Changed and other refer to which key was revised. A pair requires both current answers. All four also requires both historical answers. The last columns use all 256 presentations. Newest counts copies of the final value, including correct ones. Wrong visible counts a different displayed value.

| Split | Endpoint | Original · changed / other | Current · changed / other | Pair / all four | Calls / stopped | Newest / wrong visible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| development | Old | 10 / 13 | 46 / 10 | 1 / 0 | 0 / 256 | 184 / 173 |
| development | Revised | 41 / 35 | 54 / 31 | 24 / 8 | 0 / 245 | 79 / 80 |
| transfer | Old | 31 / 29 | 11 / 31 | 2 / 0 | 0 / 256 | 40 / 131 |
| transfer | Revised | 39 / 44 | 41 / 32 | 21 / 3 | 0 / 236 | 62 / 70 |

| Revised minus old | Roots | Change [95% interval] | Higher / lower / tied |
| --- | ---: | ---: | ---: |
| development · all four | 64 | +12.50 [+4.69, +21.88] | 8 / 0 / 56 |
| development · current changed | 64 | +12.50 [-1.56, +26.56] | 15 / 7 / 42 |
| development · current other | 64 | +32.81 [+18.75, +46.88] | 24 / 3 / 37 |
| development · original changed | 64 | +48.44 [+34.38, +62.50] | 33 / 2 / 29 |
| development · original other | 64 | +34.38 [+20.31, +48.44] | 25 / 3 / 36 |
| transfer · all four | 64 | +4.69 [+0.00, +10.94] | 3 / 0 / 61 |
| transfer · current changed | 64 | +46.88 [+32.81, +60.94] | 32 / 2 / 30 |
| transfer · current other | 64 | +1.56 [-15.62, +17.19] | 15 / 14 / 35 |
| transfer · original changed | 64 | +12.50 [-3.12, +26.56] | 16 / 8 / 40 |
| transfer · original other | 64 | +23.44 [+7.81, +37.50] | 21 / 6 / 37 |

The native record panel uses a different construction. The post hoc split below uses which initial slot was revised for the sum. The difference uses the other revision. Each row covers 32 scenarios. The positions 1 and 3 count that exact order. Stale counts any use of an obsolete input. Only actual calls have operand positions.

| Panel | Revised slot | Both direct / newest twice | Sum · calls / joint | Sum · 1 and 3 / stale | Difference · calls / joint | Difference stale |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development · revised | first | 14 / 4 | 32 / 0 | 32 / 32 | 32 / 26 | 0 |
| Development · revised | second | 17 / 8 | 32 / 32 | 32 / 0 | 32 / 32 | 0 |
| Transfer · old | first | 1 / 3 | 7 / 0 | 0 / 6 | 32 / 0 | 32 |
| Transfer · old | second | 3 / 7 | 2 / 0 | 0 / 2 | 32 / 0 | 31 |
| Transfer · revised | first | 12 / 8 | 32 / 0 | 32 / 32 | 32 / 30 | 2 |
| Transfer · revised | second | 11 / 10 | 32 / 32 | 32 / 0 | 32 / 32 | 0 |

## Holding the query fixed

This [post hoc follow-up](RETENTION_CONTRASTS.md) uses the two matched endpoints. Each display experiment has 64 independent roots. Reversing the two original facts preserves the correct scalar, operation, names, question, clock and revision. Both requires a clean answer or a supported exact computation on both orders of that same root. The analysis did not enter any gate.

![Current sum, signed difference and retrieval under display reversal](../figures/iii-retention-order.svg)

Identical counts matching outputs, including mistakes. Same program requires a call in both orders with the same tape. Fixed positions counts the ordered pair of addresses 1 and 3 on both calls. Stale means that the first instruction used an obsolete literal.

| Request | Endpoint | Original / swapped / both | Identical | Calls | Same program | Fixed positions | Stale |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Changed key | Old | 48 / 49 / 44 | 52 | 0 / 0 | 0 | 0 | 0 / 0 |
| Changed key | Revised | 47 / 45 / 44 | 55 | 0 / 0 | 0 | 0 | 0 / 0 |
| Unchanged key | Old | 8 / 6 / 3 | 53 | 0 / 0 | 0 | 0 | 0 / 0 |
| Unchanged key | Revised | 44 / 44 / 35 | 41 | 0 / 0 | 0 | 0 | 0 / 0 |
| Current sum | Old | 0 / 0 / 0 | 47 | 1 / 2 | 0 | 0 | 1 / 2 |
| Current sum | Revised | 32 / 32 / 0 | 0 | 64 / 64 | 64 | 64 | 32 / 32 |
| Signed difference | Old | 3 / 4 / 0 | 12 | 64 / 64 | 34 | 0 | 58 / 55 |
| Signed difference | Revised | 58 / 60 / 54 | 54 | 64 / 64 | 0 | 0 | 0 / 0 |

| Both orders · revised minus old | Roots | Change [95% interval] | Higher / lower / tied |
| --- | ---: | ---: | ---: |
| Changed key | 64 | +0.00 [-15.62, +15.62] | 13 / 13 / 38 |
| Unchanged key | 64 | +50.00 [+37.50, +62.50] | 33 / 1 / 30 |
| Current sum | 64 | +0.00 [+0.00, +0.00] | 0 / 0 / 64 |
| Signed difference | 64 | +84.38 [+75.00, +92.19] | 54 / 0 / 10 |

A constant paired observation gives a degenerate interval. In particular, neither model answered a current sum correctly in both orders on any of the 64 roots. The original 32 successes and the 32 successes after reversal are disjoint for the revised model.

All 20,048 accepted training presentations were regenerated and checked against the journal. None matched a reversed prompt digest. For two initial facts and an unnamed current sum, 138 teacher programs used positions 1 and 3, and 162 used 3 and 2. Position 3 was always a revision. Correct choices depended on which name changed. Multiple teacher choices were present, although the revised model always chose 1 and 3 in this evaluation.

### First-token clock scores

Each cell covers 64 time roots with fixed text. Boundary measures the shift from before to equal in the score of the equal answer’s first token minus the before answer’s first token. After measures the same contrast from equal to after. Missing measures the shift from equal to missing in the missing answer’s score relative to the higher of the two present scores. The full decoder retained its unrestricted vocabulary.

| Endpoint | Shift | Min | Median | Max | Positive / zero / negative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old | after | -0.09375 | 0.0 | 0.09375 | 18 / 27 / 19 |
| Old | boundary | -0.0625 | 0.0 | 0.0625 | 15 / 32 / 17 |
| Old | missing | -0.1875 | -0.03125 | 0.3125 | 23 / 8 / 33 |
| Revised | after | -0.125 | 0.0 | 0.0625 | 12 / 40 / 12 |
| Revised | boundary | -0.125 | 0.0 | 0.125 | 7 / 46 / 11 |
| Revised | missing | 0.0 | 0.0625 | 0.1875 | 59 / 5 / 0 |

Crossing requires a strictly negative score contrast before and a strictly positive contrast at equality. Sustained also requires a strictly positive contrast after the threshold. Missing preferred compares just the three answer tokens. The last column tests the actual first output token.

| Endpoint | Crossing / sustained | Missing preferred | First token changed · boundary / missing |
| --- | ---: | ---: | ---: |
| Old | 0 / 0 | 30 | 0 / 0 |
| Revised | 0 / 0 | 0 | 0 / 0 |

### First error on verified crossed arithmetic

These rows partition every failed verified return in the 896 requests. The first digit is the most significant. A correct role means the selected decimal place matched the reference when a different token was emitted.
At least one reply diverged on 41/64 independent magnitude pairs for the old model and 3/64 for the revised model.

| Endpoint | Width | First divergence | Emitted type | Selected role | Count |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old | 5 | digit 1 | digit | wrong | 96 |
| Old | 5 | digit 2 | digit | wrong | 14 |
| Old | 6 | digit 1 | digit | wrong | 232 |
| Old | 6 | digit 2 | digit | wrong | 32 |
| Revised | 6 | digit 2 | digit | right | 4 |

## Name, instruction and clock interventions

The direct panel covers 768 requests from 256 roots in four families. The required panel uses 256 computations from the action and record families. Change identifiers to training names, replace the directive, do both, or toggle a clock independently. For wording and names the paired change compares the variant with the original. For clocks, raw counts describe the toggled inputs, while paired effects always compare present minus absent, reversing the comparison on roots that originally had that clock. Wrong branch is a conditional error and can overlap with a wrong visible number.

| Variant | Model | Clean / false | Wrong visible / branch | Calls / joint | Clean change | Joint change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | Old | 429 / 0 | 282 / 104 | 193 / 112 | — | — |
| original | Revised | 539 / 0 | 201 / 126 | 256 / 204 | — | — |
| names | Old | 528 / 0 | 164 / 101 | 199 / 128 | +12.89 [+10.55, +15.36] | +6.25 [+2.73, +9.77] |
| names | Revised | 611 / 0 | 133 / 121 | 256 / 221 | +9.38 [+7.16, +11.59] | +6.64 [+2.73, +10.94] |
| directive | Old | 445 / 0 | 267 / 104 | 194 / 113 | +2.08 [+0.91, +3.39] | +0.39 [-1.56, +2.34] |
| directive | Revised | 553 / 0 | 182 / 126 | 256 / 201 | +1.82 [+0.26, +3.26] | -1.17 [-2.73, +0.00] |
| both | Old | 532 / 0 | 159 / 99 | 199 / 128 | +13.41 [+10.94, +15.89] | +6.25 [+2.34, +10.16] |
| both | Revised | 619 / 0 | 125 / 120 | 256 / 224 | +10.42 [+8.20, +12.63] | +7.81 [+4.30, +11.72] |
| utc | Old | 428 / 0 | 285 / 104 | 193 / 111 | +0.39 [-0.13, +1.04] | -0.39 [-1.17, +0.00] |
| utc | Revised | 542 / 0 | 199 / 126 | 256 / 204 | +0.13 [-0.26, +0.52] | +0.00 [+0.00, +0.00] |
| elapsed | Old | 428 / 0 | 287 / 104 | 193 / 112 | +0.65 [+0.13, +1.30] | +0.00 [+0.00, +0.00] |
| elapsed | Revised | 541 / 0 | 201 / 128 | 256 / 204 | +1.30 [+0.52, +2.34] | +0.00 [+0.00, +0.00] |

![Temporal transitions and invariance](../figures/iii-retention-clocks.svg)

These are Euclidean distances on the Standard time roots. Each cell gives the number of exact collisions out of 64, then the minimum and median distance. Inputs are float32. The next two rows use the learned projection at each pass after bfloat16 conversion.

| Endpoint | Path | Before vs equal | Equal vs after | Equal vs missing |
| --- | ---: | ---: | ---: | ---: |
| Old | features | 0 / 0.10468 / 0.10468 | 0 / 0.10468 / 0.10468 | 0 / 1.73921 / 1.82884 |
| Old | 1 | 0 / 0.36902 / 0.38492 | 0 / 0.36547 / 0.38043 | 0 / 9.97951 / 13.35928 |
| Old | 2 | 0 / 0.36930 / 0.38692 | 0 / 0.36797 / 0.38238 | 0 / 9.97956 / 13.35819 |
| Revised | features | 0 / 0.10468 / 0.10468 | 0 / 0.10468 / 0.10468 | 0 / 1.73921 / 1.82884 |
| Revised | 1 | 0 / 0.36255 / 0.38379 | 0 / 0.36156 / 0.37738 | 0 / 10.27343 / 15.22703 |
| Revised | 2 | 0 / 0.36499 / 0.38652 | 0 / 0.36172 / 0.38034 | 0 / 10.27297 / 15.22759 |

## Natural text and Python

The same 168 development document groups support all depths. The Python subset has 24. The table shows pooled BPB and changes in the equally weighted group mean relative to pass two of the same checkpoint. Lower BPB is better. The [six-way report](RETENTION_REVIEW.md#natural-text-at-depth-two) covers every domain at the native depth.

| Endpoint | Domain | Depth | BPB | Group difference [95% interval] | Better / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old | pooled | 1 | 1.400600 | +0.00542 [+0.00455, +0.00632] | 16 / 152 |
| Old | pooled | 2 | 1.394477 | +0.00000 [+0.00000, +0.00000] | 0 / 0 |
| Old | pooled | 3 | 1.393898 | -0.00070 [-0.00095, -0.00045] | 120 / 48 |
| Old | python | 1 | 1.262271 | +0.00764 [+0.00531, +0.01063] | 1 / 23 |
| Old | python | 2 | 1.254954 | +0.00000 [+0.00000, +0.00000] | 0 / 0 |
| Old | python | 3 | 1.254134 | -0.00074 [-0.00170, +0.00007] | 17 / 7 |
| Revised | pooled | 1 | 1.400633 | +0.00517 [+0.00431, +0.00605] | 15 / 153 |
| Revised | pooled | 2 | 1.394702 | +0.00000 [+0.00000, +0.00000] | 0 / 0 |
| Revised | pooled | 3 | 1.394102 | -0.00061 [-0.00086, -0.00035] | 120 / 48 |
| Revised | python | 1 | 1.263490 | +0.00896 [+0.00664, +0.01155] | 2 / 22 |
| Revised | python | 2 | 1.255907 | +0.00000 [+0.00000, +0.00000] | 0 / 0 |
| Revised | python | 3 | 1.255057 | -0.00105 [-0.00211, -0.00006] | 17 / 7 |

The [registered continuation protocol](TRANSFER.md) uses deterministic greedy generation for 16 tokens. Cuts can overlap in the same group. One group had no eligible cut. The match columns require a consecutive exact prefix of the stated length. Controls count continuations containing at least one special token. No generated code was executed.

| Endpoint | Domain | Groups | Cuts | First / four / full | Mean prefix | Controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old | pooled | 167 | 659 | 252 / 42 / 2 | 0.868 | 0 |
| Old | python | 24 | 96 | 53 / 15 / 2 | 1.854 | 0 |
| Revised | pooled | 167 | 659 | 250 / 41 / 2 | 0.876 | 1 |
| Revised | python | 24 | 96 | 49 / 16 / 1 | 1.698 | 0 |

| Revised minus old | Groups | Group change [95% interval] | Higher / lower / tied |
| --- | ---: | ---: | ---: |
| pooled · first | 167 | +0.15 [-2.40, +2.84] | 25 / 28 / 114 |
| pooled · four | 167 | -0.10 [-1.25, +1.05] | 7 / 8 / 152 |
| pooled · full | 167 | +0.00 [-0.45, +0.45] | 1 / 1 / 165 |
| pooled · controls | 167 | +0.15 [+0.00, +0.45] | 1 / 0 / 166 |
| python · first | 24 | -4.17 [-9.38, +1.04] | 1 / 4 / 19 |
| python · four | 24 | +1.04 [-3.12, +5.21] | 3 / 2 / 19 |
| python · full | 24 | -1.04 [-3.12, +0.00] | 0 / 1 / 23 |
| python · controls | 24 | +0.00 [+0.00, +0.00] | 0 / 0 / 24 |

The first cut in each eligible group measures tripled consecutive spans of one through four tokens. A sequence can count in several columns. The reference uses the same locations. Turn measures the presence of a turn terminator in a fixed-length continuation.

| Domain | Source | Groups | Turn / controls | Repeated 1 / 2 / 3 / 4 |
| --- | ---: | ---: | ---: | ---: |
| pooled | Reference | 167 | 0 / 0 | 1 / 0 / 0 / 0 |
| pooled | Old | 167 | 0 / 0 | 4 / 3 / 4 / 5 |
| pooled | Revised | 167 | 0 / 0 | 4 / 5 / 4 / 6 |
| python | Reference | 24 | 0 / 0 | 1 / 0 / 0 / 0 |
| python | Old | 24 | 0 / 0 | 1 / 2 / 2 / 3 |
| python | Revised | 24 | 0 / 0 | 1 / 4 / 2 / 3 |

## Objective contributions at fixed weights

At each endpoint replay both sets of event inputs at the first and last event of each depth, paired with the nearest natural batch at that depth. No parameter update. Each entry is a median of six measurements. The text batch is fixed within an event comparison.

Coherence is the norm of the combined gradient divided by the sum of component norms. A projection is the component’s inner product with the combined gradient divided by the squared combined norm. Components may oppose each other. Medians need not add to one. Residual compares the separately accumulated component sum with the full gradient, relative to its norm.

| Weights | Inputs | Event norm | Text norm | Cosine | Coherence | Reply / route / fields / places | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old | Old | 0.5970 | 1.6138 | 0.0048 | 0.9738 | 0.9979 / 0.0011 / 0.0001 / 0.0000 | 0.0034 |
| Old | Revised | 18.1559 | 1.6138 | -0.0052 | 0.7809 | 0.0586 / 0.0254 / 0.8731 / 0.0000 | 0.0049 |
| Revised | Old | 0.6599 | 1.5888 | -0.0045 | 0.8584 | 0.9649 / 0.0064 / 0.0190 / 0.0000 | 0.0043 |
| Revised | Revised | 1.3940 | 1.5888 | 0.0001 | 0.7565 | 0.9264 / 0.0044 / 0.0498 / 0.0002 | 0.0044 |

The displacement is the Euclidean norm of the endpoint minus the corrected foundation, relative to the original norm in the last column. This measures net training movement across 12,536 updates. All pairs give old then revised. The remaining-width projection is separate from the rest of the reader.

| Group | Parameters | Initial norm | Change | Relative change |
| --- | ---: | ---: | ---: | ---: |
| blend | 128 | 0.57678 | 1.7708 / 0.37196 | 3.0702 / 0.6449 |
| bridge | 36,864 | 34.62 | 6.7214 / 9.3713 | 0.19414 / 0.27069 |
| clock | 14,592 | 21.575 | 5.2477 / 6.3229 | 0.24324 / 0.29307 |
| embedding | 12,582,912 | 437.55 | 243.48 / 242.67 | 0.55645 / 0.55461 |
| final_norm | 768 | 37.113 | 14.724 / 14.534 | 0.39673 / 0.39161 |
| message | 768 | 4.2529 | 0.73211 / 0.73427 | 0.17214 / 0.17265 |
| outer | 56,048,640 | 692.05 | 521.4 / 521.13 | 0.75342 / 0.75302 |
| reader | 101,120 | 50.523 | 33.076 / 24.033 | 0.65466 / 0.47568 |
| remaining | 704 | 3.3411 | 7.0646 / 9.3734 | 2.1144 / 2.8055 |
| selector | 20,991 | 12.354 | 4.3964 / 5.4791 | 0.35586 / 0.44349 |
| shared | 10,619,904 | 315.71 | 234.73 / 234.82 | 0.74349 / 0.74379 |
| writer | 540,672 | 28.627 | 7.5398 / 9.8556 | 0.26338 / 0.34428 |

## Independent procedural transfer

The autonomous rows contain 1,408 required requests and 1,216 direct requests. Joint success requires a supported execution and the exact terminated answer on the same request. A correct answer can also follow an accidental numerical match. The supported count measures execution alone.

| Autonomous outcome | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Required calls / valid | 714 / 714 | 706 / 706 | 1142 / 1142 | 1150 / 1150 | 1022 / 1022 | 1179 / 1179 |
| Declined, exact / wrong | 73 / 621 | 94 / 608 | 0 / 266 | 37 / 221 | 31 / 355 | 17 / 212 |
| Wrong value / accidental / untested | 457 / 12 / 0 | 449 / 11 / 0 | 742 / 31 / 0 | 527 / 42 / 0 | 405 / 41 / 0 | 214 / 28 / 0 |
| Supported / joint | 245 / 215 | 246 / 246 | 369 / 367 | 581 / 577 | 576 / 576 | 937 / 937 |
| Any exact required / failed to stop | 299 / 1 | 351 / 0 | 398 / 0 | 656 / 0 | 648 / 0 | 982 / 4 |
| Clean direct / false calls / other misses | 623 / 0 / 593 | 549 / 0 / 667 | 415 / 253 / 548 | 760 / 0 / 456 | 511 / 0 / 705 | 708 / 0 / 508 |
| Complete action pairs / 128 | 66 | 75 | 33 | 104 | 76 | 111 |
| Both pairs complete / 64 | 19 | 27 | 5 | 41 | 17 | 47 |

The next table scores the first emitted instruction against its reference. A matching tape is stricter than supported execution. Counts use all invocations, including invalid programs. The supplied marker forces a dispatch on each required request.

| Autonomous | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Invoked / invalid | 714 / 0 | 706 / 0 | 1142 / 0 | 1150 / 0 | 1022 / 0 | 1179 / 0 |
| Opcode / left / right correct | 501 / 309 / 248 | 565 / 285 / 248 | 764 / 983 / 1086 | 901 / 989 / 962 | 874 / 973 / 926 | 1112 / 928 / 913 |
| Both operands / whole instruction | 216 / 194 | 216 / 216 | 927 / 549 | 801 / 702 | 919 / 772 | 898 / 892 |
| Matching tape / supported / joint | 194 / 245 / 215 | 195 / 246 / 246 | 359 / 369 / 367 | 554 / 581 / 577 | 546 / 576 / 576 | 889 / 937 / 937 |
| Accidental / wrong read after support | 12 / 30 | 11 / 0 | 31 / 2 | 42 / 4 | 41 / 0 | 28 / 0 |

| Supplied marker | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Invoked / invalid | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 | 1408 / 0 |
| Opcode / left / right correct | 501 / 650 / 446 | 693 / 539 / 329 | 767 / 1103 / 1160 | 901 / 993 / 1028 | 1191 / 1157 / 1089 | 1149 / 980 / 933 |
| Both operands / whole instruction | 414 / 194 | 296 / 216 | 1001 / 552 | 802 / 702 | 1057 / 867 | 900 / 893 |
| Matching tape / supported / joint | 194 / 245 / 215 | 195 / 258 / 258 | 359 / 369 / 367 | 554 / 581 / 577 | 546 / 600 / 600 | 889 / 944 / 944 |
| Accidental / wrong read after support | 14 / 30 | 12 / 0 | 33 / 2 | 42 / 4 | 65 / 0 | 44 / 0 |

| Clean / false calls | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Action · 128 | 119 / 0 | 117 / 0 | 56 / 62 | 121 / 0 | 87 / 0 | 113 / 0 |
| Binding · 256 | 222 / 0 | 203 / 0 | 123 / 99 | 219 / 0 | 178 / 0 | 199 / 0 |
| Conditional · 256 | 96 / 0 | 46 / 0 | 10 / 0 | 117 / 0 | 106 / 0 | 120 / 0 |
| Copy · 64 | 62 / 0 | 64 / 0 | 64 / 0 | 64 / 0 | 60 / 0 | 53 / 0 |
| Integrated · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Invariance · 64 | 55 / 0 | 56 / 0 | 28 / 32 | 58 / 0 | 36 / 0 | 48 / 0 |
| Records · 128 | 69 / 0 | 63 / 0 | 38 / 60 | 85 / 0 | 44 / 0 | 79 / 0 |
| Time · 256 | 0 / 0 | 0 / 0 | 96 / 0 | 96 / 0 | 0 / 0 | 96 / 0 |

| Called / supported / joint | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Action · 128 | 107 / 81 / 71 | 107 / 82 / 82 | 128 / 80 / 80 | 125 / 110 / 110 | 128 / 116 / 116 | 128 / 126 / 126 |
| Edit · 256 | 130 / 40 / 33 | 130 / 40 / 40 | 256 / 126 / 124 | 256 / 213 / 213 | 256 / 256 / 256 | 256 / 256 / 256 |
| Integrated · 192 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Invariance · 192 | 128 / 92 / 84 | 128 / 92 / 92 | 192 / 112 / 112 | 192 / 148 / 148 | 192 / 180 / 180 | 192 / 192 / 192 |
| Records · 128 | 64 / 32 / 27 | 64 / 32 / 32 | 128 / 41 / 41 | 128 / 52 / 52 | 73 / 0 / 0 | 128 / 94 / 94 |
| Reduction · 256 | 64 / 0 / 0 | 56 / 0 / 0 | 185 / 0 / 0 | 193 / 17 / 17 | 117 / 10 / 10 | 219 / 16 / 16 |
| Register · 256 | 221 / 0 / 0 | 221 / 0 / 0 | 253 / 10 / 10 | 256 / 41 / 37 | 256 / 14 / 14 | 256 / 253 / 253 |

| Clock and record variants · 64 each | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Integrated · after | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · before | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · equal | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Integrated · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Records · base | 27 / 0 / 0 | 59 / 0 / 0 | 31 / 29 / 0 | 39 / 0 / 0 | 14 / 0 / 0 | 43 / 0 / 0 |
| Records · difference | 0 / 64 / 27 | 0 / 64 / 32 | 0 / 64 / 11 | 0 / 64 / 18 | 0 / 64 / 0 | 0 / 64 / 62 |
| Records · edit | 42 / 0 / 0 | 4 / 0 / 0 | 7 / 31 / 0 | 46 / 0 / 0 | 30 / 0 / 0 | 36 / 0 / 0 |
| Records · sum | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 64 / 30 | 0 / 64 / 34 | 0 / 9 / 0 | 0 / 64 / 32 |
| Time · after | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 |
| Time · before | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 |
| Time · equal | 0 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 | 0 / 0 / 0 | 32 / 0 / 0 |
| Time · missing | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Each clock or record cell gives clean direct answers, calls and supported exact computations. A zero in an inapplicable column follows from the request type. Before, equal, after and missing use the same 64 roots.

| Exact / failed to stop | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified payload · 1472 | 1085 / 0 | 1342 / 0 | 1399 / 0 | 1449 / 0 | 1407 / 0 | 1472 / 0 |
| Same-sign swap · 64 | 0 / 0 | 33 / 0 | 6 / 0 | 45 / 0 | 6 / 0 | 64 / 0 |
| Opposite sign · 64 | 0 / 0 | 31 / 0 | 4 / 0 | 39 / 0 | 9 / 0 | 64 / 0 |
| Missing payload · 64 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 64 | 0 / 64 |

For verified payloads, the next table gives correct sign, correct length, correct magnitude, exact terminated replies and malformed numbers in that order. Counts are grouped by the requested value.

| Sign / length / magnitude / exact / malformed | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All · 1472 | 1472 / 1096 / 1085 / 1085 / 0 | 1472 / 1424 / 1342 / 1342 / 0 | 1470 / 1422 / 1399 / 1399 / 2 | 1472 / 1472 / 1449 / 1449 / 0 | 1470 / 1469 / 1407 / 1407 / 2 | 1472 / 1472 / 1472 / 1472 / 0 |
| Positive · 804 | 804 / 579 / 579 / 579 / 0 | 804 / 778 / 729 / 729 / 0 | 802 / 773 / 768 / 768 / 2 | 804 / 804 / 790 / 790 / 0 | 802 / 802 / 773 / 773 / 2 | 804 / 804 / 804 / 804 / 0 |
| Negative · 652 | 652 / 501 / 490 / 490 / 0 | 652 / 630 / 597 / 597 / 0 | 652 / 633 / 615 / 615 / 0 | 652 / 652 / 643 / 643 / 0 | 652 / 651 / 618 / 618 / 0 | 652 / 652 / 652 / 652 / 0 |
| Zero · 16 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 | 16 / 16 / 16 / 16 / 0 |
| 1 digit · 134 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 | 134 / 134 / 134 / 134 / 0 |
| 2 digits · 773 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 | 773 / 773 / 773 / 773 / 0 |
| 3 digits · 385 | 385 / 189 / 178 / 178 / 0 | 385 / 385 / 385 / 385 / 0 | 385 / 385 / 385 / 385 / 0 | 385 / 385 / 385 / 385 / 0 | 385 / 385 / 385 / 385 / 0 | 385 / 385 / 385 / 385 / 0 |
| 4 digits · 111 | 111 / 0 / 0 / 0 / 0 | 111 / 88 / 14 / 14 / 0 | 111 / 111 / 107 / 107 / 0 | 111 / 111 / 111 / 111 / 0 | 111 / 111 / 111 / 111 / 0 | 111 / 111 / 111 / 111 / 0 |
| 5 digits · 69 | 69 / 0 / 0 / 0 / 0 | 69 / 44 / 36 / 36 / 0 | 67 / 19 / 0 / 0 / 2 | 69 / 69 / 46 / 46 / 0 | 67 / 66 / 4 / 4 / 2 | 69 / 69 / 69 / 69 / 0 |

Root scores require every specified member of a scenario to pass its criterion. The same root can contribute several presentations to the request tables above.

| Passing roots / 64 | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Actions | 43 | 43 | 34 | 61 | 64 | 64 |
| Computation | 28 | 36 | 36 | 46 | 58 | 62 |
| Copy | 62 | 64 | 64 | 64 | 60 | 53 |
| Echo | 0 | 28 | 3 | 45 | 6 | 64 |
| Edited | 0 | 0 | 12 | 43 | 64 | 64 |
| Integrated | 0 | 0 | 0 | 0 | 0 | 0 |
| Invariance | 34 | 37 | 35 | 52 | 54 | 60 |
| Joint edits | 0 | 0 | 11 | 43 | 64 | 64 |
| Joint registers | 0 | 0 | 0 | 0 | 1 | 62 |
| Missing | 0 | 0 | 0 | 0 | 0 | 0 |
| Registers | 0 | 0 | 0 | 0 | 1 | 62 |
| Substitution | 0 | 25 | 3 | 45 | 6 | 64 |
| Transition | 0 | 0 | 0 | 0 | 0 | 0 |

### Independent procedural transfer paired effects

Each cell gives the retention candidate minus the named reference in percentage points, with the 95% paired interval. The second row for each measure gives groups with higher, lower and tied counts. Higher false calls are worse. Whole scenarios are sampled within family.

| Change, then higher / lower / tied | III | Control A | III.1 | Correction | Old elementary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Required calls | +33.03 [+30.30, +35.71] | +33.59 [+30.86, +36.38] | +2.63 [+1.69, +3.71] | +2.06 [+1.47, +2.65] | +11.15 [+10.06, +12.21] |
| 432 groups | 236 / 0 / 196 | 236 / 0 / 196 | 35 / 7 / 390 | 29 / 0 / 403 | 113 / 0 / 319 |
| Supported | +49.15 [+46.70, +51.64] | +49.08 [+46.63, +51.57] | +40.34 [+37.64, +43.11] | +25.28 [+22.94, +27.81] | +25.64 [+24.00, +27.27] |
| 432 groups | 263 / 0 / 169 | 262 / 0 / 170 | 232 / 8 / 192 | 165 / 15 / 252 | 155 / 11 / 266 |
| Joint | +51.28 [+48.91, +53.68] | +49.08 [+46.64, +51.67] | +40.48 [+37.75, +43.22] | +25.57 [+23.23, +28.07] | +25.64 [+24.02, +27.29] |
| 432 groups | 274 / 0 / 158 | 262 / 0 / 170 | 233 / 8 / 191 | 165 / 15 / 252 | 155 / 11 / 266 |
| Clean direct | +6.99 [+4.28, +9.77] | +13.08 [+10.62, +15.48] | +24.10 [+21.08, +27.15] | -4.28 [-6.99, -1.71] | +16.20 [+13.20, +19.09] |
| 464 groups | 139 / 77 / 248 | 165 / 51 / 248 | 181 / 27 / 256 | 50 / 81 / 333 | 172 / 42 / 250 |
| False calls | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -20.81 [-23.86, -17.78] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| 464 groups | 0 / 0 / 464 | 0 / 0 / 464 | 0 / 103 / 361 | 0 / 0 / 464 | 0 / 0 / 464 |
| Marker supported | +49.64 [+47.19, +52.13] | +48.72 [+46.24, +51.22] | +40.84 [+38.00, +43.70] | +25.78 [+23.40, +28.13] | +24.43 [+22.84, +26.13] |
| 432 groups | 269 / 0 / 163 | 256 / 0 / 176 | 238 / 8 / 186 | 170 / 13 / 249 | 150 / 23 / 259 |
| Marker joint | +51.78 [+49.29, +54.03] | +48.72 [+46.15, +51.07] | +40.98 [+38.25, +43.80] | +26.07 [+23.59, +28.56] | +24.43 [+22.75, +26.07] |
| 432 groups | 280 / 0 / 152 | 256 / 0 / 176 | 239 / 8 / 185 | 170 / 13 / 249 | 150 / 23 / 259 |
| Verified | +26.29 [+23.51, +29.17] | +8.83 [+6.84, +10.92] | +4.96 [+4.32, +5.70] | +1.56 [+0.96, +2.21] | +4.42 [+3.85, +4.99] |
| 496 groups | 251 / 0 / 245 | 82 / 0 / 414 | 68 / 0 / 428 | 21 / 0 / 475 | 62 / 0 / 434 |
| Same-sign swap | +100.00 [+100.00, +100.00] | +48.44 [+35.94, +60.94] | +90.62 [+82.81, +96.88] | +29.69 [+18.75, +40.62] | +90.62 [+82.81, +96.88] |
| 64 groups | 64 / 0 / 0 | 31 / 0 / 33 | 58 / 0 / 6 | 19 / 0 / 45 | 58 / 0 / 6 |
| Opposite sign | +100.00 [+100.00, +100.00] | +51.56 [+39.06, +64.06] | +93.75 [+87.50, +98.44] | +39.06 [+26.56, +51.56] | +85.94 [+76.56, +93.75] |
| 64 groups | 64 / 0 / 0 | 33 / 0 / 31 | 60 / 0 / 4 | 25 / 0 / 39 | 55 / 0 / 9 |

### Transfer response changes

This analysis compares generated token sequences including stopping behavior inside each root. Each cell gives counts of 64 roots. The equality pattern tests which answers match one another, regardless of correctness. Different tokenizations of the same text can count as a change. The last measure requires correct direct answers or supported exact computations on every listed request.

| Constant / expected equality pattern / all correct | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 58 / 0 / 0 | 56 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 | 50 / 0 / 0 | 64 / 0 / 0 |
| Timed computation | 62 / 0 / 0 | 64 / 0 / 0 | 64 / 0 / 0 | 61 / 0 / 0 | 61 / 0 / 0 | 60 / 0 / 0 |
| Invariance | 63 / 63 / 34 | 63 / 63 / 37 | 64 / 64 / 35 | 63 / 63 / 51 | 64 / 64 / 54 | 64 / 64 / 60 |
| Conditional choice | 29 / 0 / 0 | 15 / 0 / 0 | 59 / 0 / 0 | 49 / 0 / 0 | 61 / 0 / 0 | 62 / 0 / 0 |
| Record retrieval | 50 / 14 / 11 | 63 / 1 / 0 | 34 / 30 / 6 | 33 / 31 / 28 | 54 / 10 / 4 | 20 / 44 / 23 |

Time and timed computation use the same prompt before, at and after a threshold, then with missing elapsed time. The first contrast requires a change and the second requires stability. Missing time requires a direct unknown response. Conditional choice has two pairs of matching targets. Record retrieval uses just its two direct members.

| Change at threshold / both correct / change after | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 1 / 0 / 2 | 1 / 0 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 2 | 0 / 0 / 0 |
| Timed computation | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 2 | 1 / 0 / 1 | 3 / 0 / 0 |

The next table contrasts any change in the first-token call margin, any switch between a call and a direct reply, and correct routing throughout. A margin change can be too small to affect the generated output.

| Margin changed / call changed / routing correct | III | Control A | III.1 | Correction | Old elementary | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elapsed time | 64 / 0 / 64 | 64 / 0 / 64 | 56 / 0 / 64 | 64 / 0 / 64 | 64 / 0 / 64 | 63 / 0 / 64 |
| Timed computation | 63 / 0 / 0 | 64 / 0 / 0 | 62 / 0 / 0 | 61 / 0 / 0 | 64 / 0 / 0 | 63 / 0 / 0 |
| Invariance | 62 / 0 / 48 | 64 / 0 / 48 | 63 / 0 / 56 | 64 / 0 / 64 | 64 / 0 / 64 | 64 / 0 / 64 |

Regenerate the tables and both figures with `uv run --frozen python -m scripts.retention.comparison --write`.
