# III.1 at 30% exposure

**Keep the revised 40,783 model as the qualified starting point. Preserve 76,369 as the control for a targeted curriculum correction.** The extended model reads numerical returns exceptionally well. It also makes more unnecessary calls and loses many current-record computations. Further unchanged training and promotion to composition are both unwarranted on this evidence.

[Training](EXTENSION_TRAINING.md) · [Full tables and paired intervals](EXTENSION_REVIEW.md) · [Data delivery](DATA.md#elementary-extension-delivery) · [Runtime](PERFORMANCE.md#elementary-extension-on-metal) · [Recovery and replay](OPERATIONS.md#extension-closure-and-replay)

## What changed

The same 79,968,063-parameter model received 131,182,592 more natural targets and 56,944 procedural presentations. The experiment preserved the tokenizer, corpus order, learned clock conditioning, recurrent schedule, writer, selector, signed blend, bounded WASM, learned numerical reader and unrestricted decoding. Muon and AdamW retained their moments, clocks and base rates of 0.0075 and 0.0005. Global clipping stayed at 1. The fixed endpoint was the first whole text batch reaching 30% of 944,656,384 targets. No interim score selected the endpoint.

| Depth-two measure | Revised 40,783 | Extended 76,369 | Change in percentage points [95%] |
| --- | ---: | ---: | ---: |
| Clean direct /1,216 | 747 | 759 | +0.99 [−1.97, +3.85] |
| Unnecessary calls /1,216 | 0 | 24 | +1.97 [+1.06, +3.02] |
| Direct numbers /896 | 651 | 553 | −10.94 [−14.62, −7.25] |
| Supported exact /1,408 | 900 | 843 | −4.05 [−6.02, −2.17] |
| Both direct record answers /64 | 31 | 45 | +21.88 [+4.69, +39.06] |
| Current computations /128 | 90 | 55 | −27.34 [−36.72, −17.19] |
| Register programs /256 | 252 | 256 | +1.56 [0, +3.52] |
| Edited programs /256 | 256 | 256 | 0 [0, 0] |
| Crossed five and six digits /400 | 396 | 400 | +1.00 [0, +2.29] |
| Transfer direct /1,216 | 708 | 756 | +3.95 [+0.98, +6.86] |
| Transfer unnecessary calls /1,216 | 0 | 11 | +0.90 [+0.40, +1.49] |
| Transfer direct numbers /896 | 612 | 555 | −6.36 [−10.16, −2.57] |
| Transfer supported exact /1,408 | 937 | 897 | −2.84 [−3.90, −1.76] |

Each procedural panel uses 768 independent scenarios. Intervals use 2,000 paired draws of whole roots, stratified by family for combined rates. Long arithmetic has 42 contributing magnitude groups. Constant observed differences can give zero-width intervals. These intervals measure uncertainty over cases, with one training trajectory and no multiplicity correction. The numerical retrieval split and error breakdowns are exploratory. The [matched comparison at 40,783](RETENTION_RESULTS.md) remains the evidence for changing the curriculum at equal exposure.

![Paired changes across Standard, focused and transfer panels](../figures/iii-extension-effects.svg)

All 10 native foundation and 14 elementary criteria passed. The model met 12 of 13 companion requirements. False calls failed. Seven of nine previous quantitative targets passed, missing zero false calls and 60 current computations. Both paired lower bounds against the older elementary control remained positive, with unequal additional exposure. Twelve of fifteen safeguards passed. Current sums and transfer failed, and the separate equal-value distinct-address test was unavailable. Three of four extra challenges passed. [All predicates](EXTENSION_REVIEW.md#historical-predicates) retain their original thresholds.

## Which skills survived

**Numerical reading and short programs.** Every available supported Standard execution produced an exact terminated reply. All 1,472 verified payloads, 64 same-sign swaps, 57 sign flips and 264 previously shortened three-digit cases succeeded. The model solved all 896 crossed computations across six widths and all 832 inverted nonzero returns. All 256 two-step register programs and all 256 edits matched their reference instructions. The transfer panel also reached 256/256 on each.

**Missing data requires separate tests.** Missing time improved from 0 to 64/64 on the direct time question in each panel. When the numerical payload was missing, the model failed to stop normally on every one of the 64 cases in each panel. Ordinary direct numerical answers had zero malformed strings on Standard, down from 24, yet wrong signs, widths and digits remained frequent. The 106 malformed required answers, down from 136, all followed declined calls, 80 integrated and 26 reduction requests. There were three required and six direct termination failures overall. [Output positions](EXTENSION_REVIEW.md#numerical-outputs-and-crossed-arithmetic) describe emitted digits. The new review lacks a latent reader-place trace.

**Word order still matters.** Ordinary focused requests had 2,304/2,304 supported exact computations, but complete retrieval-plus-computation pairs dropped from 2,290 to 2,126. Renamed computations rose from 2,195 to 2,205 while complete pairs fell from 1,988 to 1,738. Repeated references retained 192/192 computations. The two held reversed constructions rose from 28 to 123 and 111 to 128 supported exact answers out of 384. Both remain weak. In the latter construction every left address was correct, only 128 right addresses were correct and 128 programs duplicated an address.

## Where the losses arose

**Calls and execution.** Standard lost 85 previously supported exact requests and gained 28. On 69 losses the invoked program produced the wrong value, on 15 the model declined and one was accidental. All 1,048 autonomous calls on required requests ran valid programs. Of 876 exact answers, 843 had support, two matched accidentally and 31 followed a declined call. Forcing all 1,408 dispatches raised supported exact answers to only 851. The model made 24 false calls across 16 of 464 direct roots, including eight binding, six action, eight invariance and two integrated requests. More permissive routing alone would leave most failures in place.

**State retrieval and computation diverged.** The model called and selected the correct opcode on all 64 sums and all 64 differences. Both original literal addresses were used on 45 sums, ignoring the revision. Under transfer the same error occurred on 44. Standard sum accuracy fell from 32 to 6. The revised 40,783 model had used the first and third addresses in both displays every time. This exact habit disappeared, yet the extended model used obsolete values in 52 original and 53 reversed displays. Six original-only and four reversed-only successes yielded **zero** successful sum pairs. Differences correct in both orders fell from 54 to 35, with 19 losses and no gains. On the separate four-question history test, complete answers rose from 8 to 11 roots on development and 3 to 19 on transfer. Correct individual retrieval does not ensure correct state selection in the writer.

**Reductions and integrated time.** The model lost 16 supported reductions. The entire drop of 109 required calls on Standard came from reductions. Only 88/256 were called and none succeeded with support. With dispatch supplied, all 256 stopped writing before the second instruction. Eight executions achieved supported exact agreement with shorter tapes. All 192 integrated time computations were declined. Forced dispatch selected addition on every one, where the task required multiplication and a clock-dependent rate. The two families account for 448 of 565 remaining required failures. The [delivered curriculum](DATA.md#elementary-extension-delivery) practiced two-step registers and both extrema, with no dedicated reduction chains or integrated time-and-program examples. This limits any inference about architectural capacity.

**Clock and conditional selection.** Standard clean direct answers gained 251 and lost 239. The direct time family contributed 96 net gains and integrated missing time another 14, offsetting a net loss of 98 on numerical retrieval. Those 98 comprise losses of 47 on binding, 32 on conditional selection, 27 on actions and 12 on irrelevant-clock controls, offset by gains of 17 on records and three on copying. On both panels the answer was right at equality and after on all 64 roots, wrong before on all 64 and identical across all three present times within each root. No first-token preference crossed the boundary in the Standard contrasts. The median change in the relevant logit margin was zero at equality versus +22.86 for the missing-token margin on clock removal. Earlier [input and projection measurements](RETENTION_PANELS.md#name-instruction-and-clock-interventions) distinguished adjacent times. The learned projection has since changed. The evidence supports availability detection and weak use of present-time differences. It cannot locate the failure in the clock projection, recurrence or answer selection.

On irrelevant-clock controls, complete Standard roots fell from 55 to 47 and invariant outputs from 63 to 57. On conditionals, 63/64 Standard roots emitted a constant reply across four branch questions. All 94 clean responses came from those constant roots. No complete conditional root succeeded on either panel.

## General language and computation cost

On 785,826 bytes from 168 fixed document groups, pooled BPB improved from 1.394702 to 1.380893 (−0.99%). Python improved from 1.255907 to 1.233629 (−1.77%). Six of seven domains improved by byte weight. Encyclopedic text worsened 2.03%. Across equally weighted groups, 94 improved and 74 worsened, with a mean change of −0.00860 BPB [−0.01927, +0.00168]. Python improved on 18/24 groups with mean −0.01085 [−0.03680, +0.02259]. Both intervals include zero. [Per-domain results](EXTENSION_REVIEW.md#natural-text-at-depth-two) show the sensitivity to weighting. Predictive quality is promising. Practical usefulness, repetition, free-form stopping and functional Python remain unverified at this checkpoint.

Text clipping was almost universal, and event clipping affected 78.34% of updates. All nine sampled tensors continued moving. The clock group was active on every event and accounted for a mean 0.00118% of squared gradient norm. That fraction depends on group size and scaling. It cannot establish ineffective learning. The third pass increased median text time by 154 ms over depth two. Official inference used depth two throughout. Matched inference at other depths, holding inputs and weights fixed, would be needed to infer a recurrence benefit. There is no controlled evidence here for changing the optimizer, enlarging the model or changing precision.

## Next decision

The [proposed comparison](MASTER_PLAN.md#next-decision-after-row-449) would change only procedural material, restore the revised 40,783 checkpoint into a separate lineage and reuse this completed run as the equal-exposure reference. The released worker is closed. No new training or stage change has been authorized.
