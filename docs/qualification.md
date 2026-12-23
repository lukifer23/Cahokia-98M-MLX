# Preliminary qualification

## Cahokia IV

[Native qualification](iv/BUILD.md#native-qualification) passed on the real Assembly trajectory, including a process restart and four optimizer clocks. [Public evidence](figures/iv-qualification.json) · [Reproduction](figures/README.md#iv-assembly). Later capability goals are separate from qualification. The remaining observations describe retired models.

## Cahokia II

The actual full model ran all three depth paths and a fixed set of causal and boundary checks, then learned the opening training events with the production optimizer. It retained every step. Its update-17 recovery generation restored exactly on a new PID. First text and fresh event checkpoints followed. [Numeric receipts](figures/ii-opening.json) · [Methods and limitations](research-report.md#cahokia-ii-opening-evidence).

The same full checkpoint restored again after the [first review](progress.md#cahokia-ii-first-review). An initial document backward attempt failed on integer label derivatives. A subsequent 8K attempt exceeded the memory guard. With gradient flow stopped only on the labels and the differentiable delta scan tiled, the Standard [length measurements](long-context.md#measured-backward-cost) reached 16K. These observations leave full optimizer and retrieval qualification outstanding.

### II.1 qualification

The [Metal qualification](figures/ii-qualification-71502.json) ran on the actual 71,502 state with MLX 0.32.5 at `c9da113` (ledger 220). Migration preserved the hash of all unaffected values and all three counters. A repeated migration was rejected. Ordinary last logits on the next 1,024 text positions were identical at all depths. Text and procedural differentiation were finite with nonzero reader, writer and shared gradients. Cached versus full hidden and writer relative RMS errors were at most 0.008154 and 0.001373. Peak allocation was 5.33 GiB. No step was taken in the qualification process.

The prospective audit initially failed at ledger 217 because the independent checker indexed a conditional operand incorrectly. We corrected the checker and repeated the complete audit at 218. The failed charge stands. The worker matched the qualified transformation, saved its first text step at 71,503 and saved the first new event update at 71,508. The latter supervised 43 assistant targets including seven calls, plus 30 fields.

A fresh process at 71,588 verified the full state, matched the 72-document and 32-case exit protocol and left the digest unchanged. Training restored the same digest at text cursor 278,499,328 and fresh cursor 57,248. Standard text step 71,589 received a covering save. Another [fresh comparison](figures/ii-parity-72772.json) at 72,772 also had zero maximum nats-per-target discrepancy. The [training receipts](figures/ii-windows-72772.json) record both rolling rotation and the exact restart chain. These checks establish state continuity and execution, without establishing any gain in numerical interpretation.

#### Two-hour restore and scoring

The final process restored 72,772, saved 72,773, rotated through 76,379 and closed on 76,804. [Checksums and counts](figures/ii-weights-76804.json) cover 114 model and 150 optimizer leaves per state. The final model and optimizer file SHA-256 values are `1ed6c9c9ff6bcd6ebce5ea6845dfba3a5dc5d6fef176235d615ff164e4728951` and `8855d3c5ad9e903d4206f4218c8a4d82db6e86e8a522beb3d0447cc5d5155095`. The [primary review](figures/ii-primary-76804.json) restored both and matched the timed exit with zero maximum discrepancy in nats per target and exact agreement on 32 event observations. Both comparison revisions left the digests unchanged. This qualifies preservation and inspection. The [decision](research-report.md#two-hour-decision) rules out a further window.

One supplementary review failed after computation when the summary expected a missing depth field (ledger 231, 169.302 s). It never completed the unchanged-state check. We excluded that receipt, kept the charge, bound the input and consumed-prefix hashes and reran **both** pins under `3964a2d` (232 and 233). The registered protocols had already completed. Independent generation agreed exactly with their aggregate places and pooled magnitude counts and margins. The [tests](../tests/test_ii_supplement.py) also reconcile the consumed prefix, marker decisions, endpoint identities and the early zero-intersection proof.

### Day-one qualification

The first diagnostic attempt (ledger 195) compared the BF16 forward-only objective with the objective evaluated during differentiation. The discrepancy reproduced at all depths, including 6.87047 versus 6.86284 at Standard on the first 16 development rows. The [revised check](../src/cahokia/eval/ii_recurrence.py) reconstructs both losses independently within their respective execution paths. Both must pass the original 0.0001 tolerance. Ledger 198 contains all terms, counts, errors and raw gradient norms. The training loss function is unchanged.

The first packed reset check failed (201). In an isolated replay (202), replacing the preceding document changed a single position at the first delta block, then 283 suffix positions after subsequent layers. Fast, Standard and Deep relative hidden errors were 0.00430, 0.00499 and 0.00509. The literal sequential reference gave exact isolation. Subtracting two chunk-wide cumulative log decays after reset retained FP32 rounding from the prior document. The [fix](../src/cahokia/model/delta.py) sums only within the same segment after a reset and excludes the incoming gate on the reset token. A separate shape defect affected unequal key and value widths in the carry test. Production uses equal widths.

The [regression suite](../tests/test_delta.py) reproduced both problems before the fix (203) and passed after it (204). It requires exact suffix and final-state equality as well as zero prefix gradients when varying large prior log decays. Repeating the full-model intervention (205) changed zero suffix positions at all depths. The clean [review](figures/ii-periodic.json) in row 206 retained the original exact equality assertion. Across all 114 gradient leaves at 2,053 positions the largest relative error was 0.00716 and the smallest cosine was 0.999974. All six depth and return combinations at prospective cursors 51,680 and 51,696 passed the forward and differentiated objective checks without optimizer steps or changes in tensor digest. These two batches use different examples, so their losses cannot estimate the effect of changing result provenance.

**Rejection and promotion.** That first corrected kernel failed outgoing parity in row 207. Standard BPB shifted from 1.43643654 to 1.43644816 on unchanged weights. Resetting at position zero with empty initial memory was redundant and changed the reduction order on isolated documents. The final version preserves the original empty-state calculation there. A leading marker with a nonempty carry still resets the state. Five delta tests passed in row 208, including the distinction between these cases. Row 209 then reproduced all 32 outgoing event counts and the Standard loss exactly, including each domain. Row 210 repeated the numerical and two-batch checks at all three depths. The largest relative gradient error was 0.00701 and minimum cosine 0.999975. All six event objective decompositions agreed exactly. Both successful reviews confirmed identical model and optimizer digests. No tolerance was relaxed.

This correction affects future packed computation. We cannot reconstruct how much the previous numerical coupling influenced the first day of learning. Preserve those observations under their original source identity. Both the corrected implementation and the sampling change enter at the same optimizer boundary.

## Cahokia I and shared infrastructure

The commands below run the full-size recurrent model on real local FineWeb-Edu tokens. They run at Standard depth with BF16 model computation, FP32 master weights, and FP32 gradient accumulation. Each optimizer pilot starts from the same seeded initialization and corpus cursor.

```sh
uv run cahokia prepare-fineweb --documents 4096
uv run cahokia qualify --recipe hybrid --steps 24 --repeat
uv run cahokia qualify --recipe adamw --steps 24 --repeat
uv run cahokia qualify --recipe hybrid --steps 16
uv run cahokia qualify --recipe adamw --steps 16
```

Run corpus preparation once per artifact directory. Logs are written under `CAHOKIA_HOME/runs/qualification`.

| Pilot at 512 tokens, batch one | Hybrid Muon | AdamW |
| --- | ---: | ---: |
| Repeated-batch loss, first → update 24 | 10.1747 → 0.0001 | 10.1747 → 2.6680 |
| New targets, mean loss over last 4 of 16 updates | 7.9301 | 8.0053 |
| Median synchronized update after first update | 0.604 s | 0.148 s |
| Useful targets per second at those medians | 847 | 3,460 |
| Peak MLX allocation in the fresh-token pilot | 2.64 GiB | 2.54 GiB |

The tiny pilots establish a functioning signal and show that five full-precision orthogonalization steps are expensive at this effective batch. The repeat condition measures memorization. The fresh-token pilot has only 8,192 useful targets per optimizer. It cannot resolve held-out quality or support a recipe freeze. Context and gradient accumulation affect optimizer amortization and will inform the next comparison.

## Fresh-process recovery

```sh
uv run cahokia qualify --recipe hybrid --steps 3 --checkpoint-run resume-example
uv run cahokia qualify --recipe hybrid --steps 2 --checkpoint-run resume-example --resume
```

Each example run needs a new local name. A generation stores the model once, optimizer tensors, completed update ID, exact source cursor, seed, schedule, corpus and tokenizer digests, and code provenance. The checksummed generation is flushed and published before the latest pointer changes. The restore path scans generation names and verifies checksums. Checkpoints are under `CAHOKIA_HOME/checkpoints`.

The first fresh-process comparison detected a resumed warmup rate that was multiplied twice. After capturing the base rates before restore, updates 4 and 5 matched uninterrupted cursor, depth, loss, and gradient norm. All 110 model tensors and 142 optimizer tensors matched uninterrupted execution bit for bit by name, shape, and dtype. Full hybrid generations were about 0.774 GiB and the verified writes took about 1.1–1.4 seconds under these local conditions. A disposable recovery test also restored the older verified generation when the newer optimizer file was truncated, the pointer was stale, and an interrupted staging directory was present.

## Initial context measurements

Three-step hybrid Muon completed native Metal backward and full optimizer updates at 2,048 tokens. After the first update, the two 2,048-token updates took 0.824 and 0.815 seconds, with 2.90 GiB peak MLX allocation. At 1,024 tokens with four microbatches per update, the median synchronized time after the first update was about 1.30 seconds for 4,096 useful targets, or about 3,160 targets per second. Peak MLX allocation was 3.01 GiB. These are short compute checks. Sustained throughput, useful long context, and the final token forecast remain open.

## Managed qualification

```sh
uv run cahokia launch-qualification depth-pilot --steps 35 --varying --low-resource
uv run cahokia status depth-pilot
uv run cahokia pause depth-pilot
uv run cahokia resume depth-pilot
uv run cahokia stop depth-pilot
```

Launch starts a detached worker. Status reads the worker lock and heartbeat without loading MLX. A pause request is applied after a synchronized update, with a checkpoint if the run advanced. Resume opens the most recent verified generation in a fresh process and continues to the original update target. Stop closes the run at a completed boundary. The managed worker samples AC and battery state, disk free space, memory pressure, swap growth, and thermal constraints. It limits the MLX cache to 2 GiB and pauses on sustained distress. The low-resource setting uses a 512-token context and accumulation one.

The verified 35-update run paused at update 5, released its lock, resumed from that update, and finished with 24 Standard, 6 Fast, and 5 Deep updates. Its deterministic schedule starts with ten Standard updates, then cycles in blocks of 3 Fast, 3 Deep, and 14 Standard. Qualification and production training budgets are separate.

## Matched optimizer pilots with a reserved language split

The pilots used the first 12 reserved educational documents, totaling 21,428 targets and 86,256 original UTF-8 bytes. Before training, held-out loss was 3.6618 bits per byte. Both optimizers used 1,024-token microbatches, accumulation four, identical initial weights and a shared depth schedule. Timing covers synchronized optimizer updates, including the first update and shape changes. Validation and startup are counted separately in the campaign ledger.

| Comparison | Hybrid Muon, three steps | AdamW |
| --- | ---: | ---: |
| 122,880 targets, update seconds | 46.33 | 30.44 |
| Held-out bits per byte at 122,880 targets | 2.7370 | 2.8575 |
| Approximately 30 synchronized update seconds, targets | 94,208 | 118,784 |
| Held-out bits per byte at approximately 30 update seconds | 2.7754 | 2.8626 |

The comparisons favor hybrid Muon on this small educational split and starting recipe. They establish neither a durable capability advantage nor a final recipe. Longer matched trials on the campaign mixture and a reserved capability panel are still required. These four comparisons preceded the consistent 2 GiB allocator-cache cap for foreground qualification.

The independent `cahokia score-record RESPONSE GOLD` command reports format, extracted facts, evidence, missing data, arithmetic, rule application, decision, and exact correctness. It rejects duplicate keys, duplicate citations, and text outside the structured answer. Keep the gold file in local reserved evaluation storage.

## Equal-token microbatch comparison

Use a released compute slot to compare shape and accumulation at the same 4,096 useful targets per update. Both commands use the same seed, source cursor, context, optimizer, and depth schedule. Run sequentially.

```sh
uv run cahokia qualify --mixture --steps 30 --varying --context 1024 --batch-size 1 --accumulation 4 --ns-steps 3 --eval-documents 12
uv run cahokia qualify --mixture --steps 30 --varying --context 1024 --batch-size 2 --accumulation 2 --ns-steps 3 --eval-documents 12
```

The sequence and shifted labels are identical across shapes. The grouped form changes Metal's parallel work and FP32 accumulation order. Compare cold setup, complete synchronized updates, per-depth timing, held-out bits per byte, peak allocation, and resource pressure. The per-update profile now records the forward/backward and accumulation slice, norm calculation, optimizer application, and input time. This measurement uses synchronization already needed for accumulation, clipping, and safe publication.

The currently running process predates the new timers. In a recent mixed-depth sample, about 0.44 ms of input time per update compared with roughly 1.32 s of synchronized compute. Peak MLX allocation was about 3.16 GiB. These figures motivate testing a wider microbatch and measuring optimizer cost before investing in data prefetch or a custom Metal kernel. A wider microbatch remains a candidate until measured.

For a measured broad-run improvement, `cahokia resume RUN --batch-size 2` can regroup a released worker's existing independent sequences. It keeps context, total targets per update, corpus order, depth schedule, weights, and optimizer state fixed. The restore gate verifies the old and new effective target counts match. Floating-point accumulation can differ across groupings, so compare measured quality and throughput before changing the production run.

## Performance options with the broad recipe held fixed

In the matched updates 2,971–3,170, forward/backward consumed 74.7% of synchronized update time, the optimizer 23.4%, and norm calculation the remainder. Median input assembly was 0.585 ms per update. Broad microbatch two had already raised peak allocation for under 1% more throughput. A previous coarse device-utilization sample peaked near saturation, so a useful investigation needs to distinguish bandwidth, dispatch overhead, and arithmetic throughput.

1. The performance pause captured one warm Standard update. Inspect the capture at a released profiling slot. Inspect attention, the Q/K/V and SwiGLU projections, the tied vocabulary projection, and the waits at microbatch boundaries. Use a toolchain trace to choose a candidate and untraced updates to time it. [Apple GPU visual timeline](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-a-visual-timeline)
2. If projection dispatch or repeated activation reads dominate, prototype packing Q/K/V or the paired SwiGLU input projections into a wider multiplication. Preserve the logical matrices, the checkpoint layout, and their independent Muon updates. Include packing and slicing in the end-to-end measurement.
3. If the vocabulary projection and loss are a major bandwidth cost, profile the tied weight gradients as well as forward loss. The BF16 logit tensor alone is 32 MiB per 1K example and 256 MiB per 8K example. Apple’s Cut Cross-Entropy demonstrates streaming the logits in a different backend. The benefit, backward support, and implementation cost on this exact MLX geometry need measurement. [Apple CCE source and paper](https://github.com/apple-aiml-research/ml-cross-entropy)
4. Consider compiling more of the full optimizer-boundary step if the trace shows material graph or wait overhead. Preserve the four independent microbatches, their gradient accumulation, and the loss, clipping, and nonfinite checks. Validate peak allocation and full update time. [MLX training graph compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html)

Halving the optimizer slice would give about 13% higher total throughput at the measured fractions. Reducing forward/backward time by 20% would give about 18% higher throughput. These are arithmetic scenarios. At 2,980 targets/s, a sustained 10% increase would add about 92M targets over an 86-hour broad allocation. The 15-target-per-parameter stretch with 40M continuation targets would require about 4,597 broad targets/s, roughly 54% above 2,980.

The initial candidate test used a disposable checkpoint. Use matching starting weights and optimizer moments, corpus positions, depths, effective batch, learning rates, and fixed holdout. Verify numerical agreement and break-even time before adopting any change. The current broad worker and six-hour review stay on their original recipe and evaluator revisions.

### Warm checkpoint replay

Run these commands during a released compute slot. The profiler replays the real schedule, cursor, weights, and moments in memory. It writes no training checkpoints. Its first 20 updates warm the shapes, and the next full 20 updates are the timing sample.

```sh
uv run python scripts/profile-broad.py CHECKPOINT_GENERATION
MTL_CAPTURE_ENABLED=1 uv run python scripts/profile-broad.py CHECKPOINT_GENERATION --depth 2 --trace broad-standard
```

The second form adds a single warm Metal capture after the timing sample. The trace stays under the local campaign directory and its timing is excluded from the summary. The Mac currently has Command Line Tools and MLX's capture API. The installed command-line debugger also opens saved GPU traces. [MLX Metal capture](https://ml-explore.github.io/mlx/build/html/dev/metal_debugger.html)

A disposable replay can also test packed SwiGLU inputs. This replaces the two input projections of the feed-forward block with one wider multiplication and slices the result before the SwiGLU operation. The two original parameters and their Muon moments keep their normal names and shapes. The packed array is transient, so its materialization is included in timing. A small CPU check matched the loss and gradients of both input weights and the activation. The matched full-model Metal result follows below.

```sh
uv run python scripts/profile-broad.py CHECKPOINT_GENERATION --projection-mode reference
uv run python scripts/profile-broad.py CHECKPOINT_GENERATION --projection-mode packed-swiglu
```

Use the same checkpoint and verified corpus prefix for both commands. The receipts identify each update's data cursor, depth, learning rate fraction, loss, global gradient norm, and elapsed time. Run the pair sequentially in a released compute slot. The packed path is opt-in for the disposable replay.

Save both replay outputs and run `uv run python scripts/compare-profiles.py REFERENCE.json PACKED.json`. It requires matched checkpoint and corpus digests, shape, tokenizer, MLX version, and update-by-update cursor, depth, and learning-rate fraction. Both runs also score the same Standard-depth holdout after their measured 40-update replay. The comparison reports end-to-end and per-depth throughput, loss and gradient-norm changes, held-out bits-per-byte change, and peak allocation.

### Packed SwiGLU result at update 4,767

Both arms replayed the same checkpoint, token IDs, scheduled depths, effective batch, learning rate fractions, and optimizer moments. Each took 20 warmup updates and then timed one complete 20-update cycle. The Standard holdout scores compare the two disposable states after update 4,807. The production restart check scored the original pinned state at update 4,767.

| Measurement | Reference | Packed SwiGLU |
| --- | ---: | ---: |
| Warm-cycle useful targets/s | 3,143 | 3,069 |
| Fast useful targets/s | 3,485 | 3,333 |
| Standard useful targets/s | 3,141 | 3,095 |
| Deep useful targets/s | 2,869 | 2,741 |
| Peak MLX GiB | 3.932 | 3.995 |
| Standard held-out bits/byte | 1.667139 | 1.667154 |

Packing reduced throughput by 2.36% in this matched replay. Maximum differences were 0.000645 nats per target in training loss and 0.001371 in global gradient norm. The overnight run retains the reference projections.

### Inspecting the saved Metal trace

The local machine provides Apple's `gpudebug` command even though `xctrace` is unavailable. The saved warm Standard-depth trace can be inspected locally during a released GPU slot. Apple's debugger replays on the local GPU by default, so opening this trace belongs outside the live training session. [Apple command-line Metal debugger](https://developer.apple.com/documentation/xcode/debugging-with-interactive-command-line-tools)

During an attended pause, open the trace with `gpudebug -t LOCAL_CAPTURE.gputrace`. Check `profile list` for embedded counters; `profile run --exec overlapping` can collect them on a supported device. Inspect `performance/timeline` and compare kernel cost with the untraced replay timings. End the replay with `exit --terminate` before resuming training. The capture contains local Metal buffers and stays outside the public repository. Kernel timings have yet to be recovered from it.

## Next isolated performance checks

Inspect the existing private Metal capture during a released compute slot before selecting the broad candidate. The matched replay will test one candidate in reference, candidate, candidate, reference order. Choose two-microbatch gradient evaluation only if the trace shows material synchronization gaps. Choose FFN-only FP32 Gram Newton–Schulz only if rectangular Muon products dominate the measured avoidable cost. Keep the reference unless parity, fresh-process resume, and repeated end-to-end timings justify adoption.

The isolated SFT projection benchmark uses a staged 8K assisted example, the real shifted assistant mask, and a verified checkpoint. It compares dense and target-gathered projections under the same tied weights, including the gradient contribution of both embedding uses. The benchmark awaits the staged v3 corpus and a released Metal slot.

## Matched clipping diagnostic

`uv run --frozen python scripts/probe-clipping.py` in a released slot recomputes the first applied step after the day-one and 86,267 pins, plus the 88,601 generation while retained. These are diagnostic replays only. Require the recorded loss and norm within 1e-6 and compare the independent clipped calculation to the production step before interpreting any counterfactual. Use the same incoming optimizer moments and gradient for the uncapped arm. Aggregate squared norms over each logical group, including decay in the actual step. An already-uncapped step is a negative control. This measures the immediate effect on parameters. It cannot estimate downstream validation or the effect of changing momentum history.

## II.2 read-only checks

The original [source set](checkpoints.md#ii1-boundary) is unchanged. The starting tree was `a3aea6d`. The [audited runs](figures/ii-readout-76804.json) bind the parent manifest, state, clean evaluator commit, script digest, protocol, private receipt SHA-256, MLX version, tokenizer and completed ledger row. The importer rehashes the full milestone and checks 114 model leaves, 150 optimizer leaves, three counters at 76,804, the historical source and corpus manifests. Successful Metal runs ended with the restored model and optimizer digest unchanged. The maximum reported MLX peak across those runs with allocation records was 3.28 GiB.

**Production cache qualification failed on a new input.** Ledger 241 failed the existing .05 all-position relative norm check. Rows 242–243 localized the error. For the first 128-position example, prefix → marker → tail versus full replay gave .00977 Fast, .11138 Standard and .15633 Deep. The active Standard error was .00505 versus .14146 on masked padding. FP32 alone still failed. On four inputs at all three depths, nine of twelve full replays exceeded the original limit. All active errors stayed below .00642. Across 1,830 checked teacher-forced answer positions in the novel conditions, the maximum relative hidden error was .01602 or less. **Eleven argmaxes disagreed**. Native greedy decoding remains the endpoint and cache parity is imperfect. Future-token changes left marker states and writer scores invariant on the causal probe. Packed resets isolated the new segment.

For the first row, direct replay of the captured block 5 projections and gates reproduced the original carry. The 32-wide FP32 solve differed from literal sequential carry by .45463. Width 16 gave 1.21 × 10⁻⁶ and width 8 gave 7.68 × 10⁻⁷. The exact nilpotent polynomial for the triangular inverse can accumulate and cancel large powers under repeated, nearly aligned writes. The [FLA implementation](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/solve_tril.py) uses smaller diagonal solves and block combination. We tested the existing MLX recurrence with smaller solves. No Triton dependency or new kernel.

Ledger 252 differentiated a fixed linear sum with respect to keys and values. Including padding and terminal carry gave relative gradient errors .0655 and .1818 at 32, .00000229 and .00000302 at 16. On the active prefix alone all errors were below 6 × 10⁻⁷. Future gradients were zero. In the separate [end-to-end repair replay](../src/cahokia/eval/ii_message.py) we split only the delta mixer into spans of at most sixteen real tokens, retaining the original block and carry. All twelve full rows then met the unchanged threshold, maximum .00723. Splitting a block changes dispatch and rounding. This is an offline repair demonstration, insufficient to qualify a production tile change. Recheck the full differentiable model on varied repeated and ordinary sequences, resets and cache splits, with timing, before promoting a separately authenticated fix. There is no evidence here that masked positions caused the answer deficit or that existing checkpoints are corrupt.

**Measurement correction.** The new local probability calculation in 244 accidentally normalized across answer time and vocabulary together. Its outputs failed the per-sequence negative-log-probability identity. We withdrew the observation, explicitly normalized across vocabulary, checked each score against FP32 cross-entropy and rescored the entire unchanged panel in 248. The aggregate importer rejects the old probabilities and swapped session roles. The older II.1 primary panel used independent metrics. Diagnostic failures including preparation, initial export validation and plotting are charged in place. Ledger rows 245, 264, 254 and 255 cover component gradients, candidate differentiation, clock propagation and the exploratory sign test.

The first candidate in 253 was rejected for a conditional clock shortcut. On revised candidate batch 79, 42 assistant and 14 field labels produced combined losses 2.826 / 2.820 / 2.822 and total norms 19.86 / 19.69 / 19.74 across depths. Reader and writer gradients were finite and nonzero. Context and writer scores were invariant across neutral values, and integrated tensors exactly matched ordinary packing. This test differentiates the actual objective without taking any step. It does not qualify training, a fresh successor restart or an optimized materializer. The [test suite](../tests/test_ii_readout.py) also checks exclusions, arbitrary index replay, operation failure states, signed limits, accounting and the recorded negative controls.

The final check (ledger 266) passed 84 applicable tests and fully rehashed all four II milestones and both rolling generations. The retained rolling 76,804 matched the milestone manifest. The training source and 26 bound files remained intact. Across rows 236–266, six unsuccessful sessions consumed 9.195 s, included in the 481.991 s total. Completed but withdrawn or superseded measurements remain charged too.

### Authorized II.2 numerical qualification

Use the retained II.1 model in one process. Reproduce all nine full-row disagreements at width 32, require every 16-key full/cached error below .05 at all depths, and keep the existing causality and reset assertions. Require state and tail-inclusive derivative errors below 1e−5 on the captured repeated-key probe. Compare the actual 114-leaf backward pass with literal recurrence using the existing .05 relative, .998 cosine and .01 loss bounds. Check late single-token cache positions, unmasked repetition and irregular resets. Alternate the two compiled backward paths after warmup. Investigate projected matched step overhead above 5% and reject sustained regression above 10%. Recheck the candidate hash, GPU peak and digest before and after. Rescore the parent with the qualified solver before any applied update. These checks and the parent review use the remaining diagnostic ceiling. The separately authorized post-review ceiling is 600 s.

### II.2 solver and restart

[Measured evidence](figures/ii-serialization.json) lives in `repair`, `controls`, `training` and `outputs`. Ledger 267 failed the .01 Fast objective-difference limit. The global reference switch also changes fused attention to explicit FP32. We retained that failure and its comparator instead of increasing the tolerance. At Fast, explicit attention and literal delta gave 2.964169 versus 2.953057 with fused attention and a 16-key solve. For a delta-only test we fixed fused attention on both sides, obtaining 2.958813 versus 2.953057. The all-explicit comparison still exceeds .01 and cannot certify equivalence to every reference kernel.

Ledger 268 at `5f7dc0d` checked all 114 leaves on real model inputs. Fast, Standard and Deep relative gradient errors against the one-key recurrence were .00379, .00644 and .00439 with cosines above .99997. Absolute loss differences were below .006. Tail-inclusive key and value derivative errors fell from .06551 and .18181 at 32 to .00000229 and .00000302 at 16. Repeated inputs, irregular resets, a late sliding-window split, causal marker checks and the real serialization objective passed. Nine of twelve full replays failed at 32 keys, zero at 16. Matched compiled forward/backward ratios were 1.0699 for text and 1.0127 for events. The [actual window](research-report.md#design-and-execution) stayed below the matched update thresholds.

The [managed restart](checkpoints.md#ii2-screen-boundary) passed. Both retained states and the endpoint pin were verified independently. Read-only scoring at release reproduced outgoing language results and original event counts. All 12 complete cache rows passed at both pins, with worst relative hidden error .00715 before and .00665 after. On 314 primary answer positions, cached versus full top-token differences were 2 before and 0 after, despite both paths meeting the numerical bound. The conclusion concerns this panel and hardware. It does not certify arbitrary sequence lengths or bitwise equivalence.

Final verification in ledger 284 independently authenticated all five II pins at 532, 64,622, 71,502, 76,804 and 77,604. The final model file shares the rolling inode. The 89 selected tests passed, including authenticated historical restores, schedule order, invalid cursors, latency stop behavior, replay, bootstrap pairing, altered denominators and the actual private review hashes. This was a targeted suite. The full-size Metal work is recorded separately above.

### II.3 read-only qualification

A separate 600-second cap covered all charged rows under `ii23-diagnostic`, including errors, from ledger 285. The [receipt table](figures/ii23-audit.json) lists the successful scientific inputs. The old II.2 budgets confer no authority.

- 285 and 293 replayed exposure. 286–287 recorded actual controls. 289–290 recovered production sequence probabilities within the original 1e−6 and reproduced cached responses. Relative hidden differences between full and incremental execution over 1,884 positions per pin peaked at .01402 (parent) and .00864 (endpoint) against the .05 bound. Reprojecting the concatenated cached states changed six and eight argmax decisions respectively. Do not assume bitwise cache parity.
- 291–292 reproduced autonomous transfer labels, tested semantic perturbations and checked unchanged first-marker probabilities. 296 verified all 24,576 unregistered individual executions. 298–299 reproduced the complete gradient restricted to numerical columns bit for bit at each depth. Differentiating paired losses over these columns without the other weights is technically possible. The candidate loss gradients were sometimes opposed at the endpoint (one example batch per depth, CE vs paired cosine −.117, +.591 and −.466). Depth and batch differ together.
- 301–302 checked the reader view exactly against ordinary inference and separately against native autodiff through the payload. Inference and differentiable execution differed on 42/96 endpoint divergence margins (maximum .125 nats), with no change of margin sign class. We did not establish the precise kernel responsible. Treat local derivatives as approximations, especially under BF16 rounding.
- 303–304 exercised the isolated late adapter on 12 batches per pin, across all three depths. Zero output projection preserved the original hidden state and loss exactly. Initial output gradients were finite and nonzero. The first projection has zero gradient at entry by construction. A nonzero direction taken from the actual embedding tested gating and single-position versus full adapter output. These checks cover the adapter with identical incoming states. A full trained cached deployment remains unqualified. Both model and optimizer digests matched before and after every successful model diagnostic.
- Four failed ledger attempts remain charged. 288 exposed a shape-dependent probability difference from projecting sliced states. Full projection followed by slicing restored parity. 297 used the wrong MLX module closure signature. 300 compared traced and ordinary inference indiscriminately. 305 detected an added derived zero indicator in the second audit. Reconstructing it from the first sign counts made the tables identical. A dirty-tree refusal occurred before compute admission. No failed measurement entered a result numerator.
- 307 passed 95 selected tests. 308 reproduced the full public aggregate and independently recovered every source BPB and regression count from private rows. These checks do not authorize updates, migration, window D or a new model.

Ledger 309 authenticated all five pins and both rolling generations again, including three optimizer counters and all 114 model and 150 optimizer leaves in each. The latest rolling model and optimizer share inodes with the endpoint. All 74 registered files in 24 parts matched their hashes. The ordered manifest-list fingerprint is `695ac84c002423ceef235998118d2ec44c7e9e40741be8b499a17fd4e5c94614` (canonical JSON). The closed diagnostic cost through 309 was 281.561 s, including 14.419 s of failed ledger attempts.

### II.3 screen verification

Operator approval covered one adapter-only screen and a separate 600-second assessment including qualification, checks and failures. [Source 2bc8266](https://github.com/lukifer23/Cahokia-98M-MLX/commit/2bc826673753ba6b99874c0c3d2dd5724cefd851) used native MLX on the existing M3 Pro. No original optimizer was stepped. [Evidence](figures/ii23-screen.json) records both input states, the plan digest, execution timestamps via the ledger identities, checkpoint manifests and the calibrated evaluator fingerprint.

| Ledger | Work | Charged seconds |
|---|---|---:|
| 310–311 | Initial tests, generator, overlap, differentiation, causal and cache checks | 19.837 |
| 312–313 | Step 1 and fresh-process steps 2–512, including high-water checks and saves | 100.053 |
| 314 | Restored, pinned primary review | 176.223 |
| 315 | Autonomous depth, wording, ablation and fit checks | 60.813 |
| 316–321 | First export, prefix study, aggregate revisions, tests and final private integrity checks | 20.634 |

The training ceiling was 600 seconds or 512 updates. The step cap closed it. Evaluation totaled 277.507 seconds independently. All rows closed successfully. Both clocks include initialization within the ledger session. Remaining time confers no access.

Initial zero residual preserved the original loss at every depth. Only the outgoing map received a gradient initially. Unavailable returns left every tested state unchanged. Before and after training, the causal checks preserved writer tensors and all inactive positions exactly under like shapes. Twelve BF16 cache comparisons per check covered three depths and four marker positions. At step 512 the maximum full-sequence relative RMS was .00715 or less against the .05 bound. In the separate primary answer check, maximum relative error was .01424 over 314 positions with zero argmax disagreements, compared with two at the parent. This does not guarantee exact equality under arbitrary kernel shapes.

The measured mean step time was 156.23 ms including periodic saves. The slowest matched 32-step block after warmup was 0.54% above the reference. Across 18 saves, writes took .093 s. The screen delivered 81.88 presentations and 268.16 answer labels per charged second. The first and last 32-batch mean CE values were 3.193 and 2.258, with mean contrast loss 1.062 and .372. Global norm exceeded one on 138/512 steps. Median norm was .790. Only the two new maps participated in clipping. Training peak was 1.63 GiB, minimum sampled free-memory percentage 67, swap 312.88 MiB and no thermal warning. These costs are specific to frozen-forward, adapter-only differentiation.

The final 102-test selection passed. The [paired exporter](../scripts/ii23-report.py) reproduced the public bytes. Reusing either training admission and presenting an incorrect approval were rejected. Full-generation checks verified all five broad II pins, broad rolls 76,810 and 77,604, adapter rolls 480 and 512 and final hard links. The [scientific decision](research-report.md#ii3-readout-screen) remains a no-go despite these operational checks.

### II.3b admission

**Closed after ledger 331.** The operator authorized the [matched protocol](evaluation.md#ii3b-matched-serialization) once at `dcf616f9c5edcec7edacbaa8d10f17e6f861a99d` from ledger origin 321. The single exception allowed one BPE control and one digit candidate sequentially with one frozen backbone. Both completed mechanical checks. Both [failed reader and integration qualification](research-report.md#ii3b-results). No candidate-only fallback, retry or extra use of the remaining seconds is authorized.

| Task | Ledger rows | Charged seconds |
|---|---|---:|
| Prepare and freeze the paired prefix | 322 | 18.450 |
| A and B preflight | 323, 324 | 10.484 + 10.328 |
| A proof, fresh-process continuation, assessment | 325–327 | 3.424 + 82.573 + 268.904 |
| B proof, fresh-process continuation, assessment | 328–330 | 3.433 + 82.561 + 290.271 |
| Final aggregate | 331 | 0.385 |

Total 770.813 charged seconds including 171.991 shared training seconds, 813.205 seconds elapsed including gaps. The [export](figures/ii23b-aggregate.json) lists unrounded values. The historical forecasts below preceded measurement.

| Per arm | A · BPE | B · digits |
|---|---:|---:|
| Charged training seconds | 85.997 | 85.994 |
| Qualification and assessment seconds | 279.388 | 300.599 |
| Presentations / charged training second | 95.26 | 95.26 |
| Labels / charged training second | 312.15 | 420.06 |
| Batch time, ms including saves | 153.93 | 153.97 |
| Preparation / forward / objective and backward / optimizer, ms per step | 1.59 / 119.44 / 31.89 / 0.73 | 1.53 / 119.53 / 31.93 / 0.71 |
| Save time summed over steps, ms | 97.0 | 95.1 |

Both arms matched the step-zero state, checked zero-residual identity, exercised full and cached decoding across all depths, verified exact continuation at step one and confirmed unchanged frozen state after review. The largest full-sequence relative cache difference during preflight was 0.00745 against the 0.05 limit. The largest matched slowdown was below 1%. Peak MLX allocation across training and review was under 1.7 GiB. Review memory availability stayed at or above 63%, swap at 312.88 MiB and no thermal warning was recorded. The 72 document and 64 repository losses were identical to their calibrated references. See [checkpoint identities](checkpoints.md#ii3b-isolation).

#### Public checks after close

With MLX imports blocked the receipt test initially failed because the directory sync imported the full training package. The development version syncs the directory descriptor directly, preserving the exclusive-create mode, canonical bytes, newline and file sync. Tests in a temporary directory reject an existing file and a symlink. No campaign receipt changed. Historical private reproduction stays at `dcf616f`.

The CPU selection passed 66 checks with the registered tokenizer and real Wasmtime. With an empty campaign directory the runner reported 62 tests, three skipped, including a class-level skip for the tokenizer. For a focused public check run `python -m unittest tests.test_ii23b_data tests.test_ii23b_admission tests.test_ii23b_report tests.test_ii23_screen.Screen.test_immutable_receipt` with the project environment. See the [release audit](figures/README.md#ii3b-aggregates) for table and plot reproduction. This pass checked recorded evidence without loading the model or repeating device qualification.

#### Historical admission procedure

This records the [runner](../scripts/ii23b.py) and [admission policy](../src/cahokia/runtime/ii23b.py) at experiment time. The original approval is spent.

After authorization only, encode the approved scope and actual clean HEAD with `ii23b.request(mode, ii22.revision())` and publish it once with the existing exclusive-create receipt primitive at the private `ii23b.APPROVAL` path. Pass its exact SHA-256 to [the runner](../scripts/ii23b.py) using `TASK --mode MODE --approval SHA256`, with the existing environment pointed at this checkout's src. Verify the origin and admission before each process. These are separate invocations in the following order.

1. `prepare` authenticates the dependency and realizes the protected private stream. Limit 75 charged seconds.
2. `A-qualify`, `B-qualify` must both pass before either optimizer runs. Verify zero residual, loss and gradient paths, differing future labels, causal masks, unchanged writer, full and cached execution at all depths and historical tensor parity in A.
3. For each arm in order run its `-proof`, `-continue` and `-review` tasks, following [recovery](checkpoints.md#ii3b-isolation). Each arm has 240 shared broad seconds total for proof and continuation and 600 assessment seconds total for qualification and review. Stop at 512, never train through a failed gate. A negative scientific outcome is valid evidence. Lock the protocol across both arms.
4. `report` has 45 seconds. After closure [export](figures/README.md#ii3b-aggregates) includes its own ledger charge. In separately approved candidate-only mode omit all A steps.

Require headroom for the whole selected schedule, including failed attempts, setup, checks and recovery. No retry allowance outside these ceilings. Matched maximum 1,800 charged seconds, candidate-only 960. Based on [II.3](figures/ii23-screen.json) at 100.05 charged training seconds, 0.1562 s/batch and roughly 278 assessment seconds, allow **780–1,120 s** as a planning range for matched work. This assumes 100–140 training and 280–390 assessment seconds per arm plus 20–60 shared. It is unmeasured. Preserve exclusive run and compute locks, 11 GiB MLX guard, pressure and swap checks, power and thermal telemetry, 25 GiB project cap, 2 GiB temporary allowance, 15 GiB system reserve and 256 MiB additional project headroom. Warm up 32 updates. Compare equal-depth 32-step blocks with 33–64 including saves. Investigate >5% slowdown and stop on two consecutive >10% slowdowns.

Reuse the exact [initialization](../src/cahokia/eval/ii23_late.py) and [training objective](../src/cahokia/training/ii23.py). Draw 36 × 128 FP32 down weights from the MLX standard normal with seed 20261213, divide by √6 and zero the 128 × 768 output map. Only these 102,912 weights receive gradients. Use fresh bias-corrected Adam (β₁=.9, β₂=.95, ε=1e−8), learning rate .001 × min(1, step/32) starting at step one, adapter global norm clip 1.0. Add mean active-label full-vocabulary CE and mean first-divergence logistic loss, each with unit coefficient. Marker input predicts answer token one. The last active input predicts turn. Padding, prompt, marker prediction and all program labels have zero weight. Recompute both shifts, offsets and first unequal ID in each arm. The paired causal token prefixes through the decision input must match within that arm.

Before the experiment 58 targeted CPU tests passed with an import guard rejecting MLX. With an empty campaign home, unittest reported 55 tests and three skips (a class can skip before expanding its individual methods). For the focused tests use `python -m unittest tests.test_ii23b_data tests.test_ii23b_admission tests.test_ii23b_report` with the existing environment and this checkout’s src on PYTHONPATH.

Public CPU tests check actual digit mappings where the registered tokenizer is available, real Wasmtime results, pair admission, masks, accounting, state metadata rejection and the published evidence arithmetic. These CPU checks preceded the separately authorized private checks recorded above. The original [training plan](training-plan.md) is authenticated historical input.

The [release checks](../tests/test_ii23b_report.py) additionally cross-foot the paired decisions, label and time totals and reproduced figure against the completed public table. The expanded selection passed 61 tests with MLX imports blocked. With an empty campaign home, unittest ran 58 with three skips and no failures.

## II.3b prefix study · registration

**Scope.** `ii23b-prefix-v1` is a separate retrospective CPU analysis. Baseline release [dcef02d](https://github.com/lukifer23/Cahokia-98M-MLX/commit/dcef02d7575873ccfcb5091601093d1027b43676), experiment `dcf616f`, [closed comparison](figures/ii23b-aggregate.json) SHA-256 `297ad1def5a384c31b82f869415ba75af581d66025c126b59b5b70fa0089a6d0`. Use only the registered tokenizer and the two review receipts bound by that release, ledger 327 and 330. Read the approval and ledger metadata for identity only. No model, new panels, sealed evidence, session or cursor writes. The earlier marginals, errors and decisions are known. Freeze this plan before computing new intersections. No new promotion test.

**Primary paired observation.** For each frozen adapter on the 96 supplied native Standard cases, compare the model's end-turn argmax after the complete correct answer encoded as canonical BPE versus individual digits. The decoded prefix bytes, execution, weights, clock and prompt are fixed. Count digit-only and BPE-only wins, both and neither. Separate spellings that differ in token count from identical spellings. Identical IDs must reproduce scores. A position or sequence-history dependence predicts asymmetric stopping on the changed subset. Report the digit-minus-BPE contrast in each arm and their difference across the full panel, including 2,000 deterministic percentile draws over the same 32 triplets using the registered II.2 seed. This contrast includes possible differences from sequence shape. It cannot identify a particular internal mechanism.

**Failure localization.** On the individual-digit teacher path count first-magnitude hits, all later magnitude IDs correct under gold prefixes, and correct end-turn separately. Cross first hit against exact *generated* suffix after supplying sign where applicable and the first digit. Compare free exact strings to suffix recovery and identify early errors that survive this assistance. No forced token earns credit. Stratify by expected sign, magnitude length and familiar, recomposed or novel exposure. Compare genuine versus swapped payloads against the same original target, including later-token hit rates and suffix corrections and regressions. This is a dependence check. Only exact generation of the alternative with termination counts as following a swap. Repeat on eligible BPE suffixes with separate denominators. Assess whether high first-token ranks or saturation suffice for completion.

**Checks and limits.** Verify aggregate counts, ordered panel and masks implied by the logged label counts. Keep prefix failures, malformed strings, merged-token competition and stopping distinct. Use decoding steps to check whether a pure ASCII reply used fewer tokens than characters. Never recover the alleged greedy path by retokenizing the reply. Localize full versus cached argmax disagreements to affected presentations and test overlap with exact answers. Do not guess unrecorded logit indices or token IDs. Stop on identity or denominator mismatch. Publish only grouped counts, rates, intervals and fingerprints. A later matched-prefix intervention or any new device work requires a separate protocol, budget and explicit decision.
