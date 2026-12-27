# Campaign progress

**[Cahokia IV — Assembly](iv/BUILD.md#current-execution) is paused at the operator’s request.** Row 60 closed at 109,545 updates with no unsaved work. The [latest evidence](iv/REVIEW.md#learning-after-the-repair) covers training only. Leave the worker stopped. The [qualification report](iv/BUILD.md#native-qualification) records the first 512 applications and the selected schedule. Check the private IV ledger and committed head for live progress. [III.3 ended by operator retirement](iii/COMPOSITIONAL.md). All earlier operating instructions are historical.

## Historical record

**December 14, 2026 · [Cahokia III](iii/MASTER_PLAN.md) approved for active development.** The [III progress record](iii/PROGRESS.md) took over as the handoff. I, II, II.1, II.2, II.3 and II.3b are closed. The II.3b position diagnostic is deferred. Preserve the existing ledger, model artifacts and evidence. The operator authorized implementation, bounded engineering checks and publication of verified III engineering increments. No training window was open at that handoff.

**II.3b closed · Neither reader qualified.** [Latest handoff](#ii3b-handoff) · [Results](research-report.md#ii3b-results) · [Preservation](checkpoints.md#ii3b-isolation) · [Public evidence](figures/README.md#ii3b-aggregates) · [Conditional clean start](cahokia-ii.md#clean-start-after-ii3)

**Closed at adapter step 512** · [II.3 handoff](#ii3-handoff) · [Earlier audit](#ii3-audit-handoff) · [II.2 screen handoff](#ii2-screen-handoff) · [II.2 investigation](#ii2-readout-handoff) · [Two-hour handoff](#two-hour-handoff) · [II.1 controlled intervention](#cahokia-ii1-early-intervention) · [Living paper](research-report.md#cahokia-ii1) · [Evidence](figures/README.md#ii1-refinement). Entries before the freeze describe Cahokia I.

## Initial qualification and first broad tranche

| Item | Verified result |
| --- | --- |
| Machine | Apple M3 Pro Mac15,6, 18 GiB unified memory. macOS 27.3 build 26C5056a, Python 3.12.12, MLX 0.32.5, Metal probe passed. |
| Storage | About 203 GiB device free during the first broad tranche. Campaign cap 20 GiB, system reserve 15 GiB. Resource guard checks memory, swap, thermal state, and power. |
| First commit | Local root `b46795fd80f8f4722d58cbc701800525b95e6cda` was pushed and verified on origin. Main has advanced since then. |
| Model | Exactly 97,536,768 distinct trainables. Fast, Standard, and Deep use one, two, and three passes through the tied block pair. Numerical cache tests cover all three. Broad training has applied updates at all three depths. |
| Main run | Three-step hybrid Muon on internal matrices, grouped AdamW on embeddings, gates and norms. BF16 compute, FP32 weights and moments, 1,024-token sequences, 4,096 useful targets per update. Linear warmup for 250 updates, then stable rates and a 3/3/14 Fast/Deep/Standard cycle. |
| Interim sustained rate | At update 963, 3.94M applied targets and about 3,007 useful targets/s across roughly 22 ledger minutes. The synchronized depth rates were about 3.4K Fast, 3.1K Standard, and 2.8K Deep. Peak MLX allocation was 3.16 GiB. |
| Optimizer comparison | At 122,880 matched targets, held-out bits per byte were 2.7370 for hybrid and 2.8575 for AdamW. Update time was 46.33 vs 30.44 seconds. At about 30 synchronized seconds, held-out bits per byte were 2.7754 vs 2.8626. |
| Recovery | The broad update-261 checkpoint occupied 830,728,040 bytes and took 1.23 seconds to write. It restored update 261 and resumed at its exact cursor after appending a tranche. A separate uninterrupted comparison matched 110 model and 142 optimizer tensors bit for bit by name and content. |
| Initial language trajectory | The frozen three-source language panel scored 3.7595 bits per original byte initially and 2.5159 at broad update 261. |
| Longest qualified backward | A complete synchronized hybrid update at 2,048 tokens. The late context stage needs separate 4K and 8K qualification. The implementation has accepted cached short examples at absolute positions above 9K. |
| Forecast | At 3,007 useful targets/s, 86 active broad hours yield approximately 931M targets. Adding a separately qualified 40M context stage would give about 9.96 targets per parameter. This is provisional until the one-hour and six-hour measurements and actual context throughput. |
| Next optimization | Compare batch-one accumulation-four with batch-two accumulation-two at identical target counts, recurrent depths, corpus and optimizer. Timing instrumentation is ready. The running worker began before that instrumentation and continues on its original shape. |

The qualified engineering source was a pilot. The sustained launch used the new broad tokenizer and pinned 70/20/10 three-source mixture. Checkpointed broad training began from the same reproducible initialization. The held-out capability panel is separate from the loss used here. [Training plan](training-plan.md) · [Qualification measurements](qualification.md)

## First scheduled checkpoint review

The worker published update 1,147 after 886 updates since the previous save, and a graceful pause published update 1,157. Both rolling generations fit alongside the named first recovery milestone.

| Measurement | Result |
| --- | --- |
| Training loss | 10.191 nats/target at update 1, 5.615 at update 1,157, and 5.648 over the last 100 updates before the pause |
| Reserved language loss | 3.759 bits/byte at initialization, 2.516 at update 261, 2.191 at update 1,157 |
| Reserved loss at update 1,157 | 1.834 educational, 2.121 encyclopedic, 2.489 code, all in bits per original UTF-8 byte |
| Actual changed weights | All 110 tensors changed between updates 1,147 and 1,157, including all 18 recurrent tensors, the tied embedding, and the final norm |
| Recurrent and gate probe | On one reserved prefix at Standard depth, pass-change RMS was 21.31 and 17.40. Gate saturation across the shared block occurrences ranged from 1.69% to 10.42%. This is a one-prefix diagnostic. |
| Equal-token shape comparison | Batch one with accumulation four gave 3,147 targets/s, 2.5016 held-out bits/byte and 3.16 GiB MLX peak. Batch two with accumulation two gave 3,175 targets/s, 2.5032 bits/byte and 3.92 GiB peak. Each used the same 30 updates on broad data. |
| Main-run decision | Keep batch one. The sub-1% higher observed throughput with batch two does not justify the additional allocation. Median batch-one optimizer time was 0.303 seconds against 0.972 seconds of forward/backward and accumulation. |
| Export | A 187 MiB local standalone BF16 bundle from update 1,157 reloaded in a fresh process and generated eight tokens at each depth. This is an export and cache check of an early base model. |

`cahokia compare-checkpoints BEFORE AFTER` verifies saved tensor changes by name and `cahokia measure-checkpoint GENERATION` scores the fixed language validation split and a reserved activation prefix. The upcoming training logs include recurrent and gate-specific pre-clip gradient norms and the applied clipping scale alongside the global norm.

## Device resource sample

During the resumed broad run, 16 IORegistry device-counter samples over eight seconds showed 98% median GPU utilization and a 96–99% range. This is the whole Apple GPU device. It measures occupancy in a short window and does not attribute work by process. Recent update logs showed about 0.77 GiB active MLX allocation, 3.16 GiB peak, and 2 GiB allocator cache. At the measurement, swap was about 5.54 GiB and declining from the post-review restart. The resource guard saw 64% system memory free and no thermal warning. Run `uv run cahokia gpu-samples` for the non-privileged device sample. [Apple Metal counter terminology](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)

## First active-hour checkpoint

Broad update 2,622 is pinned locally as `first-hour`. The worker applied 10,739,712 targets in 3,604 charged seconds, or 2,980 targets/s including startup, evaluation, and checkpoint I/O. At that rate, the 86-hour broad budget projects about 923M targets. With 40M separately qualified continuation targets, that would be about 9.87 targets per trainable parameter. The registered broad corpus supplies 96.0M targets, so sustaining the projection depends on publishing further tranches.

| Fixed 72-document language holdout | Nats per target | Bits per original byte | Perplexity |
| --- | ---: | ---: | ---: |
| Initialization | 10.175 | 3.759 | 26,245 |
| Broad update 1,157 | 5.930 | 2.191 | 376.2 |
| Broad update 2,490 | 4.908 | 1.813 | 135.3 |
| Broad update 2,622 | 4.898 | 1.810 | 134.0 |

At update 2,622 the source scores were 1.621 bits per byte on educational text, 1.849 on Wikipedia, and 1.798 on code. The informal explanation, correction-extraction, and arithmetic prompts produced zero correct answers out of nine depth/prompt combinations. All nine generations reached the 64-token cap and were repetitive. The prompts and raw responses are recorded locally for repetition at future checkpoints. This is a qualitative baseline for the early base model. The frozen capability holdout was untouched.

Starting from this pin, the sequential context qualification completed 40 real hybrid Muon updates, including four full 8,192-token updates. The median 8K update took 4.35 seconds. The run-wide peak MLX allocation was 7.09 GiB. This qualifies full 8K backward on the tested shapes. Useful 8K context remains unmeasured on the paired capability panel. The broad worker resumed from update 2,622 once the context and packed-inference reviews released the compute slot.

## Complete-cycle performance after the first-hour restart

These windows contain ten complete post-warmup depth cycles each. Every update used 4,096 useful targets at 1,024 context. Timing includes the synchronized update and data assembly, with the initial updates after each resume left in ledger totals and outside these windows.

| Updates | Useful targets/s | Median update | p95 update | Forward/backward share | Optimizer share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,191–1,390 | 3,110 | 1.315 s | 1.447 s | 74.9% | 23.2% |
| 2,411–2,610 | 2,871 | 1.368 s | 1.780 s | 74.8% | 23.4% |
| 2,651–2,850 | 3,081 | 1.299 s | 1.575 s | 75.0% | 23.3% |
| 2,971–3,170 | 3,122 | 1.314 s | 1.442 s | 74.7% | 23.4% |

The slower window affected all three depths while update-time proportions stayed close. Median data assembly stayed between 0.47 and 0.59 ms across the four windows, and process peak MLX allocation stayed at 3.16 GiB. Swap fell from 3,190 to 2,894 MiB during the slow window. These measurements show a temporary slowdown without identifying its cause. Throughput recovered without a recipe or batching change.

| Depth, updates 2,971–3,170 | Targets/s | Median update | p95 update | Clipped updates | Median recurrent grad norm | Median gate grad norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 3,444 | 1.190 s | 1.196 s | 3.3% | 0.079 | 0.0635 |
| Standard | 3,124 | 1.314 s | 1.328 s | 12.9% | 0.107 | 0.0661 |
| Deep | 2,846 | 1.439 s | 1.473 s | 6.7% | 0.128 | 0.0651 |

The forward/backward path is the largest measured cost. The current evidence supports keeping the qualified batch and optimizer while measuring whether the extra depth improves held-out prediction.

The next routine Standard-depth evaluation at update 3,932 used the same 72 validation documents and 260,659 scored targets. It reached 1.6925 bits per original byte and 97.59 perplexity, down from 1.8096 and 133.98 at the first-hour pin. The source losses were 1.5530 educational, 1.7594 encyclopedic, and 1.5995 code in bits per byte. This is a running evaluation point. The paired comparison below uses a separate frozen subset.

## Performance pause and corpus expansion

A requested early pause published and pinned broad update 4,767 at 19,525,632 applied targets. The matched Metal replay gave 3,143 useful targets/s on the reference path and 3,069 on packed SwiGLU, a 2.36% reduction with about 64 MiB higher peak MLX allocation. Standard held-out loss after the replay was 1.667139 and 1.667154 bits/byte respectively. One warm Standard update was captured locally for kernel analysis. On the untraced baseline cycle, forward/backward accounted for about 75% of synchronized update time, the optimizer 23%, and gradient reduction about 2%.

The new corpus tranche published 200,003,509 training IDs after 326 seconds of preparation. It added 140,000,637 educational, 40,000,166 encyclopedic, and 20,002,706 code IDs, with 581 duplicate rejections. Checksums of the original prefix manifests, tokenizer, and validation split remained identical, and the full audit passed. The total corpus is 296,022,867 stored train IDs. The new 8K bucket holds 32,407,552 targets, and the complete 40M continuation schedule now fits the verified windows.

Broad training resumed on the reference implementation. The first resumed update was 4,768 at cursor 19,525,632, Standard depth, with the three-part verified prefix registered. Full-panel Standard scoring before the first update returned 1.62902 bits per byte and 82.19 perplexity on the same 72 documents and 260,659 targets. The scheduled six-hour checkpoint will score the same panels again and resume without repeating the completed corpus append.

### Same-weight depth comparison

| Checkpoint | Fast bits/byte | Standard bits/byte | Deep bits/byte | Standard − Fast | Deep − Standard |
| --- | ---: | ---: | ---: | ---: | ---: |
| 261 | 2.45128 | 2.44932 | 2.45211 | −0.00196 | +0.00278 |
| 2,622 | 1.84550 | 1.82618 | 1.82840 | −0.01932 | +0.00222 |
| 4,767 | 1.66186 | 1.64769 | 1.64860 | −0.01417 | +0.00091 |

At 4,767 the second pass improved all 12 documents, with a paired 95% interval of −0.01587 to −0.01194 bits/byte. Its domain differences were −0.00817 educational, −0.01328 encyclopedic, and −0.02216 code. The third pass had a paired interval of +0.00014 to +0.00213 bits/byte relative to Standard and improved 2 of 12 documents. The Standard path matched the routine evaluator at every measured checkpoint within the declared tolerance, with observed differences of zero. These exploratory intervals describe document variation in a single training run. Answer quality and full-panel depth effects remain open. [Paired figures and data](figures/README.md#first-paired-depth-results)

## Post-append engineering checks

The first post-append rolling generation published at update 5,650, with 23,142,400 applied targets and the three-part corpus prefix. The audited append remains ahead of the worker's cursor. In matched ten-cycle windows before and after the restart, useful throughput was 3,009 and 3,089 targets per second, respectively. Median update time stayed about 1.315 seconds and p95 fell from 1.577 to 1.462 seconds. Both windows used the reference training path.

The research exporter produced identical output twice from a fixed snapshot through update 5,370. It matched five distinct ledger sessions, counted zero replayed targets, and preserved the recorded worker time and the verified resume cursor. The next review is queued for the six-hour pause. It includes a full 72-document paired evaluation, the existing 12-document series, and separate raw-document and chat probes.

## Post-append validation

The first post-append rolling generation published at update 5,650 with 23,142,400 applied targets. The next routine Standard evaluation at update 6,085 used the original 72 documents and 260,659 scored targets. Loss reached 1.56915 bits per byte and 69.89 perplexity, compared with 1.62902 bits per byte and 82.19 perplexity at the update 4,767 restart check. The 200M-ID extension was registered but lay ahead of the training cursor at this evaluation. The same-weight depth review still ends at the pinned update 4,767.

At update 7,443 the same panel returned 1.58173 bits per byte and 72.32 perplexity. Educational and encyclopedic loss improved, and code rose from 1.41901 to 1.51331 bits per byte. Counting exact target positions against the training document indexes shows that code represented 9.76% of targets between updates 4,767 and 6,085, then 10.30% between updates 6,085 and 7,443. The higher loss coincided with a small rise in code exposure. This is one routine validation point, with the training recipe held fixed.

At update 8,799, pooled Standard loss improved slightly to 1.57926 bits per byte and perplexity 71.83. Educational and encyclopedic loss continued to improve. Code rose again, from 1.51331 to 1.54186 bits per byte. Overall code exposure fell to 9.68%. Within Standard updates it increased from 10.12% to 10.61%, and within Fast updates it fell from 12.26% to 6.14%. The shared weights make these exposure comparisons descriptive. The six-hour review is queued to score every code holdout document at both pinned update 4,767 and the new checkpoint under the same evaluator.

At update 10,158 the same holdout scored 1.57485 bits per byte with 70.98 perplexity. Educational and encyclopedic loss improved again. Code rose to 1.57706 bits per byte, about 11% above its best observed point at update 6,085. The training recipe remained fixed.

## Code repository audit

The code holdout has 24 documents from 23 repositories. The largest repository represents 28.0% of its UTF-8 bytes, and the three largest account for 49.2%. The tokenizer and validation hashes match their frozen manifests. Repository membership was resolved using the code index and only the repository-name column of the pinned Parquet files. No held-out repository appeared in the training windows checked through update 8,799. [Data provenance](data.md)

| Updates | Code targets | Repositories | Effective repositories by target share | Three largest target share |
| --- | ---: | ---: | ---: | ---: |
| 4,768–6,085 | 526,741 | 222 | 91.5 | 8.93% |
| 6,086–7,443 | 573,031 | 144 | 46.3 | 18.06% |
| 7,444–8,799 | 537,813 | 175 | 40.4 | 18.29% |
| 8,800–10,158 | 582,988 | 205 | 57.0 | 14.88% |

The effective count is the reciprocal of the sum of squared repository target shares. The latest window had both a higher code share and more even repository coverage than the preceding window, while held-out code loss rose. The scheduled comparison uses the same 24 code documents at both checkpoints and reports pooled and equal-repository changes, plus sensitivity to excluding the largest repository. This tests the concentration of the evaluation change before selecting any data-order intervention.

## Checkpoint-based Python review

The trainer paused at update 10,629, with 43,536,384 applied targets. Full checkpoint restoration verified the model, optimizer, learning-rate and depth schedules, tokenizer, and data cursor. Both the original 23-repository Python holdout and the frozen independent 64-repository panel improved against update 4,767. The reference run resumed at update 10,630 from the verified cursor at Standard depth. The next paired review remains scheduled for six charged broad-training hours. [Decision, measurements, and limitations](research-report.md#python-decision-at-update-10629)

## First routine validation after the checkpoint review

At update 11,980, the same 72-document 1K Standard panel scored 1.50390 bits per byte and 58.58 perplexity. Educational loss reached 1.39704, encyclopedic loss reached 1.58610, and code held at 1.36411 bits per byte, close to the 1.36438 on the verified 10,629 pin. Update 11,980 is a validation observation. Its exact weights were not retained. The full paired review and independent Python follow-up remain scheduled for the six-hour checkpoint.

At update 13,348 the same holdout reached 1.49716 bits per byte and 57.52 perplexity. Python improved from 1.36411 to 1.33408, educational text improved from 1.39704 to 1.38176, and encyclopedic text rose from 1.58610 to 1.59139. The standard validation observation was ten updates after the rolling save at 13,338. The independent Python panel remains queued at the six-hour review.

## Pre-six-hour training and staging audit

At update 14,713 the same Standard panel reached 1.48389 bits per byte and 55.49 perplexity. Educational, encyclopedic, and Python loss improved to 1.37673, 1.57366, and 1.32742 bits per byte. This was a routine observation between checkpoint writes. The independent Python comparison remains tied to the scheduled checkpoint review.

At the audit snapshot, live update 14,795 had applied 60.60M targets. The durable generation at update 14,233 covered 58.30M targets. The run held two rolling generations and four named pins. The corpus indexes account for 42,259,534 educational, 12,088,610 encyclopedic, and 6,043,280 Python targets through update 14,744, within 0.03 percentage points of the configured 70/20/10 mixture.

At about 3,022 useful targets per charged worker second, the registered corpus covered another 21.6 active hours. The 24-hour pause would leave about 3.2 active hours of verified data. Reaching the 48-hour review at that rate requires about 226M additional targets. At 15.14 GiB allocated against the 20 GiB project cap, the live staging dry runs admitted 50M IDs and rejected 80M. Those dry runs preceded the six-hour pin. Recheck staging capacity after pin rotation and before each append. The 86-hour projection was 936M broad targets, conditional on registering roughly 640M additional targets. [Training plan](training-plan.md)

## Six-hour checkpoint and next data gate

Update 15,939 pinned at 65,286,144 applied and durable targets. The worker had used 6 hours and 4 seconds of charged broad time at 3,022 useful targets per second. The registered prefix contained 296,022,867 stored IDs, with 296,022,016 usable at complete update boundaries. It left 230,735,872 usable targets or 21.21 active hours. The worker resumed at update 15,940 with its original optimizer, tokenizer, model, source prefix, and depth schedule. [Six-hour results](research-report.md#six-hour-review-at-update-15939)

The post-pin dry run measured 16,259,567,616 allocated campaign bytes and 199,419,449,344 bytes physically free. The six-hour pin shares its 830,738,432 allocated bytes with the rolling generation until that generation rotates out. Charge those bytes after rotation and provisionally reserve the same footprint for a distinct day-one pin. The staging formula reserves 2 GiB for checkpoint and transient headroom, including the temporary third generation, plus 40 bytes per requested ID. The physical free-space reserve is 15 GiB. A 40M-ID tranche fit at the six-hour snapshot and under the forecast with the six-hour pin rotated out. After a second distinct pin, the conservative per-append ceiling falls to about 35.2M IDs. Recheck the physical dry run before each append and keep every shard named by a recovery prefix.

At the six-hour rate, exhaustion projects to 27.21 charged broad hours. The 24-hour gate starts with about 3.21 hours of verified runway. Preserve at least one hour of runway by treating 26.21 active hours as the latest staging boundary at this rate. To reach the 48-hour gate, stage at least 226.2M additional usable targets. The recent 200M append used 428.1 MB of persistent allocation, peaked at 11.06 GB of absolute campaign allocation in that earlier footprint, and took 326 seconds. Using the more conservative 3 persistent bytes per ID, the post-rotation storage forecast fits 240M IDs as eleven 20M and two 10M appends, with a dry run at each step. These are proposed tranche sizes. The live ceiling controls admission.

The six-hour resume verified the unchanged registered prefix. The original 96,019,358-ID boundary and post-rotation storage were subsequently verified overnight.

## Overnight run through December 7

The worker crossed into the appended 200M-ID tranche at update 23,443. Its cursor moved from 96,018,432 to 96,022,528 targets across that update, and the observer recorded the crossing at 01:07 CST. The first saved generation that included it was update 24,076. After the six-hour pin rotated out of the rolling window, the campaign used 15.92 GiB of the 20 GiB cap and the 40M-ID staging dry run passed.

At the morning snapshot the campaign retained two rolling broad generations and five milestone pins. Training was running at 3,070 useful targets per charged second with 39,602 as its durable update. At that rate the estimated data runway exceeded the 24-hour gate by about 2.8 active hours. The post-rotation result is a capacity check. The next append and restart parity check remain scheduled for the 24-hour gate. [Overnight validation](research-report.md#overnight-routine-validation)

## Morning run through update 50,509

The reference worker reached 206.88M applied targets, or 2.12 per parameter. The latest rolling generation was update 49,729 with 203.69M durable targets. Throughput was 3,081 useful targets per charged broad second. The registered prefix had 89.14M usable targets remaining, or about 8.04 active hours at that rate. The 24-hour review was 5.35 active hours away, leaving 2.69 hours of verified data at the gate. [Morning validation](research-report.md#morning-routine-validation)

## Day-one corpus extension and verified resume

The run paused at update 65,292 with 267,436,032 applied and durable targets. Its charged broad-worker rate was 3,095 targets per second. The existing prefix left 28,585,984 usable targets, or 2.57 active hours. The day-one generation was pinned before staging.

The serial extension added 250,004,956 training IDs in 11 admitted parts. Those parts accepted 174,969,831 educational, 49,992,187 Wikipedia, and 25,042,938 Python IDs. Exact or near-duplicate documents rejected by source were 46, 70, and 857, respectively. The per-part staging receipts recorded 13.1 aggregate minutes and a 16.75 GiB peak measured campaign footprint. The final physical dry run reserved checkpoint space for the day-one pin after rotation and fit the 20 GiB cap. The complete corpus audit verified 546,027,823 stored training IDs and the frozen validation split. The worker registered 546,025,472 usable targets at full update boundaries. At the day-one rate this covers the 48-hour review with about 1.01 active hours of margin.

The outgoing and fresh restored Standard observations at update 65,292 scored the same 72 documents and 260,659 targets at 1K context. Maximum window, document, and pooled differences were 0, 0, and 0 nats per target, within the declared 1e-6 tolerance. The first resumed update was 65,293 at cursor 267,436,032, using Fast depth and the original recipe. Startup verified the complete appended prefix while preserving the original three manifests and tokenizer. [Day-one review](research-report.md#day-one-review-at-update-65292)

### Post-resume check on December 7

The restarted worker reached update 69,933, with 286.45M applied targets and 286.34M durable at update 69,907. Its charged broad-run throughput was 3,098 useful targets per second. The latest Standard check at update 69,476 reached 1.41145 bits per byte and 45.61 perplexity. Python improved from 1.36597 to 1.27387 bits per byte across the last two routine observations. [Updated validation series](figures/README.md)

The worker registered the enlarged corpus on resume and was still consuming the previous prefix. The first new day-one part begins at absolute cursor 296,022,867. About 23.28 active hours of verified data remained, with 22.31 hours until the 48-hour review.

## December 8 shutdown and December 11 recovery

The software updater entered post-logout installation at 01:51:34 CST on December 8. The worker recorded its last update and published a full checkpoint at 01:51:37. The installer reported a successful reboot at 01:52:33. The legacy supervisor recorded a terminal stop for either an operator request or a termination signal. The retained request was a pause for an older attempt. The installer timeline corroborates an OS stop, while the exact signal and sender were absent from the worker record.

On December 11 the checkout was clean at `d1ad1f9`. Remote main at `3588e64` differed only in published documentation and figures. The M3 Pro passed the Metal probe on macOS 27.3 build 26C60 with the locked Python 3.12.12 and MLX/MLX Metal 0.32.5. Both pre-reboot rolling generations, **85,513** and **86,267**, were verified and hardlinked to named pins. Three duplicate immutable qualification tensors were verified before and after hardlinking, releasing 1.14 GiB of counted allocation. The 20 GiB project cap and 2 GiB checkpoint reserve remained in force.

The final complete JSONL update, worker log, status and published generation all reached **86,267**. At that boundary 353,349,632 targets were attempted, uniquely applied and durable. Observed replay cost was **0 updates, 0 targets and 0 update seconds**. The outgoing ledger row closed normally at 27,467.725 seconds. No open row required interruption reconciliation. On the day-one pin, the outgoing evaluator reproduced the earlier Standard observation on the new OS with zero maximum window, maximum document and pooled loss differences. There was no outgoing Standard observation at 86,267.

Managed resume verified the model and optimizer schema, training schedule, tokenizer and all 14 registered corpus manifests. The restored Standard measurement scored 260,659 targets on 72 documents at 3.802132 nats per target. Update **86,268** consumed cursor **353,349,632** at depth 2, learning-rate fraction 1, loss 3.884168, gradient norm 0.956386 and clip scale 1. The run kept 1,024-token context and batch size one with four accumulation steps. At restart the ledger held 31.6359 charged broad hours. The 192,675,840 remaining registered targets covered 17.25 active hours at the historical 3,102.6 targets per charged second, with 16.36 hours to the review.

The corrected tranche report places first application and first covering checkpoint at 1 and 261 for part 0, 3,911 and 4,347 for part 1, 23,443 and 24,076 for part 2, 72,272 and 72,683 for part 3, and 79,841 and 80,067 for part 4. The day-one outgoing and restored events both resolve to the day-one manifest. The restored event at 86,267 resolves to the pre-update manifest.

### First post-update rolling checkpoint

Update **87,168** published the first post-update rolling checkpoint in 1.87 seconds. Its manifest verified 830,729,347 bytes. Since restore the worker applied 3,690,496 fresh targets, bringing attempted, uniquely applied and durable exposure at that save to 357,040,128 targets each. Replay remained at zero.

The last 30 complete pre-shutdown cycles (updates 85,651–86,250) and the first 30 complete post-warmup cycles (updates 86,291–86,890) each contained 600 updates of 4,096 targets. The first 20 updates of the new segment were excluded. Rates are useful targets per synchronized update second.

| Depth | Before | After |
|---|---:|---:|
| All | 3,159.1 | 3,176.3 |
| Fast | 3,491.8 | 3,513.9 |
| Standard | 3,159.3 | 3,178.9 |
| Deep | 2,883.6 | 2,887.6 |

The pre-shutdown window had 75/75 AC samples and the new window had 0/75. These are sequential windows over different training tokens. At the forecast snapshot (update 87,187), the campaign averaged 3,102.5 useful targets per charged broad second. The registered corpus had 188,907,520 usable targets left, covering 16.91 charged hours, with 16.03 hours to the 48-hour review. [Recovery measurements and manifest digests](figures/reboot-recovery.json)

### Pause before transport

At 11:51 a.m. CST on December 11 the managed worker paused at **88,601** and released its lock. Manifest verification covered the model, optimizer and state files. The next token cursor is **362,909,696**. Rolling generations 88,072 and 88,601 and both pre-update pins were present. The post-update segment completed 2,334 updates, applied 9,560,064 fresh targets and charged 3,116.20 seconds. Tranche 5 first contributed at 87,166 and its first covering save was 87,168.

Across nine worker segments, observed attempted, uniquely applied and durable counts all reached 362,909,696 targets. Replay remained zero. Broad time totaled 32.5015 charged hours, averaging 3,101.65 useful targets per charged second. The latest periodic Standard evaluation at 87,625 scored 1.40757 bits per byte and 45.13 perplexity on 260,659 targets. The transport checkpoint has no separate validation measurement.

The verified registered prefix had 183,115,776 usable targets left, or 16.40 charged hours at that rate. The 48-hour review was **15 hours 30 minutes of training** away, leaving about 54 minutes of data margin. Time with the worker paused is outside the broad ledger. [Validation, charged-time and restart throughput charts](figures/README.md)

### Post-transport continuation

The next local attempt after transport completed 732 updates in 987.77 charged seconds. At the subsequent operator pause, update **89,333**, attempted, applied and durable exposure all reached **365,907,968** targets. The ledger recorded 117,993.11 broad seconds (32.7759 hours), averaging 3,101.10 useful targets per charged second. Both rolling manifests verified and the later manifest digest was `d2fb1a9e522eb99ff756c17d4760fdc063b8322ce2c430948383538e2674bc8f`. The operator released the machine for continuation. The restored observation at 88,601 measured 1.43477 BPB, distinct from the earlier periodic point at 87,625. There was no outgoing loss receipt at either operator pause.

Before expansion the worker had 180,117,504 usable targets left. At that rate the 48-, 72- and 86-hour budgets implied about 536M, 804M and 960M cumulative targets. The operator approved retirement of the old 4,767 GPU capture after its pin verified. We kept an inventory of all 4,660 trace entries and retained all checkpoint generations and milestone pins. Project allocation fell from 18,989,719,552 to 15,297,691,648 bytes, including the new inventory. The source pins and [profiling script](../scripts/profile-broad.py) allow a fresh capture. Timing and execution details can vary.

At 7:57 p.m. CST the managed worker restored 89,333 from the verified model and optimizer generation with the unchanged schedule and batch configuration. It registered [24 verified manifests](figures/exposure-89333.json) in ledger session 153 at source `cf793d0`. The first 14 digests matched the checkpoint prefix. The restored Standard event `20261212T015754656598Z-79488-hybrid:before` (UTC minute 01:57, update 89,333) measured 1.41610 BPB and 46.19 perplexity. Educational, Wikipedia and Python measured 1.30746, 1.48532 and 1.30582 BPB. The missing outgoing receipt prevents a parity claim at this specific pause.

Update **89,334** consumed cursor **365,907,968** at Deep depth with learning-rate fraction one, loss 4.032239, gradient norm 1.020789 and clip multiplier .979634. The fresh update confirms continuity on the older prefix. The 10 new parts begin at token offset 546,027,823. They were registered at startup and await first exposure. The next natural checkpoint review is at 48 charged broad hours.

The first post-resume save at **90,218** covered **369,532,928** targets including 885 fresh updates. The receipt records 830,730,067 bytes and 1.973 seconds. An independent rehash of the three members agreed with the complete manifest (SHA-256 `46853eacd609a4dbbc3fcd322e670e2ed25857dc625c46ddddd0394501f85e11`). Its cursor, schedule, ledger identity and 24-part prefix matched the running worker. The previous rolling generation was 89,333. Observed replay was zero.

[Thirty complete cycles](figures/resumed-cycles.csv) after the first 37 updates ran at 3,112.5 synchronized targets/s. Fast, Standard and Deep achieved 3,454, 3,112 and 2,836. Median and p95 latency were 1.315 and 1.449 s, with 244 clipped updates of 600. The correlation between code target count and clip multiplier was −.682. Rebuild with `uv run --frozen python scripts/audit-dynamics.py OUTPUT.csv 89970`. In the first 87 system samples, device-wide GPU utilization was 97–98%, swap remained at 805.75 MiB, and no thermal warnings appeared. The session includes restored validation and startup time in its charged rate.

## Interim review at update 90,668

A managed operator pause after periodic validation at **90,667** (1.42596 BPB, event `20261212T015754656598Z-79488-hybrid:1338`) published the next completed update at **90,668**. After the worker released its lock, we verified and pinned `interim-33h` using hard links. Generation `u000000090668-794fe5fbca644688b981359cc311b82d` took 1.978 s to publish. The complete manifest hash is `19651e22467935cb9e99c05a574c84fa798a6ff4eaa015d89ea505ae5a383367`. Its member hashes are below.

| Member | SHA-256 |
|---|---|
| Model | `d765e55f04052b5442206220290a882f2e5c82dc6c80707cc68fd82f3865689c` |
| Optimizer | `05798a8fe5156fe5269fa49a611b932ba8d7e917961976db7c9b0e8662ada7d7` |
| State | `3a5e185c87886fd9a2feb51a6f34594d7fb39bc558bd5d76ccb9355b033aefab` |

Attempted, applied and durable exposure agreed at 371,376,128 targets. Replay was zero. The next cursor is 371,376,128, with 628,629,504 usable targets remaining. [Ledger segment 153](figures/active-history.csv) charged 1,825.53 seconds for 1,335 updates, including startup, evaluation and two checkpoint writes. This gives 2,995.39 useful targets/s for the segment and 3,099.49 across 33.283 broad hours. The ledger had charged 124,448.09 campaign seconds immediately before the review. The storage check after rotation measured 16,332,996,608 allocated project bytes and admitted a further 2 GiB.

Full-panel Standard matched routine scoring exactly. The largest document discrepancy versus FP32 log-sum-exp minus target logit was 3.05 × 10⁻⁷ nats per target. On one minimum-hash document per source, Deep minus Standard BPB was +.00281 with BF16 and +.00262 with FP32 forward arithmetic using the same rounded weights. The full and subset evaluations used revisions `21dca82` and `0dd69f9`. Their difference affects only the separate bare decision diagnostic and its test. [Paired metadata](figures/paired-language-provenance.json)

After the two panels, a local preflight stopped before the next job. System swap had risen from 797.75 to 2,540.81 MiB. Memory pressure recovered and swap fell to 1,887.25 MiB with no thermal warning. The evaluation loader now uses the training worker's 2 GiB [MLX allocator cache limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_cache_limit.html). This bounds reusable buffers separately from live tensors. We monitored pressure and swap trends with a further 512 MiB growth limit at job boundaries. The sample cannot attribute the system-wide movement to one process.

The [extended checkpoint review](research-report.md#interim-review-at-update-90668) used [1,443.26 charged seconds](figures/interim-cost.json) across 13 evaluation categories. Broad time stayed at 119,818.64 seconds. Training remains operator-paused. We also pinned 90,218 as `interim-control` to preserve both endpoints for replication. Allocated storage rose from 16,338,194,432 to 16,338,198,528 bytes at pinning. Once the two rolling files rotate out, the pins retain about 1.55 GiB more than an unpinned run. Both complete manifests and member hashes verified again after all model evaluations. No averaged weights or optimizer states were saved.

**Accounting correction.** A verification wrapper acquired the compute lock before invoking tests that acquire it themselves. The inner attempt failed as designed. The outer exception rolled back its SQLite finalization, leaving a stale session. The next normal test invocation conservatively charged the existing 15-second interruption allowance. That row remains unchanged. We reproduced the bug in isolated ledgers and now commit the failed outcome before propagating an exception. Recovery also commits if the interruption allowance exhausts the budget. Both regression tests failed before the fix and all 42 tests passed afterward. The closed ledger recorded 125,907.96 active seconds including verification, with 133.03 hours remaining across the campaign. No further broad training or post-training was launched.

## First lineage frozen

December 11, 2026, after the extended review. The operator chose a new initialization and requested shutdown. The managed status of `broad-first` is operator-paused at 90,668 with **371,376,128 durable targets** and zero observed replay. The previous worker PID was absent. The two other managed runs had completed. No run lock or compute lock was held, no active project restart job was found and the ledger had no open session. The 48-hour review did not occur. Keep both rolling generations and their pins in place.

| Accounting at shutdown | Value |
| --- | ---: |
| Broad training | 119,818.64 s (33.283 h) |
| All charged work | 125,907.96 s (34.974 h) |
| Campaign remaining | 478,892.04 s (133.026 h) |
| Stored IDs / usable targets | 1,000,007,423 / 1,000,005,632 |
| Physical campaign allocation / device available | 15.22 GiB / 182.18 GiB |

The [new design](cahokia-ii.md) preserves the first lineage and its remaining ledger. This is a research and documentation decision. No successor training, scheduled restart or deletion accompanied it.

## Cahokia II opening

The operator released a new initialization on December 11, 2026. The worker rechecked the 24-part corpus, segment isolation and marker causality. It trained one full-size model with the hybrid optimizer. The [source and state receipts](figures/ii-opening.json) and [sanitized updates](figures/ii-opening.csv) record the following boundaries.

| Update | Observation |
| ---: | --- |
| 1 | Opening loss 13.469, norm 149.78 before clipping. This loss includes program supervision. |
| 17 | Zero incorrect teacher-forced answer or active program fields after the optimizer step. Saved 833,091,797 bytes. |
| 18 | Fresh process matched every parameter and optimizer leaf by digest. Standard consumed text targets 0–4,095 and saved a complete checkpoint. |
| 26 | First new procedural batch, 51 assistant targets and 54 supervised fields, covered by a new save. |
| 53 | First writer-selected execution batch under a supplied marker. |
| 64 | 181,157 total next-token targets, including repeated opening positions. The 44 natural updates averaged 2,875 targets per synchronized second. |

The [paper](research-report.md#cahokia-ii-opening-evidence) separates this opening from accuracy on unseen tasks. The original model and evidence remain intact.

## Cahokia II first review

December 11, 2026, Central time. Update 532 reached **2,002,944** natural targets (0.0205 per parameter), 1,314 new assistant targets and 782 repeated opening targets. The two closed broad sessions charged 756.644 seconds. The worker released its lock, and we pinned `first-2m`. The [receipts](figures/ii-opening.json) identify all four attempts at read-only evaluation.

| Ledger row | Observation | Charged seconds |
| ---: | --- | ---: |
| 187 | At Fast, Standard and Deep the 72-document scores were 2.455840, 2.455724 and 2.455683 BPB. All three depths terminated every development case, solved one of 32 and called no programs. | 67.262 |
| 188 | The rematerialized objective attempted to differentiate integer labels. Stopped before a gradient measurement. | 2.393 |
| 189 | Excluding label gradients allowed measurement through 8K. Peak allocation reached 13.17 GiB, and the guard stopped the session. | 14.982 |
| 191 | Carrying the FP32 matrix between 1K delta tiles brought the 8K peak to 4.15 GiB and 16K to 5.68 GiB. The final state digest matched. | 24.791 |

**Decision.** Continue the 1K natural and 128-position event streams on the current weights and optimizer. Only 416 fresh examples, including 208 requiring a call, preceded the review. Mean combined event loss declined from 7.020 to 5.256 between the first and last eight fresh batches at the pin. The supplied marker during training leaves autonomous triggering unresolved. Use the [decision rules](evaluation.md#first-pinned-review-and-next-decision) before considering a change.

At 21:46 the managed worker resumed in ledger session 193 from the same update-532 tensor digest. Standard consumed natural positions starting at cursor 2,002,944. The next checkpoint at 533 covered 2,007,040 natural targets, 2,009,136 total, with the fresh event cursor still at 416. It took 2.15 seconds to save. The published update table ends there to keep the snapshot durable. The resumed worker targets **24 cumulative II broad hours**, retaining periodic validation and save cadence. This schedule supersedes the shorter initial review window. No event, clock, tokenizer, optimizer or broad architecture change was made. [Live commands](../README.md#cahokia-ii)

## Cahokia II early continuation

The worker launched from `05309d3` in session 193 and retained the 24-hour schedule. The [first periodic observation](research-report.md#early-cahokia-ii-continuation) at 1,855 shows movement in language and call behavior with no correct program value. At 22:26 Central time, December 11, the worker saved update 2,285 after 8,822,784 text targets and 1,824 fresh examples. Both rolling files and the first review passed independent checksums, optimizer-step and stream-cursor checks. The save took 2.30 seconds. Allocated campaign storage before and after rotation was 18,815,533,056 bytes. There was no operator pause, new data registration or objective change. [State verification](figures/ii-weights-2285.json) · [Timing and development history](figures/ii-periodic.json)

Keep training to the timed exit unless the worker, storage, recovery or data checks fail. At release run the [outgoing parity and diagnostic procedure](evaluation.md#released-checkpoint-diagnostics). The original model remains frozen at 90,668.


At 22:46 Central time the worker saved update **3,168** with 12,263,424 natural targets, 2,512 fresh examples, 12,272,092 total next-token targets and 10,561 program fields including opening repetitions. Snapshot inspection initially overlapped retirement of 1,410. The revised inspector retries on observed directory rotation and still fails on a stable missing member or checksum mismatch. Independent reads agreed on 2,285, 3,168 and the retained first review. [Digest and cursor evidence](figures/ii-weights-3168.json)

The second Standard evaluation was nine updates after that save at **3,177** in ledger row 193, receipt line 2,653. The observed gap from logging the preceding completed step to publishing the evaluation was approximately 22.4 seconds by local file modification times. This includes host overhead. The model obtained four correct values and one exact answer. The predeclared follow-up on the immediate text loss after event updates failed to replicate the initial negative contrast. Continue unchanged to the 24-hour review. [Results and decision](research-report.md#early-cahokia-ii-continuation)

The third periodic Standard evaluation at **4,496** (ledger row 193, line 3,974) reached 1.86547 BPB on the same 72 documents. The [updated table](research-report.md#early-cahokia-ii-continuation) separates call decisions, executable programs, correct values and exact answers. Correct decisions slipped from 24/32 to 23/32 as the model stopped calling unnecessarily but missed nine required prompts. Keep the current recipe through the scheduled review.

The [verified rolling saves](figures/ii-weights-4898.json) at 4,038 and 4,898 bracket that evaluation. The later save took 2.23 seconds and covered 18,993,152 natural targets, 3,904 distinct fresh examples, 19,006,191 total next-token targets and 15,701 supervised fields including opening repetitions. The evaluation belongs to the intermediate update. The rolling saves provide no exact copy of those evaluation weights.

## December 12, 2026 · Cahokia II through update 39,099

The same managed worker continued from the first review on source revision `05309d3`. The [28th periodic Standard evaluation](figures/ii-periodic.json) at 38,545 (ledger row 193, line 38,086) reached 1.49207 BPB and perplexity 56.73. Cahokia I had slightly lower pooled loss at similar text exposure. The [comparison](research-report.md#language-near-150-million-text-targets) and [program results](research-report.md#where-computation-breaks-down) retain intervening regressions, including the termination failure at 28,904.

The [CPU inspection](figures/ii-weights-39099.json) verified the retained 532 pin and rolling saves 38,190 and 39,099. The latter took 2.19 seconds to write. It covers 152,076,288 natural targets, 31,264 fresh procedural examples, 152,175,224 total next-token targets and 117,568 program fields including the opening. All three optimizer counters matched. The next scheduled update is Standard text. The evaluation at 38,545 has no retained generation.

The live report at 12:15 Central showed one active worker, approximately 2,900 total next-token targets per charged second, flat recent swap and a 3.19 GiB peak MLX allocation. Allocated project storage was 17.57 GiB of 25 GiB. The 2 GiB checkpoint allowance fit with the 15 GiB reserve. No replay was observed. Continue unchanged to the 24-hour review and [test program construction and result use separately](evaluation.md#released-checkpoint-diagnostics).

## Cahokia II at 22 hours

On December 12 the [verified rolling generations](figures/ii-weights-58983.json) were 58,080 and 58,983. The latter saved 229,445,632 natural targets, 47,184 fresh events, 229,594,616 total next-token targets and 176,607 supervised program fields in 2.41 seconds. The CPU inspection verified all 114 model and 150 optimizer leaves, the three step counters, the 24 corpus manifests and the retained 532 pin. The worker continued on `05309d3`.

[Periodic observation 43](figures/ii-periodic.json) at update 59,068 (ledger row 193, line 58,647) scored 1.45262 BPB, 2/16 correct program values and 8/32 exact answers. This evaluation was 85 updates after the inspected save. The [new evidence](research-report.md#which-programs-did-the-model-see) links the narrow range of demonstrated programs to a limitation of the original evaluation. The new [matched tasks](evaluation.md#matched-program-transfer) are frozen and verified with the tokenizer and executor. They have no model scores yet.

At 19:37 Central, update 59,329 had reached 230,793,216 natural targets and 47,456 fresh events with zero observed replay. The ledger showed 22.06 II broad hours charged, 30.66 combined broad hours remaining and 110.93 hours left overall. The worker averaged 2,908 total next-token targets and 2,906 natural targets per charged second. The 769.21M remaining usable targets cover the current allocation. The 24-hour projection is 251.08M natural targets.

The project used 17.59 GiB of 25 GiB with 175.98 GiB physically free. The temporary 2 GiB allowance fit with the 15 GiB reserve. MLX peaked at 3.19 GiB. Recent swap was stable at 392.88 MiB. The worker held both locks, with no reported health flags. Keep the active recipe unchanged to the scheduled exit. Check outgoing parity and both pins before deciding on any curriculum change.

## Cahokia II at 24 hours

The December 12 timed exit in ledger row 193 saved **64,622** with 251,392,000 natural targets, 51,680 fresh examples and zero observed replay. We checked both rolling generations and retained the [final state](figures/ii-weights-64622.json) as `broad-24h`. Its digest begins `f88af33fb881`. The previous `first-2m` pin remains available.

On December 13, the [paired review](research-report.md#cahokia-ii-at-24-broad-hours) at evaluator `c2cfa5e` compared both pins. Ledger 198 scored the day-one behavior, 199 scored opening language and behavior, and 200 repeated day-one language and generation. Rows 194 and 200 separately reproduced the outgoing scores. The [qualification log](qualification.md#day-one-qualification) retains the loss-path failure, packed reset failure, first rejected repair and successful verification. Published [receipts](figures/ii-periodic.json) exclude private prompts and document identities.

**Decision.** Continue the same trajectory with corrected document isolation and [mixed procedural training](data.md#mixed-procedural-continuation). No change to the optimizer, parameter count, tokenizer, corpus, context, objective, return schedule or depth distribution. At release the shared broad allocation had 28.71 hours left. The 748,613,632 remaining natural targets covered an estimated 71.49 hours at the day-one charged rate. No corpus extension was required.

**Verified continuation.** Ledger 211 began at 08:26 CST from clean revision `45b294d`. The worker restored the complete model and optimizer digest and all 24 corpus parts. Deep consumed the next 4,096 text targets at cursor 251,392,000. The [new rolling generations](figures/ii-weights-64634.json) cover that first update at 64,623 and the first mixed Standard update at 64,634. The latter consumed event batch 3,230, starting at fresh example 51,680, with 50 assistant targets and 53 fields. It left cursors 251,437,056 and 51,696. Both generations passed CPU checksum, tensor digest and optimizer counter checks. Storage after rotation was 18.37 GiB of 25 GiB, with 175.48 GiB physically free.

The first mixed loss was 8.967 with clipping multiplier 0.0348. It is one update on a changed task distribution. Track stability and false calls alongside the frozen comparisons. The next managed boundary is **48 cumulative II broad hours**, subject to the shared budget and health checks.

## Cahokia II after the first mixed validation

The [CPU replay](figures/ii-exposure-65551.json) verified updates 532, 64,622, 64,634 and 65,551 against the saved tensors and receipts, including both 24-part continuations. The last retained generation at inspection covered 255,004,672 text targets and 52,432 fresh events. Its first 752 mixed examples included 373 required calls and 98 distinct programs. The [movement table](figures/ii-movement-64634.json) preserves the earlier one-step and eleven-step intervals across the first rotation.

At 65,988, ledger 211 recorded [the first periodic validation](research-report.md#first-periodic-observation-after-the-switch). The worker had consumed 1,104 mixed examples through that observation. The history now contains 123 distinct reference programs overall. Record the drop to zero correct values alongside 5/32 exact answers. Check whether it persists across the next observations. There is no paired post-switch estimate yet.

At 08:59 CST on December 13 the same worker was active with no health flags. The campaign had about 108.24 charged hours available, of which 28.18 remained under the shared broad ceiling. About 23.46 more active hours would reach the scheduled II review, leaving roughly 4.72 shared broad hours if uninterrupted. Other stages share the overall cap. Preserve the existing trajectory through that review. No model, optimizer, schedule or sampling changes accompanied this audit.

The [release procedure](evaluation.md#paired-48-hour-review) requires the same clean evaluator on both pins. CPU checks reproduced the historical paired counts from private observations. The new inference controls and richer receipts still require real checkpoint execution under the exclusive lock. The 24-hour numerical reset correction and distribution change share a boundary.

## Cahokia II mechanism audit at 69,205

On December 13 the [verified CPU snapshot](figures/ii-mechanisms-69205.json) covered 269,225,984 natural targets, 55,344 fresh events and 229 mixed batches. All 16 bound source hashes matched the worker at `45b294d`. No change was made to the worker, state, optimizer, objective, curriculum or review cutoff.

| Ledger 211 line | Update | Mixed examples | Standard BPB | Required calls / 16 | False calls / 16 | Correct values | Exact / 32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,372 | 65,988 | 1,104 | 1.43164 | 16 | 12 | 0 | 5 |
| 2,759 | 67,373 | 2,208 | 1.41964 | 14 | 8 | 0 | 7 |
| 4,147 | 68,758 | 3,312 | 1.45709 | 16 | 10 | 1 | 7 |

All calls executed. These three observations reuse the same questions. None establishes transfer to an edited program. The [reader and clock investigation](research-report.md#what-the-numerical-channel-can-distinguish) identifies an availability shortcut, sign-dominated projections and a correction to the interpretation of chain coverage. Commit `afaa47f` freezes the exploratory tools before model scoring. The [new bank](data.md#offline-availability-candidate) remains offline.

At 10:30 CST the worker was advancing in the same session with no health flags and no reported replay. About 22.11 active hours remained to the scheduled review, 26.83 under the shared broad ceiling and 106.89 overall. The review takes priority over further training. Preserve the two historical pins and [complete primary comparisons first](evaluation.md#paired-48-hour-review).

## Cahokia II.1 early intervention

December 13, 2026. The 48-hour plan was superseded at **71,502**, after 95,575.7922 charged II broad seconds. The operator pause saved the 278,163,456 text and 57,184 fresh event cursors without a timed validation. The historical worker used `45b294d`. We preserved `ii-pre-refinement` alongside the original milestones and verified both tensor files, counters, corpus and sources. [Early baseline](research-report.md#why-we-intervened-early) · [Controlled migration](checkpoints.md#ii1-boundary) · [Full-size qualification](qualification.md#ii1-qualification)

| Ledger | Closed update | Window charge | Cumulative II.1 text added | Fresh examples added | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| 221 | 71,588 | 146.98 s | 335,872 | 64 | Timed stop and independent restore |
| 223 | 72,111 | 717.85 s | 2,371,584 | 480 | Termination recovered, 12 false calls |
| 224 | 72,772 | 899.46 s | 4,939,776 | 1,024 | Python warning and independent restore |

[Source table](figures/ii-windows-72772.json) · [Per-domain findings](research-report.md#initial-ii1-observations). Through these windows the worker reported zero replay. The new exposure contained 3,293 assistant targets and 3,068 program fields. The original data cursors and global step were preserved. The three windows used 1,764.29 s of shared broad time. After rechecking the pre-intervention pin at the qualified evaluator revision (ledger 226), 105.42 campaign hours and 25.68 combined broad hours remained. They are ceilings.

Ledger 227 began the two-hour window at 12:02 CST from update 72,772. The verified tensor digest was `7f99a920a38d93aeeb770b8baf7fbb72907489e7ac4254b86f8b711ab636542d`. Standard update 72,773 used cursor 283,103,232 with a covering save. The next fresh example was 58,208. At 12:11 CST update 73,157 was applied. The worker had no health flags or recorded replay. This observation is historical. Use managed status for current progress.

### Two-hour handoff

**Paused, no-go.** Window C ended at 76,804 with a verified `ii-2h` pin. The [time and restore chain](figures/ii-windows-76804.json) closed at 7,164.20 cumulative II.1 seconds, including 5,399.91 s for ledger 227. The complete II.1 interval added 20,631,552 natural targets and 4,240 fresh rows. The run reached 298,795,008 natural targets and 61,424 unique fresh examples, with 193,649 assistant targets and 226,901 fields including opening repetitions. No text or event replay was recorded. The next scheduled step is Fast text. Do not start it.

The [two-hour results](research-report.md#two-hour-decision) failed both numerical rules. Standard scored 1.42270 BPB, 11/16 required calls, 3/16 false calls and 8/32 exact answers. None of the 16 required cases produced both a correct computation and an exact reply. The [supplementary audit](figures/ii-assessment-76804.json) found 1/128 correctly routed action pairs. No later window or other stage began.

The last segment delivered 2,906 charged and 2,982 synchronized natural targets/s. Cumulative II.1 delivered 2,880 and 2,982 respectively. After excluding first calls, Standard text took 1.336 s per step including 1.005 s forward/backward and .309 s optimizer work. Standard procedural steps took .714 s including .393 s forward/backward and .304 s optimizer work. Segment C included six saves totaling 13.36 s, 3.20 GiB peak reported MLX allocation, flat sampled swap at 312.88 MiB and no thermal warning.

After ledger 235 the 168-hour campaign had 103.625 hours left. The 86-hour shared broad ceiling had 24.178 hours left after 33.283 I and 28.539 II hours. Overall charges include the [failed review](qualification.md#two-hour-restore-and-scoring) outside broad time. Natural runway was 701,210,624 registered targets. Physical allocation was 19.18 GiB of 25 GiB, leaving 3.82 GiB beyond the 2 GiB checkpoint allowance. System free space exceeded 176 GiB. The worker and compute locks were released. Recheck live status before any new work.

## II.2 readout handoff

December 13, 2026. The [new evidence](figures/ii-readout-76804.json) and [manuscript](research-report.md#ii2-investigation-at-the-frozen-two-hour-pin) describe read-only tests on the two-hour pin. The two-hour decision stands. Native magnitude, zero and fourfold gain all scored 0/96 exact with 25/290 correct places. Only the visible copy condition recovered any exact novel answers (13/32). The independent [sign intervention](evaluation.md#ii2-causal-readout-protocol) changed no replies. The [repair test](qualification.md#ii2-read-only-checks) eliminated the nine full-row failures on its twelve input-depth combinations. The campaign source is unchanged.

**Ledger through 266.** Rows 236–266 charged 481.991 seconds of the 1,800-second diagnostic ceiling including failed and withdrawn measurements. The overall balance was 103.491 hours and the shared broad balance 24.178 hours. Zero training updates. The worker was paused with no open compute session or health flags. Both rolling generations at 76,379 and 76,804 and the four II milestones remain. The source set is still bound to `c9da113`. Physical project usage was 19.186/25 GiB with 176.42 GiB system free, 312.88 MiB swap and no thermal warning. Do not launch window D. The [bounded candidate](training-plan.md#ii2-qualification-proposal) first requires a separate technical qualification and operator decision.

## II.2 screen handoff

**December 13, 2026. Paused at 77,604.** The single authorized II.2 window reached its step cap and failed [promotion](research-report.md#ii2-serialization-screen). The [pin and restore evidence](checkpoints.md#ii2-screen-boundary) and [aggregate](figures/ii-serialization.json) are complete. No further training window is open.

| Ledger rows | Work |
|---|---|
| 267–271 | Retain failed mixed-kernel comparison, qualify delta in isolation, rescore the actual parent and check admission |
| 272–274 | Apply four text steps and one event, authenticate both saves, restore once and finish the remaining 795 updates |
| 275–278 | Rescore the endpoint, verify both rolling generations and repeat the controlled wording and payload checks |
| 279 onward | Validate exposure, intervals, plots and tests using completed receipts |

The endpoint has 301,416,448 durable text targets, 63,984 fresh event examples, 201,722 assistant targets and 229,723 program fields including the opening. No unintended replay. Charged training cost was 1,070.66 s. Through row 284 the diagnostic pool used 704.31 of 1,800 seconds including prior investigations. The post-review pool used 283.01 of 600 seconds including CPU audits. Approximately 103.05 campaign hours and 23.88 shared broad hours remained. The 25 GiB allocation held about 19.97 GiB including the hard-linked pin, leaving room for the 2 GiB temporary write. Physical free space exceeded 175 GiB. The balance is shared across stages. Additional work requires a fresh decision.

The parent and screen used the same 16-key evaluator. False calls rose from 3 to 9 of 16, all 96 supplied primary replies were negative and the one joint hit failed a perturbation check. Register pairs improved to 27/28. Pooled BPB rose 1.97%, Python rose 2.19% and 43 of 64 independent repositories worsened. Preserve the result in place. The next research question concerns the first answer decision and later digits under matched prefixes.

## II.3 audit handoff

December 13, 2026. Started at `46e6d9f`. No subsequent training, rollback, new model or corpus admission. The endpoint is still `ii22-screen` at 77,604. It has 301,416,448 natural targets, 63,984 fresh event examples, 201,722 assistant labels including opening repetitions and 229,723 fields. The 24-part registered stream has 698,589,184 further usable shifted targets. `ii-2h` at 76,804 is a retained comparison. Both pins and both rolling generations passed [full verification](qualification.md#ii3-read-only-qualification). The active model state digest is `0dcd52b26edbebf781ccf2c480c85cf08f02e8933fb95c434aa561d1759b5932`.

The [paired findings](research-report.md#ii3-causal-audit) separate unnecessary calls, correct execution and answer decoding. The call prior and magnitude pathway both need work. The depth schedule cross-confounded applied examples. Even perfect late numerical answers cannot correct an inappropriate initial request. [The proposed experiment](training-plan.md#ii3-proposal) is a selective readout qualification on the better-retained language source. It would explicitly supersede the endpoint for weight sourcing while preserving every chronological charge. At this audit boundary no supersession had occurred. A fresh [III alternative](training-plan.md#cahokia-iii-feasibility) would need its own compute and storage decision.

The closed II.3 phase used 281.561/600 seconds in ledger 285–309. Remaining campaign headroom was 102.975 hours including 23.881 shared broad hours. Disk allocation was 19.97/25 GiB with roughly 175.6 GiB physically available, leaving 3.03 GiB under the cap after reserving the 2 GiB temporary write. Swap was 312.88 MiB before and after. No worker lock or open ledger row remained. Remaining budgets do not authorize a run. Reviewers can inspect [the results](figures/ii23-audit.json), [protocol](evaluation.md#ii3-causal-protocol) and [qualification](qualification.md#ii3-read-only-qualification) without machine access.

## II.3 handoff

**December 13, 2026. Paused. Reader qualification and integrated promotion failed.** The [selective screen](research-report.md#ii3-readout-screen) ran once at `2bc8266`. It used the 76,804 II.1 network and optimizer frozen in place. It did not continue the weights at 77,604. The broad latest pointer, budget history and consumption high-water marks remain at the II.2 endpoint. Retain both permanently. The approved recipe and thresholds remain unchanged in [the historical proposal](training-plan.md#ii3-proposal).

The model source had seen 298,795,008 natural targets, 61,424 fresh events, 193,649 assistant targets including repetitions and 226,901 program fields. The readout consumed [8,192 paired presentations](data.md#ii3-paired-exposure) and 26,830 answer labels on its own clock. Its [hard-linked milestone](checkpoints.md#ii3-preservation) is `ii23-readout` step 512. The calibrated 16-key comparison retained identical natural language loss. The adapter learned sign reliably on these examples and differentiated swapped values. It gave 0/96 exact primary answers. One original arithmetic task had a joint success. No matched program pair was complete.

[Ledger 310–321](qualification.md#ii3-screen-verification) closed after 100.053 training seconds and 277.507 assessment seconds. Remaining campaign allowance was 102.870 hours, including 23.853 shared broad hours. Allocation was 19.973/25 GiB with about 175.6 GiB physically available. After the 2 GiB temporary reserve, 3.027 GiB remained under the project cap. No open worker, lock or charge remained. Physical reserve stays at 15 GiB.

Use the [public comparison](figures/ii23-screen.json), [figure](figures/ii23-screen.svg) and [evaluation record](evaluation.md#ii3-screen-review) for review. The original broad status command still reports 77,604. Do not resume that worker or run a second screen. The [next proposal](research-report.md#next-decision) is a numerical training-label change using the existing vocabulary. It needs new authorization, a separate registered protocol and explicit source and accounting decisions. There is no active training, export or III campaign.

## II.3b preparation

December 13, 2026. Development checkout from `f5200c6a7f19496a71875cf7ec792a429b44116f`, matching local and remote main. The broad worker was paused at 77,604 with no worker lock, no open session and 698,589,184 usable natural targets remaining. Ledger 321 was the last charge. The CLI showed 102.870 h remaining, 23.853 h shared broad, 19.973 GiB allocated and about 175 GiB physically available. The 2 GiB staging allowance leaves 3.027 GiB under the cap. No cursors or receipts changed. Neither the model at 76,804 nor the retained adapter was loaded.

[Public cross-check](figures/README.md#ii3b-aggregates) and [analysis](research-report.md#ii3b-hypothesis) confirm the failure to recover magnitude. The nominal next interval contains 26,843 BPE labels versus 36,123 individual-digit labels. [The protected builder](data.md#ii3b-paired-data) must still determine exact overlaps, replacements, final counts and hashes under a new decision.

The operator subsequently authorized the matched exception once. The [completed run](#ii3b-handoff) exhausted that authorization.

## II.3b handoff

**December 13, 2026 · Closed. No further training or evaluation is authorized.** On `dcf616f9c5edcec7edacbaa8d10f17e6f861a99d`, A (BPE) and B (individual digits) each completed 512 adapter steps from the same initialization, sequentially on the same 76,804 backbone. The [registered decision](evaluation.md#ii3b-matched-serialization) is a no-go for both arms. [Paper](research-report.md#ii3b-results) · [Aggregate](figures/ii23b-aggregate.json) · [Figure](figures/ii23b-aggregate.svg)

B met the relative exact advantage rule with four additional supplied successes on four roots. It missed the length and paired substitution requirements. Neither arm solved a fresh transfer case. On 192 consumed multidigit examples A solved three and B solved one. B had one autonomous joint success among 16 required calls. Neither arm separated more than one of 128 action pairs, completed any of 84 edited-program scenarios or made any of 96 genuine temporal transitions.

Ledger 322–331 charged 770.813 of 1,800 s including 171.991 shared training seconds. At close, 102.656 h overall and 23.805 shared broad h remained. Allocation was 19.983/25 GiB with 3.017 GiB cap headroom after the 2 GiB allowance. Physical availability was about 175 GiB. Both locks released and the broad pointer stayed at 77,604 with 301,416,448 natural targets, 63,984 fresh events and 698,589,184 natural targets remaining. Preserve all [endpoint dependencies](checkpoints.md#ii3b-isolation).

For the next review, isolate whether a learned position selector can improve multidigit fitting and paired substitutions without damaging termination. That proposal and any III work require a separate decision.

### II.3b independent review

On December 13, the remote and main checkout still pointed to `f5200c6`. The development checkout already contained the completed experiment and the report through `6797b4c`. The ten receipt hashes matched the public table, and all ten charges matched ledger rows 322–331. No new session, model load, fitting, data admission or checkpoint evaluation took place during this review.

The figure renderer previously accepted switched arm labels or a missing paired table despite a valid-looking list of receipt hashes. The [public checks](figures/README.md#ii3b-aggregates) now require the complete closed release and reproduce the existing figure byte for byte. The [supplement](research-report.md#ii3b-public-cross-check) quantifies changed label exposure, directional uncertainty and the limits of cache agreement. The registered outcomes stand.

The original matched exception cannot be spent again. The 64 transfer roots have been scored. Indices 1,024–1,535 supplied potential replacement pairs, so a later study cannot claim a fresh sample merely by advancing 512 indices. Any replication needs a separate identity, seed namespace, held roots, exclusions against actual prior admissions, independent clean revision, ledger boundary and authorization. The [next diagnostic](cahokia-ii.md#what-the-matched-run-changes) could first use existing receipts to localize cache flips and distinguish initial errors from suffix failures wherever the recorded prefixes allow it. Stop at missing evidence. Keep a fresh paired execution, any architecture change and [III](cahokia-ii.md#fixed-calendar-time-after-ii3b) separate from that review.

### Publication and prefix review

GitHub main was verified at `dcef02d7575873ccfcb5091601093d1027b43676` after a fast-forward from `f5200c6`. The [subsequent CPU study](research-report.md#ii3b-prefix-and-position-study) used the retained receipts from that release. Its [registration](qualification.md#ii3b-prefix-study--registration) preceded new pair counts. The [reducer](figures/README.md#ii3b-prefix-evidence) authenticates ledger 327 and 330 and checks the original study charges, approval, release and tokenizer. The two screens remain closed. No new campaign charge, model evaluation, migration or optimizer update occurred.

### Bounded position test

**Deferred · no III dependency.** The CPU study cannot separate the late adapter's phase from a different hidden prefix. Use one fixed comparison on the same 96 supplied Standard cases. Keep the original BPE and digit adapters sequential, on the frozen `ii-2h` base with the 16-key solver. No new examples, gain search, update, readout training or extra depths.

1. Authenticate both step-512 pins, parent, frozen panel, tokenizer, resident sources and optimizer inventories. Reproduce native full and cached controls on the registered paths. Preserve the original evaluator shapes. Require identical native greedy strings and stop reasons, unchanged first-pass writer and inactive positions, unchanged model and optimizer digests and all existing cache bounds. Preserve any discrepancy and stop.
2. At the complete correct answer, cross the two frozen hidden states (BPE versus digit prefix) with the two offsets (consumed BPE tokens versus consumed signed characters). Count the minus once. Derive both offsets from the visible prefix alone. Hold the payload, weights, hidden state and full vocabulary fixed when changing the phase. Use the same late maps and output projection. Compare end-turn versus the strongest competing logit, rank and top choice. Reproduce both native diagonal cells. Use complete supplied prefixes only for diagnosis.
3. Primary contrast in B is character minus token phase on the **same BPE hidden state**. Predeclare material offset dependence as at least 24 additional turn choices out of 96 net, with strictly positive lower 95% paired bound. This recovers roughly a third of the observed 67-case gap. Report the reverse comparison on the digit hidden state, the spelling effect at fixed phase and both A controls. Use 2,000 matched root draws as before. An interval overlapping zero is inconclusive. If only changing the hidden state helps, deprioritize phase correction.
4. Separately compare native and character-progress free generation from the supplied marker under native and swapped returns. Offset zero at the marker. Count only previously emitted ASCII sign and digit characters. Revert to the emitted-token count after any nonnumeric character. Leave the event clock unchanged. Never read a target, suppress a token, format the answer or change a stopping rule. Report malformed, short, long, exact, substitution following and changed answers. Report scores after the supplied first magnitude token separately. Require ≥4 net additional exact native responses on ≥3 improved roots with a positive paired lower bound, at least two roots following both values and no loss of valid signs or termination before proposing further qualification. Better stopping by itself earns no capability claim. No outcome changes the historical gates.

Reserve at most **180 charged diagnostic seconds total**, up to 90 per arm, including authentication, startup, all checks, failures and reduction. This is a proposed ceiling. Historic qualification cost about 10.5 s per arm, and the two full assessments cost 269 and 290 s. Limit assessment to the 96-case subset and controls. Time for off-diagonal scoring is unmeasured. Require room for both arms and an independently approved clean runner revision bound to the two manifests and current ledger boundary. Use separate diagnostic receipts, an exclusive compute lock and the normal ledger with a managed cutoff and close margin. Preserve the 11 GiB MLX, pressure, swap, 25 GiB project, 2 GiB transient and 15 GiB physical guards. No broad seconds, retry, automatic extension, publication or training. Stop on any integrity failure, unqualified comparison or insufficient time.
