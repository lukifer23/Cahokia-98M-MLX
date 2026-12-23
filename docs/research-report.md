# Cahokia I and II · Recurrent language modeling and verified computation on Apple Silicon

**Historical research manuscript · December 13, 2026 · Two successive training lineages**

[Illustrated IV interim study](Cahokia-IV-Assembly.pdf) · [Current IV research](iv/BUILD.md) · [Final III record](iii/COMPOSITIONAL.md)

## Abstract

**Cahokia I.** How much does an extra invocation of a shared block pair buy during small-scale language model training? We study a decoder with 97,536,768 distinct trainable parameters under a 168-hour active compute ceiling on an 18 GiB laptop. We intervene on inference depth while holding weights and validation tokens fixed. At the day-one checkpoint (267,436,032 applied targets), a second pass reduced pooled loss by 0.01259 bits per original byte on 72 documents. A third pass increased it by 0.00137. After another 104 million targets, the second pass still improved 70 of 72 documents, while the third improved eight. The pooled Standard gain across checkpoints was .38%, with a paired interval spanning zero. Better prose coincided with worse Python on 60 of 64 independent repositories. Neither checkpoint solved three informal task probes. Isolating the third pass’s directional change worsened prediction at both checkpoints. Removing earlier history raised loss, but none of the greedy outputs on the structured edit test parsed. We also find a substantial association between training-source composition and gradient clipping. In an exploratory test, averaging four retained checkpoints reduced pooled loss from 1.42620 to 1.30833 bits per byte against the latest raw pin. The average improved agreement and one lookup task while worsening Python variable binding. No averaged model produced a valid structured answer. The dataset is small, checkpoints are dependent, and there is no independently trained untied control.

**Cahokia II.** We started a separate 97,536,768-parameter model from random initialization on the same host. We integrate recurrent depth, four sequence operators, event time and a typed program return. A single trajectory receives text and procedural supervision. Standard improved from 2.45572 bits per byte at 2.00M natural targets to 1.43644 at 251.39M. At the [24-hour pin](#cahokia-ii-at-24-broad-hours) the writer returned 28/28 familiar register values but none after a matched change in operation. Cahokia I averaged lower loss at [similar text exposure](#language-through-230-million-text-targets). Across 43 periodic evaluations, four recurring arithmetic prompts accounted for 105 of 106 correct return values. Only these prompts used [reference programs seen in training](#which-programs-did-the-model-see). We find little evidence of successful multi-step computation. A tiled delta implementation completed a read-only 16K backward pass at 5.68 GiB peak MLX allocation. [First checkpoint review](#cahokia-ii-at-two-million-text-targets) · [Methods and attribution](#cahokia-ii-methods-and-attribution) · [Opening evidence](#cahokia-ii-opening-evidence)

**[Cahokia II.1](#cahokia-ii1).** After 26.55 II broad hours we jointly changed the numerical encoding, procedural distribution and return supervision. At the [two-hour review](#two-hour-decision) the number of register scenarios with two correct computations rose from 0 to 24 of 28 at Standard. Supplied addition remained at 0/128. No required computation on the original panel produced both the right value and an exact terminated answer. Neither numerical promotion rule passed. We stopped while preserving this trajectory.

**[II.2 investigation](#ii2-investigation-at-the-frozen-two-hour-pin).** With the same II.1 weights, amplifying the magnitude signal fourfold left exact replies at 0/96. A visible copy control recovered 13/32 novel integers. Changing only the hidden sign feature changed no reply. We also observed instability of the parallel delta solve on repeated padding. We retained an offline serialization candidate after correcting a conditional clock shortcut. No new training occurred during that investigation.

**[II.2 screen](#ii2-serialization-screen).** A subsequent 800-update test improved register pairs to 27/28. All 96 primary numerical replies were negative. No greedy answer followed a same-sign change in value. False calls increased and Python retention failed. We stopped at 77,604.

**[II.3 read-only study](#ii3-causal-audit).** The copy failures were immediate tool requests. Numerical substitutions barely changed decisions even with shared prefixes. We checked a late conditioning path without updating the model.

**[II.3 trained readout](#ii3-readout-screen).** With a frozen II.1 decoder, a small learned residual made the generated sign reliable on one supplied-result panel. It also changed the response to same-sign substitutions. No primary reply reproduced an exact magnitude. The integrated system remains below its promotion thresholds.

**[II.3b matched labels](#ii3b-results).** With the same 8,192 verified presentations and a fresh readout per arm, individual-digit supervision raised exact supplied replies from 0 to 4 of 96. Both arms scored 0/64 on a separate transfer sample. The candidate failed length and substitution requirements and showed no improvement in multidigit fit. Neither readout qualified.

## Questions and design

1. How do the marginal second and third pass effects evolve with applied targets, and how do the signs vary across domains and documents?
2. Can a change in direction at the recurrent pair's output help while a simultaneous change in residual magnitude hurts? We freeze a [factorial intervention](evaluation.md#separating-recurrent-direction-from-residual-magnitude) before examining that contrast.
3. Which costs and data effects limit progress under an active-time budget? We distinguish synchronized update time, whole-worker time, repeated targets, and time to useful answers.

The unit for a same-checkpoint prediction comparison is a matched document, stratified by source. We also use separate Python repositories and edit scenarios where those are the independent sampling units. Our questions concern conditional behavior within this run. Phase and checkpoint contrasts can reflect data order, optimization and exposure simultaneously.

## Related work and scope

[Geiping et al.](https://arxiv.org/abs/2502.05171) trained a 3.5B recurrent-depth model on 800B tokens using a much broader distribution of loop counts. [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) studies learned routing and selective KV caching from 135M to 1.7B parameters. Here the least frequent depths each receive three updates per 20-update cycle and all tokens take the same path. A third-pass deficit could reflect unequal training exposure. [From Growing to Looping](https://arxiv.org/abs/2602.16490) motivates separating predictive loss from task-specific gains. [Loop-μP](https://arxiv.org/abs/2606.18524) analyzes correlated increments at initialization, while [Rectifying Latent Dynamics](https://arxiv.org/abs/2611.37814) studies learned interventions on drift. We test an inference-only decomposition at trained weights. The decomposition does not estimate the effect of a different initialization.

[SmolLM2](https://arxiv.org/abs/2502.02737) uses stage-wise mixture refinement. [L20-Edu](https://arxiv.org/abs/2606.22189) trains a 134.5M model for approximately 13B tokens on a single accelerator. Even the latter budget is over an order of magnitude larger than our broad projection. We keep the source recipe fixed to interpret checkpoint differences. The hybrid optimizer follows the division of labor in [Muon](https://github.com/KellerJordan/Muon) with a local three-iteration implementation choice. [Moonlight](https://arxiv.org/abs/2502.16982) and [Polar Express](https://arxiv.org/abs/2505.16932) motivate controls for decay, update scale and polynomial choice. Their reported gains cannot be applied as speed estimates for this hardware.

## Model and protocol

Sections through the restart decision report Cahokia I. The [successor methods](#cahokia-ii-methods-and-attribution) and results follow separately.

Cahokia is a 97,536,768-parameter decoder trained from scratch on an Apple M3 Pro with 18 GiB of unified memory. Fast, Standard, and Deep invoke the same two shared blocks one, two, or three times, for 12, 14, or 16 executed blocks. The broad run uses 1,024-token sequences, 4,096 targets per update, and hybrid Muon with AdamW on the remaining parameter groups. [Architecture](architecture.md) · [Training recipe](training-plan.md)

The 768-wide stream passes through five input blocks, the shared pair and five output blocks. The tied 16,384-entry embedding contributes 12,582,912 parameters. Each of twelve blocks contributes 7,079,424, with 768 more in the final normalization. Repeated calls backpropagate through the entire chain. Each call has its own cache slot. Twelve query heads share three KV heads. Q and K receive RMS normalization before rotary position encoding. Input-dependent head gates start at unity. The FFN uses SwiGLU with width 2,432. We use the same causal attention rule across document delimiters during broad training. Held-out documents are scored separately with position resets every 1,024 targets.

A reversible byte BPE trained on stratified training text encodes [educational web text](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and [Python](https://huggingface.co/datasets/codeparrot/codeparrot-clean) in approximately 70/20/10 stored-ID proportions. The [data protocol](data.md) records the revisions, source filters, split hashing and document signatures. Database licenses and repository metadata cannot establish rights for each embedded work. No corpus text or trained weights accompany this report. The training cursor counts shifted targets including controls. For validation we predict the end marker and exclude the initial document marker from the target count. Original UTF-8 byte counts exclude both.

Four independently evaluated microbatches of 1,024 targets contribute equally. BF16 model computation uses FP32 master parameters. We average gradients before applying a global L2 cap of one. Eighty-four internal matrices use decoupled Muon at peak rate .015, with momentum .95. AdamW at .001 uses betas (.9, .95) without bias correction for the embedding, gates and scales. Decay is .01 except on gates and scales. A 250-update linear warmup at Standard precedes the deterministic mixed cycle. We use Python 3.12.12 and MLX 0.32.5 with Metal. The [OS transition](figures/reboot-recovery.json) changed build 26C5056a to 26C60. Device activity is shared with other applications. We have no energy measurements.

An exclusive lock serializes compute sessions. The SQLite ledger includes failed work and the worker's validation and checkpoint costs. A heartbeat limits unobserved time after interruption, with a 15-second charge on reconciliation. We attribute throughput to surviving applied targets over charged broad time and keep attempts separate. [Recovery](checkpoints.md) verifies full optimizer and model schemas, checksums, scheduler and recorded corpus prefix. Exact restart claims require measurements on both sides of the same boundary.

The paired evaluator loads a verified checkpoint once and scores the depths sequentially. The fixed panel contains four documents per source, selected by opaque source-document hashes. All depths use identical BF16 compute, token IDs, context boundaries, and 42,379 scored targets. Bits per byte divides total negative log-likelihood by original UTF-8 bytes and by ln(2). Perplexity exponentiates the total negative log-likelihood divided by scored targets. Standard matched routine scoring on the same documents with zero observed difference within the declared tolerance of 0.000001 nats per target. [Evaluation protocol](evaluation.md#paired-recurrent-depth-on-the-language-holdout)

## Paired prediction and cost

| Applied targets | Update | Fast bits/byte | Standard bits/byte | Deep bits/byte | Standard − Fast | Deep − Standard |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,069,056 | 261 | 2.45128 | 2.44932 | 2.45211 | −0.00196 | +0.00278 |
| 10,739,712 | 2,622 | 1.84550 | 1.82618 | 1.82840 | −0.01932 | +0.00222 |
| 19,525,632 | 4,767 | 1.66186 | 1.64769 | 1.64860 | −0.01417 | +0.00091 |

Negative differences mean the added pass lowered loss. At 4,767 Standard improved 12 of 12 documents relative to Fast and Deep improved 2 of 12 relative to Standard. The intervals resample paired documents within each domain and describe document variation for this run.

| Update 4,767 | Standard − Fast | Deep − Standard | Deep − Fast |
| --- | ---: | ---: | ---: |
| All documents | −0.01417 | +0.00091 | −0.01326 |
| 95% paired interval | [−0.01587, −0.01194] | [+0.00014, +0.00213] | [−0.01501, −0.01067] |
| Educational | −0.00817 | +0.00187 | −0.00630 |
| Encyclopedic | −0.01328 | +0.00043 | −0.01285 |
| Code | −0.02216 | +0.00191 | −0.02025 |

The early panel scoring times used a single sequential pass and varying audit work. Comparable inference latency remains unmeasured. Training costs come from ten complete depth cycles and measured 3,444, 3,124, and 2,846 useful targets/s at the respective depths. Forward and backward passes took about 75% of measured update time, the optimizer about 23%, and gradient norm calculation about 2%. The matched packed SwiGLU replay was 2.36% slower and used about 64 MiB more peak allocation, so broad training resumed on the reference implementation. [Plotted measurements and CSVs](figures/README.md) · [Matched replay details](qualification.md#packed-swiglu-result-at-update-4767)

## Corpus, recovery, and open questions

The routine 72-document Standard holdout improved from 3.759 bits per byte at initialization to 1.629 at the update 4,767 restart check, where perplexity was 82.19. The pause pinned update 4,767. It added 200,003,509 training IDs in 326 seconds and preserved the original corpus prefix, tokenizer, and holdout. Broad training resumed at update 4,768 from cursor 19,525,632. The resulting corpus contains 296,022,867 training IDs. The next routine evaluation reached 1.569 at update 6,085. It rose to 1.582 at update 7,443, with perplexity 72.32. Code contributed +0.0261 bits per byte to that pooled change while the two prose domains together improved by 0.0135. At updates 8,799 and 10,158, pooled loss improved to 1.579 and 1.575 bits per byte. Code rose to 1.542 and then 1.577. Training code exposure and repository diversity increased in the latest window, so the source mix alone gives no established explanation. The [repository audit](progress.md#code-repository-audit) records the concentration of the held-out code bytes. [Progress and recovery](progress.md#performance-pause-and-corpus-expansion) · [Data provenance](data.md)

The first-hour informal prompt check had zero correct answers across nine depth/prompt combinations. The paired language result supports a prediction improvement from the second pass within these weights. An improvement in held-out task answers remains open. An equal-compute comparison against a separately trained single-pass model requires its own control. Four complete 8K backward updates qualified the shape, and useful long-context behavior awaits separate evaluation. [Model card](../MODEL_CARD.md) · [Long-context qualification](long-context.md)

The six-hour review will repeat the full panel and informal prompts. The 12-document exploratory series remains separate. The [figure guide](figures/README.md) links the aggregate measurements, revision metadata, and exact rebuild commands.

## Python decision at update 10,629

The rise across three routine code observations triggered a graceful pause. Update 10,629 restored with the original optimizer, schedule, tokenizer, and cursor at 43,536,384 targets. Update 6,085 was a routine observation with no retained generation. The earlier comparison therefore uses pinned update 4,767. Both models were scored by evaluator `0c587ae` on identical document-local 1K windows. The largest difference between fused Standard loss and the independent FP32 calculation was 5.3e-07 nats per target. The earlier result reproduced its published pooled score.

| Python panel | Repositories | Earlier pooled bits/byte | Current pooled bits/byte | Equal-repository change and 95% interval | Repositories improved |
| --- | ---: | ---: | ---: | --- | ---: |
| Original 24 files | 23 | 1.50189 | 1.36438 | −0.14516 [−0.17090, −0.12071] | 23 |
| Independent confirmation | 64 | 1.51766 | 1.37537 | −0.13225 [−0.15436, −0.10767] | 61 |

The intervals resample paired repositories. On the original panel, all 24 files improved. Leave-one-repository-out pooled changes ranged from −0.14563 to −0.13277 bits per byte. Excluding the three largest repositories together gave −0.14851. There were no worsening original files to attribute to lexical spans. The confirmation panel uses one whole eligible Python document per repository, 90,144 targets, and four nonadjacent pinned source shards. Identifiers and token hashes were frozen before scoring. The original repositories, overlaps with consumed training repositories, and duplicate candidates were excluded. [Aggregate Python comparison](figures/python-checkpoint-comparison.csv)

| Full 72-document checkpoint | Fast bits/byte | Standard bits/byte | Deep bits/byte | Standard 70/20/10 nats/target |
| --- | ---: | ---: | ---: | ---: |
| 4,767 | 1.64498 | 1.62902 | 1.63128 | 4.47101 |
| 10,629 | 1.51851 | 1.50622 | 1.50864 | 4.14107 |

Byte pooling preserves the established evaluation series. The mixture metric weights each source’s mean NLL per scored target by 70%, 20%, and 10%, respectively. It tracks the training mixture. Equal-repository code loss and its paired interval decide whether a code intervention is warranted. Had both panels shown distributed deterioration, a candidate would have needed a fresh-code gain of at least 0.03 bits per byte with its paired interval excluding zero. The separate prose and mixture guards would have allowed at most +0.02 NLL per target for either prose domain and +0.01 for the mixture. [Full depth comparison](figures/paired-language-full.csv)

The same raw prose and Python prefixes were tested at all three depths. At Standard, reference code continuation NLL improved from 2.903 to 2.406 nats per target and prose from 5.364 to 5.218. Every generation reached the 64-token cap. The Standard prose probe became more repetitive, while the code probe repeated fewer trigrams. Generation timing was measured before reference scoring. These two probes offer limited evidence of useful generation.

Both code panels favored the current pin, so the data-order comparison was skipped and the reference run resumed at update 10,630 from the verified cursor. The review charged 7.00 active minutes across preparation, restore, scoring, and probes, including 2.24 minutes to prepare the independent panel. A summary field-name mismatch required repeating the confirmation scoring. Both published original checkpoints retained their original observations and no tokenizer or corpus change was applied.

The first routine Standard check after resume reached 1.50390 bits per byte and 58.58 perplexity at update 11,980. Python held near the pinned result at 1.36411, and both prose domains improved. This observation has no matching saved generation and remains separate from the paired checkpoint measurements.

At update 13,348, routine pooled loss improved again to 1.49716 bits per byte with 57.52 perplexity. Python reached 1.33408 bits per byte, below both its pinned 10,629 value and its previous routine best. Encyclopedic loss rose slightly. The next independent Python-panel comparison still awaits the six-hour review.

### Pre-six-hour run audit

Routine Standard validation at update 14,713 reached **1.48389 bits per byte and 55.49 perplexity**. All three domains improved from update 13,348. Python reached **1.32742 bits per byte**. The independent Python panel and the paired-depth series still await their next checkpoint measurement. [Validation chart and CSV](figures/README.md)

The reference trainer sustained 3,143 and 3,158 useful targets per synchronized second over updates 10,661–11,260 and 14,141–14,740, respectively. These windows each contain 30 complete depth cycles after restart warmup. In the later window, forward, backward and accumulation accounted for 75.1% of synchronized update time, optimizer work 23.3%, and gradient norms 1.6%. Data assembly took an additional 0.03% of synchronized time. Fast, Standard, and Deep sustained 3,495, 3,161, and 2,871 targets per synchronized second. Gradient clipping occurred in 20%, 25%, and 31% of updates at those depths. The audit found steady throughput and kept the reference recipe. The next profiling decision depends on the saved Metal trace, inspected during a released compute slot. [Sustained audit CSV](figures/broad-sustained-audit.csv)

The audit confirmed that Standard’s reported panel duration includes the optional reference-loss checks when enabled. These durations record work actually performed and should be labeled as audit-inclusive. Comparable depth latency requires timing all depths with the audit disabled. This timing detail leaves the paired loss and uncertainty estimates valid. [Evaluation protocol](evaluation.md#paired-recurrent-depth-on-the-language-holdout)

## Six-hour review at update 15,939

The worker paused with 65,286,144 applied and durable targets. The full, subset, and independent Python panels used this verified pin. The full 1K panel scored 260,659 targets. The table reports bits per original byte except for the last column, which applies the training mixture weights to each source’s mean negative log-likelihood per target.

| Depth | Pooled | Educational | Wikipedia | Python | 70/20/10 nats per target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 1.49659 | 1.38165 | 1.57722 | 1.36351 | 4.08933 |
| Standard | 1.48500 | 1.37341 | 1.56828 | 1.34469 | 4.06247 |
| Deep | 1.48700 | 1.37513 | 1.57034 | 1.34667 | 4.06769 |

| Added passes | Pooled BPB change [95% paired interval] | Equal-domain change | Educational | Wikipedia | Python | Documents improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard over Fast | −0.01159 [−0.01313, −0.01023] | −0.01200 | −0.00824 | −0.00893 | −0.01881 | 72/72 |
| Deep over Standard | +0.00200 [+0.00161, +0.00240] | +0.00192 | +0.00172 | +0.00206 | +0.00197 | 5/72 |
| Deep over Fast | −0.00959 [−0.01131, −0.00799] | −0.01008 | −0.00651 | −0.00687 | −0.01684 | 67/72 |

The historical 12-document subset scored 1.51322, 1.50178, and 1.50281 BPB at Fast, Standard, and Deep. On the full panel, Standard matched routine scoring and the independent FP32 calculation differed by at most 6.73e-7 nats per target on any document. On the three frozen precision-probe documents, Deep minus Standard stayed positive with BF16 and FP32 forward computation (+0.000258 and +0.000429 BPB). Comparable depth latency remains unpublished. The raw panel timing included extra Standard verification work. [Full and subset tables](figures/README.md)

Original Python loss improved by 0.01968 BPB from pin 10,629, with 14 of 24 documents improving. On the independent 64-repository panel, pooled loss fell from 1.37537 to 1.36106 BPB. The equal-repository change was −0.01538 [−0.03045, −0.00153], and 39 of 64 repositories improved. The restored pooled Standard score was slightly higher than the earlier periodic 1.48389, while the training-mixture-weighted NLL fell from 4.06792 to 4.06247. [Python comparison CSV](figures/python-checkpoint-comparison.csv) · [Routine and restored series](figures/standard-validation.csv)

The fixed explanation, extraction, and reasoning probes scored **0/3 at each depth** by manual review. All nine reached 64 tokens. The mean fraction of repeated word trigrams in decoded responses was 83.5%, 77.4%, and 77.4% at Fast, Standard, and Deep. The reserved final panel stayed sealed.

| Document completion | Fast | Standard | Deep |
| --- | ---: | ---: | ---: |
| Prose reference NLL per target | 4.935 | 4.971 | 4.994 |
| Prose repeated token trigrams | 69.4% | 79.0% | 79.0% |
| Python reference NLL per target | 1.990 | 1.969 | 1.965 |
| Python repeated token trigrams | 64.5% | 64.5% | 46.8% |

All six document completions reached the 64-token cap. Their likelihood results support continued prediction learning on these two references. Useful task answers remain unproven.

The outgoing worker did not record Standard loss at 15,939. The resumed worker recorded the restored observation, per-document NLL, and window token hashes before update 15,940. That restored observation matched Standard’s per-document NLL from the separately restored full-panel evaluator on the same pin. Both restored reads matched. Outgoing-versus-restored parity remains unmeasured. The next natural broad boundary captures both sides under the new restart protocol. Recovery verified the saved optimizer state, source prefix, tokenizer, and cursor. The first resumed update used 1,024 context and Standard depth at cursor 65,286,144. [Restart protocol](checkpoints.md#resume-after-an-interruption)

The released-slot Metal inspection opened the existing trace and enumerated 351 command buffers, 212 encoders, and 8,554 dispatches. It found no embedded profiles. The timed replay failed to produce kernel timings within its 55-second cap. The debugger session cleared before the trainer resumed. The trace supplied no basis for a new optimizer or synchronization replay. The earlier −2.36% packed-SwiGLU result remains the measured rejected candidate. The ledger charged about 239 seconds across the six-hour review and trace attempts. The reference recipe resumed.

## Overnight routine validation

At update 39,344, the original 72-document Standard holdout reached 1.43455 bits per byte and 48.55 perplexity, both best observed. The 70/20/10 mixture-weighted loss also reached a new low of 3.92396 nats per target. Educational, Wikipedia, and Python loss were 1.32642, 1.50629, and 1.31849 bits per byte. The overnight Python series remained volatile. It reached 1.28282 at update 28,335 and 1.58054 at 33,852 before returning to 1.31849. These are routine observations. The independent Python comparison and matched-depth review still end at pin 15,939. [Validation chart and full overnight series](figures/README.md)

## Morning routine validation

Standard validation reached a new pooled best of 1.41223 bits per byte, 3.82227 nats per target, and 45.71 perplexity at update 49,094. The 70/20/10 mixture-weighted loss was 3.88425 nats per target. Educational, Wikipedia, and Python loss were 1.31656, 1.48480, and 1.28937 bits per byte. The routine Python score had risen to 1.55041 at update 47,722 before recovering at 49,094. The latest observation at update 50,466 scored 1.42230 bits per byte with 46.97 perplexity. The scheduled 24-active-hour review is the next checkpoint comparison on the frozen independent Python panel. [Validation chart and CSV](figures/README.md)

## Day-one review at update 65,292

The worker paused with 267,436,032 applied and durable targets after 24 hours and 21 seconds of charged broad training. Routine Standard validation had set a new best at update 64,420 with 1.40686 bits per byte and 45.05 perplexity. The matched day-one pin used the same 72 documents and scored 260,659 targets at 1K context.

| Depth | Pooled BPB | Educational BPB | Wikipedia BPB | Python BPB | 70/20/10 nats per target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 1.44419 | 1.35055 | 1.53750 | 1.27448 | 3.98007 |
| Standard | 1.43160 | 1.34177 | 1.52740 | 1.25485 | 3.95125 |
| Deep | 1.43296 | 1.34293 | 1.52838 | 1.25716 | 3.95479 |

| Added passes | Pooled BPB change [95% paired interval] | Equal-domain change | Educational | Wikipedia | Python | Documents improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard over Fast | −0.01259 [−0.01425, −0.01124] | −0.01283 | −0.00878 | −0.01010 | −0.01963 | 71/72 |
| Deep over Standard | +0.00137 [+0.00084, +0.00190] | +0.00148 | +0.00116 | +0.00098 | +0.00231 | 17/72 |
| Deep over Fast | −0.01122 [−0.01309, −0.00964] | −0.01135 | −0.00762 | −0.00912 | −0.01732 | 69/72 |

The historical subset scored 1.46380, 1.45306, and 1.45492 bits per byte at Fast, Standard, and Deep. Standard matched routine scoring. The largest absolute difference from independent FP32 target log-sum-exp was 4.46e-7 nats per target across documents. The three-document precision check kept Deep minus Standard positive with BF16 and FP32 forward evaluation. [Paired validation figures and tables](figures/README.md)

The original Python panel fell from 1.34469 to 1.25485 bits per byte relative to the six-hour pin, with 22 of 23 repositories improving. The independent panel fell from 1.36106 to 1.25362, with 63 of 64 improving. Its paired equal-repository change was −0.11780 bits per byte [−0.13879, −0.09926]. These matched results support keeping the reference corpus order and training recipe despite sharp spikes in the routine Python series. [Python comparison CSV](figures/python-checkpoint-comparison.csv)

The frozen explanation, extraction, and reasoning probes again scored 0/3 at every depth. All nine hit the 64-token cap. Mean repetition by word trigram fell from 83.5%, 77.4%, and 77.4% to 69.4%, 61.1%, and 69.5% at Fast, Standard, and Deep, respectively. All six prose and Python prefix completions also hit the cap. Standard reference NLL improved from 4.971 to 4.561 nats per target on prose and from 1.969 to 1.696 on Python. The final reserved panel stayed sealed.

The day-one restart closed the parity gap. The outgoing and fresh restored measurements at update 65,292 used the same evaluator revision, window token hashes, document IDs, context and scored targets. Maximum window, document, and pooled NLL differences were 0, 0, and 0 nats per target. The staged corpus passed a complete audit and training resumed with the original recipe. [Staging and restart evidence](progress.md#day-one-corpus-extension-and-verified-resume)

## Interim review at update 90,668

We chose the first optimizer boundary after the first post-transport periodic evaluation before observing its loss. This operational checkpoint contains 371,376,128 targets (3.808 per parameter), 103,940,096 more than day one. [Protocol and decision rule](evaluation.md#interim-decision-after-the-post-transport-restore) · [Checkpoint and ledger](progress.md#interim-review-at-update-90668)

### Prediction and disagreement between domains

| Standard metric | Six hours | Day one | Interim | Interim minus day one, paired 95% interval |
|---|---:|---:|---:|---:|
| Pooled BPB | 1.48500 | 1.43160 | 1.42620 | −.00540 [−.02249, +.01397] |
| Educational BPB | 1.37341 | 1.34177 | 1.30444 | −.03733 [−.04658, −.02905] |
| Wikipedia BPB | 1.56828 | 1.52740 | 1.48746 | −.03994 [−.04831, −.03257] |
| Original Python BPB | 1.34469 | 1.25485 | 1.33880 | +.08395 [+.04761, +.11204] |
| Independent Python BPB | 1.36106 | 1.25362 | 1.36166 | +.10804 [+.09292, +.12377] |
| Mixture NLL, nats per target | 4.06247 | 3.95125 | 3.87306 | −.07819, point change |

![Two successive paired comparisons with intervals across documents and repositories](figures/checkpoint-effects.png)

**The interim screen failed.** The relative pooled gain was .377%, below .5%, with an interval crossing zero. Of 72 documents, 46 improved, including 21 educational, 23 Wikipedia and two Python. Equal weighting of domain BPB changed the sign (+.00223 BPB, interval −.01027 to +.01255). Mixture NLL improved 1.98%. This estimator places 70% weight on educational targets, versus 11% of pooled bytes contributed by those documents. The metrics answer different questions.

On a distinct 64-repository panel the repeated six-hour to day-one Standard comparison reproduced the 63 earlier wins and −.10745 BPB. At the interim pin **60 repositories worsened** relative to day one. Equal repository weighting gave +.11672 BPB [+.09401, +.14113]. This is evidence of a checkpoint-specific deficit across repositories. It cannot establish persistent forgetting. [Complete paired estimates](figures/checkpoint-comparison.json)

**Selection sensitivity.** Python accounted for 50.33% of the 20 updates immediately before day one and 3.43% before the interim checkpoint. Over 100 updates those fractions were 17.84% and 9.27%. The [source counts](figures/checkpoint-mix.csv) and the [periodic series](figures/standard-validation.csv) suggest caution about attributing all the difference to later training. In a descriptive comparison of the last ten periodic observations before each pin (51,864–64,420 and 76,470–90,667), median pooled BPB moved from 1.41824 to 1.41854, mixture NLL from 3.89435 to 3.87831, Wikipedia BPB from 1.49270 to 1.49070 and Python BPB from 1.29124 to 1.30615. The large paired Wikipedia improvement thus coexists with a nearly flat recent median. These retrospective windows differ from the prospective [ten-event check](training-plan.md#prospective-marginal-return-check-after-update-89333).

### What do more passes buy?

| Depth | 12-document BPB | 72-document BPB | 72-document perplexity | BPB versus preceding depth [95%] | Documents improved |
|---|---:|---:|---:|---:|---:|
| Fast | 1.43436 | 1.43540 | 48.67 | — | — |
| Standard | 1.42529 | 1.42620 | 47.47 | −.00921 [−.01009, −.00840] | 70/72 |
| Deep | 1.42756 | 1.42910 | 47.84 | +.00291 [+.00246, +.00335] | 8/72 |

[Full results](figures/paired-language-full.csv) · [Historical subset](figures/paired-language-subset.csv). The third pass raised average BPB in each domain and failed to improve any of the 24 Wikipedia documents. The third-pass cost in loss grew from .00137 at day one to .00291 at this pin. Independent Standard loss checks and the precision diagnostic are recorded in the [operations log](progress.md#interim-review-at-update-90668).

Both [frozen continuations](figures/generation-90668.csv) worsened at Standard. Mean reference loss rose from 4.561 to 4.794 nats per target on prose and 1.696 to 1.924 on Python. All 15 new greedy generations exhausted the 64-token budget. Standard repeated 81% of prose trigrams and 65% of Python trigrams. Informal extraction, explanation and reasoning responses still degenerated into repetitions across depths. Two continuations and three chat prompts have no claim to population representativeness.

### Decomposing the third pass

We tested whether a useful directional change was masked by an increase in residual magnitude. At every token we formed counterfactual inputs to the same final five blocks. Direction-only took the third-pass direction and second-pass root mean square (RMS). Radius-only did the reverse. The halfway arm used the arithmetic mean of the two states. All arms shared the same causal prefix and targets. Both untouched endpoints reproduced every original document loss exactly at both checkpoints. [Protocol](evaluation.md#separating-recurrent-direction-from-residual-magnitude) · [Day one](figures/factorial-65292.json) · [Interim](figures/factorial-90668.json)

| Change from Standard in BPB | Day one [paired 95%] | Interim [paired 95%] |
|---|---:|---:|
| Ordinary third pass | +.00137 [.00084, .00190] | +.00291 [.00246, .00335] |
| Direction only | +.00162 [.00126, .00201] | +.00327 [.00285, .00376] |
| Radius only | +.00082 [.00040, .00121] | +.00081 [.00047, .00111] |
| Halfway | −.00009 [−.00037, .00017] | +.00072 [.00051, .00092] |

**Reject the masking hypothesis for these checkpoints.** The primary arm missed the required −.001 BPB by a wide margin at both pins. Holding magnitude fixed made the interim third pass slightly worse than ordinary Deep (+.00036 BPB [.00007, .00068]). Damping helped against Deep on 69/72 interim documents, but beat Standard on only 16/72. None justifies an additional serving pass.

Successive displacements were broadly aligned (target-mean cosine .933 and .907). The two successive step sizes, measured by mean RMS, fell from 5.52 to 3.82 at day one and from 5.44 to 3.48 at interim. Third-pass states averaged 1.107 and 1.101 times the previous RMS. Smaller movements in a similar direction are consistent with overshooting a useful intermediate representation. Three steps and target averages cannot diagnose convergence, rule out local oscillation, or identify which training distribution caused the deficit.

### Use of earlier context

On 60 documents with at least 512 IDs, we scored 32 identical targets per document after each of three prefixes. The short prefix kept the last 64 IDs. The donor condition kept these and replaced the preceding 416 with same-domain text from a different document. Each target had the same recent history in every arm, including teacher-forced preceding targets. [Protocol](evaluation.md#does-the-model-use-information-beyond-the-last-64-tokens) · [Results by depth and domain](figures/history-90668.json)

| Standard, nats per target | Day one | Interim | Change [paired 95%] |
|---|---:|---:|---:|
| Correct 480-ID prefix | 3.6030 | 3.5988 | −.0042 [−.1087, .0976] |
| Last 64 only | 3.8410 | 3.8673 | +.0263 [−.0821, .1334] |
| Same-length donor | 3.9408 | 3.9990 | +.0582 [−.0538, .1638] |
| Short minus correct | .2380 | .2685 | +.0305 [−.0121, .0755] |
| Donor minus correct | .3379 | .4002 | +.0624 [.0157, .1111] |

At interim, correct history reduced loss versus the short prefix on 49/60 documents (mean gain .269 [.181, .371]) and versus the donor on 54/60 (.400 [.306, .510]). Both contrasts were also positive at day one. This supports use of history beyond 64 tokens. The increased donor penalty may reflect greater susceptibility to misleading context. The correct-prefix change alone is uncertain. Repeated identifiers and topic continuity can help without deliberate retrieval. Donor reuse induces dependence across pairs. These 1,920 targets do not test 8K context or show a specific benefit of Deep.

### Factual edits and behavior

The unit of analysis is one scenario with four prompts. We bootstrapped 12 scenarios from each of two domains together with all their variants, reusing 4,000 sets of draws. The development v2 challenge is separate from the sealed final panel. Full candidates score complete canonical answers including the stop token on the original, relevant and irrelevant prompts. Bare candidates score only the decision and stop token on all four prompts. They require two and three tokens respectively. The difference between relevant and irrelevant log odds removes constant label and length biases. These partial responses do not follow the requested format.

| Pin | Passes | Full contrast | Bare contrast [paired 95%] | Correct full flips | Correct bare flips |
|---|---:|---:|---:|---:|---:|
| Day one | 1 | −.028 | −.004 [−.050, .041] | 1 | 0 |
| Day one | 2 | +.010 | −.039 [−.081, .002] | 1 | 0 |
| Day one | 3 | −.026 | −.044 [−.092, .001] | 1 | 0 |
| Interim | 1 | +.044 | +.151 [.001, .359] | 0 | 0 |
| Interim | 2 | +.061 | +.091 [−.046, .296] | 0 | 0 |
| Interim | 3 | −.029 | +.122 [−.010, .336] | 0 | 0 |

A positive contrast favors the edited answer more after a relevant edit than after the same change to a distractor. Each flip count is out of 24. Only day-one Fast had a reversed full flip (one). All six full intervals crossed zero. The interim Fast bare interval barely excludes zero, but none of the six settings produced a single correct or reverse bare flip. Each preferred the correct label in 12 original and 12 relevant prompts. Swapping the selected entity produced zero correct bare flips and all six entity-shift intervals crossed zero. We do not infer decision competence from shifts that never changed preference. [All effects and paired changes](figures/edits-90668.csv)

Standard mean gold sequence loss on original prompts rose from 278.38 to 310.96 nats. Per-target NLL rose by .687 [.635, .741] on original prompts, .658 [.616, .697] on relevant edits and .689 [.638, .744] on irrelevant edits. The prompts and candidate tokens match across checkpoints. Similar changes on all variants are consistent with a broad change in response likelihood. They do not localize errors to numerical copying. The lack of bare flips weighs against successful decision selection without copying.

No greedy v2 answer parsed, terminated, or earned decision, evidence or exact credit at either pin. Time to a correct answer is consequently undefined. On the interim pin, Fast, Standard and Deep generated 330, 298 and 257 cached tokens per second after the first token. Median time to first token was 29.2, 33.7 and 39.3 ms. Prompt throughput was approximately 17,558, 15,263 and 13,162 tokens/s. Mean repeated trigram fractions were .857, .873 and .880. These are descriptive measurements from the challenge order, including cold calls. We did not counterbalance this timing sample. A missing chat style is one plausible explanation for failure, and the preference results give no evidence that adding a schema alone would solve the task.

A second unaided panel used all 96 short development cases with a 157-token answer budget at each depth. Again there were zero parseable answers, exact successes or emitted stop markers. Interim repetition ranged from .887 to .898. Across both panels, two pins and three depths this gives 1,152 failed generations. The count includes correlated variants and repeated inputs. It is not a sample of 1,152 independent tasks. [Performance and component scores](figures/development-90668.csv)

### Which parts of the response got worse?

In a post hoc [token decomposition](figures/answer-components-90668.json), all 864 candidate totals matched the primary receipts within 7.4 × 10⁻⁷ nats per target. At Standard, the 32.58 extra nats on the original answer split into +37.89 on fixed template text, +3.61 on the decision, −4.21 on the first amount, −2.25 on the repeated amount, −1.99 on the evidence ID and −.46 on the end marker. The template includes 36 tokens per answer. All component changes use the same 24 scenarios. The repeated amount is already visible in the forced answer. This result separates a format penalty from gains in reproducing local values. Neither effect implies correct selection of the relevant record. At Standard, every component interval for the interim relevant-minus-irrelevant contrast crossed zero.

### Sensitivity to checkpoint choice

Independent Python BPB moved from 1.29435 to 1.36166 in just 450 updates. It worsened on 57 of 64 repositories. All four recent raw pins were worse than day one on this panel, though 85,513 came close at 1.25736. The day-one score alone is therefore a fragile baseline. The interim regression was especially large, and the neighboring save recovered only part of the difference.

**Exploratory intervention.** We hypothesized that averaging nearby weights might attenuate short-term fluctuations during the constant learning-rate phase. [Izmailov et al.](https://arxiv.org/abs/1803.05407) studied stochastic weight averaging. [Hägele et al.](https://arxiv.org/pdf/2405.18392) evaluated window averages during language-model training. We have sparse saved endpoints, so we took equal arithmetic means of aligned FP32 tensors, then rounded once for BF16 inference. These are individual 97,536,768-parameter models with tied embeddings. All training generations and optimizer moments remain unchanged.

| Model at Standard | Pooled BPB | 70/20/10 NLL | Independent Python BPB |
|---|---:|---:|---:|
| Raw 85,513 | 1.41202 | 3.87592 | 1.25736 |
| Raw 86,267 | 1.40479 | 3.85370 | 1.28001 |
| Mean of earlier pair | 1.31632 | 3.63215 | 1.14491 |
| Raw 90,218 | 1.42038 | 3.87468 | 1.29435 |
| Raw 90,668 | 1.42620 | 3.87306 | 1.36166 |
| Mean of later pair | 1.33455 | 3.65294 | 1.19211 |
| Equal mean of all four | 1.30833 | 3.59328 | 1.14650 |

The [two-pair screen](figures/midpoints-90668.json) passed against **every** raw endpoint. Relative to the better pooled endpoint within each pair, BPB changed by −.08847 [−.09362, −.08380] and −.08582 [−.09295, −.08059]. The later average nevertheless underperformed the earlier one. Their endpoint gaps differ (754 and 450 updates). These are dependent, retrospective tests. The four-pin result was an additional exploration after seeing both pairs. It improves pooled BPB by 8.26% against the latest raw checkpoint. The earlier pair retains slightly lower independent Python BPB.

**Replication and competing explanations.** A second implementation constructed a fresh model from a tree of stacked FP32 tensors, used a separate log-sum-exp scorer and reproduced both the latest raw and two-pin mean within 5.3 × 10⁻⁷ nats per target for every document. The best raw logit multiplier on a nine-point grid from .80 to 1.20 was 1.00 for pooled BPB, mixture NLL and independent Python. Matching the averaged tensor norms while retaining raw directions gave 1.42602 pooled BPB. Using averaged directions and raw norms gave 1.33422. The effect survives controlling for per-tensor scale. These controls concern weight geometry, distinct from the recurrent **activation** manipulation above. [Replication results](figures/averaging-controls-90668.json)

We have not isolated learning rate, data order, optimizer or shared weights as the cause. Both implementations reuse the same hardware, architecture, evaluation inputs and original training trajectory. They are a numerical cross-check. A future time-selected pair is required for prospective replication. We did not install an averaged training state or choose a new primary checkpoint.

### Can the model respond to a changed fact without producing JSON?

We froze a new, deliberately small development test after the structured failures. Each pair contains two plain prefixes and two candidate tokens. The correct choice reverses. Below we count **pairs with both strict preferences correct** at Standard. A fixed answer preference earns zero pairs. These are forced comparisons. For example, interim Standard got 93.75% of the individual direct agreement choices right, while full-vocabulary greedy top-1 matched the intended verb on only 40.63%. Alternative grammatical continuations are possible.

| Task | Pairs | Six hours | Day one | Interim | Earlier mean | Later mean | Four-pin mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agreement | 32 | 31 | 32 | 28 | 32 | 27 | 32 |
| Agreement across a modifier | 32 | 30 | 27 | 28 | 32 | 29 | 32 |
| Digit copying | 32 | 28 | 30 | 27 | 32 | 26 | 28 |
| Nearby named lookup | 32 | 4 | 8 | 5 | 10 | 6 | 12 |
| Lookup with filler | 32 | 5 | 20 | 10 | 14 | 15 | 23 |
| Python variable binding | 32 | 1 | 4 | 10 | 1 | 10 | 3 |
| Python conditional | 32 | 0 | 0 | 0 | 0 | 0 | 1 |
| Small addition | 16 | 1 | 1 | 1 | 2 | 3 | 3 |

[Raw single-token comparisons](figures/completions-90668.json) · [Transfer to weight averages](figures/averaged-completions-90668.json) · [Design](evaluation.md#single-token-counterfactual-stress-test)

No Standard family met the positive change criterion from day one to interim. For the four-pin average versus raw interim, both agreement tasks improved 12.5 percentage points each [3.1, 25.0], and lookup with filler improved 40.6 points [21.9, 59.4]. Python variable binding declined 21.9 points [−37.5, −6.3]. Intervals are paired within template. The distant condition also introduces filler, so the improvement does not identify a benefit of greater distance. The tasks share vocabulary and templates. Multiple exploratory contrasts increase the risk of chance findings.

All three averages also scored zero exact, decision, evidence, parse and termination successes on the 96 v2 prompts at Standard. Repeated trigram fractions were .851, .885 and .830 for the earlier, later and four-pin means. These 288 additional failures demonstrate that the language improvement did not remove the structured generation floor. The averages exist only in evaluation memory. There is no averaged optimizer checkpoint.

## How training mix relates to clipping and validation

[Cycle measurements and recency plot](figures/README.md#clipping-and-source-recency)

We reconstructed source exposure from each update's shifted target interval. Each window contains 30 cycles of 3 Fast, 3 Deep and 14 Standard updates. A multiplier of 1 leaves the gradient intact. Correlations are Pearson coefficients across updates within one window.

| Last update | Clipped / 600 | Median when clipped | Minimum | 5th percentile | Norm p99 | Scale vs Python share | Scale vs depth |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14,740 | 151 | .879 | .380 | .716 | 2.005 | −.710 | −.040 |
| 86,250 | 298 | .894 | .184 | .639 | 2.030 | −.622 | .003 |
| 86,890 | 272 | .899 | .277 | .668 | 1.944 | −.612 | .060 |
| 89,330 | 264 | .891 | .174 | .593 | 2.145 | −.733 | −.015 |

The multiplier's median, p95 and p99 over all updates were 1 in each window. The last window's most severe clipping followed a norm of 5.763. The correlation with loss was positive (.351), so severe clipping could occur even at low loss. The association with Python share persisted within Fast, Standard and Deep (−.782, −.747 and −.669). Long files can occupy successive updates. Source, formatting, length and predictability are confounded. Gate gradient norm medians rose from .061 to .118 across the first and last windows, compared with .103 to .122 for the recurrent pair. These groups intersect at the two shared gates.

The fixed norm cap changes the contribution of the newest gradient to accumulated moments. MLX Muon uses momentum .95, Nesterov mixing, Frobenius normalization and three polynomial iterations here. A uniform rescaling of the mixed matrix largely cancels in normalization, while changing the incoming gradient relative to prior momentum can rotate that matrix. AdamW's first and second moments also carry history. A .174 multiplier alone says little about the change in parameter step. We retain the cap and optimizer. We tested that mechanism in [three one-step replays](figures/clipping-replay.json) using identical incoming weights, moments, gradients and shifted targets within each pair. The independent clipped calculation matched the production parameter step exactly in all measured groups. With a gradient multiplier of .823 at 65,293, the shared matrices retained 99.84% of the uncapped step norm, yet the norm of the vector difference was 7.29% of the uncapped step. At 88,602 a .799 multiplier left the step norm at 100.46%, with a 9.46% vector difference and cosine .99555. Embedding step differences were 2.97% and 4.79%. The naturally unclipped control at 86,268 yielded zero difference throughout. These data support directional effects despite similar matrix step lengths. The two clipped steps are restart examples, not a representative sample of the extreme tail. The [replay](qualification.md#matched-clipping-diagnostic) took 12.07 seconds with 4.55 GiB peak MLX allocation. No replay produced a checkpoint or changed the worker cursor.

**Exploratory source recency test.** We counted Python targets in the last 100 updates before each periodic validation from update 40,000 onward, with normalized weights proportional to 0.95 raised to the lag (zero for the most recent update). Across 34 observations through 87,625, recent Python fraction correlated −.657 with Python BPB, +.249 with educational BPB and +.131 with Wikipedia BPB. The Python association was weaker after the day-one review (−.386 across 16 events). This suggests measuring recent exposure alongside checkpoint scores. The sources compete for a fixed budget. Repeated measurements on the same documents are dependent, and we selected the analysis after seeing volatility. We required at least 15 new events before assessing descriptive replication. Only one more event preceded the freeze. With that event at 90,667 the [35-row table](figures/recency.csv) gives correlations of −.655, +.260 and +.141 respectively. The replication criterion remains untested.

**Cost.** Updates 88,731–89,330 sustained 3,138 targets per synchronized second. Fast, Standard and Deep sustained 3,484, 3,137 and 2,855. Overall median and p95 update times were 1.267 and 1.615 seconds. Of 783.25 synchronized seconds, 588.62 included forward, backward and accumulation, 12.17 included norm reduction and finite checks, and 182.46 included clipping and optimizer application. Data preparation added .18 seconds. Peak recorded MLX allocation was 3.16 GiB. Existing timers cannot separate compilation, forward, backward and device waits within those categories.

## Data exposure and availability

The [expanded inventory](data.md#billion-id-expansion-on-december-11) contains 821,193 training documents. At the operator boundary at 89,333 the model had seen 3.7515 shifted targets per distinct parameter, including document controls. Counting every available complete broad update would give 10.2526 targets per parameter. This upper bound on exposure does not imply semantic uniqueness. The [Python audit](figures/exposure-89333.json) checked repository separation at all 24 parts. In a fixed document sample, 38 of 301 Python files failed an AST parse. This merits a version-aware source-quality comparison before changing filters. Selection based on syntax alone could remove older APIs and fragments that generalize to the evaluation distribution.

## Interventions and limits

**Weight-space diagnostics.** [Theta](https://weightspacelabs.ai/theta/) is a learned weight autoencoder. Its encoder embeds row-wise chunks of 256 scalars, using 2,048-token windows. A network this size needs at least 381,003 weight tokens before row padding. Reconstruction quality, latent proximity and downstream performance of reconstructed networks are different quantities. In particular, our three depths have identical parameter values. A weight-only statistic cannot distinguish their outputs without information about execution. [The library](https://github.com/weightspacelabs/theta) uses PyTorch models and custom layer embeddings keyed by tensor names and shapes. Shared storage and repeated invocation would have to survive an explicit MLX mapping. [Dependencies](https://github.com/weightspacelabs/theta/blob/main/pyproject.toml) include Torch, Transformers, Diffusers, Safetensors and Hugging Face Hub. The published examples use CUDA. We have no validated MLX path or measured Apple Silicon peak. The code and the inspected [200M](https://huggingface.co/weightspacelabs/theta-200M/tree/main) and [3B](https://huggingface.co/weightspacelabs/theta-3B/tree/main) model repositories show MIT licensing. The repository sizes shown on December 11 were 2.61 GB and 14.8 GB respectively, before runtime dependencies. We did not download them. A future study would need to predict held-out behavior beyond layerwise drift and update norms on independent model lineages. Our one lineage cannot validate that use.

**Performance.** The fixed-shape broad worker compiles gradient and update functions by depth. [MLX compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) can specialize on shape, so the first calls for each length and depth need separate timing. [The installed version's Metal attention implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp) has kernel-specific mask and log-sum-exp constraints. Keep the small-sequence backward fallback and compare native GQA against explicit FP32 attention when changing shapes. Even halving norm-reduction time at the last measured mix would save under 1% of the update. A more promising but higher-risk lever is optimizer matrix work. Require identical checkpoints, interleaved order across repeated complete cycles, synchronized timing, comparable gradients and a net gain above 3% with a paired interval excluding zero. Replacing the orthogonalization polynomial changes the optimizer and requires a separate quality trial. We do not authorize that change based on kernel timing.

**Context and capability.** BF16 K and V at batch one use 2 × 3 × 64 × 2 bytes per token per executed block. A full 8,192-token cache occupies 72, 84 or 96 MiB by depth, excluding workspace, weights and allocator overhead. This estimate cannot establish backward feasibility or retrieval quality. [RULER](https://arxiv.org/abs/2404.06654) motivates testing multi-record aggregation alongside retrieval. Preserve short examples and grade paired short and long problems at several positions. A successful prefill alone provides no basis for training past 8K.

**Post-training.** The [supervised path](../src/cahokia/training/instructions.py) uses a new AdamW state, an assistant-only mask shifted with the labels, and accumulation weighted by assistant targets. It includes control tokens for model calls and excludes supplied tool results. Audit template and family overlap before training, report base-language loss as a retention check, and branch only from one verified common checkpoint. [DeepSeekMath](https://arxiv.org/abs/2402.03300) studied group-relative training at 7B. At our scale the [mixed-reward feasibility gate](reward.md) can instead yield a supervised-only result. Compare both charged time and accepted update counts, including rejected rollout groups. Avoid interpreting a difference in response length as reward learning.

**External arithmetic.** Following the distinction between selecting a call and executing it in [Toolformer](https://arxiv.org/abs/2302.04761), report argument correctness, execution, answer correctness and latency separately. The [local runtime](../src/cahokia/compute/__init__.py) checks a fixed module digest, forbids imports and memory, limits [Wasmtime fuel](https://docs.wasmtime.dev/api/wasmtime/struct.Store.html#method.set_fuel) and independently checks integer answers. Compare disabled, correct, corrupted and wrong-operand conditions. A hidden-state addition alongside a textual result cannot by itself establish a hidden-only capability.

### Alternatives considered at the interim review

**Initial recommendation, superseded by the restart decision below.** Retain the raw lineage and keep training paused for a decision. The next discriminating experiment is an isolated supervised transfer test before committing the remaining broad allocation. Use the same frozen development identities, equal assistant targets, paired data order, recurrent exposure and a freshly initialized optimizer on each branch. Compare the raw pin with a prespecified average. Measure short language retention, correct preference reversals, valid structure, evidence and decisions separately. Publishing a parseable answer alone is insufficient. Any new training branch needs an explicit ledger allocation and peak-space check.

**A loop with exact execution.** The [existing runtime](../src/cahokia/compute/__init__.py) verifies the WASM module digest and exports, disallows imports and meters fuel. The [decoder](../src/cahokia/model/inference.py) currently generates a call and appends result tokens. Its optional hidden condition also adds a representation at entry to the shared pair. The mean of result-token embeddings discards token order, so two digit sequences with the same token multiset collide. A successful answer in that condition cannot identify hidden-only use. The mechanism is different from a learned interpreter.

The [Nanochat coprocessor preview](https://huggingface.co/eastlondoner/nanochat-wasm-fused-preview-01) couples a 4.9B host to a frozen interpreter transformer through learned bridges and requires special numeric encoding. Its authors report unreliable triggering. [A Tool in the Forward Pass](https://arxiv.org/abs/2611.00783) reports object tracking with a supervised tape writer in a 1B host and weaker reliability when learning from final answers. Neither establishes feasibility here.

A compatible research target is a supervised, fixed-width operation and operand selection at a designated token after the first recurrent pass. Reuse the tied vocabulary scores and existing typed runtime. Return an order-sensitive, position-coded representation only at that position before the next pass. Test a fixed result slot with no result text. Compare no execution, textual return, hidden return, wrong operands, corrupted result and oracle calls. Freeze calls during comparisons of the return channel. Require causal cache equivalence, correct operands and a held-out paired advantage over disabled and corrupted controls after charging synchronization and recomputation. First demonstrate operand selection on development examples. Hard selection and execution are discrete, so supervision of the intermediate choices is essential to this design. This proposal has not been trained.

**Attention and optimization.** [Gated DeltaNet](https://arxiv.org/abs/2412.06464) combines selective forgetting and delta updates to a bounded recurrent memory. Its time-axis recurrence is distinct from our shared depth. A hybrid could help if 8K attention cost limits useful context. It changes the cached state, tensor shapes and backward path. The [second version](https://arxiv.org/abs/2605.22791) decouples erasing and writing, with [reported long-sequence stability concerns](https://arxiv.org/abs/2611.34051). First require a counted 97,536,768-parameter design, a native Metal training benchmark with gradients at 1K and 8K, and a retrieval control. Current short-task failures alone provide no evidence for replacing GQA.

[Polar Express](https://arxiv.org/abs/2505.16932) offers different matrix-sign polynomials. [NorMuon](https://arxiv.org/abs/2510.05491) adds row-level adaptive state. Either would require a separate matched qualification, including fresh-process recovery. Given the averaging result, a matched constant-rate versus short cooldown comparison with the existing optimizer is a more direct test of endpoint sensitivity. Keep raw and averaged endpoints in both arms. Do not change the broad schedule or infer optimizer failure from the averaging effect alone.

### Decision after the extended review

On December 11 we froze the first training lineage at update 90,668. The unresolved question is whether reliable execution can emerge when intermediate programs, operand selection and temporal validity are taught from the beginning. We chose [one integrated successor](cahokia-ii.md) with [documented sources](research-sources.md), a fresh initialization and the same overall parameter count. It receives different supervision and sequence operators. The appropriate future result is the complete system's accuracy and cost on previously unseen scenarios. Any change from this first lineage will conflate data, initialization, architecture and training history. The measurements above describe Cahokia I.

## Cahokia II methods and attribution

**Contribution.** Our contribution is assembling and implementing these methods together under a fixed laptop resource budget, and documenting the behavior of that system. We make no claim to invent the component methods, to be first to combine them or to have reproduced their authors' results. We use one initialization and no separately trained comparison models. Component effects are unidentified.

| Prior work and credit | What the Cahokia II implementation does |
| --- | --- |
| [Vaswani et al., Transformer](https://arxiv.org/abs/1706.03762), [Dehghani et al., Universal Transformers](https://arxiv.org/abs/1807.03819), [Geiping et al., recurrent depth](https://arxiv.org/abs/2502.05171) and [Thinking Machines, Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) | Return to a common stem representation on each pass. A learned vector gates a normalized residual difference. The full attention-residual routing and MoE of Inkling are absent. |
| [Liquid AI, LFM3 §3](https://arxiv.org/pdf/2612.00514), [Beltagy et al., Longformer](https://arxiv.org/abs/2004.05150), [Ainslie et al., GQA](https://arxiv.org/abs/2305.13245), [Su et al., RoFormer](https://arxiv.org/abs/2104.09864), [Qiu et al., gated attention](https://arxiv.org/abs/2505.06708) | Mix short gated convolutions, local and global GQA. Use a 256-token local window, partial global rotary encoding, four convolution taps and the existing slice-based head gates. |
| [Yang et al., parallel delta rule](https://arxiv.org/abs/2406.06484) and [Gated Delta Networks](https://arxiv.org/abs/2412.06464) | A grouped delta memory sits beside full attention inside the loop. Compute a strictly triangular solve by finite matrix powers over 32-token chunks. Pass an FP32 matrix state between chunks, separately for each invocation. |
| [RMSNorm](https://arxiv.org/abs/1910.07467), [SwiGLU](https://arxiv.org/abs/2002.05202), [Muon](https://github.com/KellerJordan/Muon), [AdamW](https://arxiv.org/abs/1711.05101) and [MLX](https://github.com/ml-explore/mlx) | Retain the original hybrid grouping of 84 projection matrices. New interfaces share the auxiliary AdamW group. Differentiate through every pass. |
| [Toolformer](https://arxiv.org/abs/2302.04761), [Meridian](https://huggingface.co/eastlondoner/nanochat-wasm-coprocessor/blob/main/meridian-paper-latex.pdf), [A Tool in the Forward Pass](https://arxiv.org/abs/2611.00783), [Wasmtime](https://wasmtime.dev/) | A directly supervised writer selects a bounded straight-line program. An import-free WebAssembly module executes arithmetic on the host. A checked binary result is injected only at the marker. Meridian's frozen neural interpreter and surrogate gradient are different. |
| [ChronoState](https://arxiv.org/abs/2608.09124) | Supply explicit elapsed and UTC features alongside event and pass encodings. This is externally supplied time. The model has no autonomous clock. |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [DeepSeekMath](https://arxiv.org/abs/2402.03300) and [Prover](https://arxiv.org/abs/2405.14333) | The design draws on intermediate supervision, checked procedural data and attention to active cost. The writer predicts instructions rather than future language tokens. No RL results are reported. |
| [Chen et al., Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) and [MLX checkpointing](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.checkpoint.html) | Recompute single-document block activations and output tiles during backward. We separately bound the chunk scan by carrying delta state between 1K tiles. |
| [PrismML, Bonsai 2](https://prismml.com/news/bonsai-2-family), [QuaRot](https://arxiv.org/abs/2404.00456) and [SpinQuant](https://arxiv.org/abs/2405.16406) | These motivate a deployment format based on fixed rotations with different precision in reused matrices. Training uses BF16 computation and FP32 master weights. A projected packed size is not a deployment measurement. |

See the [source review](research-sources.md) for scope, references and differences in model scale. The [decoder](../src/cahokia/model/ii.py), [delta operator](../src/cahokia/model/delta.py), [supervision](../src/cahokia/data/events.py), [program runtime](../src/cahokia/compute/program.py) and [training code](../src/cahokia/training/ii.py) specify the implementation.

## Cahokia II opening evidence

We recorded the first 64 updates at [revision 5419312](https://github.com/lukifer23/Cahokia-98M-MLX/commit/5419312f084e81d75150d147f527f1f1320740fa). The model first memorized 16 training events. The combined pre-update objective fell from 13.469 to 0.282 by update 17. After applying that update, all 46 masked next-token decisions and 69 supervised instruction fields were correct under teacher forcing. The result inputs were supplied by the checked training programs. The 17 repetitions contributed 782 targets from the same 46 positions. They are evidence of optimization and wiring only.

A fresh process reproduced the checksum of all parameter and optimizer leaves, resumed at text cursor zero and wrote a covering checkpoint at update 18. The first new event batch was saved at 26. At 53 the writer selected the instructions under a supplied marker. Autonomous marker selection requires separate generation evidence.

| Text updates only, excluding first occurrence per depth | Updates | Synchronized targets/s |
| --- | ---: | ---: |
| Fast | 10 | 3,385 |
| Standard | 21 | 3,008 |
| Deep | 10 | 2,655 |

The first 64 rows of the [update record](figures/ii-opening.csv) cover 180,224 natural-text targets, 151 new assistant targets and 782 opening targets. Dividing text targets by summed update seconds over all 44 text updates gives 2,875 targets/s including cold steps. These timings exclude corpus admission, checkpoint writes, data assembly and validation. [State identities and sample boundaries](figures/ii-opening.json) · [Reproduction](figures/README.md#cahokia-ii-opening)

## Cahokia II at two million text targets

We retained the first optimizer boundary beyond two million text targets as `first-2m`. It is update **532** with 2,005,040 next-token targets. The [training table](figures/ii-opening.csv) extends one update beyond the review to document the restart. All results here stop at 532. The [checkpoint and evaluation receipts](figures/ii-opening.json) bind the training revision, parameter and optimizer digest, evaluation revision, panel, denominators and charged sessions.

### Learning and cost

| Stream | Updates | Next-token targets | Supervised program fields | Updates clipped | Median multiplier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeated opening | 17 | 782 | 1,173 | 17 | .0101 |
| Fresh events | 26 | 1,314 | 1,543 | 26 | .0620 |
| Natural text | 489 | 2,002,944 | 0 | 329 | .7949 |

The fresh event stream covered 416 examples beyond the 16 opening examples. Its 26 updates account for 5.05% of the 515 post-opening steps but just 0.066% of their next-token targets. This fraction alone understates the emphasis on the events. Each procedure step optimizes two separately normalized terms, and each step advances the same optimizer. Strong clipping can change the direction of the momentum update. It cannot be interpreted as a proportional reduction in the parameter displacement. For text the minimum and fifth percentile multipliers were .0460 and .1071, with the 95th percentile at 1. The arithmetic mean training loss fell from 8.836 to 6.169 nats per target between the first and last 32 text updates. The windows contain different documents.

![Training loss, gradient multiplier, synchronized cost and throughput by depth](figures/ii-training.png)

The first two worker sessions charged 756.644 seconds, or **2,647 natural targets/s** and **2,650 total next-token targets/s**. These rates include startup, the opening exercise and saves. The review itself used another 109.428 charged seconds, including two failed attempts. All natural updates took 671.323 synchronized seconds, or 2,984 targets/s. Forward and backward accounted for 75.24% of that time, gradient statistics for 1.78% and optimizer application for 22.99% (rounded separately). Mean data preparation was 0.42 ms per text step, measured outside that interval. Peak training allocation reported by MLX was 3.19 GiB.

| Natural stream after the first step of each depth | Steps | Targets/s | Median step (s) | p95 (s) |
| --- | ---: | ---: | ---: | ---: |
| Fast | 121 | 3,394 | 1.203 | 1.283 |
| Standard | 244 | 2,997 | 1.363 | 1.451 |
| Deep | 121 | 2,675 | 1.524 | 1.629 |

### Prediction and autonomous behavior

We reused the historical panel at a 1,024-token evaluation context. The full score pools 260,659 targets and 1,017,801 original UTF-8 bytes. Each domain contains 24 documents. The smaller 12-document panel is nested. The largest document-level absolute discrepancy between fused and independently recomputed loss was below 0.0000007 nats per target. Both paths used the same logits. The mixture column weights per-target losses 70/20/10, while the equal column averages the three domain losses.

| Depth | 12 BPB | 72 BPB | Educational BPB | Wikipedia BPB | Python BPB | PPL | Mixture NLL | Equal NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 2.350778 | 2.455840 | 2.029531 | 2.301481 | 2.968182 | 770.35 | 6.244972 | 6.638404 |
| Standard | 2.350726 | 2.455724 | 2.029521 | 2.301441 | 2.967857 | 770.11 | 6.244848 | 6.638081 |
| Deep | 2.350695 | 2.455683 | 2.029534 | 2.301439 | 2.967706 | 770.02 | 6.244834 | 6.637964 |

The pooled second and third passes reduced loss by 0.000116 and 0.000041 BPB. The largest descriptive change was in Python. Educational loss rose slightly on the third pass. The receipt preserves aggregates only, so we cannot infer the number of individual documents helped or calculate a paired document interval from this observation. These small differences at one early checkpoint provide little reason to prefer deeper inference.

![Marginal depth differences in thousandths of a bit and greedy request latency](figures/ii-depth.png)

We requested 32 greedy generations per depth, four per development family, with up to 32 generation steps each. Each depth terminated 32/32, returned **one exact answer** in the register family, and emitted **zero calls** on 16 requiring a program and 16 requiring none. No generated program could be scored for operand selection or result use. The unaided match gives no evidence for successful execution. The same 32 cases recur across depths.

| Depth | Mean time to first token (ms) | Mean request (ms) | Exact | Correct executed values |
| --- | ---: | ---: | ---: | ---: |
| Fast | 8.8 | 23.5 | 1/32 | 0/16 |
| Standard | 10.2 | 26.5 | 1/32 | 0/16 |
| Deep | 11.7 | 30.1 | 1/32 | 0/16 |

Timing includes prompt preparation and decoding in fixed depth order. No call was triggered at this pin, so these timings cannot forecast successful assisted latency. The [24-hour review](evaluation.md#cahokia-ii) asks how well the model discriminates required calls and uses correct returns. We retain the training recipe and separate exactness from triggering, execution and verified value.

### Backward memory at long sequence lengths

On one indexed training document we measured increasingly long prefixes at Standard with the optimizer state resident. The first implementation asked the cross-entropy derivative for integer label gradients and failed before its first result. Stopping gradients on labels fixed that error. The next attempt reached **13.17 GiB at 8K**, exceeding the 11 GiB guard. We then subdivided the delta block into 1,024-position calls and passed the differentiable FP32 state across those calls. The 32-position solve inside each call was unchanged.

![Peak MLX allocation before and after tiling the recurrent memory, and measured execution time](figures/ii-context.png)

At 8K the revised peak was **4.15 GiB**, a 68.5% reduction on this input. The same path completed 16K at **5.68 GiB**. On the four overlapping lengths, logged losses agreed exactly and absolute gradient norm differences were below 0.000001. This checks scalar summaries only. It does not establish equality of every gradient. The two sessions ran under different power conditions. We draw no comparative speed conclusion. The [measurement table](long-context.md#measured-backward-cost) counts shape compilation, forward and backward work and the global norm. There was no optimizer step or distant-retrieval score. A post-review digest matched the pinned model and optimizer state.

## Early Cahokia II continuation

### A call can succeed at the wrong task

The first [periodic observation](figures/ii-periodic.json) after the early pin was at update 1,855 in ledger row 193. The worker scored the same 72 documents at Standard. At 7,151,616 natural targets and 1,472 fresh event examples, pooled loss fell from 2.45572 to **2.10197 BPB** (perplexity 295.62, mixture NLL 5.44628). Educational text, Wikipedia and Python reached 1.78885, 2.04238 and 2.35895 BPB respectively. The observation came between saves. The trained weights cannot be recovered from the aggregate score.

| Update | Required calls made / 16 | False calls / 16 | Correct call decisions / 32 | Executable / calls | Correct values / 16 | Exact answers / 32 |
|---:|---:|---:|---:|---:|---:|---:|
| 532 | 0 | 0 | 16 | undefined | 0 | 1 |
| 1,855 | 16 | 10 | 22 | 26/26 | 0 | 1 |
| 3,177 | 16 | 8 | 24 | 24/24 | 4 | 1 |
| 4,496 | 7 | 0 | 23 | 7/7 | 1 | 2 |

All 32 responses terminated at each of these first four observations. We count a decision as correct when the model calls on a required prompt or abstains on a no-call prompt. This gives equal weight to false calls and missed calls on the balanced panel.

The one exact response at 532 belonged to the register family. At 1,855 it belonged to arithmetic even though the program returned the wrong value. At 1,855 none of the 16 required programs matched the canonical tape. This pattern rules out failure to emit a marker as the sole explanation at this observation. A writer may select a legal operation on unrelated inputs. Independent arithmetic verification detects a bad execution of the selected program but cannot establish that the program expresses the requested operation. The same prompts recur throughout training. Treat the counts as dependent development observations.

At update 3,177, after 12,296,192 natural targets and 2,528 fresh examples, Standard reached **1.97168 BPB** (perplexity 207.77, mixture NLL 5.15830). Educational text, Wikipedia and Python measured 1.70346, 1.96286 and 2.09816 BPB. The four correct programs were exact matches, all in the arithmetic family. This subset contains **two minimum and two comparison problems**. Neither requires generating a long numerical result. Only one final response was correct among those four, despite all four returning a verified value and all four terminating. The other three required families still yielded zero correct values. All eight unnecessary calls came from binding and lookup. This evidence motivates separate measurements of result use, serialization and instruction construction. It cannot establish general arithmetic competence.

At **4,496**, after 17,428,480 natural targets and 3,584 fresh event examples, Standard improved again to **1.86547 BPB** (perplexity 155.87, mixture NLL 4.91861). Educational text, Wikipedia and Python reached 1.63129, 1.89047 and 1.90335 BPB respectively. The largest absolute change since 3,177 was on Python (−0.19480 BPB).

Eliminating eight false calls coincided with nine newly missed calls. The model called on every chain prompt, two arithmetic prompts, one expiry prompt and no register prompts. Only one required value was correct, in arithmetic. The two exact answers came from arithmetic and chain. **One chain answer was exact despite an incorrect computed value.** Every chain prompt triggered a call and none returned a correct value, so the family totals establish this mismatch even without a case transcript. The totals cannot tell us whether the model copied, guessed or recovered the answer independently. The next review will compare answer likelihood under controlled returns.

![Repeated Standard observations and checkpoint summaries](figures/ii-monitor.png)

### Language near 150 million text targets

We compared two Standard evaluations separated by just 12,288 natural targets, equivalent to three text updates. Both runs used 1,024 positions, the same tokenizer and the same 72 documents (260,659 scored targets and 1,017,801 original UTF-8 bytes). The three registered corpus manifests in the earlier run match the beginning of the later run's 24-part list. Cahokia II also saw 30,832 fresh procedural examples. The comparison aligns text exposure only. Architecture, initialization, objectives and compute differ.

| Run | Update | Natural targets | Pooled BPB | Educational | Wikipedia | Python | Mixture NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| [I](figures/standard-validation.csv) | 36,598 | 149,905,408 | 1.48209 | 1.33385 | 1.51106 | 1.47691 | 3.98251 |
| [II](figures/ii-periodic.json) | 38,545 | 149,917,696 | 1.49207 | 1.34661 | 1.53144 | 1.46268 | 4.01661 |

The pooled gap was **+0.00997 BPB** for II, smaller than the variation between successive observations. For example, II moved from 1.52973 to 1.46603 to 1.49207 in the three observations ending at 38,545. The lowest periodic score through that point was 1.45712 at 31,675. These measurements can fall between saves. We cannot select the best-scoring weights from an evaluation log.

![Periodic language scores and mean differences by source](figures/ii-comparison.png)

As a descriptive check, we took the arithmetic mean of **every periodic observation** from 100M through 150M natural targets. The interval was chosen after observation. Pooled BPB averaged 1.46831 for I (nine scores) and 1.48340 for II (ten). The difference was +0.02224 on educational text, +0.02340 on Wikipedia and −0.00622 on Python. The 70/20/10 mixture NLL also favored I, 3.97679 versus 4.03434 nats per target. Pooled BPB weights by bytes, while mixture NLL weights per-source token losses. Repeated measurements share documents and nearby weights. Unevenly spaced evaluations on one run each cannot establish a component effect. The two generations used different behavioral tests, so we compare language only.

### Language through 230 million text targets

We kept the original 150M cutoff and examined the **next 15 periodic scores** from II through update 59,068. We included all 14 observations from I in the same exposure interval, above 150,000,000 and at most 229,781,504 natural targets. This is an exploratory follow-up. The [figure above](figures/ii-comparison.png) shows each observation at its actual exposure.

| Mean over observations | [Cahokia I](figures/standard-validation.csv) | [Cahokia II](figures/ii-periodic.json) | II minus I |
|---|---:|---:|---:|
| Pooled BPB | 1.43756 | 1.45028 | +0.01272 |
| Educational BPB | 1.32395 | 1.33578 | +0.01183 |
| Wikipedia BPB | 1.50419 | 1.51923 | +0.01504 |
| Python BPB | 1.33501 | 1.34294 | +0.00793 |
| Mixture NLL | 3.92190 | 3.95680 | +0.03490 |

II improved on all three sources relative to its own earlier interval. Its small Python advantage over I reversed. At the nearest observations, I scored 1.41753 BPB at 229,646,336 natural targets (update 56,066) and II scored 1.45262 at 229,781,504 (59,068, perplexity 50.99). The 0.03509 difference is larger than the average gap. II reached its lowest periodic BPB of 1.43155 at 48,224, then varied between 1.43260 and 1.48012. We see no sustained language advantage for the new system.

### Where computation breaks down

At 38,545 Standard made all 16 required calls and eight unnecessary ones, covering every binding and lookup prompt. All 24 selected programs executed. **None of the 16 required values was correct.** All responses terminated. The six exact answers comprised one arithmetic, three clock and two conditional responses. This gives another case of a correct final answer despite an incorrect program result. An elapsed-blind shortcut can solve all four original clock questions.

The [28 scheduled evaluations](figures/ii-periodic.json) from 1,855 to 38,545 used the same four prompts per family each time. Each row below therefore represents 112 presentations of four distinct prompts. The opening review is excluded. A program counts as executable when the executor returns a verified result. A value match requires equality with the requested answer. An exact answer requires the generated response to match and terminate.

| Required family | Calls | Executable | Canonical programs | Correct values | Exact answers |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 106 | 106 | 63 | 63 | 56 |
| Registers | 101 | 101 | 0 | 0 | 0 |
| Expiry | 109 | 109 | 0 | 0 | 1 |
| Chain | 112 | 112 | 0 | 1 | 4 |

The single correct chain value at 12,569 came from a noncanonical program. Aggregate counts cannot distinguish an equivalent solution from a coincidental match. At 28,904 only 11/32 responses terminated. All 32 terminated at the observations immediately before and after it. We retain the failure in all denominators.

**How often did a correct computation lead to an exact answer?** The periodic records preserve separate counts for correct values and exact answers. We can bound their overlap without assuming that they occurred on the same prompts. In each required family at each observation, let V be correct values, A exact answers and N cases. The overlap lies between max(0, V + A − N) and min(V, A). Summing these bounds across the 112 family-by-observation groups yields **27 to 46** joint successes in 448 presentations. Thus at least **18 of 64** correct values failed to produce an exact answer, and at least **15 of 61** exact answers on required prompts occurred without a correct return. These are [counting bounds](../tests/test_ii_evidence.py). They cannot identify whether the decoder read a return, guessed, or failed to serialize a number.

Across the ten observations in the 100M–150M interval the model made 159/160 required calls and 96/160 false calls. Of 255 executable programs, 23 returned a requested value, all in arithmetic. The 120 register, expiry and chain presentations produced **120 executions, zero correct values and zero exact answers**. Overall, 54/320 answers were exact. The repeated prompts preclude treating 320 as the number of independent tasks.

This localizes one failure before the result reader. On these tasks the writer supplies the wrong value even when the model invokes the tool. Increasing marker frequency alone cannot fix this. The [released-checkpoint review](evaluation.md#released-checkpoint-diagnostics) will separate opcode, address and register errors, then test whether supplying correct results improves answer likelihood and serialization. We leave the trajectory unchanged through the scheduled boundary.

### Which programs did the model see?

At update 59,068 the model called on 16/16 required and 12/16 unnecessary prompts. All 28 programs executed. Two returned the requested value, both in arithmetic. Eight answers were exact and all 32 terminated. Over the 15 evaluations after the earlier report there were 228/240 required calls and 132/240 false calls. Of 360 executions, 42 returned a requested value. All 42 came from arithmetic. The model answered 82/480 presentations exactly. The repeated 32 prompts remain the units of observation.

![Demonstrated writer programs and autonomous performance by task family](figures/ii-programs.png)

We [reconstructed the training supervision](data.md#program-coverage) through 59,068. Among 47,248 distinct example indices, 23,624 had a program. All **16 distinct sequences of operations and operand addresses** had appeared by update 248. In the development panel, the four arithmetic prompts used demonstrated sequences. The other 12 required prompts demanded new combinations. For expiry each individual field had received positive supervision at the same instruction position. Register and chain prompts required at least one field label never targeted in that position. An equivalent alternative may exist, so an unfamiliar reference sequence alone does not imply an impossible task.

Over 43 evaluations, the model returned correct values on 105/172 arithmetic presentations, 0/172 register presentations, 0/172 expiry presentations and 1/172 chains. The family and exposure differences coincide with task difficulty and format. These data cannot distinguish failure to learn the demonstrated programs from failure to transfer them. The [matched program panel](evaluation.md#matched-program-transfer) isolates operation changes on identical numbers. It was frozen before model scoring. See the [day-one transfer results](#the-operation-edit-defeats-familiar-programs).

### What moved during learning

The mean absolute message coefficient after tanh rose from 0.01966 at the pin to 0.05706 at [1,410](figures/ii-weights-1410.json), 0.10638 at [2,285](figures/ii-weights-2285.json), 0.16027 at [3,168](figures/ii-weights-3168.json), and [0.20539 at 4,038 and 0.24086 at 4,898](figures/ii-weights-4898.json). Of 768 channels, the count below 0.01 fell from 255 at the pin to one at 4,898. None exceeded 0.95. This shows movement in the mixing coefficients. The [paired review](evaluation.md#released-checkpoint-diagnostics) measures message RMS against the anchor and compares losses and answer transitions across depths.

The final 100 natural updates at the pin clipped 24 times, compared with 329/489 over the entire opening text history. The last 100 through 4,898 also clipped 24 times. All 244 fresh procedural updates clipped. The median multiplier in their most recent 100 was 0.26948, versus 0.06197 in the initial 26. Each procedural step sums two means, one over assistant targets and one over active tape fields. Comparing these losses directly with text NLL would conflate denominators. Clipping rescales the incoming gradient before momentum and orthogonalization or adaptive normalization. It does not measure actual parameter displacement. The 4,637 natural updates averaged 2,987 targets per synchronized second, including cold steps. Excluding the first step at each depth gives 3,404 Fast, 2,991 Standard and 2,659 Deep. These rates exclude validation, saves and event work.

The [earlier export](https://github.com/lukifer23/Cahokia-98M-MLX/blob/c04ae73cdac8deb9a6df3dd5bd7cbc023b2c1cb5/docs/figures/ii-periodic.json) preserves the 4,898 cutoff. At the [verified save at 39,099](figures/ii-weights-39099.json), mean absolute message coefficient was **0.75738**. The 5th, 50th and 95th percentiles were 0.342, 0.802 and 0.985. No channels were below 0.01 and 120 exceeded 0.95. The large gap between sampled saves prevents dating this change precisely. Gate magnitude alone cannot establish useful information transfer.

Through [39,099](https://github.com/lukifer23/Cahokia-98M-MLX/blob/3f0e63e69e1ebbea871bd7f4ddd0529636de1e26/docs/figures/ii-periodic.json), 25,369/37,128 text steps and 1,954/1,954 fresh procedural steps clipped. The last 100 steps of each stream clipped 96 and 100 times with median multipliers 0.850 and 0.192 respectively. Text throughput was 3,069 targets per synchronized text second, or 3,501 Fast, 3,075 Standard and 2,722 Deep after excluding each depth's first text step. Including opening and procedural steps gives 2,985 next-token targets per synchronized update second across all streams.

At the [58,983 save](figures/ii-weights-58983.json), the mean absolute message coefficient reached 0.85367, with median 0.93062 and 324/768 channels above 0.95. To distinguish useful transmission from saturation we need the actual message relative to the anchor, the earlier-pass gradients and paired depth effects. The gate alone gives none of these.

Through [59,068](https://github.com/lukifer23/Cahokia-98M-MLX/blob/73750918ae56429febd49d32d52dc889eb4fc175/docs/figures/ii-periodic.json), 43,484/56,099 text steps and all 2,952 fresh procedural steps clipped. The latest 100 of each clipped 93 and 100 times with median multipliers 0.854 and 0.169. Synchronized throughput was 3,076 natural targets/s on text steps and 2,992 total targets/s across all updates. Excluding the first text step at each depth gives 3,510 Fast, 3,083 Standard and 2,728 Deep. Synchronized rates exclude periodic checks and checkpoint writes. The [live charged rate](progress.md#cahokia-ii-at-22-hours) includes those costs.

### Does a procedural update disrupt the next text step?

We explored the existing shuffled event slot without changing training. In each complete 20-step block after warmup, subtract the mean loss of the other same-depth text steps from the first text loss following the event. Exclude blocks ending with the event. Average over blocks equally. For a reference distribution, draw a uniform label within each eligible depth and block 2,000 times with seed 193, keeping observed text order, depth and losses fixed. This describes placement under exchangeability. Carryover, text order and shared optimizer state preclude treating the contrast as a causal estimate.

Through update 2,285 there were 97 eligible blocks. The observed contrast was −0.07338 nats per target, outside the central 95% shuffled range [−0.05428, +0.05626]. Gradient norm and clipping contrasts lay inside their own ranges. This was exploratory. We freeze one forward check on the **30 subsequent complete blocks from 2,498 through 3,097**, leaving a gap after the discovery sample. The primary outcome is the same text NLL contrast. Call it a repeat only if it is negative and below the new shuffled 2.5th percentile. Otherwise record an inconclusive replication or reversal. Gradient norm and clipping remain descriptive. Do not extend the window after observing the result, or change the recipe on the basis of this single contrast. [Estimator](../scripts/ii-evidence.py)

**Forward result.** We published the [rule and estimator](https://github.com/lukifer23/Cahokia-98M-MLX/commit/205e8a7431dcd682d4e2347927fe44b9d6afc7c3) before the first eligible update. All 30 blocks contributed. The contrast reversed sign to **+0.07622** within the shuffled range [−0.09741, +0.09052]. The initial association failed the replication criterion. Neither gradient norm nor clipping left its reference range. This small sample cannot rule out a practically important effect. We retain the schedule. The [sanitized contrasts](figures/ii-periodic.json) allow independent recomputation of both NLL estimates and reference ranges.

### Auditing the development instrument

![Call heuristics and temporal shortcuts on the original and proposed generators](figures/ii-shortcuts.png)

An elapsed-blind rule answering yes if elapsed time exists and unknown otherwise gets all four original clock cases right. Three are positive and one is missing. Across 8,192 deterministic development events, a 300-second threshold rule with access to missingness classified 818/1,024 clock questions and selected 776/1,024 expiration operands without reading the elapsed value. The last integer solved all 1,024 binding questions. The family label predicted all 4,096 call requirements in the second half. [Aggregate audit](figures/ii-procedures.json)

We therefore froze [matched temporal scenarios](evaluation.md#matched-temporal-development) before scoring the model on them. Even a rule given exact arithmetic and entity lookup reaches just 50% on the six timed variants and zero complete across-threshold pairs if it always selects from the prompt alone. Its irrelevant-feature invariance can still be perfect. A proposed [training-only curriculum](data.md#procedural-audit-and-candidate-curriculum) reduces simple call shortcuts on its own sample. This result concerns the generator. Neither a model improvement nor transfer to a new domain has been measured.

## Cahokia II at 24 broad hours

At update **64,622**, the [saved state](figures/ii-weights-64622.json) includes 251,392,000 natural targets, 51,680 fresh procedural rows and 17 presentations of the opening batch. The latter two streams contributed 163,109 assistant targets and 193,588 field labels. The natural exposure is 2.58 targets per parameter. The 72-document and original 32-prompt panels were reused throughout training. The [receipts](figures/ii-periodic.json) identify each checkpoint, evaluator revision, panel digest, attempted review and charged duration. No sealed examples enter this analysis.

### Prediction and recurrence

| Passes | BPB at 532 | BPB at 64,622 | Historical 12 at 64,622 | Perplexity on 72 | Mixture NLL | Documents improved over previous depth |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 2.455840 | 1.436996 | 1.458272 | 48.88 | 3.94172 | — |
| Standard | 2.455724 | 1.436437 | 1.457602 | 48.80 | 3.94025 | 56/72 |
| Deep | 2.455683 | 1.436305 | 1.457430 | 48.79 | 3.93978 | 53/72 |

All 72 documents improved between the two checkpoints at every depth. The Standard pooled reduction was 1.01929 BPB (95% paired interval 0.92418–1.12825). Giving each source equal weight gives a 1.04500 BPB reduction. The largest source change was 1.64293 BPB on Python. Standard scored 1.33375 on educational text, 1.50514 on Wikipedia and 1.32493 on Python. The second pass reduced pooled BPB by 0.000560 (95% paired interval 0.000445–0.000664), the third by 0.000131 (0.000082–0.000185). The 4,000 draws resample whole documents within domain. These gains are small compared with [the first lineage](#day-one-review-at-update-65292). Different architectures, token exposure and training histories confound comparisons between models.

![Language gain and paired program transfer across the two pins](figures/ii-paired-64622.png)

Gate magnitude alone overstates how much information might cross passes. At this save the mean absolute gate was 0.869, with 385/768 channels above 0.95. On eight program prompts the mean Standard second-pass message-to-anchor RMS ratio was only 0.0256, up from 0.00035 at opening. Average adjacent-state cosine was 0.9433 on pass two and 0.99996 on pass three at Deep. Standard first-answer loss had mean gradient RMS 0.00000275 at the first invocation and 0.0000251 at the last, holding the supplied result fixed. Gradients reach the earlier invocation, but near alignment on the final pass and small language gains warrant measuring the contribution of that pass separately. The writer reads the first invocation, before later passes can influence the program. Identical writer scores across depths therefore give little evidence about useful recurrence.

### The operation edit defeats familiar programs

We tested the [predeclared endpoint](evaluation.md#matched-program-transfer) on 28 scenarios per family at Standard. Each scenario pairs two questions with identical operands and a different required operation. The model called on every base and edited prompt. Supplying the marker yielded the same counts of correct values. No answer on these pairs was exact. At opening there were no autonomous calls on these pairs. Supplying a marker then produced four correct chain base values and zero register base values.

| Family | Base value | Edited value | Both values | Edit minus base, percentage points (95% paired interval) |
|---|---:|---:|---:|---:|
| Registers | 28 | 0 | 0 | −100 (−100 to −100) |
| Expiry | 0 | 0 | 0 | 0 (0 to 0) |
| Chain | 18 | 0 | 0 | −64.3 (−82.1 to −46.4) |

The 2,000 scenario resamples give degenerate intervals for constant outcomes. These describe this sample only. With implicit doubling even the familiar register operation yielded 0/28 correct values. The failure therefore spans instruction selection and addressing. Expiry failed even on the base wording. On the separate 1,056-prompt time panel, Standard classified half the timed clock cases correctly, missed all missing-time cases and got zero matched pairs right in either family. Changing elapsed time alone never produced a correct transition.

On the original panel, Standard went from 0/16 required and 0/16 unnecessary calls to 13/16 and 12/16. The mean first-token call probabilities were 0.810 and 0.735 (AUC 0.793). At this pin all 25 calls ran successfully. Only four returned the right value. With a supplied marker on the 16 required cases, the writer matched 8/33 reference opcodes, 26/33 left and 23/29 right addresses. The autonomous model answered 2/32 exactly at every depth. Standard had answered 6/32 at update 64,601 just 21 steps earlier. This instability makes single snapshots weak estimates of behavioral progress.

The Standard decoder answered 2/16 required prompts exactly given the canonical result, 2/16 given the writer result and 1/16 with the result unavailable. Removing the return raised reference loss by 3.46 nats per answer and changed 12 greedy outputs. Flipping one bit at position 0, 15 or 31 changed none, with mean penalties of 0.023–0.029 nats. A matched alternative value changed 9/10 eligible outputs. Removing a result also changes status and trace information. The evidence supports conditional sensitivity with poor numerical readout. It cannot establish reliable use of each bit or justify changing the supervision target.

### Cost and intervention

Timed Standard generation took 1.00 s over the original 32 cases, including 0.325 s in aggregate to first tokens (review 200). Output lengths and call rates vary, so these figures do not isolate the cost of recurrence.

The [pre-intervention export](https://github.com/lukifer23/Cahokia-98M-MLX/blob/0c3ce9605b20308b0b9f67e94c0a26df79fd1a75/docs/figures/ii-periodic.json) stops at 64,622. The 86,424.13 charged seconds yielded 2,909 natural targets/s. Natural updates alone achieved 3,080 targets/s of synchronized time. Excluding the first text update per depth gives 3,515 / 3,087 / 2,731 for Fast / Standard / Deep. Of 83,954 synchronized seconds for all streams, 62,853 went to forward/backward computation, 19,747 to optimization and 1,354 to gradient norms. The worker recorded another 153 seconds preparing inputs and 77 checkpoint writes averaging 2.21 seconds. In the final 100 updates of each stream 99 text and 100 fresh procedural gradients were clipped, with median multipliers 0.859 and 0.152. Neither implies an equivalent change in Muon or AdamW displacement.

The research intervention changes the [procedural sampling distribution](data.md#mixed-procedural-continuation). It preserves 8/16 familiar examples, introduces four operation and retrieval contrasts and four paired composition examples. The same optimizer, depth distribution and alternating return policy continue. The same boundary also corrects [numerical coupling across document resets](qualification.md#day-one-qualification). Exposure and time remain confounded, and the development failures helped select the new distribution. The [next comparison](evaluation.md#continuation-decision) can detect progress on these panels but cannot identify a causal effect of the mixture.

### Which instructions received supervision?

We [replayed reference labels](figures/ii-exposure-65551.json) from the worker receipts, checking the cursor, alternation of return source, assistant counts, program fields and independent Wasmtime execution at the two pins and both rolling generations retained at inspection. The opening batch contributes 17 presentations. At 24 hours, 25,976 required calls represented 16 distinct programs defined by opcode and address sequences. The most frequent program accounted for 25.0% and the first ten for 78.6%. The effective number, exp(−Σ p log p) over program frequencies, was 12.1.

![Program concentration and slot support](figures/ii-exposure-65551.png)

The writer produces separate logits for eight slots from one first-pass state. Slots three through eight received only ADD or HALT labels. Every edited chain in the matched panel required at least one unseen slot label. The 28 register edits instead combine familiar fields in a new sequence. The expiry edits combine familiar fields even though the required opcode sequence and address pattern have each appeared separately. Failure on these three families has different implications for generalization.

A simple chronological test exposes a second problem. On fresh day-one examples, learn the most common label for each sequence of alphabetic words in the first half and predict the second half, backing off to the training majority. This removes numbers, punctuation and clocks. It recovered **25,840/25,840** call decisions and **12,920/12,920** first non-LOAD operations given a required call. It recovered only 1,738/25,840 exact answers, versus 1,317 for the majority. These are available shortcuts. We have no evidence that the network implements this particular rule.

The [prospective generator audit](figures/ii-prospective.json) independently reproduced 32,497 calls and 2,017 programs in 65,536 examples. Retained, focused and paired portions contained 16, 26 and 1,985 distinct programs respectively, with overlap. Pooled effective diversity was **73.9** and the top ten accounted for **42.4%**. The same wording predictor got 28,777/32,768 call decisions and 13,791/16,279 operations, still above the respective majorities of 16,489 and 9,791. The [exploratory binding panel](evaluation.md#exploratory-readout-and-message-tests) balances the bag-of-words baseline independently.

**Observed exposure after the switch.** At 65,551 the worker had consumed 47 new procedural batches, 752 examples and 373 required calls covering 98 distinct programs. Of the 28 edited chains, 24 now combined previously supervised labels and four still had unsupported labels. None had the exact training tape. Fourteen expiry edits had an exact tape and the other fourteen recombined known fields. Even in the entire prospective audit the edited register and chain reference tapes require recombination. [Equivalent programs](#time-position-and-program-equivalence) change that interpretation for chains. The small prefix demonstrates delivery of new supervision. Model response remains an open question.

### Selection, execution and reading a number

An [archived comparison](figures/ii-pair-532-64622.json) uses actual scenario rows from reviews 199 and 198, in the order fixed by their common evaluator. The historical files lack explicit per-row hashes. This retrospective analysis rehearses the estimator. The [48-hour comparison](evaluation.md#paired-48-hour-review) requires new receipts for both pins. At Standard the supplied-marker chain base improved from 4/28 to 18/28, with 17 gains and three regressions. The paired change was +50.0 percentage points (scenario bootstrap 95% interval +21.4 to +75.0). Autonomous base computations reached 28/28 registers, 0/28 expiry and 18/28 chains. All 84 edited computations failed at both checkpoints. Zero observed changes in complete pairs give a degenerate empirical interval. No matched base or edited answer was exact at Standard on day one.

The original 32-prompt supplied-marker diagnostic at Standard scored 8/33 operation labels, 26/33 left addresses and 23/29 right addresses. The denominator excludes HALT and ignores LOAD's unused right operand. The independently reconstructed **loss** probe covers only the first 16 prompts. It averages 51 assistant targets (eight markers) separately from 63 program fields (19 instructions plus eight HALTs, 19 left and 17 right addresses). Opcode NLL rose from 4.570 to 8.995 nats between opening and day one while left-address NLL fell from 0.473 to 0.102 and right-address NLL rose from 0.455 to 1.391. A single small batch cannot establish an optimal loss weight.

On this day-one canonical batch the writer, reader, message and shared-block gradient norms were 3.852, 0.00137, 0.00421 and 4.169 respectively. Nonzero gradients establish connectivity for the measured objective. Their magnitudes reflect different parameter counts and paths. The writer receives direct label supervision. Its discrete decode and host execution prevent a final-answer gradient through the selected program. Answer targets remain canonical when the selected return is wrong. This could encourage robustness or induce the decoder to discount the result.

Of 25,976 required day-one calls, 13,056 used canonical returns and 12,920 used writer-selected returns. The former spanned −17,860 to +17,280. All bits from 15 through 31 tracked sign exactly, making isolated high-bit flips poor evidence about ordinary use. Each of the 80 reference rows in the new numerical probe uses a value observed at least 24 times in canonical returns. This verifies marginal value support only. The historical receipts cannot recover the selected-value distribution or a full opcode confusion matrix.

### Early movement and execution cost

The [verified FP32 changes](figures/ii-movement-64634.json) from 64,622 to 64,623, one Deep text update, were 0.297% of the starting shared-block norm, 0.0189% for the writer and 0.00427% for the reader. The latter two are consistent with carried AdamW moments despite no fresh program labels. The next interval included ten text steps and one mixed step. Its net displacement cannot isolate a procedural update. Through 65,551, clipping affected 846/882 text and 47/47 mixed updates with median multipliers 0.857 and 0.0985. Synchronized optimizer work took 269.9/1,168.4 text seconds and 14.3/33.5 procedural seconds. The compiled update already includes gradient scaling. Equal-shape batching of independent Muon matrices is a future profiling candidate subject to numerical and recovery equivalence. No speedup is assumed.

At day one 385/768 channels had |tanh(gate)| above 0.95. With unit RMS normalization before the bounded gate, the injected message has at most approximately unit RMS up to rounding. A growing anchor can thus reduce relative amplitude even with open gates. A saturated gate can also slow further gate learning. Neither fact establishes negligible predictive influence. The registered zero and norm-preserving permutation interventions test that dependence at fixed depth.

### First periodic observation after the switch

At [update 65,988](figures/ii-periodic.json), ledger 211 line 1,372, Standard scored 1.43164 BPB and perplexity 48.17 at 256,704,512 natural targets. After 1,104 fresh mixed examples, it made all 16 required calls and 12/16 unnecessary calls. All 28 executed, zero returned the requested value and 5/32 responses were exact. One exact answer occurred on arithmetic despite an incorrect returned value. The other four belonged to tasks requiring no program. Zero correct values had occurred at five of the 47 earlier periodic observations, most recently at 38,545. The failure deserves follow-up. Language loss was within previous variation. This is a repeated development observation between saves, with no new matched transfer scores. It cannot establish a curriculum effect.

### What the numerical channel can distinguish

We inspected the two retained pins and verified rolling update 69,205, with 269,225,984 natural targets and 55,344 fresh events. The [mechanism audit](figures/ii-mechanisms-69205.json) checks tensor digests, three step counters, training receipts and the return encoder. Each reference was executed through Wasmtime and its host verifier. The CPU experiment uses the FP32 768 × 48 weight from each save, applied to the **same day-one canonical inputs**. The 532 snapshot therefore measures an earlier matrix on a later input distribution. No inference model was instantiated.

**Clock confounding.** Of 51,680 fresh day-one rows, 50,570 supplied both UTC and elapsed time. The remaining 1,110 all had clock questions answered unknown. All 45,220 numerical targets had both readings. Of the 3,664 new mixed examples through 69,205, 3,607 supplied both, 23 supplied UTC alone and 34 supplied neither. Every one of the 57 incomplete rows targeted unknown. None had elapsed time alone. Missing time is thus a perfect predictor of unknown within these procedural rows. It does not follow that the network uses the shortcut. The 22 historical signed probes, 80 matched numerical rows and 256 exploratory binding examples all omitted both. The default event counter is also zero. In ordinary text the model supplies twelve zero features. A default event still includes two nonzero cosine features, so the two inputs differ.

**Coverage depends on the unit.** Day one had 13,056 canonical calls including repeated opening presentations. The 5,297 distinct inputs span rank 26. They include only the successful status, six possible final operations and eight lengths. All 80 new numerical rows occurred as *complete binary return vectors*, minimum seven and median 19 presentations. Each nevertheless had an operand outside the arithmetic training range of −99 through 99, and 77 had both outside it. For the older 22 probes, 18 had familiar vectors and 12 used at least one out-of-range operand. The vectors omit operand identities. Their coverage cannot certify familiar prompts.

![Reader columns and matched projection distances](figures/ii-reader-69205.png)

The matrix is far from isotropic. We define energy rank as exp(−Σ pᵢ log pᵢ), where pᵢ is a squared singular value divided by the sum of squares. The sign fraction below is the between-group sum of squares divided by the total centered sum of squares of BF16 projections, grouping negative versus nonnegative returns and weighting each by day-one canonical exposure.

| Update | Frobenius norm | Leading energy | Energy rank | Median cosine among columns 15–31 | Between-sign fraction |
|---|---:|---:|---:|---:|---:|
| 532 | 7.85 | 46.31% | 15.31 | 0.62163 | 96.72% |
| 64,622 | 336.39 | 97.18% | 1.21 | 0.99987 | 99.11% |
| 69,205 | 346.06 | 96.91% | 1.22 | 0.99987 | 99.09% |

At 64,622 the leading singular values were 331.62, 36.83 and 20.20. The smallest was 0.67. The matrix still has 48 nonzero singular values. Bits 15–31 contributed 74.37% of squared weight, lower bits 24.56%, final opcode 0.53%, status 0.14% and length 0.39%. These are weight shares. Correlated inputs introduce cross terms in the projection. Sign-extension features are identical on this canonical support, so their individual effects are unidentifiable from it. We lack the history of writer-selected bits, including possible outliers.

For observed successful one-instruction additions, median projected distances at 64,622 were 13.90 for adjacent nonnegative values, 14.57 for adjacent negative values and 1,616.70 for opposite signs with the same nonzero magnitude, each over 179 pairs. RMS over strictly positive and negative outputs was 3.33 and 60.43 respectively. These large asymmetries coexist with **zero exact collisions** among the 5,297 inputs after FP32 projection, BF16 rounding, or a separate isolated RMS normalization proxy. The model adds the return into a residual before subsequent normalization. The proxy cannot certify separability there. The [CPU reconstruction](../scripts/ii-reader.py) reproduces archived per-example projected RMS at both pins to within 1.2 × 10⁻⁷ relative error on eight cases each. The archived Standard mean marker-to-anchor ratio grew from 0.00798 to 1.02065 ([reviews 199 and 198](figures/ii-periodic.json)). A large contribution can convey little precision.

**Reinterpretation of the historical swaps.** We regenerated the operand permutations in development order and matched the affected cases to the private receipt for review 198. Nine of ten changed sign and flipped 27–31 bits. At each depth all nine changed the decoded response. The single same-sign swap changed six bits and no response. At Standard the mean reference sequence loss increase was 5.57 nats for sign changes and 0.026 for that one same-sign swap. The original effect is real but cannot isolate exact magnitude use. The [independent crossed study](evaluation.md#clock-and-return-identification) separates these questions.

### Time, position and program equivalence

The day-one clock family contained 10, 9 and 13 observations at threshold minus one second, equality and plus one second. Expiry contained 14, 12 and 5. Of the 229 later batches, the focused period family contributed 52, 68 and 60 **rows** at those offsets, four variants per underlying record. Revised-record validity added 37, 57 and 18. Dispatch added 41, 56 and 21. Both latter families include a competing entity. The active grammar uses below or switch-at rules. Reversing the textual comparison remains a transfer demand. We found no exact collisions before residual addition in either one-second contrast over 96 frozen scenarios per save, even after BF16 projection of first-pass clock features. The day-one median before-to-equality projected distance was 0.0091 in FP32 and 0.0402 after BF16 rounding. Quantization can enlarge a small difference when a coordinate crosses a rounding boundary. Decision relevance requires the downstream test.

The original [binding probe](../src/cahokia/eval/ii_probes.py) defeated an unordered-word heuristic but fixed the order of meanings. Looking up the position of the requested key predicted all 256 call decisions and all 128 operations given a call. Under independent rotations the best in-sample position-only totals are 128/256 and 64/128. The original arithmetic generator samples without replacement. All 1,133 indexed comparisons, including one opening index, therefore omit equality. The first 229 mixed batches add 208 comparisons across all executed reference slots, including five ties.

**Correction to the coverage interpretation.** Exact edited-chain reference coverage is still 0/28. A shorter observed MIN reduction is equally correct. A LOAD copies the first input and subsequent MIN instructions reduce a prefix. Starting with MIN of the first two inputs and inductively extending the same prefix produces the same signed integer for any valid list of that length. MIN cannot overflow. The [structural verifier](../src/cahokia/eval/ii_supervision.py) propagates sets of input indices and rejects unsupported operations or implicit constants. We also executed both forms on each case, reversed inputs, ties and signed extremes. The consumed original and focused tapes covered **24/28** edited chains at batch 47 (update 65,546, missing length four), and **28/28** at batch 69 (65,981). At the latter point length four appeared only once. Field coverage is a property of one chosen labeling. It understates functional support here. Arbitrary tapes that survive finite perturbations remain unproven.

### Supervision and architecture decision before the second review

**Working decision.** Preserve the current trajectory and architecture. If the registered review permits another intervention, first distinguish missing evidence, wrong instruction choice, exposure to wrong returns and weak serialization. The two changes at day one remain confounded with one another and elapsed training. The next tests are exploratory. They cannot retroactively isolate the curriculum.

The [trainer](../src/cahokia/training/ii.py) adds mean assistant loss and mean active program-field loss. An odd fresh batch uses a prefix-only first-pass decode, host execution and a detached 48-feature return. The target remains the verified reference answer. A writer error can thus create a misleading association for the reader, or encourage useful recovery. The masked next-token loss has no gradient through the discrete execution to the writer. Program labels still differentiate the writer and shared prefix. The critic we need here is a matched gradient and likelihood measurement. Historical writer errors cannot be reconstructed from logged losses or development accuracy.

Through 69,205 the mixed stream had 910 canonical and 913 predicted calls. The 2,486 nonmarker answer and end-turn targets on predicted calls are an **upper bound** on potentially conflicting positions among 11,320 assistant targets. If every predicted call were wrong, removing those positions would drop a median 44.8% of assistant labels per predicted batch and at most 53.8%. Reaveraging would increase the relative contribution of remaining marker and direct labels. The proposed diagnostic keeps all program labels, measures that reweighting and never steps the optimizer. A future canonical-only interval avoids changing either denominator but reduces exposure to imperfect calls. Verify retention under writer-selected returns before considering promotion.

#### Research basis and ranked options

The following are conditional engineering proposals. Each retains 97,536,768 parameters and the tokenizer. Estimates are arithmetic counts and live-buffer sizes, excluding framework temporaries and gradients. No option has a measured speedup. A new training recipe or execution graph requires a reviewed successor identity, fresh-process restoration and a pinned parent. Rollback would restore that exact parent and its optimizer, retain all charges and disclose replay. Do not transplant moments from a failed intervention into a parent.

1. **Correct the demonstrated supervision gap.** [Toolformer](https://arxiv.org/pdf/2302.04761) filtered API uses by their effect on future-token likelihood. That criterion differs from verified arithmetic truth. Here we can measure both. [Yu et al.](https://arxiv.org/pdf/2001.06782) motivate checking opposing gradients. A negative cosine is a local warning, insufficient to justify gradient surgery. If selected wrong returns degrade answer likelihood and produce opposing reader gradients, test a bounded canonical-return interval on unchanged events, preserving marker and field supervision. If errors instead track clock availability, prioritize matched nuisance-clock pairs. Choose one intervention. Both use the existing graph, weights and moments. A hypothetical 128 event steps at current cadence entail about 2,560 total updates, roughly one hour at the [early mixed rates](figures/ii-exposure-65551.json). Check the actual remaining broad ceiling and matched review time first. Reject if ordinary language or autonomous selection degrades, or the targeted paired behavior fails to improve.
2. **Learn serialization before replacing the reader.** [LLMs Know More About Numbers than They Can Say](https://arxiv.org/abs/2602.07812) found differences between internal magnitude probes and verbal decisions in larger models. For Cahokia, test existing answer-token supervision on independently verified pairs crossing decimal carries, signs and zero. Keep programs and the call marker. This adds no parameter buffers and fits the current 128-position event shape. Initialize from the pin unchanged. Guard against template copying by checking unseen decompositions, exact greedy digits, matched sequence margins and autonomous end-to-end answers. The [candidate bank](data.md#offline-availability-candidate) has not been activated.
3. **Local reader recoding if familiar controls still fail.** [Abacus embeddings](https://arxiv.org/pdf/2405.17399) encode digit position for synthetic arithmetic. [xVal](https://arxiv.org/abs/2310.02989) introduces continuous numerical inputs in scientific models. Neither validates our return interface. A parameter-neutral option is a 32-channel vector of ten scaled magnitude digits, ten presence flags, ten digit parities, sign and zero. Preserve the 16 metadata features. Interpolate from the existing binary encoding at coefficient zero, retaining the 768 × 48 projection and all moments at the boundary. This adds at most ten digit extractions per value and 128 bytes of FP32 features per call if both encodings coexist. Existing moment directions may be poorly suited to new semantics. Qualify the zero endpoint exactly and reject the change if it improves only sign, loses range or weakens status discrimination. This is a new representation contract despite unchanged tensor shapes.
4. **Shared writer refinement if supported operations still fail.** [Mask-Predict](https://aclanthology.org/D19-1633/) iteratively revises parallel predictions in translation. [Synthesize, Execute and Debug](https://arxiv.org/abs/2007.08095) uses execution feedback in Karel, where specifications include test outputs. Cahokia cannot assume such feedback at inference. Its single projection produces all eight slots from the same first-pass state. Shared context permits correlated choices, but later slots cannot condition on earlier decoded instructions. A possible second application uses the existing writer matrix W and a bounded residual from Wᵀ times masked field probabilities before projecting again. Initialize the feedback coefficient at zero. One refinement adds about 1.08 million multiply-accumulates and 5.75 KiB of FP32 score and state storage per call before temporaries. No new optimizer state, but shared gradients change. Check cache parity, operand dependencies, HALT, equivalent solutions, corrections versus regressions and latency. Reject self-reinforcing mistakes or a gain confined to supplied markers. Move this option ahead of recoding if verified returns are already read accurately.
5. **Multiscale timing only if downstream precision is lost.** [Time2Vec](https://arxiv.org/pdf/1907.05321) combines periodic and nonperiodic features. Preserve the existing scalar elapsed features and try an additional fixed elapsed sinusoid residual using four periods, gated off for missing time. Start at zero amplitude, reuse all moments and broadcast a single 768-wide vector per sequence, approximately 1.5 KiB in BF16 plus one vector addition per position and pass. The graph and cache semantics would require requalification. Reject periodic aliases, worse missing-time handling, or a failure on held-out thresholds and reversed comparisons.
6. **Change recurrence last.** [Geiping et al.](https://arxiv.org/abs/2502.05171) studied a 3.5B recurrent-depth model trained on 800B tokens. Cahokia uses a much smaller regime. A fixed blend of the current gated normalized message with a bounded fraction of the previous residual displacement could restore scale. Initialize the carry coefficient at zero and retain optimizer state. Extra work is linear in width per later position, up to one extra 1.5 MiB BF16 block of activations per 1,024-token sequence before autodiff. Verify cache and restart agreement, activation growth, held-out language and exact answers per unit time. Require the native, zero-message and channel-permutation controls first. Changing later recurrence cannot repair a wrong writer on a fixed prefix directly.

## Cahokia II.1

### Why we intervened early

On December 13 the operator authorized an early intervention. [Ledger 211](training-plan.md#cahokia-ii1-decision-record-before-migration) closed at update **71,502** after **26.5488 II broad hours**. The retained `ii-pre-refinement` checkpoint had consumed 278,163,456 natural targets and 57,184 fresh procedural rows. The last 5,504 came from the mixed curriculum. This is an operator boundary without outgoing evaluation. We rescored the preserved state and the 24-hour pin at a common clean evaluator revision. Neither the original planned 48-hour endpoint nor a counterfactual continuation was observed.

[Paired Standard results](figures/ii-pair-64622-71502.json) gave a modest language improvement from 1.43644 to 1.42924 BPB. The document bootstrap interval for the change was [−0.01728, +0.00318], with 42 improvements and 30 regressions. Required calls fell from 13/16 to 6/16 and false calls from 12/16 to 1/16. Correct returned values fell from four to two while exact answers rose from two to six. Pooling these successes would hide the change in behavior.

| Transfer at 71,502, Standard | Autonomous base / edit / both | Supplied marker base / edit / both |
| --- | ---: | ---: |
| Registers | 28 / 0 / 0 | 28 / 12 / 12 |
| Expiry | 12 / 1 / 1 | 12 / 10 / 8 |
| Reduction | 20 / 0 / 0 | 20 / 0 / 0 |

Each entry counts correct **computations** over 28 scenarios in its family. No pair jointly passed both computations and both answers. Supplying the marker raised the interpretability of the writer test. Correct values on the 224 supplied cases rose from 46 to 82, all by exact imitation, while premature stops rose from 11 to 68. No shorter equivalent solution was observed on the minimum edits. The [exposure analysis](figures/ii-mechanisms-71502.json) distinguishes observed alternatives with an algebraic proof from finite tests. Available equivalent programs do not guarantee the writer will select them. Multiple changes at day one preclude an isolated curriculum effect.

### Which information reaches the answer?

On the [early control panels](figures/ii-controls-71502.json), Standard gave zero exact answers on all 128 addition cases with supplied results, including the eight familiar cases with populated clocks. It solved 65/128 direct reads. Changing clock availability alone therefore cannot explain the arithmetic failure. In the consumed mixed prefix all 82 incomplete clocks still implied unknown. This association was avoidable. In the genuinely temporal test, one-second changes survived through the residual path and logits, yet failed to change the greedy decision. We prioritized correcting the examples over expanding the time projection.

Across 16 required development calls in the two frozen gradient batches, six selected results were correct and ten incorrect. On the incorrect subsets (four and six calls), nonmarker NLL increased from 2.27 to 3.16 and 1.87 to 2.01 with the writer's value. Canonical versus selected **answer-only** gradient cosines were −0.851 and −0.492 in the shared blocks, and −0.039 and +0.280 in the reader. The answer path gave no direct gradient to the discrete writer. A zero-norm cosine is undefined. No naturally invalid call occurred in this sample. Historical writer errors cannot be reconstructed from the training receipts. Unavailable returns and label masking are diagnostic interventions. Masking retains the marker while shrinking the answer denominator and can indirectly upweight other labels. We chose verified substitution with full original assistant and field supervision.

On 42,379 text targets, zeroing the message increased Standard loss by 0.00211 nats per target, and permuting channels at fixed norm increased it by 0.00259. Both controls changed two responses without changing exact counts. Fast has no second pass. These small effects provide limited evidence of useful language carry. The fixed-prefix writer has no route to revise its tape from later passes. We deferred shared iterative feedback, which would need paired counts of corrections, newly damaged tapes, inference time and full answer quality before a promotion.

### A new code for an existing channel

We reconstructed 13,056 day-one canonical return presentations including repeated opening updates (5,297 distinct vectors). Define sign fraction as the variance between the negative and nonnegative centroids divided by total centered squared distance, weighted by presentation count. The [encoding study](figures/ii-encoding-71502.json) compares the full input including fixed metadata. We tested exact signed i32 boundaries, random round trips and actual executions. Signed magnitude reserves its negative-zero bit pattern for the minimum integer. A decimal zero occupies the units place.

| Raw 48-vector | Sign fraction | Within-positive distance correlation | Within-negative |
| --- | ---: | ---: | ---: |
| Two's complement | 60.86% | .245 | .246 |
| ZigZag | 6.57% | .245 | .246 |
| Signed magnitude | 6.49% | .245 | .247 |
| Place digits, presence and parity | 8.01% | .583 | .586 |

Correlations use all distinct within-sign pairs of observed single-addition results, comparing Euclidean distance with absolute result difference. They are descriptive on this support. Binary alternatives decorrelate sign well. We selected [decimal places](cahokia-ii.md#ii1-numerical-interface) for the stronger within-sign relation and alignment to the output notation. Decimal carries can change multiple places, and BPE boundaries need not coincide with places. We did not compare accuracy by passing a novel encoding through incompatible weights.

Reconstructing just the seeded original projection with MLX 0.32.5 gave sign fraction 59.35%, leading matrix energy 3.21% and effective energy rank 46.47. This is a reconstruction, not a recovered initial checkpoint. The trained pre-intervention matrix had norm 350.28, leading energy 96.77% and effective rank 1.23. Its BF16 projection attributed 99.08% of centered variance to sign. Negative, positive and zero RMS were 62.01, 4.83 and 1.49 respectively. The negative and positive within-group covariance energy ranks were 1.60 and 1.75. The full matrix retained rank and distinct inputs still projected distinctly. Even adjacent changes could survive final normalization without changing the top prediction.

For a linear reader, each column's example gradient is its input coordinate times the same upstream vector. Repeated sign bits coactivate and receive nearly identical gradients and moment updates. They can contribute coherently before normalization. Normalization can suppress small within-sign differences relative to this common direction. These are plausible mechanisms. Neither a large norm nor a reduction in sign fraction demonstrates useful decoding.

We retained the semantic sign and metadata columns and replaced 31 numerical columns plus their moments. [Qualification](qualification.md#ii1-qualification) tested the real state before training. This is a **combined intervention** in representation, procedural distribution and return supervision. It preserves all ordinary text parameters at migration and the original tokenizer. Subsequent gradients still change the shared backbone. The [decision thresholds](evaluation.md#ii1-decision-rules-frozen-before-its-first-update) were frozen before update 71,503. We use one trajectory, one seed and repeatedly observed development panels.

### Initial II.1 observations

| Standard measurement | Pooled BPB | Python BPB | Required calls /16 | False calls /16 | Correct values | Exact /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| II at 71,502 | 1.42924 | 1.29025 | 6 | 1 | 2 | 6 |
| II.1 at 71,588 | 1.42627 | 1.27604 | 2 | 1 | 0 | 2 |
| II.1 at 72,111 | 1.43017 | 1.30534 | 16 | 12 | 0 | 1 |
| II.1 at 72,772 | 1.47427 | 1.44110 | 16 | 12 | 2 | 4 |

![Standard language loss and tool selection separated at the intervention](figures/ii-windows-72772.png)

The [early pin](figures/ii-primary-71502.json) and [three closed training segments](figures/ii-windows-72772.json) separate autonomous decisions, execution and final answers. Through 1,764.29 charged seconds, 64 II.1 event batches supplied 544 calls. All 64 updates clipped. Mean procedural objective by segment fell from 4.667 (4 updates) to 3.308 (26) and 2.940 (34). These are different batches. The last segment delivered 2,855 charged and 2,978 synchronized natural targets/s, compared with 2,925 and 3,009 in the pre-intervention mixed segment. The first 522 updates after the restart save at 71,589 moved the reader by 1.60% and the writer by 10.34% of their starting Frobenius norms. [Displacements](figures/ii-movement-72111.json) include natural and procedural steps. A clipping multiplier does not measure displacement.

**Domain warning.** Pooled BPB at 72,772 was 3.15% above the parent. Python worsened by 11.69%, while each other domain moved less than 0.4%. Against the first II.1 save reviewed at 71,588, [all 24 code documents worsened](figures/ii-parity-72772.json), with a pooled Python change of +0.16506 BPB (paired 95% interval +0.13845 to +0.19421). This triggered a source-recency investigation.

We used indexed shifted text targets to count consecutive code-free natural updates ending at each observation, capped at 100. The pause had code in the last update. The 30-minute exit followed **46** updates without code, despite a Python share of 10.85% in the last 100. Among the 28 earlier worker observations at or above update 35,000, the two with gaps of 20 or more scored 1.46268 and 1.47595 Python BPB. The other 26 had a median of 1.32051. This is a post hoc association with very few long gaps. It warrants checking subsequent observations without changing the data order. The single elevated pooled result did not meet the sustained stop rule. The high false-call count remains a separate concern.

### Two-hour decision

**No-go for six hours.** The timed endpoint `ii-2h` at **76,804** completed 7,164.20 charged seconds of II.1, including startup and exit. The [worker limits](checkpoints.md#ii1-boundary) reserve shutdown time. No policy changed at the review. We compared the operator pause at 71,502 with this endpoint, keeping Standard primary and using each pin's own numerical code. The endpoint matched the worker's outgoing language and event validation in a fresh process. The operator pause has no outgoing observation.

The [frozen rules](evaluation.md#ii1-decision-rules-frozen-before-its-first-update) preceded the first update. The [primary reviews](figures/ii-primary-76804.json), [paired estimates](figures/ii-pair-71502-76804.json) and [numerical contrasts](figures/ii-places-76804.json) determine eligibility. Additional probes below are exploratory.

| Criterion | Measured at the review | Decision |
| --- | --- | --- |
| Recovery, budget and resource limits | Full restoration, no replay, 26 bound files identical, no resource stop | Pass |
| Pooled language and domains | One observation over 1.45783, none over 1.50071. Python crossed the domain warning once and recovered | Investigated, no sustained breach |
| Synchronized rate | Mixed II 3,009, final II.1 segment 2,982 natural targets/s. Each matched stream and depth within 1.2% after warmup | Below 5% investigation and 10% stop rules |
| Retain at least 24 familiar register base values | 28/28 at both pins | Pass |
| At most four false calls out of 16 | 1 → 3, with much higher interim counts | Pass at endpoint |
| Route A. Four new supplied addition successes on at least two roots, with corroboration | 0/128 both times, zero successful roots. New decompositions 0/64 both times. Same-sign margin fell | Fail |
| Route B. Gain ≥0.05 nats, ≥5 percentage points of digit fidelity and positive swap improvement | −0.05172 nats, +4.976 points, +0.00144 nats on new decompositions | Fail |

Both numerical routes failed. Neither the one successful decimal-boundary answer nor improved selection on one transfer family can substitute for a registered criterion. We retained all evidence and left training paused.

![Language and call counts from the mixed parent through the two-hour review](figures/ii-windows-76804.png)

#### Language retention and Python recency

| Standard | Parent BPB | II.1 BPB | Parent perplexity | II.1 perplexity |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 1.42924 | 1.42270 | 47.86 | 47.02 |
| Educational | 1.32751 | 1.32078 | 51.96 | 50.93 |
| Wikipedia | 1.51017 | 1.50139 | 62.30 | 60.82 |
| Python | 1.29025 | 1.28873 | 26.96 | 26.86 |

Standard improved on 46/72 documents. The paired 95% bootstrap interval for the pooled change of −0.00654 BPB was [−0.01596, +0.00283]. Mixture-weighted NLL moved from 3.92116 to 3.90194. Fast moved from 1.42990 to 1.42328 BPB and Deep from 1.42922 to 1.42279. The endpoint shows little separation by depth.

The [recency audit](figures/ii-assessment-76804.json) uses shifted targets across all 24 parts and excludes event updates from text gaps. It records 10, 25, 50, 100 and 250-update shares alongside each available evaluation. After the 46-update gap, Python recovered to 1.27564 at 74,132 with 35.93% code over the last ten updates. At 75,494 it scored 1.33428 despite 38.87% code. At 76,804 it scored 1.28873 with 18.38% code. The corresponding distances from the last event were 32, 19 and 20 updates, versus ten at the spike. Learning rate fraction stayed at one. The last-100 median text gradient norm was 1.14 at the spike and 1.21 at the endpoint. Recent exposure is a plausible partial explanation. A single sequence of updates cannot identify a sampling effect.

On the original Python subset 15/24 documents improved, change −0.00152 BPB [−0.02434, +0.02963]. The separate 64-repository panel moved in the other direction, 1.28477 → 1.29329, with 28 better and 36 worse, paired change +0.00852 [−0.01249, +0.03546]. Both intervals include zero. Only the two pinned endpoints have these independent scores. We cannot reconstruct the temporary spike on this panel.

![Python exposure gaps and digit frequencies on the consumed II.1 stream](figures/ii-recency-76804.png)

#### Call selection, execution and answers

| Standard original panel | Required /16 | False /16 | Precision | Specificity | Balanced accuracy | Exact /32 | Correct value /16 | Joint /16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 71,502 | 6 | 1 | 85.7% | 93.75% | 65.625% | 6 | 2 | 0 |
| 72,111 | 16 | 12 | 57.1% | 25% | 62.5% | 1 | 0 | 0 |
| 72,772 | 16 | 12 | 57.1% | 25% | 62.5% | 4 | 2 | 0 |
| 76,804 | 11 | 3 | 78.6% | 81.25% | 75% | 8 | 3 | 0 |

Class sizes are equal so overall and balanced decision accuracy coincide. At both early stops the [family receipts](figures/ii-windows-76804.json) confirm calls on all 28 numerical questions, including all 12 direct ones, and none on four clocks. At 72,772 both correct values were in arithmetic with zero exact answers. The four exact answers came from clock and chain cases with no correct executions. These disjoint sets establish zero joint successes. The worker did not retain individual marker scores at these stops.

At 76,804 the four cases per family produced one arithmetic call, two register calls and four each for expiry and chain. Unnecessary calls comprised one binding and two conditional questions, none for lookup or clock. Recall rose from 37.5% at the parent to 68.75%. The false-call rate also rose from 6.25% to 18.75%. Mean marker probability rose from .393 to .655 on required calls and .067 to .210 on direct answers. AUC moved from .809 to .883. Direct numerical accuracy fell from 4/12 to 2/12. All 14 calls executed. Three exact chain replies followed wrong values, one arithmetic success omitted the call and four direct answers were correct. None of the three correct computations led to an exact answer.

![Matched values against autonomous answers](figures/ii-results-76804.png)

Across 84 matched scenarios the result was the same at each depth. Autonomous register pairs with both values correct rose from 0 to 24/28, 24 improvements and no losses, paired change +.857 [.714, .964]. With the marker supplied the count rose from 12 to 28. Expiry fell from 1 to 0 autonomously and 8 to 0 supplied. Reductions stayed at zero. At Standard none of the 56 variants involving implicit register constants returned the correct value. No scenario had both computations and both answers right.

On all 224 transfer presentations at Standard, autonomous correct values rose from 61 to 72 as calls rose from 119 to 182. The seven exact replies at the endpoint all followed wrong computations. With a supplied marker, correct values **fell from 82 to 77**. Premature halts declined from 68 to 15 while overruns rose from 10 to 56. Every correct supplied value here came from the reference tape. On the original 16 required prompts the supplied writer moved from 12 to 13 correct opcodes out of 33, 25 to 28 correct first operands out of 33 and 25 to 21 correct second operands out of 29. Correct values rose from three to four, including one noncanonical match that failed perturbation checks. Only three matched the program. The first-pass writer cannot revise a fixed-prefix proposal at later depths.

**Wording and clock controls.** Frozen crossed addition versus lookup yielded 31 versus one call per 128 prompts at the endpoint. Lookup exact fell from 65 to 60. Wording predicted execution outcomes in this panel. On one addition template **17/17** calls gave the correct value. On the paraphrase **0/14** did. Both templates covered the same operands and clocks. Conditioning on calls can select different examples. Of 64 matched pairs, only six elicited both calls. All six went from correct to wrong under paraphrase, **all from a single operand root**. This is a narrow failure, not an estimate of a general wording effect. Correct values split 9/64 versus 8/64 by familiar versus extended range. Across complete, UTC-only, elapsed-only and fully missing time, addition calls were 9, 7, 9 and 6 per 32. Changing irrelevant clock availability changed 22/96 supplied replies, up from 4/96. All additions still failed. The observed failure persists with the clock held fixed.

**Exploratory action test.** The rotated binding test had zero calls for either action and 48/128 correct reads at both pins. In the [additional paired panel](evaluation.md#supplementary-two-hour-audit), only the requested key differed within each pair. The parent made no calls and read 44/128 correctly. II.1 called 22/128 times on each action and read 32/128 correctly. It selected both actions correctly once, reversed them once, called twice on 21 pairs and abstained from calling twice on 105. Marker probabilities averaged .1654 on reads and .1661 on computations. They favored computation in 66/128 pairs. Balanced accuracy was 50%. The eight operand roots recur across layouts and clocks. The result supports sensitivity to presentation and weak use of the requested action. It does not identify a unique shortcut.

The [supplement](figures/ii-assessment-76804.json) recomputed each intersection on individual examples. Across the original, transfer, temporal, crossed, binding, rotated and new action panels, **none of 1,232 required presentations** at either pin had a generated call, verified correct value and exact terminated answer together. Many prompts share roots, so this total is descriptive. At the endpoint 108 returned correct values across these panels. The sealed final set was never used.

#### Information through the return channel

We held the 13,056 day-one canonical presentations fixed and applied each projection to its native code. [Parent geometry](figures/ii-encoding-71502.json) and [endpoint geometry](figures/ii-encoding-76804.json) separate matrix structure from output variation. The initial array in both files reconstructs the original binary projection. Only the [authenticated migration](figures/ii-qualification-71502.json) defines II.1 initialization.

| Quantity | II at 71,502 | II.1 at 76,804 |
| --- | ---: | ---: |
| Reader Frobenius norm | 350.28 | 178.75 |
| Leading squared singular energy | 96.77% | 22.01% |
| Effective energy rank | 1.23 | 26.34 |
| Between-sign share of raw input variance | 60.86% | 8.01% |
| Between-sign share of projected variance | 99.08% | 52.14% |
| RMS positive / negative / zero | 4.83 / 62.01 / 1.49 | 2.72 / 4.51 / 2.12 |
| Within-sign covariance rank, positive / negative | 1.75 / 1.60 | 8.39 / 8.33 |
| Median adjacent addition distance, positive / negative | 15.61 / 16.24 | 27.36 / 27.36 |
| Distance correlation within sign, positive / negative | .655 / .658 | .602 / .603 |
| Mean verified result / marker anchor RMS, eight calls in the first 16 cases | 63.57% | 4.29% |

Both projections remained collision-free on the measured support. Increased local separation coexisted with weaker global ordering by magnitude. The new sign coordinate and metadata kept their old weights at migration. The decrease in relative injection could matter, but projection statistics alone cannot tell us which features the decoder uses.

On the [controlled transport tests](figures/ii-controls-76804.json), exchanging adjacent values changed all eight projections, BF16 inputs, second-pass hidden states, normalized outputs and logit vectors at both pins. Mean logit L2 difference rose from 7.85 to 14.89. On decimal carries it rose from 9.58 to 26.15, while on binary boundaries it fell from 15.41 to 7.85. None of those interventions changed the first greedy token. Opposite-sign swaps changed that token in 8/8 before and 0/8 afterward. The writer scores were identical under each return change. On the 16 required original prompts, canonical and writer-selected returns each yielded 3/16 exact replies at both pins. At the endpoint replacing canonical returns with writer-selected ones changed no greedy answers. The mean sequence NLL penalty fell from .857 to .003 nats. There is no evidence here of complete precision loss. The weak behavioral response is concerning.

| Supplied verified number, Standard | Parent | II.1 |
| --- | ---: | ---: |
| Exact signed readout | 0/22 | 0/22 |
| Exact pooled magnitude contrasts | 0/80 | 1/80 |
| Correct sign in these contrasts | 80/80 | 40/80 |
| Terminated integers | 80/80 | 80/80 |
| Registered digit fidelity | 23/224 | 25/164 |
| Target over paired foil margin, nats | +.01808 | −.03364 |
| Natural minus swapped margin, nats | +.00401 | +.00095 |
| Small transfer, exact magnitude ignoring sign | 0/64 | 0/64 |
| Reserved transfer, exact magnitude ignoring sign | 0/64 | 0/64 |

The one exact answer occurred in the decimal contrast. The registered left-aligned digit score uses the longer of reply and target. Its denominator fell sharply. On new small decompositions, terminated replies with fewer digits than required rose from 8 to 60/64. At the endpoint all 64 reserved replies ended short. By right-aligned place the model matched 6/64 units, 0/60 tens and 0/18 hundreds on the small set. It matched 11/64 units and no higher digits on the reserved set. All 128 terminated. A valid stop token does not guarantee a complete number.

For new small decompositions the change in natural versus swapped margin was +.00144 nats [−.01507, +.01852]. For reserved values it was +.00246 [−.00815, +.01422]. We resampled 32 roots per stratum, keeping both directions together. Each exact count stayed at zero. A constant observed difference gives no estimate of how often an untested root would succeed.

The [consumed prefix](data.md#ii1-verified-returns) contains no ten-thousands digits above six. That makes the reserved test a joint extrapolation in value and digit at that place. In the supplementary test, each of five strata had **0/16 exact and 0/16 correct magnitudes** at both checkpoints. These include observed programs with familiar operands, the same results with novel operands, novel in-range three-digit and five-digit values, and a separate reserved set. Swapping the values also produced no exact answers. The new prompts differ from training even for familiar decompositions. Coverage is a limitation, but reserved-value novelty alone cannot explain failure.

#### Optimization and recurrence

The [stream statistics](figures/ii-assessment-76804.json) cover all 5,302 II.1 steps. The global norm threshold remained one. In each of four closed segments mean event loss declined, 4.667 → 3.308 → 2.940 → 2.639. The mix of examples changed. Falling training loss cannot locate improvement within the event task.

| II.1 stream | Clipped | Gradient norm p5 / median / p95 | Clip factor p5 / median / p95 | Median shared / gate norm |
| --- | ---: | ---: | ---: | ---: |
| Natural | 4,849/5,037 | 1.01 / 1.17 / 1.93 | .519 / .853 / .992 | .082 / .076 |
| Events | 265/265 | 8.80 / 12.82 / 19.75 | .051 / .078 / .114 | 1.737 / .650 |

Even the smallest event norm was 7.33. The event loss averages over relatively few assistant and active field targets, unlike 4,096 natural predictions per update. Coherent gradients on template families and separate normalization may contribute. We cannot reconstruct every historical group gradient. The first 64 event updates were all above threshold and the next 201 were too. Muon momentum and orthogonalization and Adam moment normalization prevent inferring displacement from these scales.

The [last rolling interval](figures/ii-movement-76804.json) covered 404 text and 21 event updates from 76,379 to 76,804. Relative Frobenius displacement was 30.95% in the shared blocks, 4.15% clock, 3.65% writer, 1.18% reader and .80% message. These are net differences across mixed steps. Across all II.1 updates the 31 new columns moved 9.64 from their verified initial norm of 153.06. All 15 digit, presence and parity columns for positions above ten-thousands had exactly zero movement. Those inputs never activated. The corresponding lower five positions all moved. The two saved moment inventories describe optimizer state, not gradients or per-update effects.

On the first 16 original cases the endpoint canonical objective gave reader, writer, message and shared gradient norms of .000379, 3.156, .000774 and 6.301. These groups have different sizes and activation scales. Evaluating their absolute norms as learning rates would be misleading. This batch supervised eight markers and 43 other assistant tokens. Field NLL there includes 27 opcode targets including HALT. The 33 opcode decisions above span all required cases and exclude the 16 additional HALT labels. The endpoint matched 12 of 16 halts. It missed all 15 MIN slots, choosing ADD eleven times, SUB twice and HALT twice.

On two fixed development batches, marker NLLs improved from 1.605 and 2.139 to .456 and .477. Active field losses moved from 2.479 and 2.573 to 1.716 and 2.787. Other assistant-token NLLs worsened from 1.671 and 2.197 to 2.497 and 2.548. Wrong supplied-marker executions numbered 10/16 then 12/16, with no invalid selections. For these differing subsets, shared answer-gradient cosine between canonical and incorrect returns moved from −.851 and −.492 to .9997 and .9999. Reader cosine moved from −.039 and .280 to .931 and .685. Direct answer-only writer gradients were zero. The endpoint nonmarker losses changed by under .002 nats in either batch when given the incorrect returns. These are development sensitivities. II.1 actually consumed verified canonical returns throughout.

On 28 edited minimum reductions an equivalent shorter computation changed endpoint nonmarker NLL from 1.2607 to 1.2615. Even an invalid empty tape yielded 1.2627, compared with 1.5409 versus 2.0450 on the parent. This makes insensitivity to result content more plausible than robust recovery from execution errors. Ten synchronized supplied-prefix trials at the endpoint gave median batch times of 102.6 ms for proposal, 1.00 ms for host transfer, .56 ms decoding, 5.32 ms checked execution, .29 ms feature construction and .55 ms projection. These timings exclude final generation.

On the 12-document message control (42,379 targets), zeroing the endpoint message raised loss by .00024 BPB [−.00005, +.00054]. Permuting channels raised it by .00070 [+.00040, +.00103]. Zeroing changed two of 32 autonomous responses, permutation none, with no corrections or regressions. Mean absolute gate rose from .885 to .895. Marker message RMS was 1.09% then .99% of anchor RMS. Relative pass displacement there fell from .546 to .031 and cosine rose from .838 to .9996. Message influence on text does not demonstrate useful recurrent computation on these tasks. On the temporal tests all 192 one-second contrasts still changed logits without changing their top choice. Both families remained at zero matched successes and zero correct transitions. This provides no reason to attribute threshold failure solely to BF16 rounding.

#### Decision before the readout study

Keep the trained backbone, writer, optimizer and current recovery point. Do not spend window D on this recipe. The smallest informative follow-up would be a **separately approved read-only test of return strength**. At Standard, hold a supplied-marker prefix, execution status, tape and metadata fixed. Compare native numerical contribution to one fixed larger gain and a zero contribution on disjoint same-sign roots. Preserve the original sign and metadata scale. Require better correct-minus-swapped sequence margins and correct magnitudes on new decompositions without excess sign errors or shorter replies. A larger activation alone would fail. This would distinguish a scale problem from a decoder that has yet to learn digit serialization. It would add no weights and end with an unchanged digest.

If stronger input still fails, the next candidate is a single supervised change. Use matched, verified programs with a neutral answer prefix where correct serialization requires reading the result, balance decimal lengths and hold back novel decompositions. Preserve marker and program-field labels. Freeze a separate evaluation before training and test against the retained pin. At the time of that decision this follow-up had no implementation or training authorization. Changing the writer and recurrence simultaneously would obscure this question.

## II.2 investigation at the frozen two-hour pin

**Decision at the end of the read-only study.** Keep II.1 at 76,804. Reject a global gain change. Prioritize verified, result-dependent answer supervision over another reader reset or more recurrent depth. II.2 denotes a diagnostic and prospective recipe here. No successor weights exist.

### Reproduction and design

We regenerated the two-hour primary, paired, control, numerical, supplementary and worker-window tables from the private receipts and compared the decoded tables with the [released versions](figures/README.md#ii1-refinement). All six agreed. In particular, more correct autonomous values (63 → 108 on 1,232 required supplementary presentations) produced no additional joint successes (0 → 0). The same observations can be repeated across conditions. These are presentation counts. The primary endpoint remains 0/16. Across the five magnitude families, right-aligned target-place matches were 9/80 units, 11/57 tens and 4/4 hundreds at the parent, versus 7/80, 16/57 and 0/4 at the endpoint. This supplementary total **fell from 24/141 to 23/141**. The registered digit score uses a different alignment and denominator and remains unchanged.

The [prespecified exploratory comparison](evaluation.md#ii2-causal-readout-protocol) asks whether the decimal payload is too weak to influence ordinary decoding. [New evidence](figures/ii-readout-76804.json) comes from the same retained model, exact executor and tokenizer. First-pass program scores were identical across interventions. Native generation and sequence NLL matched the existing supplied-return implementation on every trial. Scaling had no effect on the unmarked prefix. We held sign and execution metadata fixed for the primary swap. Teaching labels entered only the shifted scoring sequence. We never showed the correct answer to the greedy decoder except in the explicit copy condition.

![Magnitude gain, matched positions and visible copy control](figures/ii-readout-76804.png)

### Amplification moved representations without recovering magnitude

| Standard, 96 primary presentations | Magnitude removed | Native | Fourfold |
| --- | ---: | ---: | ---: |
| Mean total projection / anchor RMS | 3.15% | 4.61% | 12.56% |
| Mean answer NLL, nats including turn | 10.670 | 10.683 | 10.725 |
| Mean target-over-foil margin, nats | .842 | .841 | .853 |
| True minus swapped margin, nats | 0 | −.00516 | +.00887 |
| Swaps changing text or stop | 0 | 0 | 1 |
| Exact terminated / magnitude alone | 0 / 0 | 0 / 0 | 0 / 0 |
| Correct sign / length / termination | 47 / 34 / 94 | 47 / 34 / 94 | 47 / 34 / 94 |
| Correct fixed places | 25/290 | 25/290 | 25/290 |

A positive raw margin survives **removing** magnitude. It can arise from the prior over answers and token lengths. Subtracting the swapped margin better isolates use of the return. Amplification improved this difference by .01402 nats, paired 95% root bootstrap [.00147, .02810]. But correct-sequence NLL worsened by .04188 [.02190, .06395]. Natural margin increased by .01139 [.00237, .02065], below the .10 criterion. Recomposition discrimination changed by +.01495 [−.00830, .04116], with no place or exact gain. Performance and replication failed. Unchanged outcomes are constant on these roots. The bootstrap has no information about unseen successes. Outside the primary panel, the single exact boundary reply occurred even at zero gain. Reserved and zero controls yielded none.

For native same-sign swaps the mean RMS separation was 1.2630 in projection, 1.2631 after BF16 conversion, 1.2754 entering the second invocation and 1.3533 leaving it. Relative separation fell from 1.25% there to .61% after the suffix and .25% after final normalization. Tied-logit RMS change was .08745, rising only to .09524 at fourfold gain. Native mean true-minus-swapped log probability was −.0021 for the first target and −.0026 for the remaining sequence including turn. Both intervals covered zero. We find transmission but little useful decoding. The 4.61% ratio here and 4.29% in the original study cover different samples.

### Where generation fails

The native correct first token ranked first on 48/96. That apparent success is misleading. All 48 negative targets start with the same standalone minus token, whose mean probability was .9112 there. The correct positive first token averaged .00225. Only 47 negative and **zero positive** targets had a valid correct sign. Even after supplying a correct minus where needed, the first magnitude token averaged .0225 probability. The next two numeric tokens averaged .0284 (63 opportunities) and .0173 (11). Mean turn probability at the final correct prefix was .7543. It was already .6190 before the third required magnitude token. Greedy length was short on 33, correct on 34 and long on 29, counting invalid integers as empty. Two exhausted the cap. Stopping alone cannot explain these errors.

On the 32 novel roots the ordinary arithmetic prompt, neutral prefix, neutral swap, magnitude ablation and unavailable payload all produced 0 exact. Swapping on the neutral prefix changed no greedy response and shifted discrimination by .0149 nats [−.0041, .0343]. A **visible-number copy** prompt without a tool succeeded 13/32 times, all on negative targets, while first magnitude-token probability rose from .0119 (neutral native) to .4183. This easier condition changes both wording and available evidence. It establishes some capacity to copy, with a serious remaining sign bias.

In a follow-up chosen after observing that bias, changing only the sign coordinate on a neutral prefix changed minus probability from .8712 for positive to .8908 for negative, paired difference .01953 [.01836, .02067]. The sequence preference for negative over positive shifted .1893 nats [.1690, .2108]. Nevertheless, all 64 generations began with minus and none of the 32 pairs changed reply. A shared minus competes with many distinct positive numeral tokens. Probability fragmentation is plausible. These results alone cannot separate token competition from a learnt prior or the choice of prefix.

### Depth, time and optimization

| Same 32 novel roots | Fast | Standard | Deep |
| --- | ---: | ---: | ---: |
| Correct-sequence NLL | 13.819 | 13.836 | 13.828 |
| Mean correct first token probability | .4539 | .4534 | .4541 |
| Exact on 32 • correct places on 126 | 0 • 10 | 0 • 11 | 0 • 10 |
| True vs swap logit RMS change | .0646 | .0804 | .0782 |
| Median greedy time, ms | 37.2 | 42.9 | 48.5 |

These are ordered single-process supplied-answer timings including prefix work. With no additional success, cost per extra success is undefined. Deep's relative marker change fell from 4.52% on the second invocation to .51% on the third (cosines .99914 and .99999). Message RMS was .884 against anchor 79.03. Normalizing before a bounded gate limits message RMS to about one even if the anchor grows. The direct result is separately reinjected. Near-collinearity at one position cannot establish a fixed point. On 192 one-second time contrasts per depth, all answer-logit vectors changed, zero greedy choices changed and none of 96 record tapes changed. The clock reaches the logits. The first-pass writer cannot exploit later invocations at a fixed supplied prefix.

The two differentiated Standard batches each had 16 verified novel calls, 16 marker, 61 other assistant and 64 field targets. The recomposed loss matched the actual objective. Marker gradients had L2 norms 86.18 and 88.73 before averaging with the other assistant labels. Magnitude NLL was 5.72 and 5.92, sign .084 and .115, and field NLL .0010 and .0018 on these simple tapes. Marker and field gradients to the reader were exactly zero. Nonmarker answer loss gave zero writer gradient, as required by the discrete boundary. Reader gradient cosine of answer versus magnitude was .997 and .995, versus sign −.740 and −.714. These directions share some terms and describe only these batches.

The objective norms were 24.78 and 25.49. Tied embedding gradient RMS was .00663 and .00677 against reader RMS 7.68 and 9.38 × 10⁻⁶. The reader's corresponding relative gradients were 8.25 and 10.08 × 10⁻⁶. Saved decimal-column first-moment RMS was 7.87 × 10⁻⁹. At the retained Adam state the analytic one-step decimal RMS estimates were .000178 and .000204 after global clipping, versus .000303 and .000308 without, and .000035 from existing moments alone. No step was taken. The [stored displacement](figures/ii-movement-76804.json) is a different quantity. The optimizer uses no bias correction. Mature counters did not impose a bias-correction adjustment after the old reset. There is no measured justification for changing clipping or the hybrid optimizer.

### Implications of related work

- [Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381) tests formatting and data choices in small models. [Abacus](https://arxiv.org/abs/2405.17399) and its [implementation](https://github.com/mcleish7/arithmetic) align digits by place and study extrapolation from 20 to 100 digits. Our tied BPE output sometimes requires a single two-digit token. Input place awareness does not supply its inverse mapping to this vocabulary. We therefore test serialization directly.
- [xVal](https://arxiv.org/abs/2310.02989) studies continuous numerical tokens on scientific data. [BitTokens](https://arxiv.org/abs/2510.06824) and its [implementation](https://github.com/KreitnerL/BitTokens) learn a single numerical token using floating-point bits. [Value-aware prefixes](https://arxiv.org/abs/2601.09706) condition the input embedding while retaining the tokenizer. These distinct interfaces motivate inspecting projection geometry but offer no direct guarantee of exact signed string recovery in an already trained decoder. [Number Token Loss](https://arxiv.org/abs/2411.02083) and [code](https://github.com/tum-ai/number-token-loss) add a distance-sensitive token objective. A token-local distance can misrepresent a sign change, a carry or a different segmentation here.
- [Toolformer](https://arxiv.org/abs/2302.04761) selects API demonstrations by future loss and [Calc-X](https://arxiv.org/abs/2305.15017) supplies over 300,000 calculator examples. Their visible text interactions differ from our hidden return and 2,251 II.1 calls. [Sun et al.](https://aclanthology.org/2024.emnlp-main.790/) study faulty tools. Keep generated wrong-result trials separate from verified teaching. [Gradient surgery](https://arxiv.org/abs/2001.06782) motivates measuring conflict, but these two overlapping gradient slices do not justify editing the update rule.
- [Recurrent-depth scaling](https://arxiv.org/abs/2502.05171) operates at billions of parameters. Here extra depth has an observed latency cost without a novel-value success. [FiLM](https://arxiv.org/abs/1709.07871) modulates features on visual reasoning tasks. Its conditioning mechanism is relevant if neutral serialization fails despite usable first-token evidence. It has no demonstrated advantage at this scale. See the [candidate comparison](training-plan.md#ii2-qualification-proposal) and [numerical stability checks](qualification.md#ii2-read-only-checks).

The strongest current evidence concerns failure to **use** available result information. Program selection, composition and clock dependence remain independent limitations. Our one trajectory, selected follow-ups, repeated development cases and cache discrepancy preclude a unique causal attribution. The sealed final evaluation was never accessed.

## II.2 serialization screen

**Decision on December 13, 2026.** Stop at 77,604. After the read-only study, the operator authorized a single bounded test of verified serialization. The model improved its likelihood on some numerical targets and retained its ability to compute paired register values. It lost direct retrieval accuracy and continued to give the same answer under different returns. The experiment fails the [prospective gates](training-plan.md#proposed-single-window-and-frozen-gates). The [paired table](figures/ii-serialization.json) records all conditions, transfer checks, costs and denominators.

![Paired outcomes with the same numerical solver and thresholds](figures/ii-serialization.png)

### Design and execution

We used the existing 97,536,768 parameters, tokenizer, Wasmtime engine, decimal code, tied output, learning rates and all optimizer state at 76,804. We reduced the local delta solve from 32 to 16 keys after a [numerical qualification](qualification.md#ii2-solver-and-restart). We scored both checkpoints with the same 16-key solver and evaluator at `4b27881`. Historical measurements keep their original solver. For example, the historical length count was 34/96 and the rescored parent had 35/96. The solver addresses a measured failure on repeated inputs. We have no evidence that padding caused poor arithmetic.

Four text updates preceded each event update. Half of each event batch hid the operands and supplied a verified result at a marker, with no marker or program label on those rows. Predicting the answer still required the tied language decoder. The remaining rows included integrated and direct tasks. Compared with one event per twenty steps, this intervention changes frequency and content together. It also changes the delta arithmetic used in training. Rescoring holds the inference implementation fixed but cannot isolate these training effects.

Ledger rows 272 and 274 together charged 1,070.66 s. The proof stop, verification and fresh process are described in [recovery](checkpoints.md#ii2-screen-boundary). Synchronized update time was 1,015.31 s. The 640 text updates and 160 event updates delivered 2,448 natural targets per charged second and 2,582 per synchronized second. Fast, Standard and Deep mean text latencies were 1,216, 1,406 and 1,594 ms. Event latencies were 665, 723 and 783 ms. Eight warmup-excluded blocks were 4.61–4.77% slower than the II.1 stream- and depth-matched reference. That comparison does not control environmental drift or estimate an isolated kernel effect.

Median gradient norms were 1.177 on text and 13.443 on events. Clipping affected 619/640 and 160/160, with median multipliers .850 and .074. Event loss by successive groups of 40 updates was 3.322, 3.106, 2.902 and 2.858. Reader L2 moved from 178.75 to 181.01, with an actual displacement norm of 9.45. Writer and message displacements were 4.65 and .88. We cannot recover the optimizer displacement attributable to a single stream from these endpoints. Optimizer transformations took 248.39 s of synchronized time. Peak MLX allocation during updates was 3.16 GiB. Across 96 telemetry samples swap held at 312.88 MiB with no thermal warnings.

### Return use and numerical fidelity

Standard results below cover 32 roots with three primary examples each. A positive discrimination change means the model increasingly preferred the correct sequence over a foil when given the correct payload instead of the swapped payload. Both sequence losses include end-turn.

| Measure | Rescored parent | II.2 | Required at II.2 |
|---|---:|---:|---:|
| Exact terminated | 0/96 | 1/96 | ≥4 on ≥3 roots |
| Novel value / recomposition exact | 0 / 0 | 0 / 0 | ≥1 each |
| Roots correct under both payloads | 0/32 | 0/32 | ≥2 |
| Discrimination, nats | −.00459 | +.00905 | gain ≥.10 with lower bound >0 |
| Correct fixed places | 25/290 | 22/290 | ≥55 |
| Sign, negative / positive | 47/48, 0/48 | 48/48, 0/48 | ≥60 total, ≥24 each |
| Correct length | 35/96 | 11/96 | ≥44 |
| End-turn | 94/96 | 96/96 | ≥91 |

The discrimination gain was **+.01364 nats** (root bootstrap 95% interval +.00221 to +.02624). This small shift cleared the direction check but missed the magnitude criterion. Mean reference NLL fell from 10.68 to 9.89 nats. Mean correct-minus-foil margin under the verified return fell from .838 to .543. These are different estimands. All 96 endpoint primary replies were negative, 75 were short and 61 repeated the same reply. The only exact answer used familiar operands. None of the 96 replies changed on a same-sign swap. Units improved from 10 to 12 of 96, tens fell from 10 to 7 of 96, hundreds held at 3/68 and higher places fell from 2 to 0 of 30. Neither pin solved a reserved example. The endpoint solved 2/32 decimal boundaries and 0/8 zero controls.

On the same 32 novel values, neither the held-out neutral instruction nor an unavailable payload produced any exact answer. The additional [wording control](evaluation.md#ii2-screen-evaluation) reused the three neutral phrasings seen in training. Across those 96 presentations of 32 roots, the endpoint generated two distinct replies, zero exact and zero changed by swapping. With magnitude removed, the fixed-place count remained 27. The held-out neutral prompt produced one distinct reply. The visible-number control fell from 13/32 to 0/32 with **32 invalid controls** in the restricted answer decoder. This suggests a broader action or output regression. The receipt does not identify which disallowed token was selected. A weak hidden reader alone cannot explain the failure on a visible number with no return.

Fast, Standard and Deep each scored 0/32 novel, with no net corrections. Median greedy times at the endpoint were 30.1, 35.1 and 39.5 ms. Generated lengths vary, and cost per extra success is undefined. No useful-depth claim follows.

### Integrated performance and retention

| Standard measure | Rescored parent | II.2 | Gate |
|---|---:|---:|---:|
| Required / false calls | 11, 3 | 15, 9 | ≥11, ≤3 of 16 each |
| Correct computed values | 3/16 | 1/16 | component |
| Joint value and terminated exact reply | 0/16 | 1/16 | ≥2 |
| All original exact replies | 8/32 | 5/32 | component |
| Direct numerical / crossed lookup | 2/12, 60/128 | 1/12, 34/128 | ≥2, ≥60 |
| Familiar register bases | 28/28 | 28/28 | ≥26 |
| Autonomous / supplied register pairs | 24/28, 28/28 | 27/28, 28/28 | ≥22, ≥26 |
| Both computations and answers correct | 0/84 | 0/84 | ≥2 |
| Retrieval and computation action pairs | 1/128 | 0/128 | ≥4 |
| Original clock cases | 2/4 | 0/4 | retain both |
| Correct temporal transitions | 0/96 | 0/96 | ≥2 new, no added false calls |

The only joint hit came from a chain program that returned the expected value on that input but failed an independent operand perturbation. It remains in the frozen count. The result is compatible with accidental agreement. Chain base computations fell from 20 to 0 of 28 while edited computations rose from 0 to 11. No chain or expiry pair had both values correct. Crossed supplied addition remained 0/128. Missing-time accuracy improved to 44/48 on clock questions, alongside zero correct transitions. Predicting unavailability and comparing elapsed time are separate skills.

Pooled BPB rose from 1.422705 to 1.450771 (+1.97%, just inside the 2% tolerance). Sixty of 72 documents worsened. The paired difference was +.02807 BPB (95% interval +.02264 to +.03325). Education rose from 1.32080 to 1.34706 and encyclopedia from 1.50140 to 1.52973. Python rose from 1.28872 to 1.31693 (+2.19%, outside tolerance). The independent 64-repository panel rose from 1.29334 to 1.31960 with 43 regressions. Its byte-pooled paired interval was +.01275 to +.03880 BPB, while the equal-repository interval included zero (−.00108 to +.03255). Code accounted for 260,895/2,621,440 new shifted targets and 43,497/409,600 in the last 100 steps. Only one final text step lacked code after the last code exposure. A long terminal gap is implausible. One endpoint cannot establish persistence or assign causality to the event ratio.

**Next question.** Does the first answer decision suppress the numerical pathway before magnitude decoding? On retained weights, separate the probability of a second call, minus, digits and turn-end at the first answer position. Compare later digit likelihoods after an identical forced sign or initial digit under swapped returns. This would locate a routing or sign bottleneck versus failure to use the payload even after a matched prefix. Score forced prefixes separately. No training extension, rollback, new head, gain or recurrence change is supported by this screen.

## II.3 causal audit

**Decision, December 13.** The failure starts at different points on different tasks. Keep the II.2 no-go. A small reversible test of a *later* result interface on a frozen backbone has higher decision value than renewed joint training. At the end of the audit we had qualified differentiation only. The [subsequent screen](#ii3-readout-screen) required separate authorization. See the [protocol](evaluation.md#ii3-causal-protocol), [aggregate and source fingerprints](figures/ii23-audit.json), [future decision](training-plan.md#ii3-proposal) and [clean-start comparison](training-plan.md#cahokia-iii-feasibility).

All parent / endpoint comparisons below use 76,804 and 77,604 with the same 16-key solver, Standard depth unless specified. Each arm uses real retained weights. We replayed 32 visible copies and the 96 primary arithmetic presentations, keeping the 32 underlying roots intact. We used the endpoint results to design these exploratory probes. They cannot revise II.2 thresholds.

### Why every visible copy was invalid

The restricted decoder observed token **6**, the call marker, in position zero on every endpoint row. Zero digits preceded it. No completed number was discarded. The ordinary decoder executed 32 valid but unnecessary programs, terminated 32 times and gave **one** exact answer. At the parent only one row hit this control. The restricted path ended 29 turns, hit its budget twice and copied 13 values. Production ended 30 turns and also copied 13. These results diagnose a routing failure on this instruction. They leave open how many values the endpoint could have copied under a different instruction.

| Mean first decision on visible copies | Parent | Endpoint |
|---|---:|---:|
| P(call) | .22180 | .50262 |
| P(turn) | .00048 | .00310 |
| P(other controls combined) | .0000064 | .0000501 |
| P(minus) | .72625 | .09958 |
| P(canonical digit start), sum over 178 tokens | .03723 | .32152 |
| P(strongest such token) | .00243 | .03912 |
| P(correct token), mean rank | .40437, 19.63 | .09058, 17.66 |

### Where the numerical decision fails

On a different task, following a supplied marker and correct verified arithmetic result, all 96 endpoint generations started negative. The vocabulary has one minus token. On positive targets both the prior preference for minus and fragmentation across number starts matter.

| Retained state and target | P(minus) | P(digit starts) | Best digit token | Correct token | Mean rank | Entropy in nats | Correct pooled sign / 48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent positive | .8830 | .1083 | .0298 | .00226 | 43.33 | .75 | 0 |
| Parent negative | .9113 | .0825 | .0224 | .9113 | 1 | .58 | 48 |
| Endpoint positive | .4830 | .4606 | .0414 | .01044 | 37.13 | 3.05 | 17 |
| Endpoint negative | .5198 | .4295 | .0393 | .5198 | 1 | 2.86 | 31 |

Pooling would fix 17 positive signs and break 17 negative ones. All 17 recovered positive categories still chose the wrong numerical token. Endpoint mean probability of the **whole** reference magnitude conditional on a valid nonnegative start was .00641, or .00576 on negatives after supplying minus. End-turn is excluded from this particular statistic. Positive-target first-position tool and turn mass averaged .00340 and .00235.

| Endpoint condition | Mean minus probability, positive targets | Negative targets |
|---|---:|---:|
| Verified | .4830 | .5198 |
| Same-sign substitution | .4835 | .5188 |
| Opposite sign only | .5317 | .4761 |
| Magnitude removed | .4785 | .5147 |
| Unavailable | .4804 | .4712 |

A single sign-coordinate flip moves probabilities in the expected direction, but every flipped arm still chose minus. Combining the positive fragments into one sign choice alone cannot rescue this decoder.

Under autonomous generation on the same 96 arithmetic prompts, the parent called and computed correctly 10 times, the endpoint 53. Both produced **zero exact replies and zero joint successes**. With a correct return supplied the corresponding exact counts were 0 and 1. Supplying minus on the 48 negative rows left only one exact generated magnitude at the endpoint. After additionally supplying the first numerical BPE token, **2/63** remaining nonempty numerical suffixes were correct versus 0/63 at the parent. Supplied digits receive no credit. The endpoint generated 12/96 correct units, 7/96 tens and 3/68 hundreds without prefix assistance. The first token is only part of the difficulty.

### From injection to the next token

For same-sign pairs, absolute projection differences survived BF16 conversion. The returned vector enters only after the writer in Standard. At the marker the mean anchor RMS grew from 78.73 to 116.15, the pass-two message from .884 to .896 and the projected return from 3.63 to 3.75. The ratio of these latter two signals to the anchor shrank to .77% and 3.23% at the endpoint (ratios of means). A bounded normalized message can become relatively weak as the anchor grows. This observation alone cannot establish fixed-point convergence.

| Endpoint stage | Native RMS | RMS difference under substitution | Mean relative difference |
|---|---:|---:|---:|
| Reader FP32 | 3.7473 | 1.2687 | .37024 |
| Reader BF16 | 3.7474 | 1.2688 | .37028 |
| First pass hidden | 319.38 | 0 | 0 |
| Second input | 116.21 | 1.2753 | .01098 |
| Second hidden | 316.72 | 1.5142 | .00478 |
| Suffix | 792.79 | 2.5534 | .00322 |
| Final normalized state | 2.812 | .00387 | .00137 |
| Tied logits | 26.57 | .06311 | .00237 |

At the first differing target/foil token, the endpoint's mean correct-minus-foil margin improved by .00911 nats with the genuine payload versus the swapped one (root bootstrap 95% interval 0 to .01855). The greedy decision changed **0/96** times. In the 30 cases already sharing numerical tokens the equal-root effect was −.00198 [−.01190, .00794]. Native mean correct-token probability at divergence was .01376, against .10850 for turn. The matched signal is small even after holding the initial decision fixed.

Repeating the unmodified return projection at each causal answer position increased mean Jensen–Shannon divergence at the next position from .000052 to .000087 nats. The improvement over marker-only in full target log likelihood advantage (true versus swapped payload, including turn) was .00602 [−.00311, .01500]. First-divergence margin effect increased by .00358 [−.00293, .01042]. No first-divergence greedy corrections resulted. Repetition in an untrained location has weak evidence. It did not recover useful routing or prove that trained persistence would fail.

### Action and program transfer

The two-action panel has eight roots and 128 matched variants. Both actions expect two-digit signed integers. Pairs with both calls / neither / reversed / correct changed from 20/105/2/1 to **88/40/0/0**. Endpoint call rates were 88/128 for each role, giving 50% precision and balanced accuracy. All 88 requested computations executed, 56 returned the correct value and zero gave a joint answer. Direct exact fell from 32 to 16. Mean P(call) was .45510 on retrieval and .45533 on computation. Every clock condition had 22/32 calls per role. Putting the computation rule first yielded 40/64 retrieval calls versus 48/64 with it second. Each requested retrieval key had 44/64. Higher word overlap with the training rules gave 40/64 versus 48/64 in the lower bin. Root attributes covary.

In 32 layouts at one fixed clock per root, switching both signs or growing both absolute operands by one moved P(call) by a mean **absolute** .1180 or .1003. Replacing the linking verb, replacing key names or switching the operator moved it by .0577, .0294 or .0264. None yielded even one perfectly distinguished pair. The native *signed* action contrast there was −.00017. These metrics differ in aggregation. Numeric content influences the routing prior, but the controls cannot establish that answer type drives it across arbitrary prompts.

We replayed 168 autonomous base and edit calls or misses at each checkpoint and challenged successful tapes by changing semantic inputs. The 28 register bases and 27 correct edits at the endpoint all used their reference programs (parent 28 and 24). No expiry computation succeeded. For sums, slot two went from 27 ADDs at the parent to 10 ADDs and 15 MINs at the endpoint. Of 25 requested endpoint sums, 22 tapes ended short. All 20 correct parent sums were canonical. None remained correct. Among 11 endpoint minimum hits, **seven admit concrete counterexamples**, three survived finite checks and one was canonical. The two edited-chain joint hits included one counterexample and one finite-only match. Neither establishes general algorithm acquisition. The [historical joint metric](#ii2-serialization-screen) remains intact.

### Language, scheduling and update exposure

Independent reaggregation gave 19/24 educational, 22/24 encyclopedia, 19/24 Python documents and 43/64 separate repositories worse at the endpoint. The broad deterioration (+1.97% pooled, +2.19% Python) coincided with higher event frequency, changing content and the solver transition. Code occupied 9.95% of the screen and 10.62% of the final 100 text updates. Recency offers little support for a simple lack-of-code explanation.

The 2,560 event rows contributed 8,073 assistant targets and 2,822 fields across 160 optimizer steps. Natural text contributed 2,621,440 targets over 640 steps. The 20% procedural **step** share and .31% assistant share of next-token labels describe different exposures. Each procedural update sums separately normalized assistant and field means. All 160 clipped, as did 619/640 text steps. The learning-rate multiplier was one. All parameters participated in the optimizer. Natural text bypasses supervised programs, but optimizer moments can carry across streams.

Actual FP32 displacement divided by parent L2 was 40.23% for outer blocks, 40.06% for shared blocks, 14.03% for the tied embedding, 9.89% writer, 8.91% clock, 5.29% reader and 1.20% message. The last four event batches differentiated anew at the fixed endpoint had total gradient norms 10.65–15.17, of which the tied embedding norms were 10.43–14.96 and reader norms .000370–.000515. These are diagnostic replays. Hybrid Muon and Adam normalization, clipping and momentum preclude assigning those displacements to particular batches. The [schedule audit](evaluation.md#ii3-causal-protocol) confirms a deterministic exposure problem. It cannot attribute language drift to the confound.

### Which interface to test

For each of 94 negative correct-minus-best-rival gaps at the first differing decision we divided the absolute gap by the Frobenius norm of its gradient with respect to the 32 numerical reader columns. This is the shortest displacement to a tie in a **local linear approximation for one decision**. The median was 713.12 at the parent and 2,973.26 at the endpoint. Compare the full reader's measured displacement of 9.45. These distant extrapolations are unreliable as training predictions. They indicate poor local leverage. The derivative of an unconstrained linear map of the same inputs immediately after normalization instead gave median distances .847 and .650. That calculation is analytical, separate from the nonlinear candidate below.

A frozen-backbone, zero-residual adapter gives an explicit late route without moving ordinary language weights. Standard first-batch-of-depth output gradient norms were measurable and the initial outputs were unchanged. No trained adapter exists. The [proposal](training-plan.md#ii3-proposal) specifies the exact intervention. A typed deterministic executor already exists. The unresolved task is learning to serialize the value **and** invoke the right computation. A post-return intervention structurally cannot repair the initial request on an unchanged prefix.

## II.3 readout screen

**December 13, 2026. Decision to stop.** Can a small learned route from a verified integer into the tied vocabulary recover exact numerical answers while preserving language? The route learned the sign, some length information and a measurable preference for the appropriate value. It failed the exact serialization test. This distinction matters because a model that emits the wrong number after a correct call remains unreliable as a calculator.

### Design and identification

We preserved the complete II.2 endpoint at 77,604, including its cost and cursor history. The operator authorized a different source for the weights. We used the retained II.1 state at 76,804 for its better language and routing performance, accepting the loss of the II.2 gain in paired register computations. Both sides of this comparison use the same source with the calibrated 16-key solve. Comparisons against II.2 would confound the intervention with the choice of backbone.

After the final normalization, a [two-map residual](cahokia-ii.md) conditions the vocabulary logits on verified decimal features and answer-token offset. Only the 102,912 added weights learned. Training used 512 counterbalanced batches, 8,192 numerical presentations and 26,830 answer and turn labels. Each pair also supplied a two-way contrast at its first differing token. This combined change does not identify individual effects of conditioning location, data, contrastive supervision or freezing. The 97,536,768 original weights and all original optimizer leaves matched before and after. The [prospective gates](training-plan.md#frozen-proposed-gates), [protocol](evaluation.md#ii3-screen-review), [recovery](checkpoints.md#ii3-preservation) and [public table](figures/ii23-screen.json) identify the comparison.

![Before and after the II.3 readout screen](figures/ii23-screen.svg)

### What did the readout recover?

The primary Standard panel uses 32 roots, each with a familiar computation, a new decomposition and an unfamiliar value. We supplied a verified result and allowed unconstrained numerical token choice under the same restricted answer protocol. An invalid control fails. Only exact strings followed by turn count. The second condition substitutes another executed same-sign value on the original prefix while retaining metadata.

| Primary measure | Parent | Step 512 | Prospective requirement |
|---|---:|---:|---|
| Exact and terminated | 0/96 | 0/96 | ≥4 across ≥3 roots, including a recomposition and a novel value |
| Both genuine and substituted exact within one contrast | 0/32 roots | 0/32 roots | ≥2 |
| Mean discrimination, nats | −0.0046 | 1.9950 | Gain ≥0.10 and positive lower bound |
| Correct digit places | 25/290 | 41/290 | ≥55 |
| Sign on positive / negative targets | 0/48 · 47/48 | 48/48 · 48/48 | ≥60 total, ≥24 each |
| Correct length | 35/96 | 65/96 | ≥44 |
| Terminated | 94/96 | 96/96 | ≥91 |

The discrimination gain was **1.9996 nats** (paired 95% root bootstrap 1.5951 to 2.4673). Mean target sequence NLL including turn fell from 10.684 to 7.711. Swapping the returned value changed 60/96 replies compared with 1/96 before. The count of distinct native replies rose from 51 to 78. None had the correct absolute magnitude. The paired change in correct places was +0.167 per presentation (95% interval 0 to +0.333). Gains concentrated at hundreds (3 to 16 of 68), while thousands fell from 2 to 0 of 20. These reused roots cannot establish a general improvement in digit accuracy.

An independent manipulation of the sign feature on a neutral prefix with constant magnitude changed all 32 responses. Negative results generated a minus on 32/32 and positive results on 0/32. Mean minus probability was .9904 and .0023 respectively. This is direct evidence of sign use. The decimal-boundary control improved from 1 to 7 exact answers out of 32 with three roots following both values. Reserved values remained at 0/32 and zero at 0/8. We keep those strata separate from the primary comparison.

### Where does decoding fail?

In a supplementary analysis we held the correct response prefix fixed up to the first token where target and alternative diverged. The decoder preferred the appropriate token over the specified alternative in **both** directions on 30/96 contrasts, up from zero. With the full vocabulary competing, both correct choices won on only **2/96**. The greedy winner at that position changed on 41/96 contrasts. Mean change in the target-minus-alternative logit margin between payloads was 1.089 (root interval .813 to 1.357). A binary contrast is easier than open vocabulary generation.

When given the minus where applicable, the model selected the correct first magnitude token on 8/96 cases (parent 5/96, final median rank 15). On the 63 cases requiring further numerical tokens, supplying the first magnitude token yielded 7 exact terminated suffixes, up from zero. Under full teacher forcing 12/74 remaining numerical decisions and 87/96 turn decisions were correct. No supplied token contributes to these suffix scores. Failures occur both at the first choice and in continuation.

All 32 novel results failed under each of the original arithmetic prompt, an independent neutral prompt and three training instructions. Changing wording alone did not rescue the answers. Four fixed batches from the consumed stream gave 7/8 single-digit and 0/56 longer exact responses at Standard. The latter were sampled training examples, not a generalization test. At the final 32 updates, 49.4% of active residual coordinates had absolute value at least .24 against the .25 bound. This saturation and competition among merged number tokens merit investigation. The screen cannot distinguish insufficient fitting, representation limits, vocabulary competition and residual saturation by itself.

### Integration and retention

On the original panel 11/16 required and 3/16 unnecessary calls persisted (thresholds ≥11 and ≤3). Three of 16 required computations were correct. The joint count rose from zero to **1/16**, with a canonical program. Eight of 32 answers were exact at both observations. The nominal direct numerical score rose from 2 to 3 of 12 because one unnecessary call led to a correct reply. Exact replies made without a call remained 2/12. Crossed lookup stayed at 60/128, meeting its floor. Crossed addition increased from zero to 5/128 with the verified result supplied but stayed at zero autonomously.

On matched actions, joint successes increased from zero to 9/128. All nine came from one of eight underlying sets of operands. All nine also triggered an unnecessary request on the corresponding retrieval question. The router distinguished only 1/128 pairs (required ≥4). Register base values, autonomous value pairs and supplied-marker value pairs met their respective floors of 26, 22 and 26 at 28/28, 24/28 and 28/28. Two register bases and one edit had a joint success, on different scenarios. No complete base/edit success occurred across all 84 scenarios (required ≥2). The clock retained 2/4 original answers and gained zero of 96 true temporal transitions (required ≥2).

Autonomous generation on the 96 primary arithmetic prompts obtained 10, 10 and 11 correct executions at Fast, Standard and Deep, respectively. Each depth had zero joint successes. The corresponding summed generation times were 4.05, 4.88 and 5.24 seconds within the 60.81-second supplementary review. Cost per success is undefined. There were no joint corrections or regressions. The degenerate zero bootstrap interval says nothing about differences on unseen roots. Supplied novel exact scores were likewise zero at every depth.

All 72 language documents and 64 independent code repositories had identical losses. Pooled BPB remained 1.422705 (perplexity 47.02), including educational 1.320801, encyclopedic 1.501404 and Python 1.288716. Independent Python BPB was 1.293340. Both 2% retention limits passed. This equality was expected from the frozen path. It demonstrates preservation relative to the selected weight source only. See [qualification](qualification.md#ii3-screen-verification) for control, cache and resource checks.

### Next decision

This was the decision after II.3. The [follow-up](#ii3b-results) has since closed.

Keep the adapter pin for study. Decline longer training on this recipe. The next experiment worth requesting is a **single change to numerical training targets**. Spell each target magnitude using existing single-digit vocabulary IDs with the existing minus and turn. Keep ordinary text tokenization, the tied output, the verified feature path and unconstrained generation unchanged. Check exact byte round trips and prefix alignment before admission. Recompute first divergence on the new labels, record both per-example and per-token losses, and budget by verified examples as well as by labels. This tests whether consistent decimal positions and reuse of ten output tokens support transfer. More generation steps and an output bias toward merged tokens could still defeat it.

Require a new disjoint training prefix, the same frozen reader gates and explicit operator approval. Use the retained screen as a paired reference and keep an independent unused transfer sample for any serious promotion decision. Additional exposure would confound a sequential improvement. Do not claim a tokenizer effect without a matched control. Even successful readout would leave the frozen router below its action threshold. A broad extension or a fresh architecture needs its own decision.

## II.3b hypothesis

**Recorded before the matched run.** See the [completed comparison](#ii3b-results). The closed [II.3 screen](figures/ii23-screen.json) motivates a matched test of numerical output segmentation. In the earlier [II.1 revision](figures/ii23-audit.json), a less sign-dominated decimal interface still failed exact generation. Updating the full model in II.2 damaged language and action selection. The late II.3 residual preserved those underlying behaviors at the better 76,804 weight source, but its improved sign and length left the central failure intact.

### Where the hypothesis could fail

The verified integer has ten least-significant-first digits scaled by nine, ten occupancy bits, ten parity bits, a zero flag and a sign bit. All signed int32 values have distinct inputs. Each occupied digit has a different scaled FP32 value even before parity. At the marker the original 48-column reader sees the value and execution metadata. The writer reads the first pass before that injection. Fast adds the projected result to the first invocation's output, while later passes add it at the marker alongside the anchor, clock and bounded message. The suffix produces a normalized hidden state. The late path independently receives the 32 value features and four functions of causal token offset. It adds a bounded residual **after** normalization, before tied vocabulary projection. Cache state retains the verified payload until a control token. This extra path has no access to the generated prefix's decimal width. Only the frozen hidden state contains prefix content.

Cross-footing the published strata and position totals gives 0/96 exact and 0/96 magnitudes, 96/96 signs, 35→65 correct lengths and 25→41/290 correct positions. The net changes from units upward were +2, +2, +13, −2 and +1. The paired discrimination gain was 2.000 nats [1.595, 2.467]. Sixty replies changed after substitution. Only 30 pairs preferred both correct options in isolation and two selected both against the full vocabulary. The median first magnitude rank was 15, with 8/96 top choices and 7/63 exact suffixes given that first magnitude token. Including the easy minus in the first-token rank gives a misleadingly favorable median of one. Previously consumed samples gave 7/8 exact single digits and 0/56 multidigit. These figures establish neither a capacity ceiling nor exact position recovery.

The last 32 updates put 49.39% of active residual coordinates at absolute value ≥0.24 under a 0.25 bound. For the outer transform 0.25 tanh(4z), those coordinates have local derivative ≤0.0784. This suggests weaker local adaptation. It does not show vanishing gradients throughout the adapter. Likewise, distinguishable input features do not guarantee distinguishable projected vectors or useful vocabulary directions. Mean answer-token CE rewards the correct ID against the entire vocabulary. The mean logistic contrast can improve a difference between two low-scoring IDs while both still lose to a third. Repeated signs and turns receive a different share of the CE when the number of magnitude labels changes.

We found no public evidence of a shifted target or leaked answer invalidating the historical result. A compatibility issue arose when applying the event cache checker to the seven-array answer batch. The shared checker now reads the six common arrays and derives the span from the final active label. The earlier eight-array event checks included marker supervision. Historical outcomes remain unchanged. Device-level parity on the new inputs is still a prerequisite.

### Test and identification limits

[Singh and Strouse](https://arxiv.org/abs/2402.14903) varied number segmentation in frontier-model arithmetic. [McLeish et al.](https://arxiv.org/abs/2405.17399) tested explicit relative digit positions in arithmetic, with [public implementations](https://github.com/mcleish7/arithmetic). [Kreitner et al.](https://arxiv.org/abs/2510.06824) obtained arithmetic learning with single-token IEEE representations. The tasks and interfaces differ. There is no general implication that spelling every digit will work best here.

Our [paired protocol](evaluation.md#ii3b-matched-serialization) tests the **whole effect of label segmentation** under equal semantic exposure. Keeping BPE pair acceptance avoids changing the example distribution. Recomputing divergence, causal offsets, label counts and teacher prefixes changes the learning signal. These effects cannot be separated by this comparison. The tied decoder can still prefer merged tokens. Autoregressive errors can accumulate over longer strings. We predict improved multidigit fit and correct unfamiliar substitutions if token offset ambiguity is important. Failure on consumed inputs in both arms would instead prioritize testing learned position selection, one change at a time.

No current evidence establishes useful additional recurrence on this task. The 32 supplied novel roots had zero net exact movement at either higher depth. Separation of action twins stayed at 1/128, complete edited-program success at 0/84 and genuine time transitions at 0/96. A selective post-execution change cannot fix which prompts get routed. These are reasons to keep integration and reader decisions separate. [Clean-start feasibility](cahokia-ii.md#clean-start-after-ii3) is a conditional alternative.

## II.3b results

**December 13, 2026 · Neither reader qualified.** The operator authorized a single sequential comparison on one frozen II.1 backbone. At the registered revision `dcf616f9c5edcec7edacbaa8d10f17e6f861a99d` we trained two fresh 102,912-weight adapters from the same initialization. A used canonical BPE. B spelled magnitudes with existing single-digit IDs. The common [data order](data.md#ii3b-paired-data) fixed prompts, verified payloads, clocks and depth. Both ran 512 updates. The tied decoder retained its full vocabulary. The [preregistration](evaluation.md#ii3b-matched-serialization) and [aggregate](figures/ii23b-aggregate.json) distinguish comparison with A from absolute qualification against the calibrated II.1 parent.

![Matched BPE and single-digit outcomes on supplied, transfer and autonomous tasks](figures/ii23b-aggregate.svg)

### Exact answers and transfer

| Standard, supplied verified result | A · BPE | B · digits | Reader requirement |
|---|---:|---:|---|
| Exact string and end-turn | 0/96 | 4/96 | ≥4 across ≥3 roots |
| Familiar / recomposed / novel exact, each of 32 | 0 / 0 / 0 | 2 / 1 / 1 | ≥1 recomposed and ≥1 novel |
| Both genuine and substituted values followed in one contrast | 0 roots | 1 root | ≥2 roots |
| Sequence discrimination gain vs parent, nats | 2.000 [1.593, 2.453] | 0.364 [0.222, 0.509] | ≥0.10 with lower bound >0 |
| Correct fixed positions | 39/290 | 56/290 | ≥55 |
| Correct sign, positive / negative targets | 48 / 48 | 43 / 40 | ≥60 total, ≥24 each |
| Correct magnitude length | 62/96 | 38/96 | ≥44 |
| Turn termination | 96/96 | 96/96 | ≥91 |

B gained four exact replies across four distinct roots with no regressions. The paired difference was +4.17 percentage points [1.04, 8.33] over 2,000 whole-root bootstrap draws. This met the prospective relative advantage criterion. The interval describes variation among 32 repeatedly studied roots under one initialization. BPE discrimination gain favored A by 1.636 nats [1.273, 2.082]. A strong sequence preference can coexist with zero exact greedy replies.

All four B hits were multidigit, one with two places and three with three. Fifteen of the 17 additional correct places were units. Correct hundreds stayed at 13/68. Swaps changed 53 replies for A and 76 for B, yet only B followed both values even once. Both scored 0/64 exact on the separately reserved four- and five-digit transfer sample, 0/32 on the reserved range, 6/32 on decimal boundaries and 13/32 on visible copying. B solved 8/8 zero controls against 0/8 for A. The representation provides an explicit zero flag. No observed transfer successes means the empirical bootstrap difference is identically zero. The samples cannot establish equal population performance.

### Fitting and vocabulary competition

The fit sample drew four consumed cases from each length × training depth × quarter cell. A and B respectively reached 30 and 28 of 48 one-digit cases, 3 and 1 of 48 two-digit cases and zero of 144 longer cases each. B gained one and lost three multidigit responses, far below the required net gain of 20/192. The batch-clustered interval for the mean batch difference included zero. The change in prompt and magnitude distribution between fit and transfer panels precludes direct comparison of their success rates.

| Matched target path | Trained arm | First magnitude hit | Median rank | Later token hits | Exact remaining suffix | Both binary preferences | Both vocabulary choices |
|---|---|---:|---:|---:|---:|---:|---:|
| BPE | A | 9/96 | 14.5 | 17/74 | 12/63 | 35/96 | 3/96 |
| BPE | B | 10/96 | 25 | 6/74 | 5/63 | 10/96 | 2/96 |
| Digits | A | 11/96 | 16 | 0/194 | 2/96 | 42/96 | 0/96 |
| Digits | B | 29/96 | 2 | 31/194 | 7/96 | 54/96 | 6/96 |

Compare arms **within** a teacher-forced path. Only the suffix after the supplied first magnitude token earns suffix credit. Digit-path first-magnitude probability averaged 2.07% for A and 14.20% for B. B often ranked the right initial digit highly but failed to finish. On its 96 native replies B produced 83 canonical integers. All 83 had the right sign. A [post hoc formatting check](figures/README.md#ii3b-aggregates) found a minus after the first character in all 13 malformed outputs, including multiple minus signs in nine. All terminated. The sign criterion alone obscures this distinction.

The final 32 updates put 50.57% of A's and 70.34% of B's active residual coordinates within 0.01 of the 0.25 bound. Gradient clipping affected 131 and 37 updates out of 512 respectively. The last block's mean CE was 2.296 and 1.766, and mean paired contrast was 0.422 and 0.338. Different segmentations change the labels, effective weighting and location of the contrast. Neither these losses nor saturation identify a causal mechanism.

### Integrated outcomes

Both systems called on 11/16 required and 3/16 unnecessary original cases. Each returned three correct required values. A and B solved 0 and 1 of the 16 cases jointly, below two required. Direct numerical accuracy was 3/12 and 2/12, including 2/9 without a call in each arm and 1/3 versus 0/3 after unnecessary calls. Both reached 60/128 crossed lookups. The frozen router distinguished 1/128 matched action pairs, short of four. A achieved 15 joint hits on the computation side of those pairs, all from one of eight underlying roots. B achieved zero. Neither arm got both actions and both responses right in a pair.

Familiar register values reached 28/28, autonomous register pairs 24/28 and supplied-marker register pairs 28/28 in both arms. Neither completed both computations and both answers on any of 84 base/edit scenarios. Both retained 2/4 original clock answers and made zero of 96 genuine temporal transitions. The [language checks](qualification.md#ii3b-admission) found exact equality on all 72 documents and 64 independent repositories. Pooled, Python and independent repository BPB remained 1.422705, 1.288716 and 1.293340 respectively.

On the **separate autonomous** 96-case numerical panel, Fast / Standard / Deep yielded 1 / 0 / 1 joint hits for A and 0 / 0 / 0 for B. Standard lost one A hit relative to Fast. No higher depth corrected a Fast miss. Total generation times were 4.06 / 4.87 / 5.25 seconds for A and 4.14 / 4.96 / 5.34 for B. There is no evidence here for useful additional depth.

### II.3b public cross-check

**Post hoc, with no change to the registered decisions.** The [release checker](figures/README.md#ii3b-aggregates) reproduces the following from the paired and exposure tables. The input string, minus and terminator were matched. The two spellings gave different proportions of supervised labels.

| Pooled label exposure | A · BPE | B · digits |
|---|---:|---:|
| Magnitude | 14,614 (54.44%) | 23,893 (66.14%) |
| Minus | 4,038 (15.04%) | 4,038 (11.18%) |
| Turn | 8,192 (30.52%) | 8,192 (22.68%) |
| Total | 26,844 | 36,123 |

For the same ASCII number A can merge digits, so its spelling is always at most as long as B's. After *k* answer tokens, subtract the cumulative count finished under B from the count finished under A, excluding end-turn. At *k* = 1 through 6 this gives 1,242, 2,888, 2,893, 1,708, 548 and 0 rows where B still owes a digit and A has finished the string. These counts overlap across offsets. Their sum accounts for all 9,279 additional labels. They describe teacher forcing only.

The [loss](../src/cahokia/eval/ii23_pairs.py) averages active labels **within each batch** and adds a separately averaged contrast. Each batch has 16 turns. Adding digits can only reduce or preserve the fraction of CE coefficient mass assigned to those turns. The table pools labels across batches and cannot recover gradient contributions. A decline in correct lengths with perfect eventual termination could reflect incorrect stopping positions, malformed strings or both. The comparison cannot attribute it to weighting alone.

The [late residual](../src/cahokia/eval/ii23_late.py) uses 32 verified numerical features and four functions of token offset. Its additive correction before the cast is identical at the same payload and offset, even when two valid prefixes have consumed different numbers of digits. The frozen hidden state still sees the actual prefix. Digits fix this ambiguity on the training path but the free decoder can still emit a merged token. Only 1/192 consumed multidigit targets was exact under B. This weak fit makes a vocabulary redesign premature.

The full and cached Standard paths disagreed on one argmax in 314 canonical teacher-forced positions per arm, in the familiar stratum for A and the recomposed stratum for B. Maximum relative hidden errors were 0.01424 and 0.01477, both below 0.05. The aggregate cannot locate either mismatch relative to the four successes. Exact greedy parity across execution shapes remains unproven.

The four net-improved roots and 28 ties also allow a sensitivity check. Assuming independent, equally probable improvement and regression among discordant roots, the two-sided exact sign probability is 2/16 = 0.125. The registered bootstrap resamples observed roots and has no regressions to resample. Its positive lower bound met the engineering rule. The small number of directional observations limits generalization. Neither calculation measures variation across training seeds.

### Decision after II.3b

The relative exact-answer advantage did not extend to multidigit fit or independent transfer. Both arms fit very few consumed multidigit examples, consistent with the concern behind outcome C. The protocol defined a relative fit threshold only, so we leave an absolute fit cutoff unspecified. The observed loss of length fidelity and the post hoc sign errors motivate testing **one learned position selector** that distinguishes sign, occupied digit places and termination from the causal state and verified payload. Require better consumed fit, unseen substitutions and full-vocabulary generation before considering integration. Preserve the historical comparisons. No additional training, gain change or clean start follows automatically.

## II.3b prefix and position study

**Retrospective analysis of the two closed reviews.** [Registration](qualification.md#ii3b-prefix-study--registration) · [Paired observations in aggregate](figures/ii23b-prefix.json) · [Reproduction](figures/README.md#ii3b-prefix-evidence)

We examined Standard responses on the same 32 roots × three variants. Earlier marginal scores and errors were known. We registered the new paired analysis at `5b1d33c` before computing intersections. No model was loaded. All 96 correct answer strings have different lengths in tokens under the two spellings. No identical-token stratum is available.

### Where does the answer end?

After the entire **correct answer** was supplied, we checked whether end-turn won against the full vocabulary. The decoded answer bytes, prompt, clock and verified return were identical within a pair. The model saw different token histories and offsets.

| Trained weights | Turn on both | BPE prefix only | Digit prefix only | Neither | Digit minus BPE, percentage points [95%] |
|---|---:|---:|---:|---:|---:|
| A · BPE | 80 | 8 | 8 | 0 | 0.0 [−8.3, 9.4] |
| B · digits | 25 | 0 | 67 | 4 | +69.8 [60.4, 79.2] |

The difference between these paired contrasts was **+69.8 points [56.3, 84.4]** over 2,000 whole-root bootstrap draws. Even after substituting a different verified value while keeping the original answer prefix, B still selected turn on 87 digit prefixes versus 23 BPE prefixes. Stopping is strongly sensitive to spelling in B. This could reflect offset, hidden-state history or their interaction. It does not demonstrate verification of the answer's value. All free native replies eventually terminated.

### How far does a correct start carry?

On the digit path we counted the first magnitude argmax after the sign if needed, then separately scored a cached rollout given that sign and first digit. Only the generated remainder plus end-turn received suffix credit.

| Arm | First hit and suffix correct | First hit only | Suffix only | Neither | Free exact |
|---|---:|---:|---:|---:|---:|
| A | 0 | 11 | 2 | 83 | 0/96 |
| B | 4 | 25 | 3 | 64 | 4/96 |

In B, the four free exact answers were among the seven successful suffixes. A correct start yielded three additional successful completions. The other 89 still failed. Under BPE prefixes with at least one magnitude token remaining, A and B generated 12/63 and 5/63 exact suffixes. The two paths supply different amounts of information. Comparing those fractions as equivalent trials would be misleading.

| B with individual-digit prefixes | Cases | First digit top choice | Later hits given correct preceding digits | Generated suffix exact | Turn after complete correct prefix |
|---|---:|---:|---:|---:|---:|
| Two digits | 28 | 7 | 4/28 | 4 | 24 |
| Three digits | 48 | 21 | 17/96 | 3 | 48 |
| Four digits | 10 | 1 | 4/30 | 0 | 10 |
| Five digits | 10 | 0 | 6/40 | 0 | 10 |

The positive and negative halves had 4/48 and 3/48 exact suffixes. Familiar, recomposed and novel groups had 4, 2 and 1 of 32. Mean saturation was 71.0% on correct suffixes and 70.8% on failures. Seven successes provide little basis to identify saturation as the cause.

Under substitution the original later digit hits fell from 31 to 10 of 194. Six of seven successful original suffixes were lost and none gained. That is sensitivity to the payload. Only three free responses exactly followed the substituted value and only one root followed both. A perfect teacher-forced token path and an exact generated string are different events. A merged spelling can earn exact string credit even when a particular target token loses.

### Exploratory check on overlong responses

We inferred whether any merged digit token occurred by comparing ASCII length with the number of emitted non-control tokens from the logged decoding steps. The registered byte vocabulary has no combined sign-and-digit token. We made no attempt to recover an exact token path. The following split by generated form is observational and depends on model choices.

| B canonical replies | Count | Too short | Right length | Too long | Exact |
|---|---:|---:|---:|---:|---:|
| One token per character | 56 | 20 | 35 | 1 | 4 |
| At least one merged digit token | 27 | 1 | 3 | 23 | 0 |

Of 24 overlong B replies, 23 used a merged token. In 17 of those 23 the model used **exactly the expected number of digit-policy tokens**, including the sign and turn. The remaining 13 of 96 replies were malformed, each with a misplaced minus. A emitted a merged token in 94/96 canonical replies. Merging alone cannot explain the broader failure. Even when B produced the right length with one token per character, only 4/35 strings were correct.

One presentation per arm contained a full versus cached argmax difference on the canonical teacher path. Neither affected presentation was a free exact success. The receipts do not record the differing index or alternative winner, and these checks cannot rule out differences on other generated paths.

**Decision.** Retain the no-go. Test whether the late adapter counts tokens where decimal progress matters. The evidence also shows persistent wrong digit choices with correct prefixes. A better stopping rule alone would leave a substantial capability gap. The [proposed intervention](progress.md#bounded-position-test) is inference-only and awaits a separate decision.

## Threats to validity and reproducibility

The one seed, shared training history, repeated evaluation and small panels preclude population-level claims about training algorithms. The original language panel includes two documents from one Python repository. Its historical document bootstrap can understate uncertainty from repository clustering. Preserve that estimator for comparability and use the independent repository panel for corroboration. Shingle matching is an incomplete defense against paraphrase, forks and common boilerplate. Hyperparameter selection on this evidence would require a new control. A formal final panel remains sealed.

The [configuration](../configs), [qualification record](qualification.md), [paired protocol](evaluation.md), [sanitized tables and plotting commands](figures/README.md) and [checkpoint rules](checkpoints.md) define the reproducibility boundary. Public tables support recomputation of displayed aggregate effects. Exact replay of local scored examples requires the original private receipts and checkpoint. Do not interpret unavailable timings or unsaved generations as zeros. We report wall-clock throughput conditional on the host's contemporaneous workload, power source and OS build.
