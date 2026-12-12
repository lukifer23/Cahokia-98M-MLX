# Cahokia-98M interim research report

**Matched checkpoint review and Standard validation through update 65,292 · December 7, 2026**

A second pass through the shared recurrent blocks improved next-token prediction at all five reviewed checkpoints on the same 12 unseen passages. A third pass increased aggregate loss slightly at each checkpoint. At update 4,767 the second pass reduced loss by 0.01417 bits per byte on the fixed subset. At the six-hour pin it reduced loss by 0.01159 bits per byte on the full panel. These are exploratory results from one training run.

## Model and protocol

Cahokia is a 97,536,768-parameter decoder trained from scratch on an Apple M3 Pro with 18 GiB of unified memory. Fast, Standard, and Deep invoke the same two shared blocks one, two, or three times, for 12, 14, or 16 executed blocks. The broad run uses 1,024-token sequences, 4,096 targets per update, and hybrid Muon with AdamW on the remaining parameter groups. [Architecture](architecture.md) · [Training recipe](training-plan.md)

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

The fixed norm cap changes the contribution of the newest gradient to accumulated moments. MLX Muon uses momentum .95, Nesterov mixing, Frobenius normalization and three polynomial iterations here. A uniform rescaling of the mixed matrix largely cancels in normalization, while changing the incoming gradient relative to prior momentum can rotate that matrix. AdamW's first and second moments also carry history. A .174 multiplier alone says little about the change in parameter step. We retain the cap and optimizer. A matched single-step comparison should measure angular change and relative step norm by tensor group from identical incoming states.

**Exploratory source recency test.** We counted Python targets in the last 100 updates before each periodic validation from update 40,000 onward, with normalized weights proportional to 0.95 raised to the lag (zero for the most recent update). Across 34 observations through 87,625, recent Python fraction correlated −.657 with Python BPB, +.249 with educational BPB and +.131 with Wikipedia BPB. The Python association was weaker after the day-one review (−.386 across 16 events). This suggests measuring recent exposure alongside checkpoint scores. The sources compete for a fixed budget. Repeated measurements on the same documents are dependent, and we selected the analysis after seeing volatility. Freeze the same statistic for subsequent periodic observations through the 48-hour boundary. Consider the association replicated descriptively only if the Python correlation is negative with magnitude at least .3 across at least 15 new events. Preserve the primary panel and checkpoint schedule regardless.

**Cost.** Updates 88,731–89,330 sustained 3,138 targets per synchronized second. Fast, Standard and Deep sustained 3,484, 3,137 and 2,855. Overall median and p95 update times were 1.267 and 1.615 seconds. Of 783.25 synchronized seconds, 588.62 included forward, backward and accumulation, 12.17 included norm reduction and finite checks, and 182.46 included clipping and optimizer application. Data preparation added .18 seconds. Peak recorded MLX allocation was 3.16 GiB. Existing timers cannot separate compilation, forward, backward and device waits within those categories.
