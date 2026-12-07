# Cahokia-98M interim research report

**Matched checkpoint review through update 10,629 and routine Standard validation through update 13,348 · December 6, 2026**

A second pass through the shared recurrent blocks improved next-token prediction at all three reviewed checkpoints on the same 12 unseen passages. A third pass increased aggregate loss slightly at each checkpoint. At update 4,767 the second pass reduced loss by 0.01417 bits per byte and added 0.355 seconds to the panel scoring time. These are exploratory results from one training run.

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

Scoring the 12 passages at update 4,767 took 2.358 s at Fast, 2.713 s at Standard, and 3.135 s at Deep. These are sequential language evaluation timings. Training costs come from ten complete depth cycles and measured 3,444, 3,124, and 2,846 useful targets/s at the respective depths. Forward and backward passes took about 75% of measured update time, the optimizer about 23%, and gradient norm calculation about 2%. The matched packed SwiGLU replay was 2.36% slower and used about 64 MiB more peak allocation, so broad training resumed on the reference implementation. [Plotted measurements and CSVs](figures/README.md) · [Matched replay details](qualification.md#packed-swiglu-result-at-update-4767)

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
