# Cahokia-98M interim research report

**Paired depth review through update 4,767 and routine Standard validation through update 10,158 · December 6, 2026**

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

The next scheduled review extends same-weight scoring to the full 72-document language panel, repeats the informal prompts, and keeps the two language panels separate. The [figure guide](figures/README.md) links the aggregate measurements, revision metadata, and exact rebuild commands.
