# Cahokia model card

## Cahokia II · in training

**Intended use.** Research on small recurrent language models, local execution and program supervision. An experimental base model. Do not rely on it for factual answers, trustworthy timekeeping, decisions or general code execution. No successor weights have been published.

| Property | Implemented behavior |
| --- | --- |
| Training identity | `cahokia-ii`, schema `cahokia-ii-v1`, seed 20261211, [configuration](configs/cahokia-ii.toml), new initialization |
| Parameters | 97,536,768 trainable, 16,384 tied vocabulary, width 768, shared pair with 2,304-channel SwiGLU, 2,432 elsewhere |
| Sequence operators | Four gated short convolutions, three 256-token sliding attention blocks, four global blocks, one grouped delta memory. The middle delta and global blocks repeat together. |
| Time | Twelve external event features plus three computed pass features. Missing values have explicit availability flags. Time is constant within an event. |
| Program interface | Generated marker, eight instruction slots, at most 32 signed inputs, eight registers. No arbitrary bytecode, filesystem, network or imports. Execution errors and operand selection remain separate concerns. |
| Data | Same verified educational, Wikipedia and filtered Python stream as Cahokia I plus a deterministic eight-family [procedural stream](docs/data.md). Training content may contain errors, repetition and bias. |
| Optimization | BF16 compute, FP32 master parameters and delta state, Muon on internal matrices, AdamW on tied embedding and auxiliary tensors. One initialization and one optimizer history. |
| Context | 1,024 natural-text positions during broad training, 128-position padded procedural rows. 8,192 is the broad decoder limit. Single-document continuation can set a limit of 12,288 or 16,384. Long-distance performance is unestablished. |
| Reviewed checkpoint | `first-2m` at 532. 2,002,944 natural targets plus 782 repeated opening and 1,314 fresh assistant targets. A fresh process verified the state digest before update 533. |
| Language | On 72 documents Fast / Standard / Deep scored 2.455840 / 2.455724 / 2.455683 bits per byte. Standard perplexity was 770.11. [Denominators and per-source results](docs/research-report.md#prediction-and-autonomous-behavior) |
| Development at the pin | At each depth 32/32 terminated, 1/32 was exact and 0/16 required calls were made. Opening memorization was in-sample. |
| Standard at update 59,068 | 229,781,504 natural targets and 47,232 fresh procedural examples. On 72 documents, 1.45262 BPB and perplexity 50.99. This evaluation came 85 updates after the inspected save. [Comparison with Cahokia I](docs/research-report.md#language-through-230-million-text-targets) |
| Autonomous behavior at 59,068 | 16/16 required calls, 12/16 false calls, 28/28 executable programs, 2/16 correct values. All 32 responses terminated and 8 were exact. [Evidence by family](docs/research-report.md#which-programs-did-the-model-see) |
| Program coverage | The 23,624 program-bearing training indices used only 16 distinct sequences of opcodes and operand addresses. The four arithmetic prompts accounted for 105/106 correct values across 43 periodic evaluations. The other required prompts test new program structures. The [matched panel](docs/evaluation.md#matched-program-transfer) awaits evaluation. |
| Known limitations | The four original clock prompts admit a perfect elapsed-blind heuristic. The bound integer extractor misreads some fractions and Unicode signs. Restrict it to verified inputs. The [matched time panel](docs/evaluation.md#matched-temporal-development) and [strict parser](docs/exact-computation.md#cahokia-ii) are isolated from training. |
| Hardware evidence | Standard forward and backward reached 16K on one training document at 5.68 GiB peak MLX allocation. No optimizer step, retrieval test or end-user context guarantee at this length. [Measurements](docs/long-context.md#measured-backward-cost) |

The [method attribution table](docs/research-report.md#cahokia-ii-methods-and-attribution) credits the component research. The local work is combining and measuring it. The proposed low-bit format has no quality or throughput result for this model. The first model's export, losses, limitations and task counts below apply only to that earlier lineage.

## Cahokia I · historical model card

**Lineage I · frozen December 11, 2026.** The final retained training boundary is update 90,668. These weights predate the Cahokia II event clock, program writer and delta memory.

Cahokia-98M is a 97,536,768-parameter research language model trained from scratch on an Apple M3 Pro with 18 GiB of unified memory. The experiment measures whether extra passes through the same two learned blocks improve predictions and answers enough to justify their compute cost. The latest [matched review](docs/research-report.md#interim-review-at-update-90668) covers update 90,668 after 33.28 charged broad hours. This is a base model with no demonstrated instruction-following or factual-edit competence. The locally exported base weights come from update 1,157.

## Model and training

| Property | Configuration |
| --- | --- |
| Decoder | 12 distinct blocks, model width 768, tied input/output embeddings, RMSNorm, and SwiGLU |
| Attention | 12 query heads and 3 KV heads, head width 64, causal grouped attention with a learned output gate |
| Depth | Fast, Standard, and Deep execute 12, 14, and 16 blocks. The same middle block pair is invoked 1, 2, or 3 times. Each invocation keeps its own KV state. |
| Position policy | RoPE base 100,000 at scale 1.0 |
| Vocabulary | 16,384-entry reversible byte-level BPE trained only on the campaign training split |
| Broad recipe | Native MLX 0.32.5, BF16 compute, FP32 parameters and optimizer state, hybrid Muon and AdamW |
| Broad inputs | 1,024-token sequences and 4,096 useful targets per update, with 250 warmup updates and a repeating 3 Fast / 3 Deep / 14 Standard schedule |

Pinned sources are educational web text, English Wikipedia, and license-filtered Python code. The 24 verified parts contain 1,000,007,423 training IDs in approximately 70/20/10 proportions. At update 90,668, 371,376,128 of the 1,000,005,632 usable targets had been applied. The independent audit found no shared repositories across training and the two Python evaluation panels. Source-document and repository assignments separate the language holdout before tokenizer fitting. [Architecture](docs/architecture.md) · [Training plan](docs/training-plan.md) · [Data provenance and source licensing](docs/data.md)

## Measured results

| Measurement | Evidence |
| --- | --- |
| Fixed language holdout | 72 documents, 24 per source, with 260,659 scored next-token targets. Routine points use Standard depth and 1,024-token context. |
| Standard loss | Fell from 3.759 bits/byte at initialization to 1.629 at update 4,767 and 1.569 at update 6,085. Update 64,420 measured 1.407 bits/byte pooled, 45.05 perplexity, and 1.243 bits/byte on Python. The day-one pin scored 1.432 bits/byte pooled and 1.255 on the original Python holdout. On the independent Python panel, loss fell from 1.361 to 1.254 bits/byte between the six-hour and day-one pins. |
| [Paired depth at update 65,292](docs/research-report.md#day-one-review-at-update-65292) | Fast 1.44419, Standard 1.43160 and Deep 1.43296 bits/byte. The second pass helped 71 of 72 documents. The third helped 17 of 72. |
| [Interim depth comparison](docs/figures/paired-language-full.csv) | Fast 1.43540, Standard 1.42620 and Deep 1.42910 bits/byte. Standard improved 70/72 documents over Fast. Deep improved 8/72 over Standard. |
| Independent Python confirmation | At Standard depth, update 65,292 improved 63 of 64 repositories relative to 15,939. [Byte-weighted loss](docs/figures/python-checkpoint-comparison.csv) fell from 1.36106 to 1.25362 bits/byte, then [rose to 1.36166](docs/figures/checkpoint-comparison.json) at 90,668. The later regression spanned 60 repositories. |
| Early instruction following | At update 65,292, none of three informal prompts received a correct answer at any depth. Each of the nine generations reached the 64-token limit and was repetitive. |
| [Factual edits](docs/figures/edits-90668.csv) | Zero valid greedy answers in 96 v2 development prompts per depth per checkpoint. No bare decision preference changed correctly after a relevant edit at either pin. |
| [Earlier history](docs/figures/history-90668.json) | At Standard, the correct 480-token prefix improved prediction over 64 tokens on 49/60 documents at update 90,668. The comparison used the same 32 target IDs per document. |
| [In-memory averaging](docs/figures/averaging-controls-90668.json) | Four raw checkpoints averaged in FP32 and evaluated in BF16 reached 1.30833 BPB at Standard. The [paired task results](docs/figures/averaged-completions-90668.json) were mixed. All three averages failed the v2 structured test. These are diagnostic models without saved optimizer state. |
| Training cost | Across [updates 88,731–89,330](docs/figures/dynamics.csv), Fast, Standard and Deep sustained 3,484, 3,137 and 2,855 targets per synchronized second. This excludes validation and checkpoint writes. |
| Long context | A separate 40-update qualification completed four full 8,192-token hybrid updates, with 7.09 GiB peak MLX allocation across the run. Useful 8K task performance remains unmeasured. |
| Local export | Update 1,157 reloaded in a fresh process at all three depths. The 4-bit derivative used 52.4 MiB of weight storage versus 186.0 MiB for BF16. Packed-vs-BF16 quality remains unmeasured on a capable checkpoint. |

![Standard-depth held-out loss fell across all three data sources during broad training](docs/figures/standard-validation.png)

![Paired depth differences and document-bootstrap intervals on the same 12 held-out passages](docs/figures/paired-effects-subset-1024.png)

[Figures and reproducible series](docs/figures/README.md) · [Campaign progress](docs/progress.md) · [Local export results](docs/export.md)

## Evaluation scope and limitations

The language validation score measures next-token prediction. The paired depth experiment uses identical weights, unseen passages, target IDs, context boundaries, and precision for all three depths. Its four-per-source subset is exploratory, with paired uncertainty over documents from one training run. The full language panel and the separate capability panels answer different questions. The latter have distinct development and final cases across synthetic auction and inventory tasks, with evidence, decision, arithmetic, and output-format scoring. The final panel remains procedurally reserved.

The implementation accepts up to 16,384 tokens. Full training updates have been qualified through 8,192 tokens. Whether the model can reliably retrieve and use evidence at 8,192 tokens remains open. This campaign tests depth within the same weights. A separately trained single-pass control would be needed to test training efficiency against a model without recurrence.

The optional WebAssembly runtime performs bounded integer operations and verifies their results independently. The current hidden-result experiment leaves result tokens visible and adds an embedding signal. Learned call selection, interpretation of tool responses, factual reliability, and safe instruction following remain unverified. The early base checkpoint is suitable for controlled research and comparison. Reliability for high-stakes or production decisions has not been established. [Evaluation protocol](docs/evaluation.md) · [Exact computation](docs/exact-computation.md)

## Reproduction and availability

Use `uv sync --locked --python 3.12.12`, then follow the [campaign configuration and qualification commands](docs/training-plan.md). To compare a local export, run `uv run cahokia demo PATH_TO_BUNDLE`. The [export guide](docs/export.md) includes the terminal runner and both bundle formats. Public artifacts contain source code, figures, and sanitized measurement tables. Checkpoint weights, raw training logs, source text, and private evaluation artifacts stay local.
