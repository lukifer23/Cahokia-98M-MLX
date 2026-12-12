# Cahokia-98M model card

Cahokia-98M is a 97,536,768-parameter research language model trained from scratch on an Apple M3 Pro with 18 GiB of unified memory. The experiment measures whether extra passes through the same two learned blocks improve predictions and answers enough to justify their compute cost. Broad pretraining is in progress. The latest matched full-panel depth review is at the day-one pin, update 65,292. The [verified post-transport restore](docs/progress.md#post-transport-continuation) at 89,333 scored 1.41610 bits per byte (46.19 perplexity) on Standard. The previous periodic point at 87,625 scored 1.40757. Neither event is a paired depth evaluation. The locally exported base weights come from update 1,157.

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

Pinned sources are educational web text, English Wikipedia, and license-filtered Python code. The 24 verified parts contain 1,000,007,423 training IDs in approximately 70/20/10 proportions. At restore, 365,907,968 of the 1,000,005,632 usable targets had been applied. The independent audit found no shared repositories across training and the two Python evaluation panels. Source-document and repository assignments separate the language holdout before tokenizer fitting. [Architecture](docs/architecture.md) · [Training plan](docs/training-plan.md) · [Data provenance and source licensing](docs/data.md)

## Measured results

| Measurement | Evidence |
| --- | --- |
| Fixed language holdout | 72 documents, 24 per source, with 260,659 scored next-token targets. Routine points use Standard depth and 1,024-token context. |
| Standard loss | Fell from 3.759 bits/byte at initialization to 1.629 at update 4,767 and 1.569 at update 6,085. Update 64,420 measured 1.407 bits/byte pooled, 45.05 perplexity, and 1.243 bits/byte on Python. The day-one pin scored 1.432 bits/byte pooled and 1.255 on the original Python holdout. On the independent Python panel, loss fell from 1.361 to 1.254 bits/byte between the six-hour and day-one pins. |
| [Paired depth at update 65,292](docs/research-report.md#day-one-review-at-update-65292) | Fast 1.44419, Standard 1.43160 and Deep 1.43296 bits/byte. The second pass helped 71 of 72 documents. The third helped 17 of 72. |
| Independent Python confirmation | At Standard depth, update 65,292 improved 63 of 64 repositories relative to 15,939. [Byte-weighted loss](docs/figures/python-checkpoint-comparison.csv) fell from 1.36106 to 1.25362 bits/byte. |
| Early instruction following | At update 65,292, none of three informal prompts received a correct answer at any depth. Each of the nine generations reached the 64-token limit and was repetitive. |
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
