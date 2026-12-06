# Cahokia-98M model card

Cahokia is a research language model trained from scratch on a local Apple M3 Pro with 18 GiB of unified memory. The campaign is in broad pretraining. The available export is an early base checkpoint at update 1,157, before long-context continuation or instruction tuning.

| Property | Current evidence |
| --- | --- |
| Parameters | 97,536,768 distinct trainables, including tied input and output embeddings |
| Inference depth | Fast, Standard, and Deep execute the same two shared blocks one, two, or three times. A fresh BF16 export completed cached decoding at all three depths. |
| Context | Broad training uses 1,024-token sequences. A separate 40-update context qualification completed four full 8,192-token hybrid updates. Useful context on the paired capability panel is pending. |
| Training data | Pinned educational web text, English Wikipedia, and license-filtered Python code. A local 16,384-entry reversible byte BPE uses only training text. [Provenance and split](docs/data.md) |
| Language modeling | The fixed three-source validation split fell from 3.759 bits per original byte at initialization to 1.810 at broad update 2,622. The first-hour checkpoint scored zero correct answers across three informal prompts at three depths. [Progress measurements](docs/progress.md) |
| Exact computation | The optional runtime executes bounded integer operations in WebAssembly. Model-selected tool use and task accuracy remain unmeasured for the early export. [Exact computation](docs/exact-computation.md) |

The intended use is local study of recurrence, context, and exact computation. The early checkpoint is an unfinished base model with unmeasured instruction following and factual reliability. Final capability comparisons will pair the same problems across depths and report accuracy, answer reversals, evidence, latency, and memory. The final holdout is procedurally reserved. [Evaluation design](docs/evaluation.md)

Run the local interface with `uv run cahokia demo PATH_TO_BUNDLE`. The [export guide](docs/export.md) also covers the terminal runner and packed inference format.
