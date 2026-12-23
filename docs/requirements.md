# Experiment requirements

## Cahokia IV

[Current operating contract](../AGENTS.md) · [Execution, safety and resources](iv/BUILD.md#current-execution) · [Capability goals and evaluation](iv/BUILD.md#evaluation-and-delivery). One fresh IV model and one trajectory are authorized. All requirements below are historical.

## Cahokia II

Build one model on the original device and ledger. Use the revised 25 GiB physical allocation limit, a 2 GiB temporary-save allowance and a 15 GiB free-space reserve. Keep one worker through the 24-hour II broad boundary unless an operator or resource stop intervenes. Use actual checkpoints for evaluation and keep the first lineage frozen. The [implementation and remaining goals](cahokia-ii.md) supersede earlier proposals for separate controls. Claims concern system behavior and cost, with explicit [attribution to the source methods](research-report.md#cahokia-ii-methods-and-attribution).

## Cahokia I and shared infrastructure

The primary comparison holds weights fixed and varies the number of recurrent passes. Score the same held-out problems at each depth and publish counts for four outcomes. Those are baseline failures repaired by more compute, baseline successes harmed by more compute, successes at every depth, and failures at every depth. Report per-family uncertainty, timing, memory, and examples. Keep training-recipe comparisons and tool assistance as separate experiments.

## Operating limits

| Area | Requirement |
| --- | --- |
| Hardware | Apple M3 Pro with 18 GiB unified memory. Native MLX on Metal. One substantive compute job at a time. |
| Scope | Exactly 97,536,768 distinct trainable parameters for every model experiment. Initialize weights and the 16,384-token byte BPE from scratch. |
| Time | Up to 168 active hours across data preparation, failed and successful computation, recovery, evaluation, and writes. Preserve a single local ledger. |
| Resources | Start around 10–12 GiB process working set. Monitor RSS, MLX active/peak/cache, swap trend, thermal state, battery, and free space. Preserve other projects and normal macOS safeguards. |
| Storage | Project-owned local artifacts outside Git. Bound staging and retention, keep a free-space reserve, and retain replayable data for each recovery point. |
| External services | This campaign runs locally without cloud training, paid data or generation, administrator privileges, or imported weights. Public Git contains code and sanitized summaries. |

## Acceptance criteria

- **Core model.** Twelve distinct blocks with tied input/output embeddings, recurrent blocks 6–7, grouped query attention, causal learned head gates, and consistent RoPE positions. Prove the distinct parameter count and recurrence gradient sharing. Compare reference, full, prefill, and incremental inference at each supported depth.
- **Pretraining.** Confirm Metal backward and real learning on the full model. Compare hybrid Muon and AdamW on identical starting weights and data at matched tokens and active time. Freeze the architecture, optimizer, curriculum, and depth schedule after qualification. Report actual token exposure and resource use.
- **Data.** Select and record allowed sources and exact revisions. Split by source document or generated problem family before tokenization and variation. Deduplicate across sources, exclude evaluation overlap, and keep manifests, hashes, cursors, and byte counts. Freeze a stratified tokenizer, template, special IDs, and a broad training mixture.
- **Long context.** Progress from 512 and 1,024 through 2,048 and 4,096 to real 8,192-token updates when feasible. Separate accepted length, trained length, and useful held-out length. Test performance by evidence position and compare each long task with a short counterpart. Evaluate 12,288 as a stretch target after 8,192.
- **Recovery.** Commit at completed optimizer-update boundaries. Checkpoint weights, optimizer, schedule, counters, data replay state, lineage, and provenance with checksums and atomic publication. Maintain verified rolling checkpoints, pinned continuation and SFT milestones, and a supervisor with status, graceful pause and resume, bounded retries, and an exclusive lock.
- **Post-training.** Train one common assistant-only SFT checkpoint at all supported depths. Evaluate synthetic auction-style records and a second domain with held-out families and separate scores for facts, missing evidence, citations, rules, arithmetic, format, and decisions. Branch into additional supervised training and conditional verifiable-reward RL only after measuring informative reward variation.
- **Computation.** First train model-selected calls to a small audited external WASM runtime with typed inputs, explicit bounds, and independently verified outputs. Measure aided and unaided accuracy. Investigate causal hidden-state result injection and compiled transformer primitives within the remaining budget.
- **Evaluation and demo.** Reserve a final holdout before selecting models. Run a terminal comparison with a single loaded checkpoint, depth selection, a document, optional visible tool calls, and timing. Include reproducible failures.
- **Handoff.** Publish code, sanitized reports, learning curves, and paired results. Keep exports local and verify reload and cached decoding in a fresh process. Recommend the next investment based on measured bottlenecks and behavior.

The [campaign plan](campaign.md) tracks phase budgets and decision gates. The [qualification report](qualification.md) records current evidence.
