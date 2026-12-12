# Cahokia II · A recurrent language model that can run a program between passes

**Training began December 11, 2026.** The [managed worker](../src/cahokia/training/ii.py) runs the [full architecture](../src/cahokia/model/ii.py) from a new initialization. The original run remains frozen. [Source review](research-sources.md) · [Component attribution](research-report.md#cahokia-ii-methods-and-attribution) · [Measured opening](research-report.md#cahokia-ii-opening-evidence).

The implemented stages are the opening curriculum, broad training, clock-conditioned event supervision, cached generation, program execution, periodic language and development evaluation, and full-state recovery. Context extension, post-training and deployment results remain future work. The description below distinguishes targets from demonstrated capabilities.

## What we want to find out

Can one small, recurrent model select the right records, write a short program, execute it between passes and use the result in a correct answer on a consumer laptop? A perfect calculator cannot fix selection of an expired record. A fluent answer can hide a wrong program. Score each step separately and report correct answers per charged second.

**One build.** One seed, one model, one training trajectory, one edge packing policy. Every sequence operator, clock, writer and reader belongs to the same decoder. Measure actual training checkpoints and the final deployment artifact. No pilot models, random restarts for selection, ablation runs, teacher models, shadow checkpoints or parallel training branches. This supports a system result. It cannot establish the causal contribution of any component.

## Why start again

| Observed in Cahokia I | Consequence for the design |
| --- | --- |
| At 371,376,128 durable targets (3.81 per parameter), Standard scored 1.42620 bits per byte. The second pass helped 70 of 72 documents. The third helped eight. | Preserve a shared middle pair. Give later passes the original input, a learned message and a distinct job. Test serial tasks by number of required steps. |
| The [four-checkpoint mean](research-report.md#sensitivity-to-checkpoint-choice) reached 1.30833 BPB. Lookup with filler improved from 10 to 23 strict pairs out of 32, while Python binding fell from 10 to three. | Report the real endpoint and its preceding learning curve. Score behavior independently. Preserve optimizer continuity. |
| [Two panels](figures/development-90668.csv), two checkpoints and three depths produced zero parseable outputs across 1,152 correlated generations. Even without JSON, interim Standard solved 27/32 copying pairs, 5/32 nearby lookup, 0/32 conditionals and 1/16 addition. | Begin with verifiable intermediate supervision. Probe selection, execution, evidence and generation separately. Keep no-tool tasks. |
| Python worsened on 60/64 repositories. Python's [last 20 updates](figures/checkpoint-mix.csv) differed in share from 50.33% to 3.43% between pins. | Log the preceding 20 and 100 updates. Compare matched windows. Preserve document order within the reference stream. |

The base model had received no common instruction tuning. Its failures leave the value of supervised adaptation unresolved. Starting again buys an opportunity to study a new interface and curriculum. The 33.28 broad hours already spent stay charged to the campaign. A comparison with the first lineage cannot identify an architectural effect because training data, supervision and initialization change together.

## Implemented model

The instantiated decoder has **97,536,768** trainable parameters. Keeping width and the overall count preserves most measured projection shapes and a known storage reference while introducing the new mechanisms. The largest model that fits at inference may leave too little room for backward or too few updates for learning. Use the original 16,384-token byte BPE, tied input and output, width 768, BF16 computation with FP32 master parameters and full gradients through all applications of the shared pair. The recorded seed is 20261211. Preserve the old schema, weights, optimizer and loader intact. A different architecture needs a distinct manifest, run ID, optimizer inventory, evaluation identity and export schema.

```text
tokens → C S C G S → [ D G ] × passes   → S C G C G → tied scores
            anchor       ↑
                   clock + prior message + verified result at the call position
```

- **C** is a gated causal short convolution. Keep the original four bias-free projection sizes. Multiply two 192-channel projections, apply a four-tap causal depthwise filter, repeat the result across four groups, multiply by the 768-channel query projection and apply the output projection. Initialize the filter as an identity and check product RMS. This narrower variant needs a small history buffer. Liquid's wider seven-tap operator is a different design.
- **D** is a gated delta memory across tokens, paired with global attention inside the depth loop. This gives the model a place to revise a binding and a way to consult the underlying record again.
- **S** is gated grouped-query attention over the current and preceding 255 positions. **G** has the full causal history. Both keep 12 query and three KV heads of width 64, QK normalization and the original head gates. Use full RoPE locally and rotate only the highest-frequency half of each global head, retaining their frequency indices at base 100,000. S uses a bounded ring during decode. A dense training mask alone offers no assurance of lower cost.
- Use separate KV rings, convolution tails or delta states at each invocation. Reset at independent example boundaries. The document-start token increments the attention and convolution segment and resets the delta state. Procedural rows are independent. Keep absolute RoPE offsets across ring wrap. Require full-prefix, irregular chunk and single-token agreement through wrap, tool calls and time changes. Lock depth per request. Changing depth requires replay of the prefix.

**Depth.** The one parameter tree supports one, two and three invocations of the pair. Train all three within that trajectory. Two passes are the reporting default. The first can write a program, the second can interpret its result, and the third can reconcile it with the original record. These roles are hypotheses. Further passes would require cache and stability evidence. The invocation count belongs to a request, never to a second set of weights.

**A message between passes.** Let `a` be the stem output, `P` the pair and `c_j` a projected clock vector. Compute `h1 = P(a + c1)`. At an authorized call position compute a verified vector `r` from h1. Elsewhere r is zero. For j > 1 use

```text
m = RMSNorm_without_scale(h_previous - a)
h_j = P(a + c_j + tanh(g) * m + r)
```

Use epsilon 1e−5 and a shared vector g initialized to zero. Apply r once per pass input at the same position. For Fast feed h1 + r to the suffix, otherwise feed the final pair output. This gives Fast access to the same result. Start clock and result projections with small nonzero variance. Record relative RMS, gate movement, gradient by invocation, change direction, correct-to-wrong transitions and the norm of each pass's departure from a. A closed gate initially blocks the path from the last language loss through the earlier message. Monitor whether it opens and whether earlier invocations receive gradients, including direct program supervision. Track whether the output uses a computed value and whether later decisions remain correct as the number of required operations grows.

### Parameter and state accounting

| Distinct trainable tensors | Scalars |
| --- | ---: |
| Tied vocabulary | 12,582,912 |
| Ten outer blocks, projections and SwiGLU width 2,432 | 70,778,880 |
| Two shared blocks, projections and SwiGLU width 2,304 | 13,565,952 |
| Twelve mixer gates or filters, twelve FFN norms and final scale | 19,200 |
| Program writer, 768 × 704 | 540,672 |
| Result projection, 48 × 768 | 36,864 |
| Clock projection, 15 × 768 | 11,520 |
| Message gain, 768 | 768 |
| **Total** | **97,536,768** |

Each mixer has two 768-square matrices and two 768 × 192 projections. Four taps × 192 channels replace a 64 × 12 gate in C. The shared FFN reduction releases exactly 589,824 scalars. All new maps are bias-free. Count parameters once by object and track gradient coverage for each trainable tensor on real training examples. No padding parameters.

Run `python3 scripts/check-design.py` for the arithmetic. At batch one and 8,192 tokens the **estimated** persistent sequence state is 24.75 / 30.94 / 37.13 MiB at Fast / Standard / Deep. Standard holds five global caches, three local rings, two delta states and four convolution tails. The [current all-global decoder](architecture.md) needs 84 MiB at Standard. These are capacities excluding working memory, activations, allocation granularity, clock records and tool state. Even the projected 53 MiB saving is small on an 18 GiB Mac. The case for hybrid mixing rests on speed and accuracy.

### Memory inside the shared pair

Use a **Gated DeltaNet-inspired** causal associative memory in block six. Keep the projection shapes. Broadcast grouped K and V across query heads, L2-normalize q and k, omit RoPE there, and replace 64 × 12 gate weights by two 32 × 12 maps on disjoint input slices. Let beta be a sigmoid write strength and alpha a sigmoid retention with fixed offsets for initial half-lives of 16, 64 and 256 tokens across heads. For column vectors, maintain one FP32 matrix per head and invocation.

```text
B = alpha * previous_state
state = B + beta * (v - B k) kᵀ
output = state q
```

This variant has grouped projections and no extra convolution. It differs from the published model. Its 12 × 64 × 64 FP32 state occupies **exactly the same 192 KiB** as the S ring at BF16. Monitor overwrite errors, long-distance recall, state-norm tails and the native MLX backward cost during real training. An inference-only kernel cannot train this layer. The differentiable path is required in the full build.

## A program inside the loop

1. Permit one generated `<|tool_call|>` marker in an assistant turn. Use the tied vocabulary to decide whether to emit it. User-supplied text, prompts containing the delimiter, training document text and results cannot authorize execution. On the marker's forward pass, gather only h1 at that position. The marker is visible. The selected program and binary result need no additional generated tokens.
2. Enumerate at most 32 signed 32-bit literal spans from the authorized input up to that position in reading order. Reject ambiguous, out-of-range or excess inputs. Do no relevance filtering in the host. Reserve eight addresses for registers initialized to public constants 0, 1, −1, 2, 10, 60, 100 and 3,600. Instruction i reads before it writes register i. A read of an unwritten register sees only its initial constant. All 40 addresses can therefore be used even in the first instruction when 32 literals are present. The writer outputs eight groups of 88 logits, each selecting one of eight operations and two of 40 addresses. Mask absent spans. Future results are never available. The operations are HALT, LOAD, ADD, SUB, MUL, CMP, MIN and MAX. LOAD uses one operand. CMP returns the comparison sign. Stop at HALT or slot eight and return the last completed register. An empty program is invalid.
3. The host validates the whole straight-line program, then dispatches each arithmetic instruction to a fixed, hashed, import-free WASM module. Require checked widening to signed 64-bit intermediates and signed 32-bit register outputs. Preserve zero WASI, network, filesystem, linear memory, tables and dynamic code. Use one Wasmtime store with 128 fuel per program and at most eight dispatches. Independently recompute every register in host integers. Reject overflow, traps and invalid calls, and abort on verifier disagreement. The [instruction module](../src/cahokia/compute/program.wat) and [host verifier](../src/cahokia/compute/program.py) are separate from the original arithmetic runtime. General execution of generated WASM is outside this experiment.
4. Project a 48-vector of ordered two's-complement bits (32, least significant first), last operation (8), status (4, success/invalid/overflow/unavailable) and unsigned executed length (4 bits). Clear value bits on failure. Inject at that one causal position. Later tokens can attend to the result. Keep the program and consumed time in the private trace. The [first lineage](exact-computation.md) left result tokens visible. This design supplies the result only through the position-specific vector.
5. The Wasmtime call introduces a host synchronization between MLX graphs. Execution has no gradient. Supervise marker selection, opcodes and valid pointers explicitly. Start with independently verified training labels, then interleave model-selected programs. Record the source of every program. Train answer tokens only with the appropriate condition, including recovery and abstention for bad calls. Execute the real module for program examples and check the returned registers against the independent verifier. For predicted calls, recompute with the sampled program held fixed if needed for backward. Charge both passes. Use the same execution semantics for training and inference. Ordinary text batches avoid this synchronization.

Log the emitted marker, actual register trace, selected source spans, verification status, predicted answer and total cost privately. Count exact final answers even when the chosen program differs from the canonical trace. Report semantically valid alternative programs separately. An unseen computation that happens to return the right number once is weak evidence of program correctness.

## A clock with explicit semantics

Use 15 inputs per event. Three encode the pass through log1p of the zero-based pass index, its sine and its cosine. One indicates UTC availability and four encode sine and cosine of UTC day and week phase. One indicates elapsed-time availability and two carry log-scaled and clipped elapsed seconds. Four encode sine and cosine of the request-local event number at periods 16 and 256. Use `log1p(min(seconds,86400))/log1p(86400)` and `min(seconds,3600)/3600`. Zero absent channels. Pass numbers and event order remain available offline. These periodic features cannot uniquely identify calendar dates. Exact dated arithmetic needs explicit timestamps.

The host snapshots UTC and monotonic elapsed time at the start of each external event, before processing any tokens in it. Freeze across chunks and passes. Start elapsed time at the first event and reset at session end. Replay recorded values verbatim. Never infer age from future completion time, batch duration, token count or GPU speed. Wall-clock corrections cannot affect elapsed time. Treat missing or discontinuous timing as unavailable. No background clock process or persistent cross-session memory is required.

Use naturally timestamped or procedurally generated events with competing values, superseding edits, validity intervals, multiple units and distractors. Evaluate expiry errors, valid-record selection, near-boundary errors, out-of-order events, correctly declined calls and missing-time abstentions. Hold out interval and template families. A successful answer does not prove the model used the clock.

## Planned edge deployment format

The [earlier export probe](export.md#packed-mlx-inference) verified an MLX path at update 1,157. Four-bit weights fell from 186.0 to 52.4 MiB. Eight of nine answers changed and both formats scored zero exact. A smaller file alone cannot establish utility.

Use **one mixed-precision representation** of the final trained parameters. The ten surrounding blocks use signed blockwise Hadamard rotations and ternary matrix weights in two-bit storage. The repeated pair and tied vocabulary use four-bit affine groups to limit repeated rounding and preserve a single tied table. Keep gates, filters, norms, writer, clock, return and message tensors in BF16. Use full master precision for recovery. There is no independently trained quantized model.

For column x and fixed orthogonal signed block Hadamard R, transform x to Rx and W to WRᵀ before rounding. Use width 128, which divides all targeted matrix inputs. Fit one nonnegative scale per group of 128 rotated weights by minimizing squared error over ternary codes. Map −1, 0 and +1 to unsigned codes 0, 1 and 2, with offset equal to minus the scale. Reserve code 3 as invalid. Use explicit packing because generic four-level affine rounding cannot enforce this convention. Record rotation seeds, row layouts and checksums. Keep all rotations local to the relevant linear maps to preserve residual, gate and embedding semantics. This is a proposed encoding inspired by Prism, with no claim to reproduce its optimization process.

The [arithmetic](../scripts/check-design.py) gives **34.173 MiB** of projected payload, versus 186.037 MiB for the BF16 parameter tree. Count BF16 scale and offset per 128 outer weights and per 64 four-bit weights. This excludes signs, padding, headers, tokenizer, runtime and cache. The 8K Standard sequence state alone is another 30.94 MiB. Record real file bytes, active and peak memory, call accuracy, latency, first token, throughput and correctness on the actual shipped format. Publish failure if the prescribed pack loses required functionality. No inference speed or quality result is available yet.

## Training protocol and later stages

1. **Preserve provenance.** Reuse the [24 immutable parts](data.md#billion-id-expansion-on-december-11) and tokenizer in place. The new run starts at its own recorded origin in that corpus. The archived run's cursor never changes. Reverify digests, license metadata, source revisions, split assignments, exact and near duplicates and repository separation. The billion-ID inventory includes 821,193 documents from FineWeb-Edu, Wikipedia and license-filtered Python. The earlier Python screen found 38/301 files failed Python 3.12 parsing. Keep the measured stream intact and report parse failures and repeated lines by source.
2. **Teach the interface early.** The opening curriculum repeated the first 16 training events at Standard until token and field decisions matched. Those updates and moments persist. Follow with 19 original broad updates and one procedural update per 20, placed by a recorded permutation. This is a starting sampling choice, not a token-share guarantee. Preserve the 70/20/10 target recipe inside the natural stream. Give each stream its own cursor, depth counter and token accounting. Generate binding, temporal validity, short algorithms, chained lookup, comparisons, arithmetic and abstention examples with independently verified traces. Split by task generator, program shape, scenario seed and template family before sampling. Preserve sealed tasks. Do not put relevance flags, future facts or expected answers into operand addresses.
3. **Train one trajectory.** Use every mixer from the first update. Shuffle depth 1/2/3 in a 1:2:1 ratio separately within each stream so procedural updates cannot lock to one depth. Normalize ordinary cross-entropy by shifted targets. The event objective adds the separately normalized assistant and program terms. The worker logs their sum and both denominators. Autonomous call counts come from development generation. Give mean assistant loss and mean trace loss equal initial weight on procedural examples. Alternate canonical and writer-selected returns on successive event updates with a supplied marker. The latter pass uses a truncated visible prefix and the real executor. Mark the provenance of every result. Avoid scoring supervised answers as autonomous successes.
4. **Optimize and observe.** Retain the [hybrid optimizer](../src/cahokia/optim/__init__.py) with three-step Muon on the 84 dense block projections, AdamW on tied embeddings and a separate non-decayed AdamW group on gates, filters, norms and new interface tensors. Persist parameter names, shapes, schedule, moments and stream counters. Monitor scale, gate movement, gradient clipping, matrix update angles and update-to-weight ratios by source, depth and operator. Use fresh-process recovery of the actual lineage and compare the outgoing and restored receipts before accepting new progress.
5. **Extend context.** Progress from 1K through 2K and 4K to 8K and optionally [12K and 16K](long-context.md), tracking within-document exposure, backward memory, distant retrieval, short-context retention and source composition. The [inventory](long-context.md#inventory-after-part-23) gives 13,250 nonoverlapping 8K windows across 9,783 assigned documents. Python supplies 21.7% of available 8K targets. Recompute overlap at the new cursor. Position support or prefill alone cannot establish useful context.
6. **Post-train in sequence.** Continue the same model on diverse instruction and code tasks, with assistant-only token masks, structured answers and verifiable programs. Retain ordinary language exposure and score retention. Reward updates are conditional on observed within-problem outcome variation, trustworthy independent verification and adequate remaining resources. Without variation, continue supervised learning. This plan has no second supervised branch and supports no claim that reward learning is superior.

## Compute and evidence

There is no new fixed duration or automatic finish line. [Shutdown accounting](progress.md#first-lineage-frozen) leaves 133.03 active hours in the original ledger. The original 86-hour broad envelope has 52.717 hours unused. Preserve the remaining phase allocations for context, post-training, evaluation, export and recovery. Charge all work, including failures. A new ledger or extension beyond the existing campaign would require a new resource decision. The supervisor distinguishes lineage review time from combined broad charges. The original 48-hour review was never reached.

At the previous 3,099 charged targets/s the remaining broad envelope would yield 588.13M targets (6.030 per parameter). At 85% of that speed it yields 499.91M (5.125 per parameter). These are sensitivity calculations. Actual masks, recurrent state, depth, host synchronization and checkpoint costs will change the rates. Report unique exposure, repeated positions and attempted, applied and durable targets separately. The available 1,000,005,632 targets leave adequate source coverage in both cases. Never add the old model's exposure to the new model's.

**Engineering risk.** The most serious memory risk is the training graph for D. Saving every intermediate 192 KiB state for 8,192 steps costs 1,536 MiB per invocation and sequence, or 3 GiB for two passes before gradients and all other layers. The [implemented scan](../src/cahokia/model/delta.py) solves all writes within 32-token chunks in parallel and carries 256 incoming matrices (48 MiB per invocation at 8K), plus local operators and backward workspaces. These are storage calculations, with no measured kernel speedup. Record actual allocation and step time. Do not infer hardware fit from the packed file.

**Evaluation on actual checkpoints.** Record the first durable update, periodic observations and phase transitions with model, optimizer, data, evaluator and environment digests. Freeze scoring rules before starting. Report BPB per original byte, perplexity, mixture NLL, equal-domain loss, source curves, independent Python repository scores, fixed continuations, repetition and termination. Keep the 12- and 72-document historical panels and v2 edit protocol as development evidence. Use the 24 scenarios as independent units for edit uncertainty. Include free generation, teacher-forced likelihood, structured validity, evidence, decisions, selected operands, trace correctness, verified execution, timing errors, hop count and final exact answers. Count failures in denominators. Record end-to-end correct answers per second including extraction, synchronization, tool execution, prefill and all decoding. Report estimated uncertainty by resampling independent scenarios or repositories, keeping related observations together. Repeated checkpoints are dependent.

**Paper and model card.** Append to the [same manuscript](research-report.md) with the prespecified system question, complete architecture, actual token and time ledger, learning curves, task results by difficulty, compute and storage costs, failures and single-run limitations. Keep the [existing model card](../MODEL_CARD.md) scoped to the first lineage. Publish a distinct section for the trained successor with actual source digests, depth exposure, supported context, clock semantics, execution privileges, packed format, device measurements, failure modes and intended use. Use the sealed panel once on the selected deployment artifact. Keep answers, raw traces, data and weights private. A single integrated build cannot establish that a particular mixer, clock, quantizer or optimizer caused a gain.

**Operational preconditions.** The [supervisor](../src/cahokia/runtime/supervisor.py) uses the same ledger and exclusive compute lock as the archived run. Keep the old run read-only. Require the exclusive lock and a new power, swap-trend, thermal and physical-space check. The physical storage cap is now 25 GiB. Two rolling generations and the 2 GiB temporary checkpoint allowance remain mandatory. Remeasure new optimizer files and hard-link retention before every pin or export. Maintain the 15 GiB system reserve. If a save cannot fit, stop before admitting the work. No prior generation is disposable merely because a new run has started.
