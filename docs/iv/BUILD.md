# Building Assembly on the M3 Pro

[Architecture and evidence](ASSEMBLY.md) · [Tensor and time arithmetic](../../scripts/iv_budget.py) · [Last III study](../iii/COMPOSITIONAL.md)

This is a proposed implementation order, with no new compute authority. Test the lowest-cost way the design could fail first. A small model that consistently knows when to answer directly, retrieves a corrected fact and builds one right instruction is more useful than a larger model that writes eight plausible wrong ones.

## Migration ledger

The reference donor is the [qualified revised 40,783 checkpoint](../iii/RETENTION_TRAINING.md), `8e11146d6f1d159a5c7eb3b69e0008fc468084b2467fb4045579d18ea5507d14`. Its exposure was 152,215,552 natural targets. Verify the lineage, tokenizer identity, all weights, all optimizer leaves and cursor against its own frozen source before any import. Keep the old elementary control at the same update separate.

```sh
uv run --frozen python -m scripts.iv_budget
uv run --frozen python -m scripts.iv_budget --inventory
```

The calculation reads the [existing shape contract](../../scripts/confluence/spec.py), [optimizer grouping](../../src/cahokia/iii/config.py) and a checked public timing record. It does not load private tensors. The detailed mode emits the name, disposition and shape of **each** model and optimizer leaf, including archived leaves. All model leaves are FP32. Array notation below places output dimensions first.

| Disposition | Weights | Optimizer leaves | Unique parameters | FP32 model plus optimizer bytes |
| --- | ---: | ---: | ---: | ---: |
| Copy exactly | 119 | 160 | 79,406,272 | 686,274,852 |
| Archive with the donor | 7 | 14 | 561,791 | 6,741,492 |
| Initialize for IV | 95 | 192 | 19,533,215 | 234,398,592 |
| **Proposed IV** | **214** | **352** | **98,939,487** | **920,673,444** |

Preserve the 108 block arrays (66,668,544 scalars), the tied 16,384 × 768 embedding, final norm and feedback vector (768 each), 768 × 19 clock, 768 × 48 bridge and six reader arrays (101,824). Repeating a block does not increase this count. Archive the 704 × 768 writer, all five selector arrays and `blend[2,64]` with their own moments. Keep the old model runnable in its original checkout.

| New group | Exact inventory | Parameters | Dominant cost |
| --- | --- | ---: | --- |
| Interface | Three 512 × 768 input maps, 512 × 32 numbers, 8 × 512 types, 768 × 24 elapsed periods, 8 × 129 distances, 512 carry gains | 1,220,104 | Projecting prompt tokens at each pass |
| Memory | Two layers and output norm as below | 8,130,048 | 36 slots attending over the accessible prompt |
| Binding | 128 × 512 identity, two 128 × 512 predecessor projections, 128 null, 5 × 512 roles | 199,296 | Quadratic in at most 32 literal mentions |
| Comparison | Two 32 × 512 node maps, 32 × 10 differences, 32 biases, 4 × 32 order, 4 offsets, 8 × 6 head bias map | 33,300 | Building numeric pairs once and learning relations at each pass |
| Answer | 512 route and scalar bias, 768 × 512 output, 768 channel gains | 394,497 | Per-token memory read on direct answers |
| Prefix | Seven 512-wide operation rows, one start, eight slot and eight register rows, three 512 × 512 projections | 798,720 | Sequential state updates and gather gradients |
| Decoder | Two independent layers and output norm | 8,130,048 | Short, dependent kernels at up to eight steps |
| Action | 7 × 512 operation, 13 queries and two keys of 64 × 512, two pair maps and six gates of 32 × 512, two 512-wide heads with scalar biases | 627,202 | Up to 9,640 continuation scores per step |

Each layer has eight 512 × 512 matrices for self- and cross-attention, three 512-vector pre-norm gains and three 512 × 1,280 or transposed matrices for the gated feed-forward network. Two layers plus a 512-vector output norm give `2 × (8 × 512² + 3 × 512 + 3 × 512 × 1280) + 512`. No unlisted projection biases, copied output embeddings or per-depth copies. The two stacks account for 16,260,096 new parameters. Width 512 gives eight full 64-channel heads, leaves the 768-wide language path intact and confines the cost to event data. The first memory layer gathers context, the second uses learned relations. The decoder can first resolve history and then attend again with the provisional action context.

### Optimizer and initialization

* Retain all 84 Muon velocities for the 66,650,112 block-matrix scalars. Keep AdamW first and second moments for the tied embedding and 173,248 carried auxiliary scalars. Preserve three original step counters and learning-rate leaves exactly. Keep [the donor's base rates](../../scripts/confluence_next/recipe.py), global norm clip 1.0, original weight decay policies and [AdamW settings](../../src/cahokia/iii/training.py).
* Introduce one event-only auxiliary AdamW group with both moments zero, rate ceiling 0.0005, β = (0.9, 0.95), zero decay and no bias correction. Ramp the new group over the first 128 event updates. Its own step counter starts at zero. Update the retained groups on each application and the fourth group only on events. A global norm covers all active gradients once. Never apply fictitious zero-gradient event steps during language batches. Preserve the original three clocks on import, and log the new fourth clock separately. Test the scheduler at text-to-event transitions.
* Use independent, name-keyed, recorded initialization. Draw projection weights with standard deviation `1/√fan_in` per actual map, embeddings with `1/√512`, set normalization gains to one and biases, distance corrections, periodic projection and direct output gain to zero. Give the carry gain an initial `atanh(0.25)`. Check the zero gain has a live derivative. Expect delayed gradients behind the initially closed direct branch. Start the copied groups from their verified rates. Seal the actual rates, seed and schedule in a future run.
* Verify bitwise equality by name, shape, dtype and bytes for copied tensors, including optimizer slots. Also verify the same next natural input, the copied model's text logits and the forced-return reader using the same frozen prompts before enabling new paths. Expect different call decisions at initialization. Never load a past approval, event cursor or rating as IV authority.

The [49,161 origin](../iii/COMPOSITIONAL_TRAINING.md#three-identities-at-49161) and both longer III.1 and III.2 models are useful alternative donors for compatible tensors. The longer histories buy more language exposure, but entangle that exposure with measured losses of record retention. The III.2 refiner has different dimensions, role indexing and operation semantics from Assembly. Archive it intact, including its moments. Carry its useful prompt-to-literal attention idea into the memory. Do not slice moments into unrelated arrays. The existing endpoint comparison will inform the final donor recommendation. A fresh foundation is expensive and would discard demonstrated language and reader capability. Revisit it only for a verified data or tokenizer failure, an incompatible backbone, or measured failure of an otherwise correct transplant.

## One overlapping curriculum

Propose a first envelope of **32,768 updates**, with three language applications and one event application per four. Each includes 4,096 natural targets or 16 event presentations. This gives 100,663,296 natural targets and 131,072 presentations. Include the first 1,024 updates in those totals once. Preserve the 1:2:1 depth mixture separately for each stream. Rotate the event position within each cycle independently of depth and task. Repeat a 256-event allocation eight times per quarter with new examples. The counts below are in **units of 16 presentations**. Mix complete linked groups across batches. Keep the stated totals after actual tokenization, collision rejection and packing.

| Primary training purpose | Q1 | Q2 | Q3 | Q4 | Presentations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same facts, read or compute, original or revised | 56 | 48 | 40 | 32 | 22,528 |
| Directed actions, renaming and revision | 64 | 56 | 48 | 40 | 26,624 |
| Reductions with and without adjustments | 28 | 40 | 48 | 48 | 20,992 |
| Signed and temporal decisions with varied follow-up | 24 | 32 | 40 | 40 | 17,408 |
| Register trees, repeated reads and changed prefixes | 20 | 24 | 32 | 32 | 13,824 |
| Supplied verified returns, including unavailable status | 32 | 24 | 16 | 16 | 11,264 |
| Plain instructions, realistic records and short Python | 32 | 32 | 32 | 48 | 18,432 |
| **Each allocation** | **256** | **256** | **256** | **256** | **131,072** |

* Begin with many one-step decisions, including all operations, matched retrieval and abstention. Keep every length present throughout. Balance lengths **within reductions**, including seven plus halt and eight with no halt. Expose the same numbers under changed syntax, requested time, role and operation. Change the first write while maintaining a valid continuation. Include expressions that require an earlier nonfinal register. Use the bounded verifier and counterfactual inputs to check dependence.
* Mix plain requests with direct numbers, short answers, missing information and corrections. Teach calls without arithmetic keywords and no-calls with them. Separate the semantic question from display choices. In III.3, [literal count alone](../iii/COMPOSITIONAL_DATA.md#realized-material) predicted 74.81% of the route labels. Balance matched routes exactly within each comparable count, syntax and metadata cell. Report cross-validated shortcut rates for the entire stream, including prompt length, count, last literal, opening and their interactions. Keep one world in one fold. Report exclusions and any unavoidable semantic dependence.
* Freeze test families, not just strings. Use [SCAN](https://arxiv.org/abs/1711.00350) to motivate novel reuse of familiar primitives and [CFQ](https://arxiv.org/abs/1912.09713) to separate the distribution of primitives from their compositions. Partition by scenario, rewrite family, entity lexicon, expression tree and operand group before rendering. Hold out combinations such as a changed right operand in a passive deduction and an elapsed boundary choosing a multiplication. Also hold out complete natural phrasings and identifiers. Ensure each component has separate training witnesses. Score entirely unseen primitives separately. Preserve all III exclusions and protect the final tier.
* Continue the donor's natural stream at verified text count 37,162. Its remaining 792,440,832 labels suffice for this envelope. Recheck exact document matches, fuzzy overlap, repository and author grouping and domain gaps. The [existing mix](../iii/COMPOSITIONAL_DATA.md#natural-work) has only 2% dialogue and 4% records. The largest five Python groups contributed about 12.7% of Python labels in III.3. A clean export can still repeat boilerplate.
* Before a future instruction phase, seek 5–10 million additional rights-cleared targets in short user exchanges, edited records, quantity and time questions, explanations and documented Python tasks. Reserve whole sources and reviewers' prompts. Require provenance, rights, scrubbing, deduplication and a stratified manual audit. Avoid synthetic restatements of evaluation cases. [SmolLM2](https://arxiv.org/abs/2502.02737) motivates staged data curation at a very different scale. No new corpus is assumed available here. If real instruction material is insufficient, reduce the proposed scope before registration and disclose the gap.

### Optimization contract

Keep the language batch objective. For an event update, take a separate active-label mean over all four microbatches for each term. Supply the denominators up front. A term with zero eligible labels contributes zero. The following weights are starting proposals.

| Weight | Loss and eligible labels |
| ---: | --- |
| 1 each | Binary call decision, conditional answer tokens including end-turn, joint action likelihood per emitted write, binary halt decisions at legal positions only |
| 0.25 | Existing occupied-place reader loss on successful supplied or reference returns |
| 0.1 each | Same-entity binary labels, predecessor choice including null, role labels, numeric order, pass-two improvement penalty |
| 0.1 | Additional compatible-prefix action and halt loss, using the same two normalizers on that branch |
| 0.05 | Compatibility classification on the additional branch |

Use teacher-forced verified returns for reading. Mask the call token from text loss and all supplied actions from the gate and writer objectives. Keep the answer branch causal, and pair a wrong generated return only with its own faithful reading target if explicitly used. No policy gradient through the executor. Report clipping frequency, gradient share by group, drift per retained tensor, role gains and losses across passes and unsupported agreement. A lower training objective alone cannot advance the model.

## Feasibility on an 18 GB M3 Pro

Use native MLX and Metal on either power source. The [III.2 reference](../iii/DELIBERATION_TRAINING.md) sustained 3,246 synchronized and 3,168 charged natural targets/s with one event per ten updates. Its mean warm application took 1.18054 seconds for text and 0.73019 seconds for an event. The [thirteenth III.3 block](../figures/iii-compositional-progress.json) measured 3,235 synchronized targets/s. Interruptions and replay increase the cost per unique target. None of these numbers measures Assembly.

For each row multiply those warm seconds by the two assumed stream factors, add three text steps and one event step, then multiply by the overhead factor and 8,192 cycles. The extra overhead represents saves, checks and idle gaps within a ticket. The first 256 cycles cost about 21–36 minutes by this estimate, plus first compilation, custody and independent verification.

| Text factor | Event factor | Overhead factor | Natural targets/s | Training hours |
| ---: | ---: | ---: | ---: | ---: |
| 1.00 | 1.5 | 1.05 | 2,524 | 11.08 |
| 1.05 | 2.5 | 1.10 | 2,015 | 13.88 |
| 1.15 | 4.0 | 1.20 | 1,464 | 19.10 |

For planning, allow another two hours for preparation and native qualification overhead, six for matched assessments and two for interruptions. This would be roughly 21–29 hours of work before any subsequent language or instruction phase. Price the real held-out panels from measured warm and cold request costs before setting a limit. Do not use III's remaining budget.

**Memory.** State plus one FP32 gradient is 1.226 GiB. Relative to III.2, stored state grows by 202,652,352 bytes. Two simultaneous gradient buffers add another 135,101,560 bytes of growth. For four rows and eight writes, an FP32 action grid costs 1.18 MiB. One 35 × 35 × 32 comparison bank across the batch costs 0.60 MiB, one layer's prompt attention scores 0.56 MiB and eight register snapshots 0.50 MiB. Activations for backward, additional prefix decoding, temporary optimizer arrays, graph retention, cache and serialization can dominate. Use 6 GiB as an initial engineering target, investigate above 8 GiB, retain the hard 11 GiB device limit and pressure, swap, battery and thermal protections. Measure active, peak, cache and OS readings separately. No additive estimate certifies the peak.

**Storage.** Five full states for origin, two rolls, incoming serialization and a distinct endpoint would require 4,603,367,220 bytes before headers. Budget 2 GiB more for manifests, examples, logs and evaluations and 2 GiB separate transient room. Seek a new incremental allocation of 9 GiB for this scope, excluding any new corpus. Count physical inode allocation, hard links once, and preserve the 15 GiB physical floor even at peak. Keep III pins, data and journals untouched. Recheck actual available space before an IV proposal.

**Performance path.** Start with the [III stepper](../../src/cahokia/iii/training.py), BF16 matrix work, FP32 normalization, loss and optimizer state. Keep the language path free of memory, decoder and auxiliary optimizer work. The [MLX compilation guide](https://github.com/ml-explore/mlx/blob/v0.32.5/docs/src/usage/compile.rst) describes shape-driven recompilation. Compile fixed shapes by stream, depth and training branch, pad legal axes and pass changing values as arrays. Use explicit state as in the [MLX language example](https://github.com/ml-explore/mlx-examples/blob/main/transformer_lm/main.py). Follow the [lazy evaluation guidance](https://github.com/ml-explore/mlx/blob/v0.32.5/docs/src/usage/lazy_evaluation.rst) and avoid host reads per instruction. Synchronize at real microbatch boundaries to bound retained graphs, and once before the fixed executor. Compare recomputation costs against [MLX LM's trainer](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py) on the same hardware before enabling more checkpointing. Profile prompt projections, pair scores, eight dependent prefix steps and end-to-end cached inference individually. Optimize those measured costs before writing custom kernels.

## Recovery with one durable cursor

1. Keep one owner with the existing two locks. Separate the immutable work manifest, the append-only attempt log and the latest **committed** generation. Record attempted applications and all elapsed charges even between saves. Only a committed generation advances durable exposure.
2. At an optimizer boundary, synchronize and flush the attempt log. Write a unique staging directory on the same filesystem with model, moments, scheduler, random state, cursors, health clock, parent, last included attempt and next-work digests. Flush contents. Independently reopen and compare every stored tensor bit and manifest field with the outgoing state. Rename to an immutable generation. Flush the directory. Publish one atomic head file containing the new and preceding verified generations. Retain the older pair until the new head is durable and verified.
3. After a crash, validate the head and parent link. A staged directory or an orphan without a committed head grants no progress. Quarantine it. An invalid committed head requires investigation and a recorded rollback to the verified prior generation. Restore exact tensor bytes, clocks and next work in a fresh process. Never accept a torn manifest, schedule gap or divergent stored tensor.
4. Mark abandoned attempt ranges and retain original hashes, metrics and charges. Rebuild the deterministic schedule from the durable cursor using the sealed inputs. New attempts have distinct identities. Match work, roles, labels and depths exactly. Compare overlapping numerical summaries and record differences. The abandoned tensor values are unknown. Count each position once in the committed chain. Never choose by score. The same algorithm handles any endpoint.
5. Test live process termination during a step, during serialization and on either side of the head swap. Verify exactly two valid generations after rotation, single ownership, full charged time and uninterrupted committed work order. A power-source transition alone is telemetry. Ask for a managed save before resource exhaustion.

[III.2](../iii/DELIBERATION_TRAINING.md) spent 150.527 seconds on 31 saves, about 4.86 seconds each including verification. An initial 6-second allowance for IV is an assumption. For save time `C` and mean time between unsaved losses `M`, minimize the approximate fractional waste `C/T + T/(2M)`. With independent interruptions the starting interval is `√(2CM)`. At 1, 4, 12 and 24 hours between losses this gives 208, 416, 720 and 1,018 seconds. Start near **420 seconds** at the four-hour planning point. Recompute from measured save cost and interruption risk. Distinguish clean pauses from actual losses. This prospective change leaves III.3's rules intact.

## Build order and decisions

These are proposed tests for the next generation. Freeze exact splits, model identities, counts, comparison margins and timing limits before any IV fit. The only current training comparison is III.3.

1. **Implement the first decision end to end.** Reuse the actual tokenizer, causal backbone, parser, executor and reader. Add occurrence memory, comparison, gate, ordered joint action and legal halt. Wire migration and the two-generation save path. Require complete shape coverage, exact copied bytes and clock restoration. Check full versus cached distributions on every depth and missing-input case. Require identical discrete actions and masks, finite gradients and no change to a pre-call prediction when future targets or returns change. Validate recovery before sustained training.
2. **Complete the shared decoder before the first optimizer step.** Use all eight slots, train against real programs and verify legality for each length. Force different legal prefixes on the same input. Earlier logits must be invariant, later states must follow the chosen prefix, and full and incremental register histories must agree. Exercise constants before overwrite, repeated references, eight real binary writes, implicit termination, explicit halt and overflow. Require zero grammar, mask, cache or executor disagreements on the preflight battery.
3. **Qualify once on the prospective trajectory.** Over the first 1,024 applications, require complete work and tensor restoration, finite group gradients, activity for every intended path, a verified cold restart, all forced-return sanity checks, and no hard resource incidents. Investigate a warm text slowdown over 15% or event cost over 4× the observed III.2 reference before admitting more. Measure complete cycles by depth, including the greedy-prefix branch before it enters training. Reprice remaining time with measured overhead.
4. **Measure the first instruction separately.** Reserve at least 256 new paired worlds, with familiar and novel constructions and direct twins, before training. Require a positive lower paired 95% bound over the strongest frozen III comparator designated in advance on autonomous and supplied-marker **exact first actions** under new wording. Require at least 75% correct complete state cells, false calls ≤1% and recall ≥95% on this new panel. Keep the stricter zero-false-call native gate. Report operation given correct pair, ordered pair given operation, revision and same-address cases. Failure here precludes scaling the architecture on the strength of long-program results.
5. **Require useful composition at the fixed end.** Pair the same input across systems and resample whole scenarios 2,000 times within family. Require positive lower bounds for strict all-input list completion and complete clock transitions on fresh cases versus the predeclared control. Split seven-write halts from eighth writes. Compare forced compatible prefixes with autonomous ones. Improvement confined to forced prefixes identifies a deployment gap. Retain the [native and independent preservation tests](../iii/COMPOSITIONAL_PROTOCOL.md) including pooled and Python BPB within 1%, verified reading and paired latency. Report p50/p95 time to first answer and to termination. Also require no more than 25% p95 regression for direct answers and 2× for calls on fixed prompts. These thresholds are proposed product constraints, not predictions.
6. **Check usefulness directly.** Blind the model labels on a separately reserved set of everyday requests, short continuations and Python completions. Score factual support, correct clarification or abstention, completion, irrelevant calls and syntax on all examples. Never run generated code. Publish category counts and paired errors with no private text. Single-seed intervals describe scenario variation. A donor with different prior exposure is an engineering control and cannot isolate architecture effects.

**Defer** more depth, search, live execution feedback, longer context, parameter expansion beyond the costed design and a foundation restart. Consider verifiable post-training only after the supervised model transfers. Then use provable equivalence and exact termination for positive examples and documented counterexamples for negatives, with explicit language and no-call retention checks. Never reward a lucky final number.
