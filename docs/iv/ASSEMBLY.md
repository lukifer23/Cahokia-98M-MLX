# Cahokia IV — Assembly

**Approved design for a fresh model.** Initialize every learned tensor and optimizer slot independently of earlier models. Use the new IV numerical span contract and BPE. [Implementation, data, costs and recovery](BUILD.md) · [Reproducible tensor inventory](../../scripts/iv_budget.py) · [Last III experiment](../iii/COMPOSITIONAL.md)

Start with the **first instruction**. Require the model to choose a compatible operation and ordered pair of actual addresses from the same facts under changes of wording, revision and display order. Use that same decision as step one of a causal, eight-write decoder. A sequential decoder can condition a later step on what it wrote. It cannot use an earlier step to explain a mistake on the first one.

## What the III.2 writer could see

In [Deliberation.forward](../../scripts/deliberation/model.py) both successors share one learned 768-dimensional state at the call marker. At depths two and three a learned skip connection forms `first + tanh(mix) ⊙ (second − first)` before normalization. A negative coefficient can extrapolate past the first state. A single 704 × 768 projection produces eight rows of 88 scores, each containing eight operations and two 40-way address vectors. The [inherited selector](../../scripts/confluence/model.py) adjusts literal choices. The newer refiner attends to prompt context from each literal and adjusts 16 sets of address scores using the commitment pass. Neither changes an operation. The [decoder](../../src/cahokia/compute/program.py) chooses each field greedily, constrains legal input addresses and stops at the first halt. There is no edge from an emitted decision to the next row of logits.

The rows can coordinate through a shared representation. A parallel writer can in principle plan a whole fixed computation. The missing capability is to adapt the next distribution to the actual selected prefix, including a surprising choice or changed register. The historical measurement required the selected scores at the execution callback. The returned writer field during execution exposes the raw logits. A first-pass probe at depth three also misses the state that committed.

| Published observation | Consequence for the design |
| --- | --- |
| [III.2 independent state](../iii/DELIBERATION_RESULTS.md) gained 239 pairs and lost 57 within the refiner. The final pair count was just 11 above III.1. Addition appeared on 276 of 384 differences. | Keep contextual address refinement. Let operations compete jointly with directed pairs. An improved address-only head cannot fix a wrong opcode. |
| [Subtraction](../iii/DELIBERATION_DIAGNOSTICS.md#rephrasing-subtraction) scored 383/384 in the ordinary form and 0/384 with reversed grammatical roles. Supplying the marker in the latter condition produced the correct first operation 9 times. | Separate routing from interpreting the question. A gate alone has little room to cure this particular error. |
| On 512 [independent lists](../iii/DELIBERATION_RESULTS.md) with supplied markers, 384 programs used an intermediate, 314 propagated every input and 104 matched reference length. Strict proof removed 89 autonomous credits. | Learn when to continue and what prior writes mean. Measure dependence and proof separately from length. |
| On the same III.2 weights the delayed writer gained 18 position pairs and lost 15. In [the depth comparison](../iii/DELIBERATION_DIAGNOSTICS.md) language improved while supported calculation showed no net gain. | Give the early pass a binding objective and the next pass a chance to revise it. Require evidence before paying for adaptive depth. |
| Verified numbers were read correctly on 1,471 of 1,472 Standard requests. The reader reproduced the wrong return on all 491 incorrect independent state calculations. | Preserve the reader, bridge and bounded execution. Test the decision and the returned answer on the same request. |

## One example of the proposed computation

In a new stock record, a bin initially holds 18, a second holds 7 and the first is corrected to 16. The question asks how much the revised lead over the second bin increases if 4 more items arrive in the first. The change alone is 4. A superficially similar request for the **resulting lead** requires the revised difference plus the delivery. A request for the **original lead** must ignore both later numbers. Keep such meaning changes together for evaluation.

For the resulting lead, number addresses in appearance order. The first action could select `sub(2,1)`. The previous contents of register 32 are now replaced. A second action `add(32,3)` can read that new state. Only a halt or the eight-slot bound ends writing. A changed first action must change the decoder input even if the numbers coincide. The example illustrates a legal trace. No model output is implied.

## Implemented data path

```text
user tokens + actual clock inputs
             │
     shared language passes ──────► causal text logits
             │                              ▲
  occurrence and clock memory ──► direct readout
             │                              │
       learned call gate ──────────────── direct
             │ CALL
  marker + memory + previous action + register states
             │                       ▲
       joint action ── write ─────────┘
             │ halt or eight writes
   validate once → bounded WASM → 48 features → bridge and reader → turn end
```

Use a new 16,384-entry byte BPE with reserved controls and atomic digits, tied vocabulary, block order, pass codes and causal cache. Keep the [16 clock inputs](../../src/cahokia/iii/execution.py), their three pass features and the [24 periodic features](../../scripts/deliberation/model.py) in the conditioning path. Keep commitment after pass 1, 2 or 2 at depth 1, 2 or 3 initially. At depth three the next shared pass sees the return. At the shorter depths inject once before the suffix. Separate program steps from recurrent language passes. Use the same tensors for full teacher batches, cached prompts and one-token decoding.

### Occurrences and entity binding

Use 512-wide slots, 8 heads of 64 and two memory layers. Each layer has pre-normalized self-attention over slots, cross-attention into the prompt, then a gated feed-forward block with hidden width 1,280. Use SwiGLU, residual addition and an output RMS norm. The two layers have independent weights. Reuse the stack across passes. Its full input is the known user segment, ending at the assistant boundary. Mask shorter examples and all other segments. No slot sees an answer token, marker choice, future clock or payload.

* Align the IV integer and currency spans in original Unicode text with the production token offsets. Use boundaries for indexing only. Keep equal values at different occurrences and allow multiple reads of one occurrence. An unsupported grammar has no valid numeric spans. The text path still works. An attempted call on that input is unavailable. Preserve the actual attempted call in scoring.
* For each pass project the prompt activations and original token embeddings separately to 512 and add. Start each of up to 32 literal slots at the last token of its span with its number vector, type and a fixed positional code. Cross-attention adds an eight-head relative bias indexed by signed distance to the literal, clipped at ±64. Include three clock slots and a readout initialized from the prompt decision state. There are 36 slots including padding. The eight type rows are readout, literal and present or absent for each clock. Text attention for nonliteral nodes uses no distance bias.
* From first-layer literal states predict same-entity affinity via a shared 128-wide key and symmetric dot products. Predict the preceding assignment with two 128-wide projections, a learned null and a mask over earlier occurrences. Predict five independent roles per applicable span, covering original value, current value, requested direct source and left or right source of the first instruction. Both version labels may be true on an untouched entity. Both operand labels can point to one occurrence. Mask unobservable or ambiguous labels and marginalize commutative order. Entity identities from construction supervise losses only.
* Bias the next self-attention with a learned projection of the identity, predecessor and four comparison probabilities. Each head learns its own six coefficients. Fill inapplicable channels with zero. This retains the old and new occurrences simultaneously. No hand-built name matching, last-occurrence rule or entity index enters inference.

[Recurrent Entity Networks](https://arxiv.org/abs/1612.03969) associate updates with persistent keyed states. [Relational recurrent networks](https://arxiv.org/abs/1806.01822) let memory slots interact. [Emergent Symbols through Binding](https://arxiv.org/abs/2012.14601) separates content and binding in visual reasoning. Here a value's address is permanent for one request, and its relation to other mentions is learned. [Pointer Networks](https://arxiv.org/abs/1506.03134) motivate indexing the variable input. The main cost is cross-attention over prompt length. Cache the projected prompt once per pass. Cap and test the first implementation at the existing 128-token event length before attempting longer structured contexts.

### Numbers and time

Initialize the base clock projection from scratch and set the 24 periodic columns at zero in a separate matrix. The extra memories represent elapsed seconds, Unix UTC seconds and UTC seconds within the day. Take values from the actual [clock](../../src/cahokia/data/events.py) before casting, clipping or applying logarithms. Split integer magnitudes into four base-256 bytes on the host. Supply normalized bytes, sign, zero, log magnitude, fractional magnitude and 12 sine/cosine pairs with periods `4 × 2^k` seconds or integer units, `k = 0…11`. This gives 32 features. Normalize bytes by 255 and the logarithm by `log(2^32)`. For missing values suppress the features and learn the distinct missing type. Explicitly reject nonfinite clocks. Mark values outside the four-byte magnitude range unavailable to the comparison path and log this separately from missing input. Keep support for all signed 32-bit literals.

For all pairs of present numeric nodes, form signed differences in host double precision before device conversion. Provide `tanh(Δ/s)` and `exp(−|Δ|/s)` at four scales `1, 60, 3600, 86400` plus both availability bits. Set the first eight features to zero for an absent member. The host computes the same continuous features for every pair. It has no access to the requested comparison, units, threshold identity or branch. A 32-wide GELU network adds separate left, right and difference projections and predicts less, equal, greater or unavailable. Mark relevant pairs in the **loss mask only**. Never expose the gold pair or its class to the forward pass. Supervise ordered same-unit comparisons and complementary predicates, switch both branches and hold unrelated clocks fixed. Keep equality exact in the declared source units. Test ±1 s at large epoch values, fractions where inputs support them, both signs, unrelated clocks and independently missing channels. No host comparison selects the result. Clocks do not become new WASM addresses.

[Neural Status Registers](https://arxiv.org/abs/2004.07085) motivate smooth information about the sign and closeness of a difference. [Numerical feature embeddings](https://arxiv.org/abs/2203.05556) motivate periodic bases. Neither study establishes language-conditioned comparison on this device. Distinguish source selection, relation classification, predicate interpretation, branch choice and the downstream instruction. Correct time availability can coexist with failure on every transition.

### Routing and direct answers

The [III objective](../../src/cahokia/iii/objectives.py) logs routing loss within assistant-token likelihood. In IV let `r` be one affine logit of the final pre-call memory readout. At the decision token define `P(CALL) = sigmoid(r)`. Multiply the conditional non-call text distribution by `1 − P(CALL)`. Use binary cross-entropy once for the route and ordinary conditional text loss for direct output. Mask later calls and exclude supplied markers from route supervision. Keep possible choices identical in full batches and cached decoding. For assistant requests without a number train the direct route too. Plain corpus continuation bypasses the event modules.

For direct generation, query the memory at each assistant token using the shared query projection. Add a learned 512-to-768 projection of the attended vector with a zero-initialized channel gain before the tied vocabulary projection. Keep this path out of the return reader. Cache prompt memory throughout generation. Give the first token exactly the same available information as the gate.

Use [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) on a disjoint calibration set and freeze both temperature and decision threshold before evaluation. Select the threshold for maximum required-call recall subject to the prespecified false-call ceiling, breaking ties toward fewer calls. Report reliability bins, Brier score, precision, recall, false calls by family and the risk at the default 0.5 threshold. Report failure if calibration can meet the false-call limit only by missing the recall floor. Measure autonomous and supplied-marker results on identical prompts.

### Instruction state and execution

After an actual or supplied marker, add its pre-injection query projection to the readout. Decode with a second two-layer stack of the same widths. Self-attention is causal over the shifted action history. Cross-attention sees the prompt memory plus the eight register states **as they stood before this step**. Use the same weights at all eight positions. Retain per-layer keys and values for incremental inference. No output token or externally supplied result enters the program.

1. Initialize registers 32–39 from the shared numeric embedding of `0, 1, −1, 2, 10, 60, 100, 3600` and distinct learned register rows. All eight are legal immediately. At position `t = 0…7` read earlier writes and the unmodified remaining constants. Mask literal indices beyond the actual count. Do not infer that a reference to an unwritten register is invalid.
2. Add a learned slot embedding and the preceding action vector to the question state. Use a learned start vector at zero. At later steps construct the preceding vector from the **selected** operation embedding, two different projections of the selected pre-write representations, GELU and a learned output projection. Add fixed address encodings to the selected representations. Omit the right contribution for LOAD. Write this vector plus the destination's register embedding into `32+t` only after reading both inputs. This models the expression, without feeding back a computed or gold integer.
3. Decide halt versus continue with a binary logit when at least one instruction exists. If continuing choose one complete instruction. Halt is illegal at step zero. At position seven, either stop after seven writes or predict all fields of write eight and finish implicitly. Freeze completed rows in a batch, mask later losses and never request a ninth prediction.
4. Transfer the complete selected tape once. Pass only the selected instructions and parsed inputs to the existing [validator and WASM engine](../../src/cahokia/compute/program.py). Keep fuel 128, the fixed no-import module, i32 checks after every write and independent execution verification. A bad call keeps its status. Never replace a failed prediction with a reference. Use the [decimal payload](../../src/cahokia/compute/decimal.py), return bridge and numerical reader unchanged. No generated program bytes or Python execute.

[Neural Programmer-Interpreters](https://arxiv.org/abs/1511.06279) use trace supervision and a recurrent controller. [RobustFill](https://arxiv.org/abs/1703.07469) studies explicit program synthesis alongside direct output prediction. In [FinQA](https://aclanthology.org/2021.emnlp-main.300.pdf) the [generator](https://github.com/czyssrs/FinQA/blob/main/code/generator/Model_new.py) attends to decoding history. [CrossBeam](https://arxiv.org/abs/2203.10452) updates [argument selection state](https://github.com/google-research/crossbeam/blob/main/crossbeam/model/op_arg.py) using chosen embeddings inside a search. Borrow the explicit trace and prefix dependence. Defer search, recursive calls and live partial execution. The cap is eight learned decisions and one bounded dispatch.

### Joint operation, operands and direction

[Jie, Li and Lu](https://arxiv.org/abs/2203.10316) score relations between quantities and build new quantities. Their [implementation](https://github.com/allanj/Deductive-MWP/blob/main/src/model/universal_model.py) enumerates pairs with replacement, masks absent variables and combines label, variable and stopping scores. Here use **ordered** addresses and factor the pair interaction to avoid materializing a hidden vector per triple.

For decoder state `h` and current address vectors `z`, form a scalar logit `u_o(h)`, 64-dimensional opcode-specific left and right queries, two shared address keys, two 32-dimensional pair projections `U,V` and one 32-dimensional gate per binary opcode. The score for a complete binary action is

```text
u_o(h) + qL_o(h)·kL(z_a)/8 + qR_o(h)·kR(z_b)/8
       + [U(z_a) ⊙ tanh(g_o(h))]·V(z_b)/√32
```

[The joint decoder](../../src/cahokia/iv/decoder.py) subtracts `log(m)` from each unary score and `2 log(m)` from each binary score, where `m` counts occupied literals plus eight registers. With zero evidence the seven operations have equal marginal mass at every occupancy. Greedy tuple selection can still favor an individual unary action. Report operation probabilities and actual selected operations by literal count.

Use a single conditional softmax over all legal continuations. LOAD contributes only its operation and left term and emits the engine's canonical right address 32. The maximum is `6 × 40² + 40 = 9,640` logits, with halt separate. Repeated addresses are legal. For training sum probability on a proven commutative swap when distinct. Use exact order for subtraction and comparison. Never identify two addresses just because they currently hold the same value. Use log-sum-exp in FP32. At inference greedily choose halt at probability ≥0.5 where legal, otherwise take the best legal tuple with fixed tie order. The joint normalization lets strong address evidence change the winning operation.

### Learning the prefix and the second pass

The teacher can compute register history with eight shifted vector updates before the batched causal decoder because each write uses only the operation and prior address representations. Compute the attention over registers with a per-step mask or a per-step small bank. Never provide the final register bank at every position. For deployment unroll on device, keeping selected indices discrete and gradients away from argmax. A full batch with a supplied prefix and an incremental decode forced to that same prefix must produce matching distributions.

Exposure to predictions matters when actions change the next input. [Scheduled sampling](https://arxiv.org/abs/1506.03099) and [dataset aggregation](https://arxiv.org/abs/1011.0686) address this training mismatch in different ways. A gold suffix can be wrong after a bad write. After the first curriculum quarter, add a detached greedy prefix on one in four event batches. Retain the supervised branch. On the extra branch teach the next action only while the prefix is reference-compatible, including local proven argument swaps. For live steps after the first write train one auxiliary logit to predict compatibility of the observed prefix. Take gradients through the decoder and its input embeddings with the emitted indices held fixed. A divergent prefix gets no forced suffix or fabricated return. Mask after a stop, including a premature stop. This narrow compatibility target can reject valid alternative structures. Keep it out of decoding and score valid alternatives by [structural proof](../iii/PROGRAM_AUDIT.md).

For pass two, add a per-channel bounded residual `tanh(carry) ⊙ M₁` to freshly seeded slots before the shared memory stack. Train the first pass to resolve identity, chronology and numeric relations. Train both passes to identify requested roles. The commitment memory supplies the final route and action losses. Allow gradients through the carry. Use a paired improvement loss on the gold role distributions of changed records, `max(0, NLL₂ − stop_gradient(NLL₁))`. This provides a cost for damaging a correct binding. There is no second execution. Test by removing the carry, swapping equal-valued mentions and comparing unchanged-depth first-pass commitment with the default at fixed weights. Report gains and damage, including direct answers. Conflating additional language depth with extra time before the call would hide the reader's contribution.

[Universal Transformers](https://arxiv.org/abs/1807.03819) and [recurrent-depth language modeling](https://arxiv.org/abs/2502.05171) motivate shared transformations. [Adaptive Computation Time](https://arxiv.org/abs/1603.08983) adds learned stopping. Defer adaptive language depth until a fixed extra pass helps on held-out bindings per unit of latency. Instruction halt is required from day one.
