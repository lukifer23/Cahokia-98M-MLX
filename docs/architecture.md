# Recurrent decoder

## Cahokia IV

[Assembly](iv/ASSEMBLY.md#implemented-data-path) starts fresh with 98,939,487 parameters. Its 768-wide recurrent backbone runs independently on natural text. Structured turns add two layers of learned memory over distinct number mentions, explicit clocks and a query. The [gate and direct path](../src/cahokia/iv/memory.py) share this memory. A call commits on pass one at depth one, or pass two at depths two and three. The [sequential decoder](../src/cahokia/iv/decoder.py) conditions each new write on previously selected instructions and register representations.

[Tensor inventory](../src/cahokia/iv/spec.py) · [Execution](exact-computation.md#cahokia-iv) · [Qualification](iv/BUILD.md#native-qualification). All designs below are historical.

## Cahokia III.3

[Compositional Generalization](iii/COMPOSITIONAL.md) restores the 82,051,792-parameter [Deliberation model](../scripts/deliberation/model.py). The comparison changes supervised examples and instruction labels. It adds no parameter, clock, register or inference rule.

![Direct and computational paths and the point of commitment at each depth](figures/iii-compositional-inference.svg)

The [recurrent language model](../src/cahokia/iii/model.py) supplies the next-token distribution. It can reply directly or choose the call marker. A call uses the cached causal prefix and a learned writer. At depths one, two and three the writer commits at passes one, two and two respectively. The original selector and the learned refiner adjust scores for literal addresses. The refiner leaves the opcode and register logits intact. A wrong operation can therefore survive correct address selection. Both the first and commitment passes are observed separately in the [revised-record probe](../scripts/compositional/observe.py).

The [bounded execution path](exact-computation.md#cahokia-iii3) returns numerical features to the network. The reader must generate a faithful answer and stop. A correct reference program can supervise learning or isolate reading in a diagnostic. Only the chosen program from the actual autonomous request establishes what the model computed. Elapsed-time conditioning keeps the existing multiscale projection and availability mask. Distinguishable elapsed representations alone do not establish that a learned threshold comparison succeeds.

See the [protocol](iii/COMPOSITIONAL_PROTOCOL.md), [teacher interface](iii/COMPOSITIONAL_DATA.md) and [checkpoint identities](iii/COMPOSITIONAL_TRAINING.md#three-identities-at-49161) for the matched history.

## Cahokia II

The [Cahokia II decoder](../src/cahokia/model/ii.py) uses the ordered operators `CSCGS (DG) SCGCG`. The parenthesized pair repeats with a new cache slot per invocation. C is a four-tap gated convolution, S is 256-position sliding attention, D is a gated delta memory and G is global attention. See the [equations, clock, typed return and parameter ledger](cahokia-ii.md#implemented-model) and [source attribution](research-report.md#cahokia-ii-methods-and-attribution). The historical dimensions below cannot load the successor.

The [II.3 and II.3b readouts](../src/cahokia/training/ii23.py) add a learned 102,912-weight residual to normalized hidden states before the tied vocabulary projection. A successful verified call supplies 32 numerical features. Four causal token-offset features carry position until the next control. Routing and writing precede the residual. The [matched labeling comparison](research-report.md#ii3b-results) changed supervision with the same architecture and ordinary greedy decoding. Each readout is a separate private dependency on frozen II.1 weights. The broad model still has 97,536,768 parameters.

The [long-document path](long-context.md#measured-backward-cost) carries the same 12-head FP32 delta state between 1,024-token tiles without truncating gradients. The attention blocks still see the entire causal prefix or local window as appropriate. This execution change leaves the parameter tree, packing rules for broad updates and number of recurrent invocations intact.

## Cahokia I and shared infrastructure

Twelve distinct blocks are executed in the order 1–5, then the pair 6–7 one, two, or three times, then blocks 8–12. The execution lengths are 12, 14, and 16. The recurrent pair shares parameter objects and uses separate attention state at each invocation. A fourth pass is available for out-of-distribution experiments. Depth support in this document refers to the implementation.

| Component | Distinct parameters |
| --- | ---: |
| Embedding and tied output | 12,582,912 |
| Q, K, V, output per block | 1,474,560 |
| SwiGLU per block | 5,603,328 |
| Gate per block | 768 |
| Pre-FFN norm per block | 768 |
| Twelve blocks | 84,953,088 |
| Final norm | 768 |
| Total | 97,536,768 |

The default has three KV heads, twelve query heads of width 64, and FFN width 2,432. The six-KV layout uses width 2,304 and preserves the total. Each gate uses a different 64-channel slice of the normalized block input and multiplies the corresponding head by twice the sigmoid of a learned logit. Its zero initialization gives exactly one. Each linear receives a reproducible Gaussian draw with standard deviation equal to inverse square root of fan-in. Attention output and FFN down projections additionally scale by the inverse square root of 24. Embeddings start with standard deviation equal to inverse square root of 768.

RMSNorm uses epsilon 1e-5. Attention input and per-head Q/K norms are parameter-free. Q and K are normalized before non-interleaved RoPE. The initial candidate fixes base 100,000 and position scale 1.0 during a request. The native attention scale is 1/8. Model parameters are FP32 with BF16 compute by default and a separately callable explicit FP32 attention reference.

A request fixes its depth, position origin, and capacity. Appending reuses each occurrence's own KV slot and advances the visible prefix once per chunk. MLX's lower-right causal mask aligns the new queries to the end of that prefix. Allocation grows in 256-token increments bounded by capacity. Raw full KV storage at Standard depth with three KV heads is 84 MiB at 8,192 tokens in BF16. The position and request interfaces accept up to 16,384 tokens. Useful trained context remains unmeasured.

On MLX 0.32.5, tests check full-sequence, chunked, and token-by-token logits at every supported depth, BF16 grouped attention backward against the explicit reference, and recurrent gate-gradient accumulation. Uncached queries of up to eight tokens use explicit attention because this release's Metal vector kernel cannot return the log-sum-exp needed for backward. Cached inference retains native vector attention. The upstream mixed-precision gradient fix is present in this release. [MLX PR 4910](https://github.com/ml-explore/mlx/pull/4910)
