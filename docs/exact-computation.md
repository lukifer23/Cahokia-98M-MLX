# Exact computation and instruction transcripts

## Cahokia IV

[Original-text spans](../src/cahokia/iv/spans.py) give each supported signed integer a separate address. Unsupported notation makes the operand list unavailable. [Request features](../src/cahokia/iv/features.py) expose explicit clocks and pairwise numerical differences. The model learns when to call and which values, comparisons and operations to use. Follow the [joint action contract](iv/ASSEMBLY.md#joint-operation-operands-and-direction).

The [inference path](../src/cahokia/iv/inference.py) runs only the selected program, up to eight writes, inside the bounded interpreter. The reply must reproduce the result and stop. [Scoring](../src/cahokia/iv/scoring.py) also requires semantic proof of the selected program. Verified and counterfactual supplied results measure reading separately. The protocols below describe earlier releases.

## Cahokia III.3

The [III.3 teacher](../scripts/compositional/teacher.py) and the [bounded decoder](../src/cahokia/compute/program.py) share an eight-instruction limit. A shorter program teaches an explicit halt. At capacity the eighth slot teaches an instruction with its actual argument fields and decoding ends at the bound. Unary writes mask the unused argument. Nine writes are invalid. Historical releases keep their original encoder.

The [native review](../scripts/deliberation/semantic.py) binds each selected program to the invocation and the resulting answer. A verified numerical return tests reading. A supplied marker tests execution after a forced call. Both are distinct from an autonomous answer with proof. See the [support audit](iii/PROGRAM_AUDIT.md) for cases where numerical agreement is insufficient and the [new measurement procedure](iii/EVALUATION.md#iii3-compositional-generalization) for the development panels.

## Cahokia II

The bounded module and verifier are unchanged in II.1. The [return codec](cahokia-ii.md#ii1-numerical-interface) is versioned with the checkpoint. Reconstruct results from the actual executed program. Preserve the original binary representation on older checkpoints. A supplied result tests readout and cannot count as autonomous tool use.

Cahokia II uses a [typed program writer and result reader](cahokia-ii.md#a-program-inside-the-loop). The host accepts at most one generated marker and eight instructions. It uses a pinned [module](../src/cahokia/compute/program.wat) and [independent integer verifier](../src/cahokia/compute/program.py). It does not execute generated WebAssembly bytes. Marker supervision differs from free generation. See the [Meridian and tape-module attribution](research-report.md#cahokia-ii-methods-and-attribution).

At the [first review](research-report.md#prediction-and-autonomous-behavior), each depth produced one exact answer in the register family but selected no tool calls. The executor received no requests during generation. Conditional accuracy among executed programs is undefined. Do not infer calculation ability from the lone match, or a runtime failure from zero calls. The [supervision path](../src/cahokia/data/events.py) explicitly trains the marker, while the writer during training receives its location.

The historical integer extractor can silently turn leading fractions and a Unicode minus into positive integers. The [strict grammar](../src/cahokia/compute/integers.py) checks new development and mixed procedural training data. It accepts standalone signed ASCII decimal int32 values, up to 32 in a 65,536-character input. It rejects non-ASCII input, percentages, leading zeros, confusable signs, exponents, ambiguous punctuation, separators and ranges. This conservative rule also rejects some legitimate prose. Do not expose the original parser to untrusted free-form arithmetic. The mixed sampler checks agreement between both parsers before batching. The legacy evaluation and execution functions remain unchanged.

On alternate **fresh event batches** the writer sees the teacher-provided marker and a masked future. Its actual result features replace the canonical features. Assistant labels and canonical field labels stay fixed even when the value is wrong. This could teach recovery or reduce reliance on the result channel. The [review protocol](evaluation.md#released-checkpoint-diagnostics) measures both effects before any objective change. Keep canonical field supervision intact.

## Cahokia I and shared infrastructure

## A. External WebAssembly arithmetic

```sh
uv run cahokia exact '{"op":"sum","args":[3,-2,10]}'
uv run cahokia generate GENERATION --prompt-file PROMPT --depth 1 --depth 2 --depth 3
uv run cahokia generate GENERATION --prompt-file PROMPT --depth 2 --tool
```

Cahokia accepts a small JSON request containing `op` and `args`. Operations are signed 32-bit addition, subtraction, comparison, and sum of up to eight integers. The bundled 123-byte module uses signed 64-bit intermediate results so overflow is explicit. Wasmtime runs the hash-pinned module without imports, linear memory, a table, or WASI, and gives each call 128 fuel units. The reviewed functions are straight-line code. Python independently verifies the result and rejects mismatches. The runtime accepts no supplied modules.

When tool use is enabled, only model-emitted call delimiters trigger parsing. The model chooses whether to call, the operation, and each operand. The host feeds the verified result into the same cached request and caps calls per response, generated call length, and result size. The CLI reports tool calls and timing, and the plain mode excludes the call opener.

The tool runtime is verified against exact arithmetic, type and range errors, and overflow. The shared transcript path masks system and user prefixes, padding, and externally supplied results from next-token loss. It supervises the model's call JSON, call delimiters, assistant response, and end of turn. The same frozen panel can be scored with or without `evaluate-panel --tool` to record separate assisted and unaided results. The common SFT builder uses independent training generator families and the Apache-2.0-tagged training conversation split. This branch has code and transcript validation evidence. Learned tool accuracy remains an experiment for the trained checkpoint. [Everyday Conversations pinned source](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/tree/14f543216b9ba42b6b951dc5bd199460d193b162) · [Wasmtime bounds](https://docs.wasmtime.dev/security.html) · [Toolformer](https://arxiv.org/abs/2302.04761)

## B. Frozen computation with an internal bridge

The fused Nanochat preview describes a 1.4B language model connected by learned cross-attention to a frozen interpreter. Cahokia's development intervention adds a frozen result vector to one residual position without adding trainable parameters. [Pinned fused Nanochat preview](https://huggingface.co/eastlondoner/nanochat-wasm-fused-preview-02/tree/1840806aabb1908db52f494825c7f11203526752)

In the `hidden` condition, the model sees the same result tokens as in the token condition and receives an additional embedding signal. The model emits its own call. After successful independent verification, the runner averages the tied embeddings of the signed decimal result in FP32. At the closing tool-result delimiter, just before the first shared block, it scales this vector to 25% of the local residual RMS and adds it with stopped gradients. The ordinary result tokens are identical to the `tokens` condition. The experiment tests whether adding the representation changes how the model uses the same information.

Run the same development subset from one pinned checkpoint and keep the response budget fixed.

```sh
uv run cahokia evaluate-panel GENERATION --split development --context 0 --cases 12
uv run cahokia evaluate-panel GENERATION --split development --context 0 --cases 12 --tool --tool-condition tokens
uv run cahokia evaluate-panel GENERATION --split development --context 0 --cases 12 --tool --tool-condition hidden
uv run cahokia evaluate-panel GENERATION --split development --context 0 --cases 12 --tool --tool-condition corrupt
uv run cahokia evaluate-panel GENERATION --split development --context 0 --cases 12 --tool --tool-condition wrong-operand
uv run cahokia summarize-panel HIDDEN_RECEIPT --paired-against TOKENS_RECEIPT
```

The corrupt control alters the numeric value after verification. The wrong-operand control changes one argument and verifies the altered call. Receipts retain the model request, executed call, verified value or error, and supplied text for intervention events. The scorer grades the original task under all conditions. Run the interventions only on development examples and report call coverage with paired outcomes. Trained-model results remain pending.

## C. Execution through transformer weights

Percepta's transformer VM compiles a bespoke interpreter into weights, then evaluates generated instruction streams in its own inference engine. This is a distinct execution mechanism. Cahokia's present tool is A. The interpreter weights and execution engine are not part of this model. [Pinned Percepta VM reference](https://github.com/Percepta-Core/transformer-vm/tree/f13a48f90aa8655f1bcc18c0dcc584f5665702d1)
