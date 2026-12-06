# Exact computation and instruction transcripts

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

The fused Nanochat preview describes a 1.4B language model connected by learned cross-attention to a frozen interpreter transformer. Its additional bridge parameters and GPU setup differ from Cahokia's fixed-size contract. Cahokia's possible follow-up is to inject a fixed normalized tied-embedding representation of a model-requested, verified result before the recurrent core, at its result position. It would add no trainable weights. Compare identical ordinary result tokens, injection, disabled tool, corrupted result, and wrong operands. This remains a hypothesis. [Pinned fused Nanochat preview](https://huggingface.co/eastlondoner/nanochat-wasm-fused-preview-02/tree/1840806aabb1908db52f494825c7f11203526752)

## C. Execution through transformer weights

Percepta's transformer VM compiles a bespoke interpreter into weights, then evaluates generated instruction streams in its own inference engine. This is a distinct execution mechanism. Cahokia's present tool is A. The interpreter weights and execution engine are not part of this model. [Pinned Percepta VM reference](https://github.com/Percepta-Core/transformer-vm/tree/f13a48f90aa8655f1bcc18c0dcc584f5665702d1)
