# Local model export

## Cahokia IV

The [delivery code](../src/cahokia/iv/delivery.py) packages the private model, actual BPE, configuration, inference source, executor and dependency lock. The [qualification test](../tests/iv/integration.py) exercised clean-process loading at initialization. The operator [paused pretraining](iv/BUILD.md#current-execution) before endpoint review. There is no trained export. The following commands apply only to a verified bundle.

From inside a verified Assembly bundle with the frozen interpreter in `PYTHON`, run the [CLI](../src/cahokia/iv/serve.py) as follows.

```sh
export PYTHONPATH="$PWD/src"
"$PYTHON" -m cahokia.iv --interactive --depth 2 --trace
"$PYTHON" -m cahokia.iv --elapsed 60 "A rate changes from 4 to 6 at 60 seconds. What is the current rate?"
"$PYTHON" -m cahokia.iv --complete --max-new 48 "def running_total(values):"
```

Each interactive line starts a separate request. Use `/quit` to exit. Omit a clock for missing time. Zero is a valid explicit input. `--utc` takes Unix seconds. `--complete` bypasses the chat protocol. With `--trace`, private diagnostics go to standard error. Keep those traces outside Git. The examples show command syntax only.

All earlier formats and workflows below are historical.

## Cahokia II

The II schema requires its own decoder and program interface. The [deployment proposal](cahokia-ii.md#planned-edge-deployment-format) is inspired by PrismML and rotation-based quantization. Its 34.173 MiB payload is arithmetic only. The existing I export and demo commands below must not be used as II loaders.

The [16K measurement](long-context.md#measured-backward-cost) includes resident optimizer state and a full-precision training parameter tree. Its peak allocation cannot be used as a packed deployment or decoding footprint. The retained `first-2m` checkpoint is for research comparisons only.

## Cahokia I and shared infrastructure

The reference inference format contains BF16 weights, the original 16,384-entry tokenizer, the hashed chat template, RoPE and model configuration, supported depth options, and a minimal MLX loader. The bundle carries the source checkpoint digest, update, training phase, and source revision. Reports linked to a verified checkpoint can attest to observed trained depths. The loader allows all three architectural depths and labels depth training evidence gaps.

```sh
uv run cahokia export CHECKPOINT_GENERATION EXPORT_NAME
uv run cahokia verify-export EXPORT_NAME --prompt-file PROMPT.txt
```

Exports live under the local campaign's `exports` directory. The export command checks the recovery checkpoint and tokenizer before writing. It validates exact parameter inventory and payload SHA-256 digests, flushes a temporary directory, and publishes by rename. The temporary and final inference bundle fit inside the campaign's disk guard. The optimizer remains in the retained recovery generation. A BF16 weights file should occupy about 186 MiB for this model.

For a standalone Mac installation, enter the bundle directory, install its pinned `requirements.txt` under Python 3.12, and run the bundled module from that directory.

```sh
python -m cahokia.model.bundle_cli . --prompt-file PROMPT.txt --depth 1 --depth 2 --depth 3
```

Add `--tool` to enable the bundled fixed arithmetic module. The launcher loads one model and executes depths sequentially, recording prefill and decode timings, token counts, peak Metal allocation, and tool events.

The first reference round trip used broad update 1,157. The folder occupied about 187 MiB. Its standalone loader verified bundle contents and completed cached decoding at depths 1, 2, and 3 in a fresh process. The probe exercised the export path and does not estimate answer quality.

## Packed MLX inference

Create a local experimental affine export from a verified BF16 bundle. The converter supports 4-bit and 8-bit groups of 64 weights. It shares the packed embedding and output projection and keeps attention gates and normalization weights in BF16.

```sh
uv run cahokia quantize-export PATH_TO_BF16_BUNDLE PACKED_NAME --bits 4
uv run cahokia verify-export PACKED_NAME --prompt-file PROMPT.txt
uv run cahokia compare-exports PATH_TO_BF16_BUNDLE PATH_TO_PACKED_BUNDLE --cases 6
```

The comparison loads the two bundles sequentially and pairs their outputs on the frozen development set. It records scores, memory, prefill and decode latency, cached decoding agreement, and gate drift at each depth.

On the M3 Pro, the 4-bit derivative of broad update 1,157 reduced weights from 186.0 MiB to 52.4 MiB, a 72% decrease. Across three short development prompts per depth, median answer latency fell from 116–144 ms to 77–92 ms. The gate weights matched, tied embeddings and shared block identity passed, and cache-logit relative RMS stayed at or below 0.0031 across depths. Eight of nine answers changed and both formats scored zero exact answers on this early checkpoint. This verifies the packed Metal path and measures a small latency sample. Quality retention after instruction tuning remains unmeasured.
