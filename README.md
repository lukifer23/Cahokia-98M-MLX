# Cahokia-98M

Cahokia is a from-scratch language model experiment for an 18 GiB Apple M3 Pro. It asks whether a 97,536,768-parameter model can solve more problems by spending extra inference compute through the same shared blocks. The local demo compares Fast, Standard, and Deep answers from one checkpoint.

## What the experiment measures

- **Variable depth.** Two middle blocks repeat one, two, or three times for 12, 14, or 16 total block executions. Standard uses two passes. Paired evaluation reports answer changes, evidence, latency, generated tokens, and memory.
- **Long documents.** The primary target is useful context at 8,192 tokens. The held-out tasks include corrections, distant evidence, distractors, aggregation, and justified abstention.
- **Exact computation.** A switchable local WASM runtime implements bounded integer operations. The model must select each operation and its operands. The CLI can show this trace beside unaided answers. Learned tool accuracy is measured after instruction tuning.
- **Training recipe.** Hybrid Muon updates the internal projection matrices, with AdamW on embeddings, gates, and learned norms. A matched AdamW control uses the same recurrent architecture.

## Current status

**December 11, 2026.** Broad training resumed from update **89,333** with **365,907,968 durable targets** after 32.78 charged broad hours. The next verified save at **90,218** protected **369,532,928 targets** with zero observed replay. A [600-update window](docs/figures/resumed-cycles.csv) sustained 3,112.5 targets per synchronized second. The worker registered 24 verified parts containing **1,000,005,632 usable targets**. That supplies 10.25 targets per parameter if fully consumed. At the measured 3,101 targets per charged second, the 86-hour broad allocation projects about 960 million. The next scheduled review is at 48 charged broad hours.

The restored checkpoint scored **1.41610 bits per byte** at Standard depth on the same 72 documents. At the earlier day-one pin the second pass improved 71 of 72 documents and the third improved 17 of 72. Python improved on 63 of 64 independent repositories against the six-hour pin. All three depths still failed the informal task probes at day one. [Living manuscript](docs/research-report.md) · [Checkpoint evidence](docs/progress.md#post-transport-continuation) · [Research figures](docs/figures/README.md)

## Stack and quick start

Cahokia uses Python 3.12.12, native MLX 0.32.5 on Metal, and `uv` for its locked environment. Hugging Face Hub and PyArrow provide bounded Parquet reads. Hugging Face Tokenizers trains the byte-level BPE locally. Recovery writes SafeTensors and JSON, with SQLite for campaign compute accounting.

```sh
uv sync --locked --python 3.12.12
uv run cahokia inspect
uv run cahokia storage --peak-gib 8
uv run python -m unittest discover -s tests
```

The default artifact directory is `~/.local/share/cahokia`. Set `CAHOKIA_HOME` to another dedicated local path outside the checkout if needed. The storage dry run uses a 20 GiB project cap and a 15 GiB free-space reserve by default. Large artifacts, corpus text, credentials, private evaluation records, and weights stay local.

To compare a local export, run `uv run cahokia demo PATH_TO_BUNDLE` and open the printed loopback address. Select one or more depths, type a prompt or load a local text document, and optionally enable exact computation. The page shows each answer, tool transcript, token counts, latency, and peak MLX allocation. A comparison needs the campaign compute slot, so the page can open during training and inference becomes available when the slot is free. The examples include expected answers for inspection. The bundled terminal runner is also available. [Export guide](docs/export.md)

## Documentation

| Document | Contents |
| --- | --- |
| [Experiment requirements](docs/requirements.md) | Research question, scope, constraints, and acceptance criteria |
| [Full-run training plan](docs/training-plan.md) | Target count, source split, tokenizer, workers, optimizer, and schedule |
| [Campaign plan](docs/campaign.md) | Phase budgets, stop conditions, and primary-source decisions |
| [Architecture](docs/architecture.md) | Parameter accounting, initialization, recurrent attention, and cache behavior |
| [Model card](MODEL_CARD.md) | Checkpoint measurements, intended use, and current limitations |
| [Reserved evaluation](docs/evaluation.md) | Separate development and final generator families, paired contexts, and scoring |
| [Checkpoints and milestones](docs/checkpoints.md) | Save cadence, rolling cleanup, and compare-ready pins |
| [Exact computation](docs/exact-computation.md) | WebAssembly arithmetic, transcript masking, and experiment boundaries |
| [Long-context continuation](docs/long-context.md) | Coherent windows, progressive context schedule, and cooldown |
| [Campaign progress](docs/progress.md) | Verified training, checkpoint, machine and forecast evidence |
| [Living research manuscript](docs/research-report.md) | Same-weight depth results, measured costs, and remaining questions |
| [Research figures](docs/figures/README.md) | Validation and depth-cost charts, plotted data, and rebuild command |
| [Local export](docs/export.md) | Reference BF16 format and independent loader |
| [Reward probe and supervised control](docs/reward.md) | Signal gate, matched branch, and recovery |
| [Data](docs/data.md) | Source provenance, tokenizer, local shard format, and current coverage |
| [Qualification](docs/qualification.md) | Runnable pilots, preliminary measurements, and current recovery behavior |
| [Operating contract](AGENTS.md) | Repository and machine limits |
