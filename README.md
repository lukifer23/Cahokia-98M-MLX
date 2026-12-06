# Cahokia-98M

Cahokia is a from-scratch language model experiment for an 18 GiB Apple M3 Pro. It asks whether a 97,536,768-parameter model can solve more problems by spending extra inference compute through the same shared blocks. The eventual local demo compares Fast, Standard, and Deep answers from one checkpoint, including when added depth turns a correct answer into a wrong one.

## What the experiment measures

- **Variable depth.** Two middle blocks repeat one, two, or three times for 12, 14, or 16 total block executions. Standard uses two passes. Paired evaluation reports answer changes, evidence, latency, generated tokens, and memory.
- **Long documents.** The primary target is useful context at 8,192 tokens. The held-out tasks include corrections, distant evidence, distractors, aggregation, and justified abstention.
- **Exact computation.** A switchable local WASM runtime implements bounded integer operations. The model must select each operation and its operands. The CLI can show this trace beside unaided answers. Learned tool accuracy is measured after instruction tuning.
- **Training recipe.** Hybrid Muon updates the internal projection matrices, with AdamW on embeddings, gates, and learned norms. A matched AdamW control uses the same recurrent architecture.

## Current status

The recurrent model, cached decoding, and Metal gradient checks are implemented. The first educational qualification corpus and tokenizer were built locally. Full-size optimizer pilots have run, including a repeated-batch overfit. See [qualification results](docs/qualification.md) for measured behavior and [campaign requirements](docs/requirements.md) for the acceptance criteria.

## Stack and quick start

Cahokia uses Python 3.12.12, native MLX 0.32.5 on Metal, and `uv` for its locked environment. Hugging Face Hub and PyArrow provide bounded Parquet reads. Hugging Face Tokenizers trains the byte-level BPE locally. Recovery writes SafeTensors and JSON, with SQLite for campaign compute accounting.

```sh
uv sync --locked --python 3.12.12
uv run cahokia inspect
uv run cahokia storage --peak-gib 8
uv run python -m unittest discover -s tests
```

The default artifact directory is `~/.local/share/cahokia`. Set `CAHOKIA_HOME` to another dedicated local path outside the checkout if needed. The storage dry run uses a 20 GiB project cap and a 15 GiB free-space reserve by default. Large artifacts, corpus text, credentials, private evaluation records, and weights stay local.

## Documentation

| Document | Contents |
| --- | --- |
| [Experiment requirements](docs/requirements.md) | Research question, scope, constraints, and acceptance criteria |
| [Full-run training plan](docs/training-plan.md) | Target count, source split, tokenizer, workers, optimizer, and schedule |
| [Campaign plan](docs/campaign.md) | Phase budgets, stop conditions, and primary-source decisions |
| [Architecture](docs/architecture.md) | Parameter accounting, initialization, recurrent attention, and cache behavior |
| [Reserved evaluation](docs/evaluation.md) | Separate development and final generator families, paired contexts, and scoring |
| [Checkpoints and milestones](docs/checkpoints.md) | Save cadence, rolling cleanup, and compare-ready pins |
| [Exact computation](docs/exact-computation.md) | WebAssembly arithmetic, transcript masking, and experiment boundaries |
| [Long-context continuation](docs/long-context.md) | Coherent windows, progressive context schedule, and cooldown |
| [Campaign progress](docs/progress.md) | Verified training, checkpoint, machine and forecast evidence |
| [Local export](docs/export.md) | Reference BF16 format and independent loader |
| [Reward probe and supervised control](docs/reward.md) | Signal gate, matched branch, and recovery |
| [Data](docs/data.md) | Source provenance, tokenizer, local shard format, and current coverage |
| [Qualification](docs/qualification.md) | Runnable pilots, preliminary measurements, and current recovery behavior |
| [Operating contract](AGENTS.md) | Repository and machine limits |
