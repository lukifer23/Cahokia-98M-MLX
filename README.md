# Cahokia II · Recurrent language modeling on Apple Silicon

Cahokia II is a **97,536,768-parameter** decoder training from scratch on an 18 GiB Apple M3 Pro. Can a small model select a program, use its verified result between passes and answer a time-dependent question correctly? We study this in one model with one training history. Our contribution is the integration and measurement. [Prior work and attribution](docs/research-report.md#cahokia-ii-methods-and-attribution) · [Source review](docs/research-sources.md)

## Cahokia II

```text
input → convolution / local / global stem → [delta memory → global attention] × depth → suffix → tied scores
                                                ↑
                               event clock, learned message, checked WASM return
```

The same pair runs one, two or three times. A generated call marker can activate a learned writer with eight instruction slots. A fixed local WebAssembly module executes bounded integer operations, with independent checking of every result. A later pass receives an ordered binary representation. Fast receives it before the suffix. UTC and elapsed time come from an explicit event record. See the [architecture and parameter inventory](docs/cahokia-ii.md), [actual configuration](configs/cahokia-ii.toml) and [model card](MODEL_CARD.md).

**First review · December 11, 2026.** At update 532 the model had seen **2,002,944 natural-text targets**. Standard scored **2.45572 bits per byte** on 72 documents. All three depths answered **1/32** development cases exactly and made **zero tool calls**. The worker restored the same model and optimizer, saved update 533 and resumed toward its first 24 charged hours. [Review and limits](docs/research-report.md#cahokia-ii-at-two-million-text-targets) · [Progress](docs/progress.md#cahokia-ii-first-review) · [Checkpoint evidence and figures](docs/figures/README.md#cahokia-ii-opening)

**December 12 · Standard evaluation at update 59,068.** After 229.78M natural targets, Cahokia II scored **1.45262 bits per byte** on 72 documents. From 150M through 229.78M targets, II averaged **1.45028** against **1.43756** for Cahokia I. Lower is better. [Comparison and limitations](docs/research-report.md#language-through-230-million-text-targets)

**The writer learned from a narrow set of programs.** The model made all 16 required calls and 12 unnecessary calls. All 28 programs executed, two returned the requested value and 8/32 answers were exact. Across 43 evaluations, four repeated arithmetic prompts accounted for 105 of 106 correct values. Only those four prompts have reference programs demonstrated during training. [Training coverage](docs/research-report.md#which-programs-did-the-model-see) · [New matched development panel](docs/evaluation.md#matched-program-transfer) · [Verified save at 58,983](docs/figures/ii-weights-58983.json)

![Language, autonomous calls, objectives and message gates](docs/figures/ii-monitor.png)

Broad training uses 1,024-token sequences. A [read-only forward and backward measurement](docs/long-context.md#measured-backward-cost) on the full checkpoint reached 16,384 positions at 5.68 GiB peak MLX allocation. Long-context training, reliable instruction following and packed deployment remain open.

Read the current local state without starting a job.

```sh
uv run --frozen cahokia status cahokia-ii
uv run --frozen cahokia run-report cahokia-ii
uv run --frozen cahokia campaign-report
uv run --frozen cahokia storage --peak-gib 2
```

The training corpus, checkpoints, prompts, answers and raw logs remain local. A fresh checkout contains the code and sanitized measurements. See [operations](AGENTS.md) before launching anything.

## Cahokia I · frozen historical results

The first model stopped at update **90,668** with **371,376,128 durable targets** and **33.28 charged broad hours**. Its checkpoint, optimizer and measurements are separate from Cahokia II. Both use the verified 24-part corpus and tokenizer. The second initialization starts its own exposure count.

**Prediction improved unevenly.** On 72 fixed documents, Standard scored **1.42620 bits per byte**, a 0.38% gain over day one that missed the interim threshold. Educational text and Wikipedia improved. Python worsened on 60 of 64 independent repositories. Recent training exposure differed sharply between the two checkpoints.

The second pass improved 70 of 72 documents. The third improved eight. Standard benefited from correct history beyond 64 tokens, but no depth generated a valid answer on the structured factual-edit challenge. The current base model is unsuitable for instruction following.

**Checkpoint averaging improved language loss, with mixed task results.** The [four-pin mean](docs/research-report.md#sensitivity-to-checkpoint-choice) reached **1.30833 BPB** in a read-only experiment. It improved longer lookups but worsened variable binding. All three weight averages scored zero valid answers on the 96-prompt structured edit challenge. The original checkpoints are intact.

[Living manuscript](docs/research-report.md#interim-review-at-update-90668) · [Checkpoint evidence](docs/progress.md#interim-review-at-update-90668) · [Research figures](docs/figures/README.md)

## Environment and local tools

Cahokia uses Python 3.12.12, native MLX 0.32.5 on Metal, and `uv` for its locked environment. Hugging Face Hub and PyArrow provide bounded Parquet reads. Hugging Face Tokenizers trains the byte-level BPE locally. Recovery writes SafeTensors and JSON, with SQLite for campaign compute accounting.

```sh
uv sync --locked --python 3.12.12
uv run --frozen cahokia storage --peak-gib 2
```

The default artifact directory is `~/.local/share/cahokia`. Set `CAHOKIA_HOME` to another dedicated local path outside the checkout if needed. The storage dry run uses a 25 GiB project cap and a 15 GiB free-space reserve by default. Large artifacts, corpus text, credentials, private evaluation records, and weights stay local.

The following demo is for **Cahokia I** bundles. To compare a local export, run `uv run cahokia demo PATH_TO_BUNDLE` and open the printed loopback address. Select one or more depths, type a prompt or load a local text document, and optionally enable exact computation. The page shows each answer, tool transcript, token counts, latency, and peak MLX allocation. A comparison needs the campaign compute slot, so the page can open during training and inference becomes available when the slot is free. The examples include expected answers for inspection. The bundled terminal runner is also available. [Export guide](docs/export.md)

## Documentation

| Document | Contents |
| --- | --- |
| [Cahokia II](docs/cahokia-ii.md) | Current implementation, data, deployment plans and open questions |
| [Source map](docs/research-sources.md) | Prior art, research scope and transfer limits |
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
