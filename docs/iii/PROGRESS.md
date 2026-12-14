# Cahokia III engineering record

Read [MASTER_PLAN.md](MASTER_PLAN.md) and [the operating contract](../../AGENTS.md) before continuing. Log genuine check results and clean Git milestones here. Historical decisions stay closed. Engineering readiness and hardware qualification are separate.

## Intake · December 14, 2026

- Main, origin/main and the separate II.3b checkout were clean at `ffb394022b825ef122878b305e86bb7da024fa2c`. Active local development is on `development/cahokia-iii`. No external publication authorized.
- Broad status paused at 77,604, exclusive worker released, no open ledger session, approximately 102.656 h total remaining, 19.982 GiB allocated, about 176 GiB physically free. No new compute window.
- Updated instructions, README, model card and handoff. Consolidated operator directives and available III design. Historical control sources, panels and private state unchanged.
- Backlog in order: production configuration and model, learned numerical and program interface, tokenizer, data and curriculum, objectives and optimizer, evaluation, worker and recovery, inference and export, integrated qualification commands, verification matrix and independent gap audit. Next implement the full-size forward contract.

## Production foundation

- Added `configs/cahokia-iii.toml`, inventory, native MLX backbone, learned multi-place selector and CLI. Verified 79,946,240 parameters in 119 leaves, including 101,120 selector parameters, 84 Muon matrices. All depths share exactly these leaves.
- `uv run --frozen python -m cahokia.iii check-model` on CPU FP32 gave maximum absolute hidden differences 0.00001991 cached, 0.00000483 sequential reference, zero prefix change under substitution of unavailable for verified execution. The short fixed check tests alignment, not generation quality. Real Wasmtime, no training, no campaign artifacts.
- Four foundation checks passed including live selector gradients and exact isolation. Different GEMM row positions produced up to 0.0000079 difference even for identical inputs. The isolation test swaps surrounding documents at fixed row positions and requires bit equality. See [coverage](COVERAGE.md).
- Next implement strict tokenizer preparation, provenance and data admission. Metal BF16, sustained memory, full backward and update checks remain prospective.

## Tokenizer and natural stream

- Implemented the digit-aware and reference tokenizer, private immutable artifact contract, streaming JSONL and Parquet ingestion, pinned source approval, filtering, grouped splits, cross-source deduplication, target-weighted packing, deterministic cursor replay, per-source inflation and protected fingerprints. [Data operations](DATA.md) document admission.
- Five new public tests passed. Two full 16,384-ID tokenizer fits matched byte for byte. Rebuilding 73,728 public shifted targets reproduced the whole manifest and verified non-overlapping groups. Changed inputs, outputs and unapproved licenses failed. The sample is solely a format test. No private corpus build or measured natural compression.
- Next implement real matched event families, clock and execution truth, loss masks, counterbalanced schedules and deterministic replenishment.
