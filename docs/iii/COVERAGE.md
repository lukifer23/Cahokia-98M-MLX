# Cahokia III verification matrix

Paths below are relative to `src/cahokia/iii` unless specified. Commands use `P=uv run --frozen python` as shorthand. In shell use `uv run --frozen python` directly. Only authorized engineering checks appear as passed. This matrix tracks implementation separately from empirical capability.

| Requirement | Source | Implementation | Verification command | Result | Hardware remaining | Approval remaining |
|---|---|---|---|---|---|---|
| Full-size construction | config.py, model.py, configs/cahokia-iii.toml | Exact tied inventory, group partition, shared DG execution | `P -m cahokia.iii inventory` and `P -m cahokia.iii check-model` | CPU FP32 pass, 79,946,240 | Metal BF16 | Device qualification |
| Hybrid, recurrence, caches | model.py, ../model/delta.py, checks.py | Causal conv, local and global gated attention, delta, scaled messages, clock, distinct invocation state | `P -m cahokia.iii check-model` | CPU pass at 1, 2, 3 | BF16 comparison and sustained context | Device qualification |
| Position-aware interface | reader.py, model.py | Causal progress, occupied roles, unrestricted output, valid status, program projection | `CAHOKIA_III_MLX_CPU=1 P -m unittest discover -s tests/iii -p test_foundation.py` | 4 passed including gradient checks | Full backward and learning | Device qualification, then training |
| Digit policy and reference | tokenizer.py | Byte BPE fits, controls, minus, digit isolation, round trips, inflation | `P -m unittest tests.iii.test_tokenizer` | 2 passed | Full corpus memory and inflation | Private preparation |
| Natural data and replay | sources.py, corpus.py, artifacts.py, limits.py | Audited JSONL and Parquet, grouped split, deduplication, signed catalog use, two token streams and provenance | `P -m unittest tests.iii.test_data` | 3 passed | Real source yield, memory and disk | Rights review and bounded build |
| Verified procedural training and clocks | events.py, execution.py, batch.py, schedule.py | Four-member contrasts, strict WASM, curriculum bags, exclusion and shifted targets | `P -m unittest tests.iii.test_events` | 6 passed, 1,024 public rows audited | Real tokenizer and realized training prefix | Private data and training |
