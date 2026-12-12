# Full-run training plan

## Cahokia II

The [current plan](../configs/cahokia-ii.toml) starts one random initialization. After the opening lesson the worker interleaves one procedural update per 20 and schedules depths independently within each stream at 1:2:1. The 250-update warmup includes the opening updates. Checkpoint cadence is 20 minutes and periodic evaluation cadence is 30 minutes, measured at optimizer boundaries. See the [training protocol](cahokia-ii.md#training-protocol-and-later-stages) and [runtime evidence](progress.md#cahokia-ii-opening).

The [early review](research-report.md#cahokia-ii-at-two-million-text-targets) preceded one charged hour. Continue the existing 1K stream to 24 cumulative II broad hours with normal periodic saves and evaluations. A resumed worker receives only the remaining time to the milestone and stays subject to the combined broad and campaign budgets. Use the [evaluation decision rules](evaluation.md#cahokia-ii) before changing the mixture, objective or operator choices. Enter the [context stage](long-context.md) only after selecting the broad endpoint.

## Cahokia I and shared infrastructure

## Research target and budget

Cahokia trains the 97,536,768-trainable-parameter architecture from random initialization. The intended outcome is a usable base checkpoint, a context-extended and instruction-tuned model, and a local paired comparison at different recurrent depths. Early loss tests establish that the implementation learns and resumes correctly. Model utility requires sustained training and reserved evaluation.

| Scope | Proposed useful targets | Targets per parameter | Active allocation |
| --- | ---: | ---: | ---: |
| Base target | 975.4M | 10.00 | Up to 102 h |
| Broad share at the base target | 935.4M | 9.59 | Up to 86 h |
| Context extension and cooldown share | 40M | 0.41 | Up to 16 h |
| Stretch base target | 1,463.1M | 15.00 | Conditional on measured throughput |
| Initial conservative forecast | 840M | 8.61 | At approximately 2,584 broad and 694 context targets/s |

The 10-target design point requires about 3,021 useful targets/s in the broad phase and 694/s in context extension. The 15-target stretch requires about 4,597 useful targets/s in the broad phase with the same 40M extension. These rates include data waits, validation, and recovery. The matched hybrid run averaged about 2,652 useful targets/s across 30 synchronized mixed-depth updates at 1,024 context and accumulation four, excluding validation and startup. The 840M scenario is a conservative forecast. Reforecast at one and six sustained hours and daily thereafter. At each gate, use held-out learning curves, per-depth exposure, and resource stability to decide how far the run supports going. Preserve evaluation and recovery allocations.

10–15 is a campaign target for this fixed model. Chinchilla studied the compute-optimal tradeoff between parameters and data for a different setup. Its 70B demonstration used 1.4T tokens, about 20 per parameter. The L20-Edu single-GPU study trained its 134.5M model for approximately 13B tokens. Both motivate more useful exposure if time permits. Neither measures the optimal horizon of Cahokia's recurrent architecture on an M3 Pro. [Chinchilla](https://arxiv.org/abs/2203.15556) · [L20-Edu-135M](https://arxiv.org/abs/2606.22189)

## Corpus, provenance, split, and tokenizer

Use pinned FineWeb-Edu-Dedup, English Wikipedia, and license-filtered Python code at about 70/20/10 by useful targets. That implies about 655M educational, 187M encyclopedic, and 94M code targets in the proposed broad phase. We will report actual exposure and the proportion of unique documents. If one stratum exhausts its verified supply, revise the mixture explicitly using measured coverage. [Pinned provenance and eligibility](data.md)

Assign prose by stable source document ID and code by repository before tokenization. The current builder keeps up to 24 validation documents per source and tests overlap against the tokenizer sample and accepted sources. Build a distinct procedurally reserved capability set from held-out problem families for depth, long-context, extraction, and exact computation. Keep those examples out of pretraining and use a separate development set for selecting checkpoints. The small engineering validation split remains useful for regression comparisons.

Train the final 16,384-entry reversible byte BPE on a bounded sample from each training stratum, with no Unicode normalization and ten reserved controls. The broad candidate uses up to 8 MiB from each stratum. Before committing to the main run, record the tokenizer digest and verify UTF-8 round trips, reserved-token handling, source bytes per token by stratum, and fragmentation of integers, source code, and JSON. Bind that digest to every corpus tranche, checkpoint, post-training branch, and export.

## Storage and worker model

Read pinned Parquet columns by range. Maintain one substantive worker at a time. The data worker samples, validates provenance, runs cross-source duplicate checks, writes IDs and document indexes, validates hashes, and publishes whole tranches from a temporary directory. The training worker memory maps the published token stream and reads contiguous ranges. Python batch assembly took well under 1 ms per measured 4,096-target update in the pilot. Start with synchronous reads because that work is small relative to Metal. Add a bounded one-update prefetch only if sustained data wait becomes material. Data staging and training run sequentially under the same campaign lock.

Use little-endian uint16 IDs, giving roughly 1.82 GiB for 975.4M IDs before indexes and other artifacts. The original plan used a 20 GiB project cap and 15 GiB volume reserve. Forecast raw staging, duplicate indexes, temporary writes, logs, tokenizer, retained checkpoints, and exports separately. Publish verified immutable tranches in a deterministic order. The first mixture builder creates one bounded tranche; continuation across tranches with the same tokenizer and deduplication state is required before budgeting the whole stream as available. Keep every shard needed by a retained recovery generation.

## Architecture and optimization

Use 768 width, 12 query heads and three KV heads, width-2,432 SwiGLU, 12 distinct blocks, tied token embeddings and output, and the learned head-output gates. Attention is causal Metal GQA with pre-RoPE Q/K RMS normalization, fixed RoPE base 100,000, and unit position scale. The standard path backpropagates through both passes of the two shared blocks from update one. Use Standard during stabilization, then 3 Fast, 3 Deep, and 14 Standard updates per 20-update cycle. Inspect depth-specific loss, residual behavior, and gate evolution before final freeze. [Architecture](architecture.md)

Use next-token negative log-likelihood over useful targets. The fused vocabulary cross-entropy accumulates in FP32. Model computation uses BF16 with FP32 parameters, gradients and optimizer state. Report nats per target and held-out bits per original UTF-8 byte by source. Only the assistant's generated spans contribute loss during instruction tuning. The token budgets above refer to broad and context pretraining.

Use hybrid Muon provisionally. Apply three Newton–Schulz steps to the 84 independent projection matrices, decoupled weight decay 0.01, AdamW on the tied embedding with decay 0.01, and AdamW on gate and norm parameters without decay. The pilot peak learning rates were 0.015 for Muon and 0.001 for the AdamW groups, with betas 0.9 and 0.95 for AdamW. Global gradient norm clips at 1.0. Hybrid had lower held-out loss in both preliminary comparisons, with slower updates. Freeze after the longer broad split comparison and resource measurements.

Start from 1,024-token microbatches with accumulation four for 4,096 targets per update. Plan a 250-update linear warmup, then stable learning rates. Qualify 2,048 and 4,096 before using them for meaningful broad exposure. Preserve the token-indexed warmup and decay state across context-shape changes. For the final base cooldown, pin the pre-cooldown generation and decay over the final 5% of the achieved base token forecast to 10% of peak by cosine schedule. Train progressively at longer contexts with coherent documents and some short examples. Keep a measured record of actual full-length 8K updates separately from useful held-out context.

## Launch and decision gates

Use the same compiled trainer, optimizer, and atomic recovery path for qualification and campaign training. Managed jobs checkpoint at elapsed intervals and pause at synchronized update boundaries. Before the long run, verify the frozen tokenizer and mixture, exact replay against uninterrupted training, disk admission for the next generation, and the optimizer/context configuration on the broad split. Use the measured run to choose a stable target and retain checkpoints for long-context continuation and common SFT. [Qualification and recovery evidence](qualification.md)

The first tranche uses [configs/pretrain.toml](../configs/pretrain.toml). Launch it with `uv run cahokia launch-pretraining RUN --plan configs/pretrain.toml`. The worker computes the update target from the verified data length, checkpoints every 20 minutes, reports held-out loss before and after each work interval and every 30 active minutes, and pauses at cumulative active-time reviews near one hour, six hours, and each day while targets remain. Use `uv run cahokia status RUN` to inspect the worker and `uv run cahokia resume RUN` after reviewing the one-hour evidence.

`uv run cahokia run-report RUN` summarizes current and checkpointed update boundaries, exposure by depth, synchronized and ledger-adjusted throughput, validation measurements, and checkpoint writes. The first 261 broad updates applied 1,069,056 useful targets. The checkpointed run averaged about 2,918 targets/s including startup, initial validation, and the pause checkpoint. That interval was predominantly Standard depth during warmup. Use the first sustained mixed-depth interval for the next forecast.

The broad report estimates time left in the corpus prefix registered by the worker, the projected target count at the 86-hour budget, and the amount of additional verified data needed to reach that projection. A newly published tranche enters the worker's registered prefix on resume. The projection assumes the observed ledger-adjusted rate continues. Context continuation has a separate budget and throughput measurement.

## Theta follow-up

After the 48-hour review, the first proposed Theta experiment is a read-only comparison of movement in the two shared blocks and the ten unshared blocks across consecutive retained broad pins. Match tensors by block and projection, and record update and target distance between pins. Compare the Theta measurement with raw Frobenius weight distance and distance divided by the earlier weight norm. Report per-block results so repeated use of a shared block does not count it twice. The comparison can describe changes across pins. A causal claim about sharing would require a separately trained control. Theta dependencies, downloads and experiments are deferred beyond recovery.

## Prospective marginal return check after update 89,333

Use the first ten complete periodic Standard events after 89,333 at 1,024 context on all 72 documents. Skip restored, outgoing and duplicate events. Use the previous ten periodic events ending at 87,625 as the reference. This check reads existing logs and costs no additional training or evaluation passes. A low-cost early warning matters because the 48-hour review is over 15 broad hours away at restore.

The [reference series](figures/standard-validation.csv) gives median pooled BPB 1.417728 and 1.420075 in the two ten-event windows ending at 73,672 and 87,625. Median 70/20/10 NLL fell from 3.888774 to 3.884542, a 0.109% improvement. The latter window's median absolute deviations are 0.01270 BPB and 0.02254 nats per target. These movements are small relative to within-window variation. Points share documents and training history.

Flag low return if neither median improves by at least 0.5%. Use this threshold as an engineering screen, without a significance claim. If flagged, examine per-source medians, Python recency, clipping and data integrity before allocating further hours. A single volatile Python checkpoint is insufficient evidence to change course. At the scheduled pin, compare paired language and repository effects with day one, and score the independent edit contrasts before extending broad time. Preserve the context, common SFT, matched-control and evaluation allocations. Time ceilings are not spending targets.

Recompute with `uv run --frozen python scripts/check-returns.py`. This reads the managed report's surviving evaluations, validates the panel denominators and segment source, reconstructs BPB and checks the pooled loss against the three domain sums. The script has no worker controls. It emits `pending` until ten eligible events exist, then retains the first ten even if more events arrive. The observation at 90,667 is event one. At the 0.5% threshold, median pooled BPB must reach 1.412975 or mixture-weighted NLL must reach 3.865119 nats per target. A passing result still requires a review of domain-specific regression and resource conditions.
