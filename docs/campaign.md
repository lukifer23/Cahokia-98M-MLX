# Campaign plan

## Cahokia IV

[Assembly](iv/BUILD.md#current-execution) is paused by operator direction. The single trajectory used 133,618.80 of 604,800 active seconds through row 60. The original 14-day deadline still applies. Unspent time does not authorize a restart. The [campaign code](../src/cahokia/iv/campaign.py) charges preparation and failed attempts, takes the global and IV locks and enforces the 49 GiB project allowance. The 15 GiB physical floor and 2 GiB working reserve remain separate. Monitor power, low charge, thermal state, swap and memory on both AC and battery. [Routine recovery](iv/BUILD.md#recovery-with-one-durable-cursor) follows the committed cursor.

All plans below are historical. The [retirement record](iii/COMPOSITIONAL.md) closes every III operation.

## Cahokia III.3

The [last III study](iii/COMPOSITIONAL.md) and its [master plan](iii/MASTER_PLAN.md) drew on the III pools. The storage allowance included the entire contingency.

## Cahokia II

**Paused after the [II.3b comparison](progress.md#ii3b-handoff).** The II broad worker stopped at update 77,604. The separate readout comparisons used frozen II.1 weights. There is no open training or assessment allocation. The 24-hour II review is historical. An early intervention superseded the planned 48-hour review.

The shared limits remain 168 charged hours overall and 86 broad hours. The operator increased storage from 20 to 25 GiB on December 11. Keep 15 GiB physically free and 2 GiB available for temporary saves. After ledger 331 the balances were 102.656 h overall and 23.805 h shared broad. Earlier tables record the original plan and historical measurements.

## Cahokia I and shared infrastructure

## Baseline

The initial host inspection found Mac15,6 with an Apple M3 Pro, 18 GiB unified memory, macOS 27.3 build 26C5056a, and 120 GiB available. It was on AC with no reported thermal warning. Existing swap was about 5.5 GiB. Recheck the trend at admission and during full updates. These figures describe the host before training.

## Sequence and phase budget

| Phase | Active hours | Exit evidence |
| --- | ---: | --- |
| Qualification | 16 | Full-size recurrent cache and gradient parity, data replay, matched optimizer pilots, overfit and fresh-process resume |
| Main pretraining | 86 | Stable learning, measured exposure by depth and context, held-out loss, pre-cooldown recovery point |
| Context continuation | 16 | Progressively qualified full attention and paired held-out context results |
| Common SFT | 10 | Assistant-only supervision and one pinned branch point across all trained depths |
| Exact computation and demo | 4 | Model-selected audited calls, disabled and corruption controls, sequential local demo |
| Additional SFT | 6 | Control branch at matching task distribution |
| Reward training | 6 | Reward variation probe first, then matched comparison if viable |
| Evaluation and export | 12 | Frozen holdout results, fresh export reload and cached decode |
| Recovery and extensions | 12 | Measured value or recovery need |
| Total ceiling | 168 | Shared monotonic ledger |

Initialize on main with inspection and publication checks. Follow with model and cache, data and independent scoring, trainer and recovery, measured qualification, then experimental milestones. Use `uv run cahokia inspect`, `uv run cahokia storage --peak-gib 8`, and `uv run python -m unittest discover -s tests` at bootstrap. Document subsequent command invocations after implementation. Stop a run on sustained resource distress, repeated failure, nonfinite updates, or broken data signal. Budget long-run tokens from measured synchronized useful-target throughput at each shape, with reforecasts at one hour, six hours, and daily.

## Initial research decisions

These decisions combine primary-source findings with local hypotheses. Full configuration freeze follows qualification.

| Evidence | Local decision and measurement |
| --- | --- |
| [How to Loop Your Transformer v1](https://arxiv.org/abs/2610.40325v1) studies from-scratch models up to 1B parameters and 155B tokens. Middle-block reuse helps under a training-compute constraint. | Adopt shared blocks 6–7, full backpropagation, Standard depth from update one. Track residuals and paired depth changes. Avoid loop-specific trainables. |
| [Parcae v1](https://arxiv.org/abs/2604.12946v1) studies recurrent stability up to 1.3B parameters; [Closing the Loop v2](https://arxiv.org/abs/2610.00673v2) reports a 310B-token from-scratch recipe at 1.4B parameters. | Start with output projection scaling, warmup and clipping. Investigate one parameter-free blending intervention if recurrent residuals or loss destabilize. |
| [Gated Attention v1](https://arxiv.org/abs/2505.06708v1) compares attention gating at 1.7B dense and 15B MoE scale over a 3.5T-token dataset. [GQA v3](https://arxiv.org/abs/2305.13245v3) evaluates uptraining from MHA checkpoints. | Adopt the specified compact zero-initialized gate and three KV heads. Measure gate movement and saturation and qualify GQA backward independently of cache bandwidth. |
| [MLX issue 4904](https://github.com/ml-explore/mlx/issues/4904) documents plausible forward outputs with incorrect low-precision gradients at high scores in 0.32.4. | Pin 0.32.5 for qualification. Compare normalized BF16 causal GQA against explicit FP32 attention including gradients before timing; inspect exact Metal dispatch at representative lengths. |
| [Muon](https://github.com/KellerJordan/Muon) orthogonalizes momentum updates for internal matrices. | Qualify decoupled decay numerically and compare hybrid Muon with AdamW at identical initial state and exposure. Compare both wall time and tokens before freezing. |
| [PoSE v3](https://arxiv.org/abs/2309.10400v3) and [YaRN v3](https://arxiv.org/abs/2309.00071v3) extend existing model context. [RULER v3](https://arxiv.org/abs/2404.06654v3) measures several forms of long input use. | Start with a fixed position policy and real coherent long-document updates. Require paired retrieval, correction, aggregation, and abstention evidence. Set thresholds before final evaluation. |
| [L20-Edu v1](https://arxiv.org/abs/2606.22189v1) uses approximately 13B pretraining tokens on one NVIDIA L20 for a 134.5M model. | Adopt auditable source selection and split/dedup before tokenization. Establish a separate local token forecast. |
| [Shallow Training, Deep Gains v1](https://arxiv.org/abs/2612.03067v1) reports transfer to deeper rollout settings when shallow rewards are informative. | Probe Fast and Standard from common SFT; choose by informative groups per minute and compare each branch at all trained depths. |
| [Transformer VM](https://github.com/Percepta-Core/transformer-vm) describes compiled transformer programs. The [fused nanochat preview](https://huggingface.co/eastlondoner/nanochat-wasm-fused-preview-02) describes a separate computational stream. | Implement a bounded external WASM path first. Reserve trainable count and compare internal injection only if the primary path works and time remains. |
| [PreTrainBench](https://pretrainbench.org/) was inaccessible through the initial web lookup. | Verify the benchmark rules and failure cases before adopting its scoring. |

## Optimization follow-up

[Cut Your Losses v1](https://arxiv.org/abs/2411.09009v1) streams classifier tiles and avoids allocating the complete vocabulary tensor. The installed MLX fused cross-entropy has FP32 accumulation and consumes materialized logits. Profile vocabulary projection and loss independently at larger contexts before implementing a streaming variant. Validate embedding gradients from both input and output use for any change.

The installed MLX Muon couples decay into the gradient before Newton–Schulz. Cahokia disables that behavior and applies decoupled parameter shrinkage while preserving Q, K, V, output, and SwiGLU logical matrices. The preliminary five-step cost at batch one motivates accumulation and a three-step comparison before more complex polynomials. [KellerJordan/Muon source revision](https://github.com/KellerJordan/Muon/tree/f98f1cacc0263b04290753e32be8d498c1efc806)

## Reading the live compute ledger

Run `uv run cahokia campaign-report` for active seconds by phase and the remaining 168-hour budget. Each attempt contributes the elapsed time recorded by the ledger, including failed and interrupted work. The open attempt's duration reflects the latest 15-second heartbeat. Unaccounted wall time includes idle time, planning, and any time since the latest heartbeat.

## Post-append storage and time forecast

The December 6 snapshot used 13.58 GiB of the 20 GiB project cap. The local Metal capture accounted for 3.44 GiB, checkpoints occupied 7.74 GiB, and milestone files occupied another 1.55 GiB after counting shared hard links once. The broad recoverable generations each occupy about 0.77 GiB. The staged corpus occupies about 0.61 GiB, and the existing BF16 and affine bundles together occupy about 0.24 GiB. The live staging check admitted 100M IDs and estimated a ceiling of 118.6M IDs for this allocation. It reserves 2 GiB plus 40 bytes per requested ID while the most recent published tranche used about 2.14 bytes per stored ID.

| Remaining allocation | Planning case |
| --- | --- |
| Broad corpus growth | About 624M additional IDs to sustain the 86-hour broad projection. At the latest measured committed density, about 1.31 GiB before staging. Resize each later request against the live ceiling. |
| Retained pins | Up to about 3.1 GiB for four additional distinct hybrid-sized generations, using the current broad generation size as a proxy. A common SFT pin can be larger. A pin shares bytes with its rolling generation while both exist. |
| Rolling phase transitions | Keep the active phase's rolling pair plus one temporary write. Retaining each finished phase's full rolling pair adds about 1.55 GiB per hybrid pair. An FP32 AdamW generation with two dense moment tensors has a first-order estimate of 1.09 GiB. |
| Final export | Reserve about 0.24 GiB for BF16 plus affine weights at the measured early bundle sizes. Leave space for the new bundle while a previous export is retained. |

Retaining all qualification artifacts, the trace, and every future rolling generation can exceed the cap before final export. Recheck the live peak and preserve checkpointed recovery at each transition. Any cleanup needs a file-level inventory and verified pins before completed-phase or qualification-only generations can be retired. This forecast counts storage once for shared files.

At about 2,973 useful targets per active second, the 86-hour broad projection is roughly 920M targets. About 55.0M context-stage targets would then reach 10 applied targets per parameter. The unchanged length schedule assigns about 27.38M of those to 8K, below the verified 32.41M 8K capacity. The first-hour timing rates imply about 6.8 active hours of continuation, leaving about 9.2 hours of the original context allocation. This is a forecast from short qualification windows. Recheck throughput, long-window mixture, and repeated broad exposure before assigning the context schedule or moving any hours. The 168-hour ceiling and existing phase limits remain in force.

After checkpoint 7,435, an older pinned generation held its own disk blocks following rolling prune. Project allocation rose to 14.36 GiB. A live dry run admitted 90M IDs and rejected 100M IDs, for a calculated staging ceiling of 97.75M IDs. Once an independent six-hour pin occupies a further 0.77 GiB, the projected ceiling is about 77M IDs at the same footprint. Recheck before the next build. The two rolling recovery generations and named milestone pins remain retained.

The update 8,326 staging forecast estimated 37.3M targets left at the 24-hour pause and about 221M additional targets needed to reach the 48-hour review. Four successive 60M-ID tranches fit the forecast after the six-hour pin, assuming three allocated bytes per new stored ID. If another independent pin reduces headroom, eight 30M-ID tranches also fit that scenario. Either estimate gives about 25.7 active training hours from the 24-hour pause. Recalculate from the actual cursor and dry-run each build because persistent storage and yield vary.
