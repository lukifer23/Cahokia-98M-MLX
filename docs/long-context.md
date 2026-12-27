# Long-context continuation

## Cahokia IV

[Assembly](iv/BUILD.md#feasibility-on-an-18-gb-m3-pro) implements a 16,384-position backbone limit. Verified native backward passes reached 8,192 natural and 1,024 structured positions. At the [operator pause](iv/BUILD.md#current-execution), actual training reached 2,048 natural and 512 structured positions. The [training schedule](../src/cahokia/iv/schedule.py) reserves longer examples for later stages. A long text update still scores only 4,096 new targets. An 8,192-position example adds unscored history from the same document. Effective context needs evaluation. All continuation procedures below are historical.

## Cahokia II

At a released checkpoint use the [numerical review](evaluation.md#released-checkpoint-diagnostics) before considering continuation. The [comparison](../src/cahokia/eval/ii_numerics.py) uses 2,053 positions from a verified training document and checks packed against activation-recomputed execution. It compares all gradient leaves, global relative norm, cosine, loss and hidden states at each depth. Investigate relative hidden error ≥2%, relative gradient error ≥5%, cosine ≤0.998 or loss gap ≥0.01 nats. These are discrepancy screens, not quality guarantees. The separate [delta test](../tests/test_delta.py) requires a final read to differentiate through earlier tile writes, including overwrite and reset cases.

The cache test starts with 255 positions, crosses the local window one token at a time and checks the supplied marker and writer against full execution with a document reset. Local caches retain 256 positions and global caches keep the request history. Each invocation has separate storage. The II attention path concatenates old keys and values, and short queries explicitly repeat KV heads fourfold in FP32. Report logical slot bytes separately from the allocator peak. Views can retain larger buffers. Timing here includes synchronization and diagnostic work. Profile before changing storage.

At [day one](qualification.md#day-one-qualification), the reset comparison exposed a numerical coupling in the chunked delta scan. After correction, ledger row 210 passed at every depth on the same checkpoint. The [public reductions](figures/ii-periodic.json) include both gradient and cache measurements. These are individual synchronized diagnostic passes with no warmup exclusion.

| Depth | Gradient relative error | Cached tail relative error | Logical cache bytes | 255-token prefill (ms) | 162 incremental positions (s) |
|---|---:|---:|---:|---:|---:|
| Fast | 0.00675 | 0.00602 | 2,081,856 | 20.27 | 1.044 |
| Standard | 0.00701 | 0.00553 | 2,600,388 | 23.58 | 1.188 |
| Deep | 0.00665 | 0.00571 | 3,118,920 | 28.08 | 1.362 |

Peak allocation across the full numerical check reached 3.75 GiB at Deep. This includes gradient work. No sustained optimizer or distant retrieval result follows from that test.

The current run trains on 1,024-token natural sequences. The decoder accepts up to 8,192 positions. No useful long-context claim follows from this limit. Counting each candidate length independently over the same 24 parts yields the capacities below. Rows overlap in documents and must never be added. These include document controls, not a semantic coherence judgment. The assigned buckets in the later historical inventory are smaller because each document is allocated once.

| Length | Eligible documents | Complete windows |
| ---: | ---: | ---: |
| 1,024 | 263,647 | 600,291 |
| 2,048 | 102,666 | 201,992 |
| 4,096 | 37,611 | 62,287 |
| 8,192 | 12,251 | 16,599 |
| 12,288 | 5,487 | 6,777 |
| 16,384 | 2,747 | 3,200 |

[Reproducible counts](figures/ii-opening.json). Each document supplies floor((IDs − 1) / length) nonoverlapping windows. The last two rows exceed the original broad decoder limit. The continuation configuration accepts both lengths.

### Measured backward cost

The first-2m pin was loaded with the hybrid optimizer on the M3 Pro for a read-only measurement. All inputs start at the same position in the first 16K training window of the 16K allocation. Each length uses a single sequence at Standard depth. The clock has no external features, and no program is inserted. Single-document global attention uses a causal mask. Activations are recomputed, the vocabulary loss is tiled, and the derivative excludes integer labels. The completed implementation also passes the FP32 memory matrix between 1K tiles inside the delta block without detaching it.

| Tokens | Peak GiB before delta tiling | Peak GiB after | Seconds after | NLL after | Gradient L2 after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1.97 | 1.97 | 0.342 | 6.272835 | 1.438243 |
| 2,048 | 2.61 | 2.04 | 0.933 | 6.156772 | 1.143206 |
| 4,096 | 4.99 | 2.50 | 1.565 | 6.244775 | 1.456533 |
| 8,192 | 13.17 | 4.15 | 3.367 | 6.378692 | 0.999224 |
| 12,288 | — | 4.53 | 6.142 | 6.305777 | 0.988003 |
| 16,384 | — | 5.68 | 9.198 | 6.306435 | 0.962793 |

[Receipts, sessions 189 and 191](figures/ii-opening.json) · [Figure](figures/ii-context.png) · [Method and limitations](research-report.md#backward-memory-at-long-sequence-lengths). Each row includes any first-use compilation, loss, backward and norm synchronization. The earlier attempt stopped after exceeding the memory threshold at 8K. That limit is checked after each measurement and cannot prevent a transient peak. The new path matched the ordinary 1K hidden states on this prefix. A single gradient measurement cannot qualify sustained memory, Deep, a complete optimizer step, restart at length or useful long-context behavior. No broad positions were consumed.

### Disjoint II windows

The 16K policy applied to the same 24 verified parts yielded these counts. Unlike the overlapping counts above, a document contributes to just one row. The last column illustrates demand and does not assign a training budget.

| Width | Assigned documents | Available windows | Requested windows in 256 updates |
| ---: | ---: | ---: | ---: |
| 1,024 | 177,361 | 212,520 | 304 |
| 2,048 | 55,135 | 61,918 | 176 |
| 4,096 | 21,009 | 22,230 | 72 |
| 8,192 | 5,669 | 5,837 | 34 |
| 12,288 | 2,292 | 2,340 | 32 |
| 16,384 | 2,181 | 2,548 | 72 |

Reproduce with `uv run --frozen cahokia context-inventory --ii --max-context 16384 --updates 256 --broad-targets 2002944`. There was no shortfall. At this early cursor 2,048 requested targets would repeat. The overlap grows as the broad stream advances. Recompute it before the stage change. Of 41,746,432 available targets at 16K, Python accounts for 11,452,416 (27.4%), so the length curriculum can change domain exposure.

### Cahokia II continuation procedure

Inspect the verified, disjoint allocation with `uv run --frozen cahokia context-inventory --ii --max-context 16384 --updates 256`. This is an illustrative demand calculation. Pass the latest natural-text cursor with `--broad-targets` to estimate repeated exposure. Independent capacities above overlap. The actual scheduler assigns each document to exactly one length with a deterministic source-cursor hash and rejects a shortage before the stage changes.

At the end of broad training, after a verified managed pause, `uv run --frozen cahokia continue-ii --max-context 16384 --updates N` commits the stage change for the selected number of updates. The CLI requires a released optimizer boundary. It validates the corpus chain, reserves space for a retained broad endpoint and temporary save, pins `broad-end`, archives the broad config and continues the same parameter and optimizer leaves. Choose the update count and maximum using the measured time allowance and inventory at that boundary. Subsequent recovery uses `resume cahokia-ii`. No stage transition is needed for a read-only length measurement.

The [schedule](../src/cahokia/data/context.py) rehearses shorter lengths and introduces 2K, 4K, 8K, 12K and 16K in that order. With maximum 16K the first 12K and 16K updates are 50 and 66 within the stage. Each length independently cycles through depths 2, 1, 2, 3. Updates up to 8K contain 8,192 targets. A 12K or 16K update contains exactly one full window and 12,288 or 16,384 targets. Recovery checks the sum by length against the actual prefix of the schedule, and the optimizer update number continues across phases.

The [document path](../src/cahokia/training/long_document.py) uses activation recomputation per block and 512-position output tiles. It omits the global segment mask only on verified single-document rows. The original packed training path retains segment boundaries. A new depth checks its 1K prefix against the original forward path. Keep the 11 GiB process limit. Record memory, gradient, repeated targets and short-context scores at each stage. Successful arithmetic at a sequence length does not establish retrieval at that distance.

## Cahokia I and shared infrastructure

The first broad run used 1,024-token examples. The context stage starts from a pinned broad checkpoint, including its hybrid Muon moments and step counters, and preserves the fixed tokenizer, RoPE, and recurrence architecture.

```sh
uv run cahokia context-inventory
uv run cahokia context-inventory --updates 40 --max-context 8192
uv run cahokia launch-context CONTEXT_RUN PINNED_BASE --updates 40 --max-context 8192
uv run cahokia run-report CONTEXT_RUN
```

Use the bounded 40-update schedule to qualify physical Metal updates for the three larger shapes before committing the long-context allocation. Schedule this work at a checkpoint review when the broad worker has released the compute lock. The procedure preserves the selected base. Use a separately named production run after checking the measured latency, memory, and held-out trajectory.

The first 16 updates mix 1,024 and 2,048 inputs. The next 16 introduce 4,096. A subsequent cycle includes 1,024, 2,048, 4,096, and real 8,192-token causal examples. Each update has 8,192 useful targets with a single sequence per microbatch. At 8,192 that is one microbatch. The schedule keeps short inputs in circulation. The staged `context-depth-by-bucket-v2` policy indexes the existing depth cycle by occurrence within each length. Every complete 20 occurrences at one length contain 3 Fast, 14 Standard, and 3 Deep updates, even when the length and depth cycles share factors. All 20 starting phases passed enumeration on the real 6,484-update window schedule. Window addresses and resume cursors are unchanged. Legacy checkpoints without a depth policy retain their original global update schedule. The v2 policy awaits a real 8K optimizer update at each depth during a released slot.

The reader assigns each indexed training document to a single length bucket. Each example consumes consecutive tokens and a next-token target from that same document. It rejects an undersupplied schedule before loading the base. Selected broad documents can be re-exposed in this stage, and the accounting treats that as repeated exposure. The fixed corpus manifest and deterministic window order make the update cursor replayable. At the first-hour review, the two-tranche 8K inventory held 995 documents with 1,304 usable windows and 10,682,368 targets. The [post-append inventory](#inventory-after-the-200m-id-corpus-append) supersedes that snapshot.

Use a separate small evidence-based instruction mixture to test distant-evidence retention. The independent capability panels contain paired short and long cases for development and final evaluation. The staged language monitor uses the same frozen four-per-source panel as the paired review. It reports short context throughout and adds the longest context after a real update at that length. First-hour monitor results use the historical selection. It does not establish usable long context by itself. [Evaluation protocol](evaluation.md)

The worker tracks time, exposure by context and depth, Metal peak, and process memory. Full optimizer updates need to fit normal resource guards. If 8K memory is the bottleneck, measure the saved activations and test selective recomputation before making an architectural change. The 12K stretch follows a successful measured 8K run.

Select `--cooldown-updates` from the remaining token forecast. Continuation keeps the base group rates before cooldown and decays toward 10% by a cosine calculated from accepted updates, each worth the same 8,192 targets. When decay follows a stable interval, a verified pre-cooldown generation is pinned before the first decayed update. If the entire stage is a cooldown, the required pinned base is the pre-cooldown point. Preserve a named final base and score it before common instruction tuning.

## Capacity check for the first review

The first-hour 96.0M-ID broad corpus covers the 40-update qualification schedule, including four full 8,192-token updates. For the planned 40M-target context stage, that same schedule would assign about 19.87M targets to 8,192-token windows. That inventory contained 10.68M targets at that width, with adequate supply at 1,024, 2,048, and 4,096. Re-run `uv run cahokia context-inventory` after adding broad tranches and confirm the final full schedule fits before starting sustained continuation.

Use `cahokia context-inventory --updates 4883 --broad-targets BROAD_CURSOR` to assess the whole 40M-target schedule. The inventory reports eligible windows by source, any per-width shortages, and which scheduled token positions overlap the broad-training prefix. At the first-hour cursor the verified 8K pool comprised 6.21M educational, 2.38M encyclopedic, and 2.09M code targets. The broad run stays at 1K. The completed append expanded the long-document inventory as shown below.

## Long instruction tuning

`cahokia prepare-sft` writes a separate `instructions-v3` corpus. Its builder and trainer admit an 8,192-token bucket. Both training record families have qualified examples with more than 4,096 tokens between required facts. Encoding with the campaign tokenizer placed the inspected examples at 6,338 and 6,065 total tokens, and CPU batch checks confirmed external tool results, the user prefix, and padding were masked out of next-token loss. Full-corpus staging and masked Metal training await their scheduled slot. Existing v1 and v2 artifacts and managed resumes retain their original limits and paths.

Arithmetic training now balances tool assistance and second-operand sign within the operation. The v3 manifest records standalone arithmetic counts by operation, sign, and assistance. It also audits assisted and unaided record calculations by family and document length. In 4,096 generated training examples, the assisted and unaided counts differed by at most one in each of the six family and length combinations.

## Active-time estimate from the first-hour qualification

The 40-update continuation ran for 114.7 charged seconds, of which 107.6 were synchronized update time. Observed useful targets per synchronized second were 3,434 at 1K, 3,397 at 2K, 2,922 at 4K, and 1,875 at 8K. To estimate a longer run, sum the scheduled targets at each width divided by its measured rate, then multiply by 114.7 / 107.6 for the observed overhead. This is provisional because the qualification contains four full 8K updates.

| Continuation scenario | Equal-target updates | Required 8K targets | Estimated active time |
| --- | ---: | ---: | ---: |
| Approximately 40M total targets | 4,883 | 19.87M | 5.0 h |
| Approximately 53.1M total targets | 6,484 | 26.43M | 6.6 h |

At the early projection of about 922M broad targets, the 40M scenario reaches roughly 9.87 targets per parameter. The 53.1M scenario would reach roughly 10.0 if broad throughput and context inventory support it. The first-hour 8K pool had 10.68M eligible targets. Both scenarios fit after the append described below. Count overlap with the actual broad cursor separately. No phase allocation, recipe, or continuation target has been changed. Recalculate from the six-hour result and the post-append inventory before choosing the production schedule.

### Inventory after the 200M-ID corpus append

At the 296.02M-ID corpus snapshot, window counts supported both continuation scenarios. The 53.1M-target scenario has 5.98M eligible 8K targets in reserve.

| Context | Verified target capacity | Demand for 6,484 updates |
| --- | ---: | ---: |
| 1,024 | 64.90M | 13.28M |
| 2,048 | 38.16M | 6.73M |
| 4,096 | 28.86M | 6.68M |
| 8,192 | 32.41M | 26.43M |

The 8K pool contains 20.50M educational, 5.05M Wikipedia, and 6.86M code targets. At the expansion checkpoint's broad cursor, 3.12M scheduled targets in the 40M scenario repeat already seen broad positions. Recompute that count at the actual phase transition because the broad cursor continues to advance. The 10-target-per-parameter projection counts applied targets and includes repeated exposure. This capacity check does not select a new phase budget.

## Inventory after part 23

`uv run --frozen cahokia context-inventory --updates 6484 --broad-targets 365907968` counted 24 verified parts. Each document contributes to exactly one length bucket. Each window supplies the full number of shifted targets within one document. This rules out concatenating shorter unrelated documents to reach the desired length. It does not guarantee semantic coherence.

| Length | Assigned documents | Nonoverlapping windows | Available targets | Scheduled targets | Already in the 89,333 broad prefix |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 177,490 | 214,979 | 220,138,496 | 13,279,232 | 4,769,792 |
| 2,048 | 55,203 | 62,539 | 128,079,872 | 6,733,824 | 2,416,640 |
| 4,096 | 21,171 | 22,973 | 94,097,408 | 6,676,480 | 2,449,408 |
| 8,192 | 9,783 | 13,250 | 108,544,000 | 26,427,392 | 9,969,664 |

At 8K, Python supplies 23,543,808 available targets (21.7%), more than twice its broad share. Wikipedia supplies 13,934,592 (12.8%). Measure the actual scheduled mix before starting continuation. This inventory is a capacity calculation. Repeat the exposure calculation at the selected broad checkpoint.
