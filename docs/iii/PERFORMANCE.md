# Cahokia III engineering measurements

## Public CPU profile · December 14, 2026

M3 Pro, MLX 0.32.5, production parameterization, public inputs, random initialization. All times below are milliseconds. Each column reports medians over three independent fresh processes with a single precision setting. The profile synchronizes each component. It includes no campaign step and checks both state digests. Repeat the following commands sequentially three times.

```sh
uv run --frozen python -m tests.iii.test_profile
uv run --frozen python -m tests.iii.test_profile --bf16
```

The first two 128-position, single-row microbatches use Standard depth and the same global denominators. The second accumulation includes tree addition. Each optimizer group consumes real clipped gradients in separate scratch state containers. The profile discards the proposed parameters. Group times are eager isolated costs. Neither the total nor the fractions estimate compiled Metal throughput. BF16 denotes compute precision. Weights, gradients and optimizer state here remain FP32.

| Component | FP32 | BF16 |
|---|---:|---:|
| First gradient | 164.078 | 218.503 |
| Second gradient | 125.164 | 173.648 |
| Second gradient accumulation | 15.328 | 15.439 |
| Gradient reduction | 20.922 | 20.738 |
| Clipping | 7.129 | 7.064 |
| Muon, 84 matrices | 746.470 | 748.663 |
| AdamW, tied embedding | 32.891 | 32.759 |
| AdamW, remaining 34 leaves | 2.456 | 2.444 |
| Finite scan, initial state | 199.072 | 198.578 |
| Prefix, 35 tokens | 21.161 | 30.552 |
| Marker through logits | 7.680 | 21.782 |
| Wait for writer | 2.813 | 9.136 |
| Writer scores to host | 0.073 | 0.065 |
| Decode, execute and verify proposal | 0.295 | 0.299 |
| Result vector | 0.018 | 0.018 |
| Verified reference | 0.074 | 0.070 |

The dispatch example uses one supplied marker. Host and executor times are nested in the marker time. The reference time is the median of five verified program executions. The writer's proposed tape executed successfully, which says nothing about task correctness. Each profile took about 2.706 or 3.095 seconds respectively.

## Inference cache decision

One real global attention layer, batch one. Prefill measures attention over the given input length after Q/K/V projection. Expanded and grouped measure only the single-query attention primitive. Append and pre-sized measure only extending the two tensors and segment tags. Decode includes RoPE, append, causal mask, attention and the resulting cache view. The pre-sized candidate uses a buffer with 64 spare positions while keeping its predecessor alive. Report medians of five repeats in each process. The last two columns cover a separate compiled one-query probe, first call and median of three subsequent calls. Production generation uses eager MLX.

| Compute | Keys | Prefill | Expanded | Grouped | Append | Pre-sized | Decode | Pre-sized decode | First graph | Reused |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 256 | 1.772 | 0.159 | 0.062 | 0.061 | 0.042 | 0.207 | 0.209 | 0.555 | 0.059 |
| FP32 | 1024 | 20.356 | 0.552 | 0.136 | 0.152 | 0.056 | 0.324 | 0.241 | 0.180 | 0.124 |
| FP32 | 2048 | 65.032 | 1.105 | 0.269 | 0.287 | 0.088 | 0.500 | 0.321 | 0.264 | 0.208 |
| BF16 | 256 | 4.896 | 0.164 | 0.079 | 0.056 | 0.036 | 0.219 | 0.247 | 0.594 | 0.072 |
| BF16 | 1024 | 70.518 | 0.573 | 0.160 | 0.139 | 0.056 | 0.329 | 0.350 | 0.209 | 0.141 |
| BF16 | 2048 | 207.205 | 1.246 | 0.353 | 0.234 | 0.063 | 0.483 | 0.492 | 0.367 | 0.249 |

MLX traced once per distinct key length in the probe. Short queries can use the existing three KV heads by folding groups of four query heads into the row dimension. This removes explicit repetition of the history. Maximum observed expanded versus grouped difference was 2.39×10⁻⁷ in FP32 and zero for these BF16 inputs. Independent CPU gradient comparisons cover one, three and eight query positions and multiple histories. The expanded path remains the reference. Keep ordinary concatenation for the live cache. Pre-sizing sped up isolated append but failed to improve full BF16 decoding in these trials, and the limited FP32 gains at long lengths do not justify a second production strategy. Retest on the target device before drawing a device performance conclusion.

An active global KV slot requires two 192-channel vectors and an int32 tag per position, 772 BF16 bytes or 1,540 FP32 bytes. Standard has five global invocations. Local attention exposes at most 256 positions per invocation. These logical sizes exclude views retaining larger allocations, delta carry, convolution, reader, allocator cache and execution workspaces. Doubling global context does more than double the pairwise attention work. A single layer at 2,048 keys is not evidence for long-context training or useful recall.

## Disposable first boundary

```sh
CAHOKIA_III_BOUNDARY_CPU=1 CAHOKIA_III_TIMINGS=1 uv run --frozen python -m unittest tests.iii.test_boundary
```

One public FP32 eager opening application on 16 × 128 at Standard and a second application in a fresh process. On this invocation the first synchronized step was 2.420 s, including 1.454 s for forward, backward and accumulation, 0.028 s for reduction and 0.938 s for optimizer application **including** the mandatory full-state check. Preparation took another 0.0037 s. A separately timed extra full-state scan of the changed tensors took 0.198 s. It cannot establish the isolated marginal cost inside a compiled update. The additional scan runs only on the first application. The normal integrity check stays in every step.

The second publication took 2.298 s including digest and read-back verification through the generation inspection. The generation occupied 692,784,741 logical file bytes, including 692,754,468 tensor bytes. Restoring and authenticating the updated state took 1.030 s. The subsequent synchronized step took 2.394 s. This ephemeral test discards the new in-memory state and deliberately damages only its disposable copy to exercise recovery. It has no training or promotion authority.

After the parent verification change at `dac0e44`, repeating the check at `0c3c83e` measured 2.370 s for the first step, 2.691 s to publish, 0.989 s to restore and 2.385 s for the continuation. The extra finite scan took 0.195 s. Both sets of figures are single CPU observations. Retain the parent integrity check.

## Device verification still required

The separately authorized qualification runs all six stream/depth specializations, recording each synchronized microbatch and accumulation, the isolated transform costs on actual opening gradients, writer dispatch and cache comparisons. Timing includes real graph creation on first use, with no inferred compile-time subtraction. The preflight has extra barriers. It does not estimate normal throughput. Use `run-report` for those timings, actual measured first post-update scan, production step components, saves, restores and assessment charges. Investigate a sustained 5% throughput loss against a matched qualified baseline and pause for diagnosis at 10%. The project has no measured III training baseline yet. Compare charged and synchronized rates separately, retaining data, validation, recovery, compilation and startup costs.

## Production Metal opening · December 14, 2026

Native Apple M3 Pro with 18 GiB unified memory, MLX 0.32.5. [Source ef82052](https://github.com/lukifer23/Cahokia-98M-MLX/tree/ef82052b28ef84a3356770a783b7ccf3a0426309) used the [production corpus](DATA.md#production-corpus--december-14-2026) and the unchanged 79,946,240-parameter model. The initial and final read-only digests of the preflight agreed. All three depths used compiled BF16 computation with four 1 × 1,024 natural microbatches and four 4 × 128 event microbatches per gradient. A single short measurement at each setting includes specialization and warm-up.

| Depth | Natural objective | Event objective | Cache wrap relative error | Message gradient norm | Reader gradient norm | Writer gradient norm |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 10.1844 | 12.9340 | 0.01136 | 0 | 1.2283 | 7.3584 |
| Standard | 10.1995 | 12.9121 | 0.01195 | 0.3178 | 1.2281 | 7.3584 |
| Deep | 10.1926 | 12.9698 | 0.01205 | 0.3143 | 1.2399 | 7.3584 |

The three component norms are from event gradients before clipping. Standard clock and bridge norms were 3.0271 and 0.8757. Short prefix and writer mismatches were zero. Maximum absolute short cached discrepancy was 0.0625. The wrap check crossed a document reset and used the existing BF16 relative limit of 0.05. The initial Standard second-pass message was 1.00% of anchor RMS on the return probe. It had a measurable gradient. Its usefulness requires matched outcomes.

**Opening learning.** The same 16 examples appeared 16 times. The Standard probe objective fell from 12.909729 to 0.608883, passing both ≤1.0 and ≤20% of initial loss. The differentiated first objective was 12.912065. The value used for the predicate is the separately reproduced no-gradient probe. The opening supplied 1,136 assistant, 768 field and 832 role labels. There were zero fresh broad updates in this proof.

**Recovery.** Rows 345 and 346 charged 24.017 and 47.663 seconds against the same 600-second deadline. The worker saved at update 1, replaced its process image, restored the same weights, moments and counters in 2.58 seconds and matched the next batch, rate, depth and probe loss. The first forward/backward after restore took 19.74 seconds. The following three took 0.418–0.421 seconds. The worker authenticated both rolls (2 and 16), retained the `opening` pin and released both locks. Broad row 347 then restored update 16 with the same tensor digests and probe. It applied Deep text update 17 from offset zero and saved the covering generation in 4.05 seconds. The first fresh procedural update was 28.

**Isolated costs.** Preflight retained the old parameters and optimizer. A single synchronized transform took 300.3 ms for the 84 Muon matrices, 18.6 ms for the tied embedding and 2.4 ms for the 34 other AdamW leaves. Clipping took 12.0 ms and the full finite scan 37.1 ms. These eager measurements cannot be added to predict compiled update latency. One marker-to-logits path took 8.18 ms, including a 2.79 ms writer wait and 0.35 ms dispatch. A single global layer at 1,024 positions took 0.422 ms median for growing-cache decode versus 0.491 ms with reserved storage. At 2,048 the values were 0.510 and 0.515 ms. Keep the current cache and integrity checks.

**Inactive numerical paths.** A read-only comparison of the opening and first covering roll found zero ordinary-text gradients on the reader, bridge and writer. The stored relative L2 changes were 0.1243%, 0.0982% and 0.0496% respectively. We compared the relevant FP32 tensor ranges in the two published files and the first text receipt before rotation. The auxiliary AdamW group has zero decay and retained moments from the opening. This observation is consistent with moment-driven updates. The covering roll rotates, so reproducing that single-step difference requires the original pair. No optimizer settings changed. No downstream damage or benefit follows from that displacement measurement alone.

| Evidence | SHA-256 |
|---|---|
| Training lineage | `7af2bf6e483470949cb0ad05a743bc42c811be1359f674ee3c67a47aab61238c` |
| Initial calibration | `7393367d770ad9e0ca023a046ce79a9d270378d63a123712f963414410d05075` |
| Fresh-process restore | `ccd9cce7aea47db484573fa6e4cce0c9b81fddf30a6ecb7b0ae75914f9ca4e3d` |
| Opening certification | `b9003b7220f2175a37a701834a356addb3e2bfda34a2f730fc69ba2aed4a0ca5` |
| Opening state | `3afc0858c52fcd8de659a64d0b2c0817feaddfb4f8ff06eb6dc60e016edce1d1` |
| Opening model tensors | `1cc64600033c90c8d36db35ab65cffce3a2f8cd4920b644a94413906762ab67a` |
| Opening optimizer tensors | `7c6d8ec4fcd8d7a4f08b2ee442f5b164b4ea5f6b1c7b4b929e52b5ecb6ccb6c0` |
| First broad covering state | `22a795d9a7bc500bcc845e9a62f2f79a1db48a4adb50c2d489beda11f30f45f5` |
