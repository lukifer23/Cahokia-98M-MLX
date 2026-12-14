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
