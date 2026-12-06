# Preliminary qualification

The commands below run the full-size recurrent model on real local FineWeb-Edu tokens. They run at Standard depth with BF16 model computation, FP32 master weights, and FP32 gradient accumulation. Each optimizer pilot starts from the same seeded initialization and corpus cursor.

```sh
uv run cahokia prepare-fineweb --documents 4096
uv run cahokia qualify --recipe hybrid --steps 24 --repeat
uv run cahokia qualify --recipe adamw --steps 24 --repeat
uv run cahokia qualify --recipe hybrid --steps 16
uv run cahokia qualify --recipe adamw --steps 16
```

Run corpus preparation once per artifact directory. Logs are written under `CAHOKIA_HOME/runs/qualification`.

| Pilot at 512 tokens, batch one | Hybrid Muon | AdamW |
| --- | ---: | ---: |
| Repeated-batch loss, first → update 24 | 10.1747 → 0.0001 | 10.1747 → 2.6680 |
| New targets, mean loss over last 4 of 16 updates | 7.9301 | 8.0053 |
| Median synchronized update after first update | 0.604 s | 0.148 s |
| Useful targets per second at those medians | 847 | 3,460 |
| Peak MLX allocation in the fresh-token pilot | 2.64 GiB | 2.54 GiB |

The tiny pilots establish a functioning signal and show that five full-precision orthogonalization steps are expensive at this effective batch. The repeat condition measures memorization. The fresh-token pilot has only 8,192 useful targets per optimizer. It cannot resolve held-out quality or support a recipe freeze. Context and gradient accumulation affect optimizer amortization and will inform the next comparison.

## Fresh-process recovery

```sh
uv run cahokia qualify --recipe hybrid --steps 3 --checkpoint-run resume-example
uv run cahokia qualify --recipe hybrid --steps 2 --checkpoint-run resume-example --resume
```

Each example run needs a new local name. A generation stores the model once, optimizer tensors, completed update ID, exact source cursor, seed, schedule, corpus and tokenizer digests, and code provenance. The checksummed generation is flushed and published before the latest pointer changes. The restore path scans generation names and verifies checksums. Checkpoints are under `CAHOKIA_HOME/checkpoints`.

The first fresh-process comparison detected a resumed warmup rate that was multiplied twice. After capturing the base rates before restore, updates 4 and 5 matched uninterrupted cursor, depth, loss, and gradient norm. All 110 model tensors and 142 optimizer tensors matched uninterrupted execution bit for bit by name, shape, and dtype. Full hybrid generations were about 0.774 GiB and the verified writes took about 1.1–1.4 seconds under these local conditions. A disposable recovery test also restored the older verified generation when the newer optimizer file was truncated, the pointer was stale, and an interrupted staging directory was present.

## Initial context measurements

Three-step hybrid Muon completed native Metal backward and full optimizer updates at 2,048 tokens. After the first update, the two 2,048-token updates took 0.824 and 0.815 seconds, with 2.90 GiB peak MLX allocation. At 1,024 tokens with four microbatches per update, the median synchronized time after the first update was about 1.30 seconds for 4,096 useful targets, or about 3,160 targets per second. Peak MLX allocation was 3.01 GiB. These are short compute checks. Sustained throughput, useful long context, and the final token forecast remain open.
