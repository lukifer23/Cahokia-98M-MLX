# Cahokia research figures

The first two figures report completed measurements from the broad run. The charts are versioned snapshots. The CSV files contain every plotted point along with its update range and source segment.

![Standard validation loss by source and applied targets](standard-validation.png)

[Validation measurements CSV](standard-validation.csv)

The Standard-depth validation points all use the same 72 holdout documents and 1,024-token context. At update 65,292 the outgoing and restored source events retain separate CSV rows. Their identical scores overlap in the graph. The source lines use each source's observed bytes and loss. The overall line divides summed loss by summed original bytes. The lines connect observed points for readability. They do not identify an effect of recurrent depth.

![Training throughput and update latency by recurrent depth](broad-depth-cost.png)

[Depth cost measurements CSV](broad-depth-cost.csv)

The comparison uses ten complete cycles covering broad updates 2,971–3,170. Each update contributes 4,096 useful targets. There are 30 Fast, 140 Standard, and 30 Deep updates. Throughput divides the total useful targets by the sum of synchronized update and data assembly times. The p95 is the nearest-rank percentile.

The [sustained audit CSV](broad-sustained-audit.csv) preserves two later 600-update windows from the same resumed worker. Each contains 30 complete depth cycles at 1,024 context and 4,096 targets per update. The file includes an aggregate row and a row per depth for each window. Divide useful targets by synchronized update seconds for training throughput. Data assembly is recorded separately. The p95 uses nearest rank. Clipping frequency is the number of clipped updates divided by all updates in the row.

## Rebuild from the CSV files

From the repository root, run the following with a separate, pinned plotting environment.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures
```

Checkpoint-level tables and raw log availability are described in the [paired evaluation protocol](../evaluation.md). The paired curves below use three completed subset receipts.

After at least two checkpoints have completed the same paired panel and context, pass the exported milestone table to also render the depth curves and paired prediction differences with 95% document-bootstrap intervals.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures FIGURE_OUTPUT --milestones RESEARCH_OUTPUT/milestones.csv --panel subset --context 1024
```

Use `--panel full` for the full 72-document curve. The plotter requires complete Fast, Standard, and Deep observations for every included checkpoint.

## Throughput and loss over active training

![Broad-worker throughput and Standard-depth validation loss across the first hour](active-history.png)

[Active-history measurements CSV](active-history.csv)

The first-hour timeline joins three completed broad-worker segments to their compute ledger rows. Throughput includes all charged worker time in each segment. Dashed separators mark the resumes, including the append that expanded corpus capacity to 96M IDs. A validation point is located within bounds set by logged update and data times and the segment's total charged time. The older logs lack exact evaluation timestamps, so the plot shows horizontal timing bounds. Pauses between worker segments contribute no active time.

Rebuild from the checked-in CSV with the command below. The original CSV was exported with `uv run python scripts/export-active-history.py broad-first OUTPUT.csv --through-update 2622`. That command requires local logs and ledger records.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures --active-history docs/figures/active-history.csv
```

## First paired depth results

![Held-out loss at Fast, Standard, and Deep on the same passages](paired-depth-subset-1024.png)

![Paired loss change with uncertainty for each additional depth](paired-effects-subset-1024.png)

[Sanitized paired measurements CSV](paired-language-subset.csv) · [Revision and configuration metadata](paired-language-provenance.json)

Join the paired CSV to the metadata by `metadata_id`. The metadata gives the training and evaluation revisions separately, plus the panel fingerprint, corpus-prefix and tokenizer hashes, checkpoint configuration, and software versions. The earliest checkpoint has no recorded prefix hash. The update 2,622 checkpoint records a dirty training checkout.

The same 12 passages, four per source, were evaluated at pinned broad updates 261, 2,622, 4,767, 15,939, and 65,292. Curves connect measured points. Bands describe stratified document variation within this run. At update 4,767 Standard improved on Fast in all 12 passages. Deep slightly increased overall loss relative to Standard.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures --milestones docs/figures/paired-language-subset.csv --panel subset --context 1024
```

## Full language and Python checkpoint review

![Same-weight depth comparison on the full language holdout](paired-depth-full-1024.png)

![Paired differences for the full language holdout](paired-effects-full-1024.png)

[Full language measurements CSV](paired-language-full.csv) · [Python checkpoint comparison CSV](python-checkpoint-comparison.csv)

The full language figures cover pinned updates 4,767, 10,629, 15,939, and 65,292 on the same 72 documents. The Python comparison reports cross-checkpoint changes on two panels at Standard depth. Its intervals resample repositories. Both source and evaluation revisions belong to the original checkpoint records described in the [research report](../research-report.md#python-decision-at-update-10629).

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures --milestones docs/figures/paired-language-full.csv --panel full --context 1024
```
