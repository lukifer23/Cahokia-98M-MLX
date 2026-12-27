# Cahokia research figures

## IV Assembly

[Illustrated interim study](../Cahokia-IV-Assembly.pdf) · [Learning figure](iv-learning.svg) · [Training](iv-progress.json) · [Gradients and motion](iv-health.json) · [Cost forecast](iv-forecast.json) · [Opening review](iv-opening.json) · [Main decision](iv-main.json) · [Grounding repair](iv-repair.json) · [Development review policy](../iv/REVIEW.md) · [Current handoff](../iv/BUILD.md#current-execution).

The [operator pause](../iv/BUILD.md#current-execution) closed row 60 at 109,545. In `iv-progress.json`, `managed_pauses` records each signal-driven save with its own job’s final applied position, the published position and the preceding save. The first stop preceded the repair. The second ends this snapshot. The forecast’s UTC estimates assume uninterrupted work from that checkpoint and are no longer expected dates.

The paper reads the committed training record, material summaries, engineering checks and historical aggregates. The learning figure uses completed, disjoint training windows and a fixed language sample. A trailing partial window appears separately in the data. To verify these reports without a checkpoint, run the following from the repository root.

```sh
uv run --frozen python -m scripts.iv_progress --check docs/figures/iv-progress.json
uv run --frozen python -m scripts.iv_health
uv run --frozen python -m scripts.iv_forecast
uv run --frozen python -m scripts.iv_review opening --check
uv run --frozen python -m scripts.iv_review main --check
uv run --frozen python -m unittest tests.iv.test_progress
uv run --frozen python -m scripts.iv_learning > /tmp/iv-learning.svg
cmp docs/figures/iv-learning.svg /tmp/iv-learning.svg
uv run --frozen python -m scripts.iv_paper --html /tmp/iv.html --pdf /tmp/iv.pdf
```

On the training machine, set `REPORT` to an existing private directory outside the executable. From the separate reporting checkout run `nice -n 15 python -m scripts.iv_health --capture "$REPORT"` and `nice -n 15 python -m scripts.iv_forecast --capture "$REPORT"` with the frozen environment. Use a heartbeat that covers the checkpoint. This reads the authenticated parent chain and verifies natural training index hashes without opening the blind split or loading a model. Review the resulting aggregates before publication.

Public review replay checks the [frozen denominators](iv-review-design.json), proof counts, paired changes, language arithmetic and checkpoint transition. The [private verification](../iv/REVIEW.md#checking-an-actual-review) also reruns the selected programs and checks their traces and semantic evidence. The opening report separates the predeclared screen from exploratory wording and clock diagnostics. Its continuity section records the verified transition to update 30,684. The main report checks the same 64 worlds and all 320 separately. It includes the 81,068 to 81,069 transition, return controls and exploratory counts from decoding the 83,162 training requests with program labels through main. The current training capture spans both executable revisions. The original [main-review snapshot](https://github.com/lukifer23/Cahokia-98M-MLX/blob/e0d006aaa10da9ece085f0ed9149b70da195c1b2/docs/figures/iv-progress.json) ends immediately before that review.

The [repair record](iv-repair.json) links the incoming checkpoint, matched frozen probes, changed material, verification and the covered restart. The material and schedule checks reconstruct the old denominators from the saved prefix and unused original batches, then compare the actual suffix with the new plan. Generated-prefix labels depend on the model. Public replay checks their realized totals separately. Private tensor restoration and the original development traces stay local.

The health report separates the shared ramp, remaining event ramp, all work after both ramps, and two disjoint 2,048-step comparisons. Phase numbers follow the zero-based schedule. Each component's RMS is the square root of summed preclip squared norms divided by applications and parameter count. Tensor-level gradients within a pooled component are unavailable. Motion is the observed change norm divided by the pre-update norm on instrumented steps. Missing samples stay missing. Each loss uses its actual eligible labels. A joint write conditional on the right operation allows valid commutative swaps. The review measures first-instruction operand pairs separately. For each event group the tail diagnostics use chronological successors in that same group. A peak at the end of a group has no observed successor.

The [assignment audit](../iv/REVIEW.md#matching-records) used `--binding-window 2049 4096 --binding-window 28636 30683 --binding-window 54287 58382 --binding-window 76973 81068 --binding-window 96261 100356` on the health capture. Use the final `first` and `last` in `binding_windows` for the later range with a further `--binding-window`. For the historical snapshots use the ranges recorded in the corresponding revision. Each range uses only training material. Pair frequencies count the lower triangle of eligible entity occurrences. The [motion record](iv-binding-motion.json) compares two then-current generations. After verifying the receipts and file checksums we read the selected FP32 SafeTensors arrays, measured the RMS of the difference divided by the earlier weight RMS, and counted nonzero entries in the second generation's group-three AdamW moments. This measures net movement across 42 event steps. Those rolling weights have since rotated. The public record supports inventory and arithmetic checks.

Timing windows cover consecutive blocks of 400 committed updates. The trailing partial interval is separate. UTC intervals begin with the initial committed generation and use consecutive journal append times, so they include saves, reviews, restarts and sleep. An interval over 15 seconds describes a gap without assigning its cause. Synchronized device times come from the step reports. Only the active ledger charges compute. For each resumed job, `to_first_append` is the UTC interval from process admission to its first committed journal entry, including verification, compilation and the step. The separate `step_seconds` covers the synchronized update. Neither interval is an extra ledger charge. Swap growth is relative to the first observation in each job.

The cost report uses all actual 400-step blocks and cumulative warm timings by stream, depth, context and generated prefix. Eight warm measurements on the corrected event graph take precedence over the pooled timing of the same shape. With fewer than eight warm examples it uses a depth-three gradient probe scaled by the measured depth ratio of gradient times, plus the actual mean optimizer cost for that stream. For unmeasured generated prefixes it shows added costs of 0, 1 and 3 seconds per update as sensitivity cases. The single cold prefix probe cannot identify sustained cost. Overhead uses at least 1% or the observed training charge relative to synchronized work, whichever is larger. The ledger heartbeat can include post-checkpoint work. Public replay takes the 8K eligibility counts from the authenticated private index audit and checks them against the deterministic candidate bounds.

The PDF requires Chromium or Chrome and `pdftotext`. Use `--html` alone for a deterministic manuscript without a browser. Fonts, browser version and timestamps can change the PDF bytes.

[Native qualification](iv-qualification.json) · [Training and limits](../iv/BUILD.md#native-qualification). Replay counts, optimizer clocks, exposure, gradient transitions, timing and held-out byte arithmetic with `uv run --frozen python -m scripts.iv_progress`. This reads public measurements only. On the private machine, `--live` follows the committed journal back to initialization and checks the work schedule without loading any tensors. `--through` selects a retained rolling position. A later attempt, when shown, is evidence of continuity only. The public record does not include raw examples, traces or restorable state.

[Additional practical reservation](iv-practical-extra.json) · [Rubrics and comparison](../iv/REVIEW.md#separate-practical-development-set). The private command `python -m scripts.iv_usefulness verify` checks the panel seal, numerical references and overlap tests on training inputs. No raw prompts, outputs or answer keys are in this record.

[Procedural pool and shortcut measurements](iv-events.json) · [Initial engineering measurements](iv-engineering.json) · [Fresh natural and instruction corpus](iv-corpus.json) · [Sources, vocabulary and ordering](../iv/DATA.md). Check the public aggregate and reproduce its deterministic schedule with `uv run --frozen python -m scripts.iv_material_report`.

[Storage reclamation](iv-storage-retirement.json) · [Scope and limitations](../iv/BUILD.md#retirement-and-fresh-inputs) · [III.3 operator retirement](iii-compositional-retirement.json)

## III.3 Compositional Generalization

[Recovery after loss of AC](iii-compositional-power.json) · [Recovery after swap growth](iii-compositional-recovery.json) · [Gradient repeatability and loss differences](iii-compositional-recovery.svg) · [Dated training observations](iii-compositional-progress.json) · [Verified rolling generations and allocated storage](iii-compositional-storage.json) · [Qualification](iii-compositional-qualification.json) · [Migrated origin](iii-compositional-origin.json) · [Paired migration checks](../iii/COMPOSITIONAL_TRAINING.md) · [Realized material](iii-compositional-material.json) · [Interpretation and limitations](../iii/COMPOSITIONAL_DATA.md#realized-material) · [Replay](../iii/OPERATIONS.md#iii3-evidence)

[Inference and commitment](iii-compositional-inference.svg) · [Routing shortcuts](iii-compositional-routing.svg) · [Program length and final writer slot](iii-compositional-capacity.svg). Regenerate all III.3 figures with `uv run --frozen python -m scripts.iii_compositional_figures --output docs/figures`. The figures consume only checked public aggregates.

### III.3 illustrated draft

The [18-page draft](../Cahokia-III-Compositional-Generalization.pdf) covers the methods, control comparisons, early checks and interrupted recovery through row 478. Figures use the signed public records above and the published Deliberation controls. [Reproduce the inputs](../iii/OPERATIONS.md#independent-public-review) before typesetting. Use `uv run --frozen python -m scripts.iii_compositional_paper --html /tmp/cahokia-iii3.html` for the standalone manuscript. Use `--pdf docs/Cahokia-III-Compositional-Generalization.pdf` with Chromium or Chrome and `pdftotext` to render and check the PDF. The HTML is deterministic. Browser and font versions can affect the PDF, as can creation timestamps.

## Earlier releases

**III.2 final comparison.** [Findings and decision](../iii/DELIBERATION_RESULTS.md) · [Matched diagnostics](../iii/DELIBERATION_DIAGNOSTICS.md) · [Combined evidence](iii-deliberation-result.json) · [Closing storage](iii-deliberation-result-storage.json) · [Outcome chart](iii-deliberation-result.svg) · [Replay](../iii/OPERATIONS.md#reproducing-deliberation-milestones).

**III.2 native assessment at 76,369.** [Findings and paired comparisons](../iii/DELIBERATION_REVIEW.md) · [Aggregate](iii-deliberation-review.json) · [Replay](../iii/OPERATIONS.md#reproducing-deliberation-milestones).

**III.2 training through 76,369.** [Results](../iii/DELIBERATION_TRAINING.md) · [Training](iii-deliberation-training.json) · [Signed worker samples](iii-deliberation-training-telemetry.json) · [Storage](iii-deliberation-training-storage.json) · [Replay](../iii/OPERATIONS.md#reproducing-deliberation-milestones).

**III.2 at one quarter of planned text.** [Dated report](iii-deliberation-quarter.json) · [Interpretation](../iii/PERFORMANCE.md#deliberation-at-one-quarter). Reproduce with `uv run --frozen python -m scripts.iii_deliberation_observation --quarter | cmp - docs/figures/iii-deliberation-quarter.json`. With `--saved FILE` the original private status archive supplies only the three new blocks. The first 34 come from the verified closed segment. Replaying the cursor identifies the first whole text batch at or past 25%.

**III.2 training through 62,761.** [Results](../iii/DELIBERATION_TRAINING.md) · [Training](iii-deliberation-segment.json) · [Signed worker samples](iii-deliberation-segment-telemetry.json) · [Storage](iii-deliberation-segment-storage.json) · [Replay](../iii/OPERATIONS.md#reproducing-deliberation-milestones).

**III.2 at 200 million cumulative text targets.** The [status observation](iii-deliberation-observation.json) covers the open row 458 at 02:38:01 UTC. [Interpretation](../iii/PERFORMANCE.md#deliberation-at-200-million-text-targets) includes the first 11 complete blocks. Reproduce it with `uv run --frozen python -m scripts.iii_deliberation_observation | cmp - docs/figures/iii-deliberation-observation.json`. Private reconstruction uses `--saved` with the original archive containing the status object and one worker report per completed block. It never reads an active journal.

**Binding and State Correction.** [Sealed material and pause](iii-binding-pause.json) · [Qualification](iii-binding-qualification.json) · [Row 453 observation](iii-binding-status.json) · [Coverage and historical routing](iii-binding-coverage.json) · [Interpretation](../iii/EVALUATION.md#what-the-binding-panels-can-distinguish) · [Reproduction](../iii/COVERAGE.md).

**Supplemental program checks.** [WASM stress counts](iii-reduction-audit.json) · [Analysis and reproduction](../iii/PROGRAM_AUDIT.md).

**Elementary extension at 76,369.** [Findings and decision](../iii/EXTENSION_RESULTS.md) · [Paired changes](iii-extension-effects.svg) · [Review tables](../iii/EXTENSION_REVIEW.md) · [Review data](iii-extension-result.json) · [Training record](../iii/EXTENSION_TRAINING.md) · [Training curves](iii-extension-training.svg) · [Exposure, optimization and health](iii-extension-training.json) · [Replay](../iii/OPERATIONS.md#extension-closure-and-replay).

**Qualified correction at 28,247.** [Four checkpoints](iii-confluence-repair-standard.svg) · [Paired changes](iii-confluence-repair-paired.svg) · [Clipping](iii-confluence-repair-clipping.svg) · [Review](iii-confluence-repair-result.json) · [Training](iii-confluence-repair-training.json) · [Release accounting](iii-confluence-accounting.json) · [Replay](../iii/OPERATIONS.md#corrected-results-replay).

**Matched correction.** [Accepted material](iii-confluence-repair-material.json) · [Distribution chart](iii-confluence-repair-material.svg) · [Health checks](iii-confluence-repair-health.json) · [Eight aligned blocks](iii-confluence-repair-blocks.json) · [Progression chart](iii-confluence-repair-blocks.svg) · [Measured rates](../iii/PERFORMANCE.md#corrective-metal-window).

[Confluence endpoint diagnostics](iii-confluence-probes.json) · [Reading and role graph](iii-confluence-probes.svg) · [Interpretation](../iii/EVALUATION.md#crossed-arithmetic-and-operand-roles) · [Replay](../iii/OPERATIONS.md#public-test-accounting)

**Cahokia III.1** · [Confluence training and health aggregates](iii-confluence.json) · [Measured exposure, limitations and reproduction](../iii/PERFORMANCE.md#confluence-at-the-system-update-pause). Partial window through update 26,344. The [early health chart](iii-confluence-health.svg) shows the sample at 25,351. Rebuild from the public aggregate with `uv run --frozen python -m scripts.iii_confluence_figure`. The [first new save](../iii/PERFORMANCE.md#post-reboot-recovery) covers 26,345. The [first complete resumed block](iii-confluence-resume.json) ends at 26,728 and includes cold calls.

The [updated health comparison](iii-confluence-trajectory.svg) includes observations through 26,881. Rebuild with `uv run --frozen python -m scripts.confluence_analysis.figures` from the public [two checks](iii-confluence-health.json) and pause aggregate. With private receipts, `uv run --frozen python -m scripts.confluence_analysis.health` reproduces the new JSON.

**Cahokia III** · [Operand selection](iii-operand.svg) and [wording transfer](iii-roles.svg) · [Anonymous root counts](iii-operand.json) · [Paired wording results](iii-roles.json) · [Public replay and private verification](../iii/OPERATIONS.md#operand-evidence-replay). These comparisons keep the production model frozen. The earlier [three-record comparison](iii-three-record.svg) used two separate training successors.

**Cahokia II** · [II.3b results and reproduction](#ii3b-aggregates) · [Matched table](ii23b-aggregate.json) · [Figure](ii23b-aggregate.svg)

## II.1 refinement

[Living analysis](../research-report.md#cahokia-ii1) · [Intervention](../checkpoints.md#ii1-boundary) · [Decision criteria](../evaluation.md#ii1-decision-rules-frozen-before-its-first-update)

**Final two-hour tables.** [Primary](ii-primary-76804.json) and [paired scenarios](ii-pair-71502-76804.json) use ledger rows 226 and 228 under `c9da113`. [Controls](ii-controls-76804.json) and [paired numerical estimates](ii-places-76804.json) use 229 and 230. [Exploratory audit](ii-assessment-76804.json) uses 232 and 233 under `3964a2d`. The private input identities differ by protocol. Keep each evaluator pair together. [Window charges](ii-windows-76804.json), [verified states](ii-weights-76804.json), [last interval movement](ii-movement-76804.json), [reader](ii-encoding-76804.json) and [265 applied batches](ii-verified-places-76804.json) support the [decision](../research-report.md#two-hour-decision).

[Language and calls](ii-windows-76804.png) uses window charges and the parent review. [Program and answer outcomes](ii-results-76804.png) uses the paired scenarios and exploratory audit. [Recency and digits](ii-recency-76804.png) uses the same audit. Reproduce those PNGs with the plotter command below. For local authenticated receipts use the following commands in a released slot. Audit and geometry runs also require the campaign ledger.

```sh
uv run --frozen python scripts/ii-evidence.py --through 76804 --windows
uv run --frozen python scripts/ii-evidence.py --through 76804 --periodic --reviews-only --reviews 226 228
uv run --frozen python scripts/ii-compare.py --refined ii-2h --before 226 --after 228
uv run --frozen python scripts/ii-evidence.py --through 76804 --periodic --reviews-only --reviews 229 230
uv run --frozen python scripts/ii-compare.py --refined ii-2h --controls --before 229 --after 230
uv run --frozen python scripts/ii-assess.py --before 232 --after 233
uv run --frozen python -m unittest tests.test_ii_supplement
```

The inspected rolling pair is time-specific. Use `scripts/ii-state.py --pin ii-pre-refinement --movement` while these generations remain available and select the last interval to exclude migration. Use `scripts/ii-encoding.py --pin ii-2h` and `scripts/ii-procedures.py --refinement 265` with the same restrictions as the historical runs below.

The [window figure](ii-windows-72772.png) uses [complete worker segments](ii-windows-72772.json) plus the [operator-pause score](ii-primary-71502.json). Each line ends at its own recipe boundary. The [matched comparison](ii-pair-64622-71502.json) used ledger 213 then 212, and the [pre-intervention controls](ii-controls-71502.json) used 215 and 216. The [encoding comparison](ii-encoding-71502.json) holds the day-one canonical support fixed. The [procedural audit](ii-verified-places.json) is prospective. [Qualification](ii-qualification-71502.json) identifies the unchanged and changed slices and the exact source. The [movement file](ii-movement-72111.json) retains only within-II.1 differences captured from rolling saves. These snapshots cannot be reconstructed after rotation. [Restore comparisons](ii-parity-72772.json) use 222 and 225.

Run these read-only reports against local receipts. The training export checks update order, ledger charges, digest continuity, first stream, curriculum origin and the single transformation. Timing by stream and depth separates the first observation in each process. All charged figures include startup, checkpoints and validation. Recent code exposure includes document controls and counts only natural updates. No prompts, individual replies or per-case likelihoods are released.

```sh
uv run --frozen python scripts/ii-compare.py --early --before 213 --after 212
uv run --frozen python scripts/ii-evidence.py --through 72772 --windows
uv run --frozen python scripts/ii-evidence.py --through 72772 --periodic --reviews-only --reviews 222 225
uv run --frozen python -m unittest tests.test_ii_evidence
uv run --offline --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures /tmp/cahokia-figures
```

The plotter needs only the public tables. For the original geometry protocol, run `scripts/ii-encoding.py --pin ii-pre-refinement` with the frozen environment plus NumPy 2.5.5 under exclusive ownership. The audit uses `scripts/ii-procedures.py --refinement 1024` in a charged audit session. Do not run substantive checks alongside a worker.

## Cahokia II opening

The first pinned review covers update **532**. The [update table](ii-opening.csv) includes one more row to verify restart. The [receipts](ii-opening.json) include target counts, timing, program calls, source identities, completed evaluations and failed attempts. We only report full-session charges up to the pin. The next worker was still active at export.

![Natural language loss, clipping and step timing at update 532](ii-training.png)
![Held-out depth differences and greedy event latency](ii-depth.png)
![Memory and synchronized backward cost of one document at increasing lengths](ii-context.png)

The clipping multiplier is min(1, 1 / gradient norm). Throughput divides summed useful targets by summed synchronized seconds. The training plot excludes the first text update per depth only in the two cost panels. In the depth plot each bar subtracts the preceding depth on identical documents. The memory plot retains the 8K guard failure. The second attempt with measurements used the revised delta tiling. [Interpretation and denominators](../research-report.md#cahokia-ii-at-two-million-text-targets).

Run `python3 -m unittest tests.test_ii_evidence` to recompute exposures, pooled losses, mixture weighting and development totals from these files. Rebuild all three charts with the [plotting command](#rebuild-from-the-csv-files) below. To regenerate the underlying export from the original campaign use `uv run --frozen python scripts/ii-evidence.py --through 533 --reviews 187 188 189 191`. The last numbers are local ledger rows, in order covering language and events, an integer derivative failure, the memory stop, and the completed length measurement. The exporter matches those rows by time and checks the state digest against the corresponding save. It rejects discontinuous histories and validates stream, cursor, depth and restore receipts. Different Git revisions can span the same training snapshot only when the bound source files and configuration agree.

## Cahokia II continuation

![Standard validation, decisions and message development](ii-monitor.png)

![Deterministic call and temporal shortcut baselines](ii-shortcuts.png)

Panel B of the first plot separates required calls, false calls, correct program values and exact answers. Count correct decisions as required calls made plus 16 minus false calls. The first three curves each have 16 eligible prompts and the final curve has 32. The dashed line in C separates the first mixed batch from the opening recipe. Bins never span that change. Panel D shows only inspected saves. Its vertical lines summarize variation across channels within a save. The gaps from 4,898 to 38,190 and 39,099 to 58,080 have no intermediate gate measurements.

The second plot compares feature-based predictors trained separately within each synthetic split. The clock comparison uses only the original development questions and the matched panel. No trained model scores enter that plot. For a complete, verified three-depth review the plotter also renders marker probabilities and ranks, supplied-marker operand accuracy, signed loss differences after return interventions, temporal pairs and first-pass delta gates for that ledger row.

![Paired marginal depth effects and autonomous transfer](ii-paired-64622.png)

[Opening diagnostics](ii-review-199.png) · [24-hour diagnostics](ii-review-198.png) · [Saved tensor summaries](ii-weights-64622.json) · [Forward curriculum audit](ii-curriculum.json)

The [periodic history](ii-periodic.json) records counts, synchronized costs and source-stratified metrics through the stated cutoff. Each evaluation identifies a training ledger row and line in its private receipt. The opening observation uses the 532 pin. Later observations may fall between saves. Per-depth rates exclude the first natural step at each depth. Overall rates include all steps of the named stream. Charged times for ongoing sessions are deliberately omitted. Recreate the public aggregates with `uv run --frozen python scripts/ii-evidence.py --periodic --through 65988 --reviews 194 195 198 199 200 201 206 207 209 210`. Preserve the listed review IDs when adding future reviews. The exporter excludes private per-document and per-prompt observations. `program_support` retains the original recipe through 64,622. `continuation_support` measures the full history up to the export cutoff.

The [day-one save](ii-weights-64622.json) and [first two continuation saves](ii-weights-64634.json) extend the record. The rolling snapshots through [1,410](ii-weights-1410.json), [2,285](ii-weights-2285.json), [3,168](ii-weights-3168.json), [4,898](ii-weights-4898.json), [39,099](ii-weights-39099.json) and [58,983](ii-weights-58983.json) came from `uv run --frozen python scripts/ii-state.py` while the generations were present. Their common state digests link to the training receipts. The plot omits the single-step save at 533. An old rolling file may no longer exist locally. The table retains the reductions used in the figure. See the [generator audit](../data.md#procedural-audit-and-candidate-curriculum) for the [separate shortcut measurements](ii-procedures.json).

![Standard language loss from 100 to 229.78 million natural targets](ii-comparison.png)

The comparison uses every periodic observation from 100,000,000 through 229,781,504 natural targets inclusive. The first interval includes 150,000,000 and the second starts above it. Filter [Cahokia I](standard-validation.csv) on `evaluation_kind` and `applied_targets` and [Cahokia II](ii-periodic.json) on `kind` and `text_targets`. Average each series separately, then subtract I from II. Negative differences favor II. The [public tests](../../tests/test_ii_evidence.py) compare per-domain target and byte counts and reconstruct both mixture losses. For the [procedural table](../research-report.md#where-computation-breaks-down), sum each family's counts across periodic evaluations through update 38,545, excluding the opening pin.

![Program coverage and autonomous outcomes by family](ii-programs.png)

Both panels stop before changing the curriculum. The left panel counts how many of four original prompts have all their individual labels, their opcode sequence or their full program represented in the consumed training stream. The right panel adds counts across all 47 periodic observations through the 24-hour review. Its denominators are presentations of the same prompts. Rebuilding the [coverage audit](../data.md#program-coverage) requires the local tokenizer and worker receipts. Redrawing the figure needs only the public JSON. The [matched transfer panel](../evaluation.md#matched-program-transfer) has a frozen digest in that file. The coverage counts are independent of model scoring.

The placement contrast arrays give the observed difference first and other same-depth placements in text order, rounded to nine decimals. The [public checks](../../tests/test_ii_evidence.py) reconstruct the two means and 2,000-draw shuffled ranges directly. These ranges are conditional reference distributions, not confidence intervals for a training effect.

### Writer exposure and transfer

![Slot-level instruction coverage and effective program diversity](ii-exposure-65551.png)

The [training snapshot](ii-exposure-65551.json) verifies both retained pins and both rolling saves at inspection. The right panel contrasts the 25,976 required day-one calls with the first 373 required calls after the switch. It excludes HALT. Only nine mixed calls reached slot eight. The last three rows on the left show separate components of the [prospective replay](ii-prospective.json). Counts can overlap across components. The future distribution cannot substitute for exposure at a pin. The plotting command below regenerates this figure from the two JSON files.

The [movement intervals](ii-movement-64634.json) use FP32 tensor differences at the [first continuation saves](ii-weights-64634.json). The [historical paired table](ii-pair-532-64622.json) uses actual private observations under a common historical evaluator with implicit row order. It lacks supplied-marker answer results for the transfer panel. This legacy mode cannot admit the next comparison.

```sh
nice -n 19 uv run --frozen python scripts/ii-exposure.py
nice -n 19 uv run --frozen python scripts/ii-exposure.py --prospective
nice -n 19 uv run --frozen python scripts/ii-state.py --pin broad-24h --movement
nice -n 19 uv run --frozen python scripts/ii-compare.py --opening-rehearsal --before 199 --after 198
```

All four commands run on CPU. The first and third sample the current retained saves. Preserve the dated tables once rolling generations rotate away. The other two reproduce the same fixed inputs with the campaign tokenizer and, for the paired table, local private receipts. New review exports should use separate files to stay below the publication size limit. Follow the [paired review procedure](../evaluation.md#paired-48-hour-review).

### Reader and clock audit

![Column norms and BF16 projection distances](ii-reader-69205.png)

The [mechanism snapshot](ii-mechanisms-69205.json) covers first-2m, broad-24h and the rolling save at 69,205. The weight comparison holds the day-one canonical inputs fixed. The [offline candidate](ii-availability.json) is a separate unconsumed bank. Regenerate with the private checkpoints, training and review receipts and tokenizer. The matrix analysis uses optional CPU NumPy in an isolated tool environment. No MLX import is needed.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 uv run --frozen --offline --with numpy==2.5.5 python scripts/ii-mechanisms.py
nice -n 19 uv run --frozen python scripts/ii-procedures.py --availability
```

The first command reads the current rolling pointer. Keep dated snapshots once that save rotates away. The figure rebuild uses the committed aggregates alone with the plotting command below. See [definitions and caveats](../research-report.md#what-the-numerical-channel-can-distinguish) and the [release-only controls](../evaluation.md#clock-and-return-identification).

## Cahokia I archive

These figures report completed measurements from the broad run. The charts are versioned snapshots. CSV and JSON files contain the plotted measurements and the checkpoint or segment identities.

![Standard validation loss by source and applied targets](standard-validation.png)

[Validation measurements CSV](standard-validation.csv)

The series contains 73 evaluation events through update 90,667. The Standard-depth validation points all use the same 72 holdout documents and 1,024-token context. At update 65,292 the outgoing and restored source events retain separate CSV rows. Their identical scores overlap in the graph. The source lines use each source's observed bytes and loss. The overall line divides summed loss by summed original bytes. The lines connect observed points for readability. They do not identify an effect of recurrent depth.

![Training throughput and update latency by recurrent depth](broad-depth-cost.png)

[Depth cost measurements CSV](broad-depth-cost.csv)

The comparison uses ten complete cycles covering broad updates 2,971–3,170. Each update contributes 4,096 useful targets. There are 30 Fast, 140 Standard, and 30 Deep updates. Throughput divides the total useful targets by the sum of synchronized update and data assembly times. The p95 is the nearest-rank percentile.

The [sustained audit CSV](broad-sustained-audit.csv) preserves two later 600-update windows from the same resumed worker. Each contains 30 complete depth cycles at 1,024 context and 4,096 targets per update. The file includes an aggregate row and a row per depth for each window. Divide useful targets by synchronized update seconds for training throughput. Data assembly is recorded separately. The p95 uses nearest rank. Clipping frequency is the number of clipped updates divided by all updates in the row.

## Matched throughput across the macOS update

![Useful targets per synchronized second before and after the restart](reboot-throughput.png)

Each window contains 600 updates with the same schedule, including 90 Fast, 420 Standard, and 90 Deep. Pre-shutdown and post-restore throughput averaged 3,159 and 3,176 useful targets per synchronized second. The earlier window ran on AC power and the later one on battery. [Window boundaries, timings and recovery receipts](reboot-recovery.json)

## Rebuild from the CSV files

From the repository root, run the following with a separate, pinned plotting environment.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures
```

Checkpoint-level tables and raw log availability are described in the [paired evaluation protocol](../evaluation.md). The paired curves below use six completed subset receipts.

After at least two checkpoints have completed the same paired panel and context, pass the exported milestone table to also render the depth curves and paired prediction differences with 95% document-bootstrap intervals.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures FIGURE_OUTPUT --milestones RESEARCH_OUTPUT/milestones.csv --panel subset --context 1024
```

Use `--panel full` for the full 72-document curve. The plotter requires complete Fast, Standard, and Deep observations for every included checkpoint.

## Throughput and loss over active training

![Broad-worker throughput and Standard-depth validation loss across 33.28 charged hours](active-history.png)

[Active-history measurements CSV](active-history.csv)

The timeline joins eleven completed broad-worker segments through the interim checkpoint at update 90,668 to their compute ledger rows. It covers 33.28 charged hours. Segment throughput includes validation and checkpoint work. Dashed lines mark resumes. Horizontal bars around the validation points bound their timing using logged update and data times and total segment time. Time between worker sessions contributes no charged training hours.

Rebuild from the checked-in CSV with the command below. The current CSV was exported with `uv run --frozen python scripts/export-active-history.py broad-first OUTPUT.csv --through-update 90668`. That command requires local logs and ledger records.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures --active-history docs/figures/active-history.csv
```

## First paired depth results

![Held-out loss at Fast, Standard, and Deep on the same passages](paired-depth-subset-1024.png)

![Paired loss change with uncertainty for each additional depth](paired-effects-subset-1024.png)

[Sanitized paired measurements CSV](paired-language-subset.csv) · [Revision and configuration metadata](paired-language-provenance.json)

Join the paired CSV to the metadata by `metadata_id`. The metadata gives the training and evaluation revisions separately, plus the panel fingerprint, corpus-prefix and tokenizer hashes, checkpoint configuration, and software versions. The earliest checkpoint has no recorded prefix hash. The update 2,622 checkpoint records a dirty training checkout.

The same 12 passages, four per source, were evaluated at pinned broad updates 261, 2,622, 4,767, 15,939, 65,292 and 90,668. Curves connect measured points. Bands describe stratified document variation within this run. At update 4,767 Standard improved on Fast in all 12 passages. Deep slightly increased overall loss relative to Standard.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures --milestones docs/figures/paired-language-subset.csv --panel subset --context 1024
```

## Full language and Python checkpoint review

![Same-weight depth comparison on the full language holdout](paired-depth-full-1024.png)

![Paired differences for the full language holdout](paired-effects-full-1024.png)

[Full language measurements CSV](paired-language-full.csv) · [Python checkpoint comparison CSV](python-checkpoint-comparison.csv)

The full language figures cover pinned updates 4,767, 10,629, 15,939, 65,292 and 90,668 on the same 72 documents. The historical Python comparison through day one reports cross-checkpoint changes on two panels at Standard depth. Its intervals resample repositories. Both source and evaluation revisions belong to the original checkpoint records described in the [research report](../research-report.md#python-decision-at-update-10629).

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/plot-research.py docs/figures docs/figures --milestones docs/figures/paired-language-full.csv --panel full --context 1024
```

## What changed between checkpoints?

![Changes from six hours to day one and from day one to the interim checkpoint](checkpoint-effects.png)

The [three-depth comparisons](checkpoint-comparison.json) include all 72 original documents and one document from each of 64 independent Python repositories. The figure shows Standard. Each interval uses 4,000 paired draws with the original grouping for its panel. The pooled measure weights original UTF-8 bytes, while the equal-domain measure averages the three pooled source scores. In the paired CSV, each metadata key uses the shared fields in the [provenance file](paired-language-provenance.json) followed by the overrides for that key. [Evaluation protocol](../evaluation.md#interim-decision-after-the-post-transport-restore)

The [greedy sample table](generation-90668.csv) includes the five diagnostic prompts at both checkpoints. Prefill, first token and total are seconds. Decode rate excludes the first emitted token. Reference NLL is in nats per target. Empty fields reflect measurements unavailable on the older chat receipts or prompts without a reference. The plain document receipts bind the prompt and reference hashes. Chat prompt identity relies on the local file history.

## Clipping and source recency

![Gradient multipliers and recent Python exposure](training-dynamics.png)

The [cycle table](dynamics.csv) uses depth 0 for all depths combined. Percentiles use nearest rank including the minimum at p0. The clipped-only median averages the middle two scales for even counts. Source attribution intersects each shifted target interval with verified training indexes, including the document control tokens. The [recency table](recency.csv) includes all periodic observations from updates 40,000 through 90,668. Windows must be contiguous in one segment. Rebuild into new files using local logs and indexes, then use the existing plotting command above.

```sh
uv run --frozen python scripts/audit-dynamics.py OUTPUT/dynamics.csv 14740 86250 86890 89330
uv run --frozen python scripts/audit-dynamics.py OUTPUT/recency.csv --recency 90668
```

The [checkpoint source counts](checkpoint-mix.csv) use 1, 5, 20 and 100 trailing updates, including the checkpoint update. Python columns give target fractions. The exponentially weighted estimate uses lag weights of 0.95 to the power of the lag over the last 100 updates. Clipping counts and minimum scales use that same window.

```sh
uv run --frozen python scripts/audit-dynamics.py OUTPUT/checkpoint-mix.csv --endpoints 15939 65292 85513 86267 90218 90668
```

## Interim controls and behavioral evidence

The [day-one](factorial-65292.json) and [interim](factorial-90668.json) third-pass interventions contain one set of aggregate scores per arm. Differences label the arm first and the reference second. The reported geometry averages over scored target positions. Both checkpoints used the same probe digest. The [history comparison](history-90668.json) gives paired means and intervals in nats per target. A positive local-minus-full or donor-minus-full value favors the correct long prefix.

The [v2 development results](edits-90668.csv) compare updates 65,292 and 90,668. The 702 estimates cover the same 24 scenarios. They include correlated summaries, component scores, and exploratory depth contrasts. No correction for simultaneous comparisons was applied. The predeclared contrasts, controls, and export commands are in the [evaluation protocol](../evaluation.md#reproducing-the-development-aggregates).

[Greedy performance](development-90668.csv) compares both development panels at all three depths. Each row covers 96 generations. The case dependencies differ between panels. The v2 panel groups four versions of each of 24 scenarios. The short panel covers eight task families with 12 cases each. An empty cost per exact answer reflects zero exact successes.

## Read-only follow-up

The [answer decomposition](answer-components-90668.json) reports losses in nats per response. Its `change` contrasts subtract day one from the interim checkpoint. [Midpoint comparisons](midpoints-90668.json) include changes versus each individual endpoint and versus the mean endpoint loss. The [independent reconstruction](averaging-controls-90668.json) uses the later midpoint as the reference for `minus_mean`. The scalar in the calibration table multiplies logits before softmax. The original 72 documents and 64 independent Python repositories are reused.

The [single-token test](completions-90668.json) records individual binary preferences, both-correct and reversed fractions, ties, greedy top-1 and signed logit sums. Multiply the both-correct fraction by the number of pairs to recover each count. A strict two-token comparison can be correct while neither token is the global maximum. The confidence intervals resample pairs within each template and exclude uncertainty in template choice. [Frozen protocol and commands](../evaluation.md#single-token-counterfactual-stress-test)

The [averaged-model test](averaged-completions-90668.json) reports strict pair results at all three depths and structured v2 generation at Standard only. The later and four-pin mean changes use raw 90,668 as reference. The earlier mean has no matched raw endpoint on this new test. Each comparison is conditional on the chosen templates.

## II.2 read-only investigation

[Aggregate](ii-readout-76804.json) · [Figure](ii-readout-76804.png) · [Analysis](../research-report.md#ii2-investigation-at-the-frozen-two-hour-pin) · [Protocol](../evaluation.md#ii2-causal-readout-protocol)

The plotter above reads the aggregate directly. The independent unit for A4−A1 is one root containing three related primary examples. Fixed positions count from the units digit and retain missing positions as errors. Intervals in `ci95` and `paired` are estimate, lower and upper percentiles. Log-probability differences favor the true return when positive. `cache` metrics cover every target prefix on novel roots, including end-turn. Per-leaf statistics are norms and counts. No generated text or tensor values are included.

For local reproduction, the existing completed receipts are sufficient. The following **charges a CPU audit** and revalidates the milestone and generated support. In an exclusive released slot after preflight, use the original ledger IDs.

```sh
uv run --frozen python scripts/ii-readout.py --cache 243 --gain 248 --gradients 245 --stability 252 --candidate 264 --timing 254 --polarity 255
```

Each original mode used `scripts/ii-review.py --pin ii-2h --readout MODE`. Do not repeat it as routine inspection. The table records exact evaluator revisions and raw receipt hashes for each mode. Session 244 is withdrawn, 248 is the corrected full rerun. The aggregate validator checks that token probabilities reconstruct the reported sequence NLL and that each family, depth and arm occurs in frozen order. No scoring uses the candidate training generator. The prospective part audits it separately under the original exclusion sets. Commit `9990016` retains the rejected candidate v1 table from ledger 253. Ledger 264 tests v2 with conditional clock balance. All other session results agree exactly. The reviewed files live in [evaluation](../../src/cahokia/eval), isolated from worker admission.

## II.2 serialization

[Paired results](ii-serialization.json) and [chart](ii-serialization.png) cover the authorized bounded screen. The parent is rescored at solve size 16. The original at solve size 32 remains in [the diagnostic study](ii-readout-76804.json). The plotter reads the exported counts and fixed denominators. Use the existing offline plotting command above. No checkpoint or private data is needed to render it. The right panel counts a joint success even when the program later fails an operand perturbation. See `after.original.joint_relation`.

The table retains the [training revision](../checkpoints.md#ii2-screen-boundary), receipt digests, paired intervals, all gates, system costs, component displacement and exposure checks. In the original private environment the export command was `uv run --frozen python scripts/ii22-report.py 275 277 278`. It uses the CPU, takes the exclusive lock and charges the post-review allocation. Preserve the output and use the aggregate for routine review. No new session is authorized. The primary review and both supplemental measurements have been completed. The 600-second review allowance is a ceiling. Further evaluations require new authorization.

## II.3 readout

Use [the causal audit](ii23-audit.json) for the two historical pins and [the paired table](ii23-screen.json) for the later screen. The new [figure](ii23-screen.svg) compares the exact same 76,804 base with and without its learned readout. It does not plot a continuous learning curve across the change in weight source.

From the repository root, `uv run --frozen python scripts/ii23-figure.py` rebuilds the SVG solely from the sanitized table. Check `jq '{gates,paired,stable,documents}' docs/figures/ii23-screen.json`. Private reproduction with [the exporter](../../scripts/ii23-report.py) requires the historical campaign ledger, receipts, authenticated pin, matching source and an explicitly authorized evaluation window. Do not replay training or the model reviews to redraw a chart.

## II.3b aggregates

The [matched table](ii23b-aggregate.json) and [SVG](ii23b-aggregate.svg) are the exact allowlisted outputs of the [registered comparison](../evaluation.md#ii3b-matched-serialization) at `dcf616f9c5edcec7edacbaa8d10f17e6f861a99d`. Both screens failed qualification. Read the [results](../research-report.md#ii3b-results) for the differences between supplied, free and teacher-forced decisions. The plot shows observed proportions. Use the paired intervals in the table for inference.

With the existing project environment, from the repository root, the following checks need no campaign artifacts or MLX execution.

```sh
export PYTHONPATH="$PWD/src"
table=docs/figures/ii23b-aggregate.json
python scripts/ii23b-report.py review --table "$table"
python scripts/ii23b-report.py plot --table "$table" | cmp - docs/figures/ii23b-aggregate.svg
python -m unittest tests.test_ii23b_report
jq '{paired,seconds,wall_seconds,charges}' "$table"
```

The `audit` command checks the earlier II.3 tables. Both `review` and `plot` check the SHA-256 of the complete, canonically serialized II.3b release, including arm assignments, unplotted paired outcomes and provenance. Key order and JSON whitespace can differ. The digest identifies the released aggregate. It cannot authenticate private checkpoints or reproduce individual trials. The [supplementary analysis](../research-report.md#ii3b-public-cross-check) reports pooled label shares, spelling lengths, cache differences and a direction test on discordant roots.

The public file includes receipt digests, per-arm block summaries, paired changes, fit and evaluation aggregates. Divide each arm's training charge by its own example and label counts. The cost per success includes that arm's assessment and excludes shared work. A zero denominator produces null. The total includes preparation and reporting.

**Historical verification.** Private export requires the exact clean experiment checkout, original receipt bundle and closed ledger through row 331. The exporter authenticates its own revision. Run `python scripts/ii23b-report.py export --mode matched --approval "$digest"` there with the operator receipt SHA-256 in `digest` and use a pipe or destination outside the checkout. The recovered table matched SHA-256 `297ad1def5a384c31b82f869415ba75af581d66025c126b59b5b70fa0089a6d0`. Do not reopen the run or regenerate the panel to reproduce a plot.

**Exploratory formatting audit.** This separate check on the private B receipt counted 13 invalid integer strings, 13 with a minus after the first character and nine with multiple minus signs. It prints counts only. It changes no gate.

```sh
table=docs/figures/ii23b-aggregate.json
receipt="${CAHOKIA_HOME:-$HOME/.local/share/cahokia}/runs/ii23b/B-review.json"
test "$(shasum -a 256 "$receipt" | cut -d' ' -f1)" = "$(jq -r '.receipts["B-review"]' "$table")" &&
jq '[.result.original.numbers[] |
     select(.depth==2 and (.group=="familiar" or .group=="recomposed" or .group=="novel")) |
     .native | select(.integer==0) | .reply] |
    {invalid:length, later_minus:(map(select(.[1:] | contains("-")))|length),
     multiple:(map(select(test("-.*-")))|length)}' "$receipt"
```

## II.3b prefix evidence

[Study registration](../qualification.md#ii3b-prefix-study--registration) · [Aggregate](ii23b-prefix.json) · [Reducer](../../scripts/ii23b-prefix.py)

The top-level arms are trained weights. Within an arm, `continuation.A` and `continuation.B` mean BPE and individual-digit **teacher paths**. The stopping table counts BPE on the left and digits on the right at the same final answer bytes. `first_suffix` pairs first-magnitude argmax with a successful generated suffix. `free_suffix` pairs a free exact answer with suffix success. The swap tables put the original target under native conditioning on the left and the same target under substitution on the right. `swapped_foil_exact` instead counts terminated answers matching the alternative. Unscored suffixes are excluded. All groups under `digits` refer to the individual-digit path and overlap across breakdowns. The intervals list estimate, lower and upper bound as fractions.

Check the table against the public experiment marginals using `python -m unittest tests.test_ii23b_prefix` with the repository source on the Python path. The exact paired outputs require authenticated private receipts. In the prepared development checkout the following commands use the existing CPU environment without launching a worker, evaluating a model or entering a compute session.

```sh
export PYTHONPATH="$PWD/src"
python scripts/ii23b-prefix.py | cmp - docs/figures/ii23b-prefix.json
CAHOKIA_PREFIX_RECEIPTS=1 python -m unittest tests.test_ii23b_prefix
```

The aggregate SHA-256 is `d2c0f70c013f814d048bb23d1c3d3e3fdd73b4eb7d938140a2982827cead4f74`. Private decision rows lack separate root IDs. Their order is bound by the original evaluator, ordered panel checks and intact receipt hashes. The reducer also checks canonical scores against each corresponding observation. It emits no prompt, reply, root record or token sequence.

## Deliberation research draft

The [December 18 paper](../Cahokia-III-Deliberation.pdf) puts the main findings on page 2. Pages 3–11 explain the project's history, earlier comparisons and the difficulty of judging a program by its output. Pages 12–19 cover the [transition](iii-binding-training.json), [incoming model](iii-deliberation-baseline.json), architecture, [migration](iii-deliberation-migration.json), practice tasks and [training to 30%](iii-deliberation-training.json).

Pages 20–22 compare [native results](iii-deliberation-review.json) with the three references. Pages 23–31 cover independent state tests, writing before execution, routing, clock signals, composition, language and changes across depth. Pages 32–33 give costs and the decision. Pages 34–35 link the methods and checked inputs. The [builder](../../scripts/iii_paper.py) checks aggregate identities and validates counts, paired changes, costs and checkpoint links. The summary chart uses the same vector graphic as page 2.

From the repository root, render the source and optionally print a PDF.

```sh
uv run --frozen python -m scripts.iii_paper --html /tmp/cahokia-paper.html --summary-svg /tmp/cahokia-outcome.svg
cmp /tmp/cahokia-outcome.svg docs/figures/iii-deliberation-result.svg
uv run --frozen python -m scripts.iii_paper --pdf /tmp/cahokia-paper.pdf
uv run --frozen python -m unittest discover -s tests/iii -p test_paper.py
```

The HTML is self-contained and deterministic. PDF production uses a local Chromium browser with GPU disabled and Poppler's `pdftotext`. Use `--browser` for a nonstandard executable. Rendering can vary with browser, fonts and print timestamps. The builder checks page fit, page count and private path leakage before writing the PDF. A historical checkpoint may be linked to several questions with different denominators. The charts keep those tests separate.
