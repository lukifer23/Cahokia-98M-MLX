# Reserved evaluation

## Cahokia II

**Current endpoint.** The [II.2 screen](#ii2-screen-evaluation) closed at 77,604 without promotion.

**II.1 decision.** The [two-hour comparison](research-report.md#two-hour-decision) failed both numerical routes. Window D is closed. The original criteria and commands below are retained for replication. The [additional analysis](#supplementary-two-hour-audit) did not set the thresholds.

**II.1 protocol.** The [II.1 rules](#ii1-decision-rules-frozen-before-its-first-update) supersede the 48-hour schedule. Keep the historical procedures below for reproducibility. Review the appropriate pin with the checkpoint's own codec. A high-bit flip in the old integer intervention changes an integer before encoding. In II.1 that change can affect multiple decimal channels. Use the controlled same-sign contrasts for numerical identification.

At 30-minute intervals the [trainer](../src/cahokia/training/ii.py) scores the 72 original documents at Standard and runs [greedy generation](../src/cahokia/eval/ii.py) on 32 fixed development cases with 32 generation steps per case. Only the generated marker triggers the executor. Count terminated exact answers over all cases, program matches over required calls and false calls over other cases. Report executable and correct-value counts separately. A valid computation can implement the wrong task. These are repeated development observations. The future final family panel remains sealed.

### First pinned review and next decision

The [first review](research-report.md#cahokia-ii-at-two-million-text-targets) used the retained `first-2m` checkpoint, no optimizer steps and no access to the sealed final panel. Reproduce the successful measurements only when both the managed worker and campaign lock are released.

```sh
uv run --frozen python scripts/ii-review.py --pin first-2m --language --events 32 --depth 1 2 3
uv run --frozen python scripts/ii-review.py --pin first-2m --maximum 16384 --depth 2
```

The language scorer reuses the 72 frozen document identities and recomputes the historic subset. It checks the fused loss against FP32 log-sum-exp minus selected logits on identical predictions. This comparison detects denominator and loss implementation discrepancies only to the extent covered by that shared input. The evaluator requires the same registered corpus, module digest and restored state. The local review file records a final digest check. A failed session with partial measurements cannot establish unchanged state.

The [first three scheduled observations](research-report.md#early-cahokia-ii-continuation) yielded 22, 24 and 23 correct call decisions out of 32. A correct decision means calling on a required prompt or withholding a call on an unnecessary one. Each class has 16 cases. At 4,496 the model made no false calls but missed nine necessary calls, including all four register prompts. Check whether both classes' marker probabilities shift together or their separation changes. A shift in greedy calls alone cannot distinguish these explanations. Retain the same prompts and score result interpretation, serialization and program construction separately.

The [24-hour results](research-report.md#cahokia-ii-at-24-broad-hours) compare matching documents from both pins at a common evaluator revision. Language pairs require identical document order, domain, UTF-8 bytes and targets. Keep the first 24-hour result separate from later observations under the changed curriculum.

The [100M–150M interval](research-report.md#where-computation-breaks-down) motivates a specific check. On the repeated register, expiry and chain prompts, all 120 calls executed and zero returned the requested value. For each family, compare the selected operation, operand addresses, intermediate registers and length with the reference program. Check value equivalence separately. Then compare final answers under autonomous generation, a supplied marker, the writer's result and a supplied correct result. Report termination in every condition. A short-lived failure to terminate at 28,904 affected 21 prompts. Preserve the full denominator.

### Released-checkpoint diagnostics

The `--curriculum` check is specific to the 24-hour pin and reads two upcoming batches without stepping. Omit it on later pins. Use these read-only protocols after both locks are released. The commands show the completed 24-hour review. For II.1 compare the early pin with the timed successor and verify outgoing parity on the successor. Outgoing verification requires the latest timed exit. The opening pin followed an operator pause and has no timed receipt.

```sh
uv run --frozen python scripts/ii-review.py --pin broad-24h --verify-outgoing --language --events 32 --depth 1 2 3
uv run --frozen python scripts/ii-review.py --pin first-2m --language --events 32 --diagnostics --temporal --transfer
uv run --frozen python scripts/ii-review.py --pin broad-24h --diagnostics --temporal --transfer
uv run --frozen python scripts/ii-review.py --pin broad-24h --numerics --curriculum
```

The [review script](../scripts/ii-review.py) charges the campaign ledger, verifies the generation, bound files, corpus registration, tokenizer, MLX revision and restored state, then rechecks the model and optimizer digest on exit. The outgoing check matches the producing ledger row, commit, update, save digest and timed evaluation. Standard must match pooled and per-domain counts and differ by at most 0.000001 nats per target. With `--events 32` it also checks every recorded greedy count for the full panel and each family, excluding latencies. The worker stores aggregates, so agreement cannot rule out offsetting changes within one family. Paired language intervals resample documents within source. Retain private case records under the campaign home. Repeat all three depths on both pins with the same clean evaluator commit.

The [decision protocol](../src/cahokia/eval/ii_diagnostics.py) observes the first real greedy prediction. Partition the 32 cases by whether a program is required. Record marker probability, rank (lowest ID wins ties), logit margin over the strongest rival, end-turn probability, entropy and greedy outcome. AUC compares all 16 × 16 required/unnecessary scores with half credit for ties. A late generated marker still counts as an autonomous call. Greedy generation length includes control steps. Keep four conditions separate.

| Condition | Model decision | Interpretation |
|---|---|---|
| Autonomous | All tokens and any program | Only source of end-to-end capability claims |
| Supplied marker | Writer on the cached marker | Length, opcode, active addresses, registers, verification status, value |
| Supplied verified return | Decoder after a canonical program | Conditional likelihood and greedy serialization |
| Supplied writer return | Decoder after the writer's actual program | Interpretation after correct and incorrect executions |

A program returning the reference number may match by coincidence. Report exact tape matches separately from other matches, including those preserving the reference **program function** on finite single-operand perturbations. That last check cannot prove semantic equivalence. Compare label likelihood including end-turn, exact generation and changed responses under unavailable, bit-flipped, alternative verified and irrelevant event inputs. Bit flips alter only value features and are never labeled successful computation. An expiry edit also changes the target, so analyze it separately. A separate 22-row addition probe includes two decompositions of each signed result including zero. It never enters autonomous accuracy.

The [recurrence protocol](../src/cahokia/eval/ii_recurrence.py) checks traced final states against the real forward pass. It measures clock, residual, message and result RMS, displacement and cosine between invocations, delta state norm and retention/write quantiles. We also differentiate the first reference answer token loss backwards through the shared messages with the supplied result fixed. Report RMS sensitivity to each invocation’s output separately from tied weight gradients. Half-life assumes a constant gate and no subsequent write interference. The first 16 development events yield separate assistant, marker, opcode, left and right argument sums and denominators, verified against the original objective, with raw group gradient norms for both return sources. These are checkpoint probes. They cannot reconstruct historical training components. Matched binding reversals compare two single-token candidates after 0, 8, 32 or 96 distractor assignments. Count both directions correct to guard against a fixed digit preference. This tests the whole model.

### Matched program transfer

We froze [ii-program-transfer-v1](../src/cahokia/eval/ii_transfer.py) after the 43rd periodic observation and before any model scoring. The fingerprint covers ordered prompts, token IDs, clock features, target encodings and reference programs. All 224 cases across 84 scenarios require a program. The original 32-prompt panel remains the measure of false calls. The new cases diagnose transfer on three families where the original development programs had no exact match in training.

| Family | Demonstrated program structure | Operation edit | Other variation |
|---|---|---|---|
| Registers | Add, multiply by the literal two | Subtract, then multiply | Repeat both with implicit doubling, preserving the answer |
| Expiry | Select a time-dependent balance and add | Subtract instead | Seven cases each at −9, −1, 0 and +9 seconds relative to the threshold |
| Chain | Sum the list using successive registers | Take the minimum instead | Four cases at each length from two through eight |

Each operation pair uses the same numbers in the same order and the same clock. The requested value always changes. A fixed program executed on both inputs therefore scores zero pairs correct. Wording and token lengths can change. The register notation comparison deliberately removes a literal and changes its reference address. The [coverage audit](data.md#program-coverage) confirms the reference structure of every base case occurs in training. No edited or implicit reference structure occurs there.

**Primary endpoint.** At the 24-hour pin report, per family, the fraction of 28 scenarios where both autonomous programs returned the requested value on the base and operation edit. Use Standard depth and explicit doubling for the primary result. Report the paired edit-minus-base difference alongside it. Resample the 28 whole scenarios within each family 2,000 times for descriptive 95% percentile intervals. Report individual rates even if both endpoints are zero. The intervals describe variation over these cases and omit training-seed uncertainty.

**Secondary diagnostics.** Repeat at the opening pin and other depths. Record calls, termination, canonical programs, exact answers, joint value and answer success, and supplied-marker writer accuracy. Missed calls remain failures for autonomous value accuracy. Average the register implicit-minus-explicit contrasts over the two operations within each scenario. A match on one input cannot prove program equivalence.

If the base programs already fail under a supplied marker, inspect writer fields and familiarity with the new wording. If base programs work but edits fail, prioritize improving program diversity. If verified values are correct but responses fail, test the result reader and serialization with the separate forced conditions. Evaluate these alternatives before changing the active recipe.

### Continuation decision

The superseded plan was to compare at 48 cumulative II hours, using Standard on the unchanged 84 scenarios to the 24-hour pin. Report both-correct value rates per family and paired changes, resampling the same scenarios across pins. Keep zero outcomes and all denominators. Favor further procedural training if two families gain complete pairs, base performance holds up and false calls decline. Investigate a drop in base performance or a sustained language regression before another continuation. Inspect exact answers separately on the original and matched panels. If only program values improve, prioritize result interpretation. If neither improves, inspect field losses and training support before changing the objective. Keep Fast and Deep secondary. This decision uses repeated development data and cannot validate a general-purpose capability.

### Paired 48-hour review

**Historical procedure only.** No 48-hour endpoint was collected. Use the [early and refined modes](#ii1-decision-rules-frozen-before-its-first-update) for this trajectory. Do not run a model review alongside training. Check `status`, `run-report`, `campaign-report` and `storage --peak-gib 2` first. Confirm a timed exit at 172,800 cumulative II broad seconds, released worker and campaign locks, successful final save and matching outgoing evaluation. Use the exit update for `EXIT_UPDATE`. Preserve the older pins. Check projected rotation headroom with the new pin retained.

```sh
uv run --frozen cahokia pin-checkpoint cahokia-ii broad-48h --update "$EXIT_UPDATE"
uv run --frozen python scripts/ii-state.py --pin broad-48h
uv run --frozen python scripts/ii-exposure.py
uv run --frozen python scripts/ii-review.py --pin broad-24h --language --events 32 --diagnostics --temporal --transfer
uv run --frozen python scripts/ii-review.py --pin broad-48h --language --events 32 --diagnostics --temporal --transfer --verify-outgoing
uv run --frozen python scripts/ii-compare.py --before "$REVIEW_24" --after "$REVIEW_48"
```

Run both pins at the same clean Git commit. The diagnostic selectors default to depths 1, 2 and 3. The two `REVIEW` variables are the completed review ledger IDs, separate from training IDs. Give the original protocols priority. Save private receipts under the campaign home. Check the new 24-hour baseline against archived review 198 and language review 200 before interpreting any difference. Explain any discrepancy, especially the change of reset implementation. Never replace a historical observation.

The [CPU comparison](../scripts/ii-compare.py) verifies ledger phase, process and timestamps, save and tensor digests, source identities, tokenizer, MLX, evaluator revision, completed review and unchanged state. It checks the 48-hour exit parity receipt. Pair documents in the frozen order using the original stratified estimator. Pair each family's 28 scenarios after re-verifying the [frozen digest](../src/cahokia/eval/ii_transfer.py), ordered per-scenario identities, variant labels, private decoded tapes, reconstructed Wasmtime outcomes and original summaries. Preserve the original implicit-constant contrasts. The added supplied-marker answer condition uses the selected program's actual return and the existing forced decoder. Every answer requires the exact string and end-turn. Joint success requires both correct computations and both exact answers. An absent autonomous call fails computation even if a guess matches.

For each binary endpoint report successes at both pins, gains, losses, stable successes and stable failures. The [paired estimator](../src/cahokia/eval/ii_pair.py) resamples differences on whole scenarios with 2,000 draws and fixed seed `ii-transfer-pins-v1`. A zero-width interval with `constant_difference` means this sample offers no variation to resample. It cannot bound an unseen success rate. The 32 original prompts use separate required and unnecessary strata. A decline in false calls is an increase in correct rejections. Use the raw counts too. Keep the sealed panel untouched.

The [writer report](../src/cahokia/eval/ii_writer.py) counts misses separately from the called-program confusion matrices. Rows are reference labels and columns are decoded choices. The first missing slot is HALT, later unexecuted slots are absent. A full eight-slot tape has no stop label. LOAD's filler right address is unused. Retain historical match counts for comparability. Supplied-marker field loss uses the masked address support and all reference labels even after a premature predicted stop. Report HALT separately, along with length, invalid, overflow, wrong-value and finite operand perturbation checks. Correctness on the observed arguments alone cannot establish program equivalence.

### Exploratory readout and message tests

Only after the primary reviews, check remaining evaluation time and run each protocol separately on each pin. Both use the existing exclusive ledger and digest checks. These new Metal paths require qualification at release. A failed control invalidates that diagnostic.

```sh
uv run --frozen python scripts/ii-review.py --pin broad-24h --probes
uv run --frozen python scripts/ii-review.py --pin broad-48h --probes
uv run --frozen python scripts/ii-review.py --pin broad-24h --messages
uv run --frozen python scripts/ii-review.py --pin broad-48h --messages
```

* [Binding and numbers](../src/cahokia/eval/ii_probes.py) froze at `0a933bc6977da32b344177eacce90ca1ce4ea3c1287fe126b990c0f443c02446` before model scoring. Eight sets of operands cross four code assignments, four questions and two wordings. A best in-sample bag-of-words predictor gets 128/256 call decisions and 64/128 required operations. Order and syntax remain informative. Evaluate paraphrase agreement alongside both-correct rates. Do not treat 256 variants as independent scenarios.
* Five groups of eight natural pairs test adjacent values, a single low bit, opposite signs, crossing zero and equal results from different address orders. All are independently executed. For unequal pairs only, replace just the 32 value features with the verified partner value under a fixed prompt, forced marker, status, opcode and trace length. Retain the original target. Compare greedy answers, termination, returned-value echo, integer validity, sign errors among valid integers and aligned digits with denominator the longer unsigned length. Invalid formats score zero digits. Sequence log odds equal foil NLL minus reference NLL including end-turn. Report lengths, ties and within-prompt changes. Separate naturally changed prompts from causal value changes. Equal returns with different programs test invariance. Reused values across groups make these descriptive probes.
* [Message controls](../src/cahokia/eval/ii_message.py) apply zero or a fixed one-cycle channel permutation after the learned gate at each later invocation. Permutation preserves each current token's message norm and time index while disrupting channel identity. Subsequent trajectories can diverge. Keep the anchor, pass encoding, clock, return, cache slot order and weights fixed. Require native forward and greedy parity, a Fast no-op check and identical fixed-prefix first-pass writer scores. Later passes can change whether and when a call happens. They cannot revise the writer on a fixed marker prefix. Measure the frozen 12-document language subset, all 32 greedy cases and 16 supplied canonical returns. Pool squared activation norms separately over ordinary text, prompt, marker and post-marker answer inputs. Report native-to-intervention corrections, regressions, changed responses and paired losses. This estimates immediate dependence on the learned signal. It cannot estimate how a model trained without messages would perform.

### Reading the decision

Apply the [unchanged rule](#continuation-decision) to Standard first. Distinguish language loss, autonomous call selection, supplied program quality, verified execution, response to a supplied number and exact end-to-end results. If required calls fail while supplied programs work, inspect marker separation and false calls. If operations fail despite strong address choice, stratify by slot and training support before considering operation supervision. If verified values improve but answers fail, inspect within-range likelihood shifts and digit errors before considering targeted numerical supervision. If natural returns move likelihoods yet greedy responses have poor formatting, isolate serialization. Consider an architectural experiment only after replicated failures on supported examples and evidence from the inference controls. An intervention would need a separate approved boundary and recovery plan. No automatic continuation follows this report.

### Clock and return identification

Use [these exploratory controls](../src/cahokia/eval/ii_crossed.py) only after the [registered paired comparisons](#paired-48-hour-review). Leave the original probes intact. Freeze `ii-crossed-reader-v1` at `fe8957333cc74514150c96e1763613da6e7d418eedca1afe65bf9106ac98b980` before scoring. It covers exact case order, clock features, prompt and answer IDs, reference tapes, independently executed returns and the gradient batches. The existing temporal digest applies to resolution. Each invocation requires exclusive compute, an unchanged state digest and a completed ledger row. Budget the original message controls first. If time is limited, start the additional paired measurements with `--depth 2` at both pins. Default depth selection covers all three.

```sh
for pin in broad-24h broad-48h; do
    uv run --frozen python scripts/ii-review.py --pin "$pin" --crossed
    uv run --frozen python scripts/ii-review.py --pin "$pin" --resolution
    uv run --frozen python scripts/ii-review.py --pin "$pin" --signal
done
```

* Clock invariance uses eight answer roots, two tasks, two operand ranges, two wordings and four availability states. Keep the event counter fixed within each set. Change only clock availability within a quartet. Compare greedy responses including stop reason to the populated case. Report direct retrieval likelihood without inserting a marker, and arithmetic likelihood after a supplied verified return. Familiar means familiar syntax and magnitude. The retrieval range manipulation changes the distractor only. Independently rotate the order of keys and meanings on 256 further prompts. Multiple variants of the same root are dependent.
* Eight pairs per contrast isolate adjacent values, one low bit, equal magnitudes across sign, larger same-sign changes, zero, decimal and binary boundaries, equivalent programs, opcode and length. Score both naturally valid sides with the verified return. Separately intervene on the same prompt by exchanging only value bits, swapping metadata at fixed value, or changing status alone while retaining a payload. The latter is deliberately inconsistent. It tests a feature and must never be counted as real execution. Positive sequence margin favors the target over the independently executed foil, including end-turn. Report changes in margin, exact response, termination, echo, validity, digit matches and sign and absolute magnitude errors conditional on valid integers. Distinguish the target from the intervened value.
* [Time propagation](../src/cahokia/eval/ii_signal.py) compares before and after against equality over the original 96 scenarios. For selection cases, hold the marker and its zero return features fixed so a changed program cannot cause a changed time trace. Require bitwise forward parity with native inference. Count identical vectors, distances, decoded tape and top-token changes from input features through each pass and first answer logits. A nonzero difference need not carry a useful decision.
* Gradient comparisons use development indices 16,384 through 16,415, two fixed 16-row batches. Check the production prefix decoder against real execution. Compare canonical with selected features on all rows and within each observed outcome stratum. Within each nonempty stratum also isolate non-marker answer gradients to avoid masking a conflict with large shared instruction losses. Compare against unavailable results and a hypothetical mask dropping non-marker assistant labels for failed calls. The latter changes the assistant denominator. Preserve marker and field supervision. Reconstruct differentiated component losses, report component gradient norms, differences and cosines, and leave empty strata and zero-norm angles undefined. These are local measurements before clipping or optimizer state, with no optimizer step. They cannot recover past writer errors or establish how training would respond.

Use `scripts/ii-evidence.py --periodic --through "$EXIT_UPDATE" --reviews-only --reviews` followed by completed ledger IDs for a separate sanitized export. Inspect before publishing. Keep receipt paths, raw generations, tensors and private case evidence local. Record failed qualification separately.

### II.1 decision rules frozen before its first update

The operator pause supersedes the proposed 48-hour comparison. Use `scripts/ii-compare.py --early --before 213 --after 212` for the [authenticated original comparison](figures/ii-pair-64622-71502.json) under `12aba1e`. No outgoing evaluation exists for this pause. Re-evaluate the early pin and the new timed endpoint with the same clean evaluator. Use the registered primary flags first and `--verify-outgoing` only on a new timed endpoint. Then run the crossed, transport (`--places`), signal and message controls. Compare with `--refined ii-2h` or `--refined ii-6h`. The [value test](../src/cahokia/eval/ii_places.py) freezes two adjacent magnitudes for each of 32 roots, with new wording and decompositions. One stratum uses small integers. The second reserves absolute results from 70,000 through 79,999 from canonical training. This does not guarantee absence from natural text or unlogged writer outputs.

Standard is primary. The [early pin](figures/ii-primary-71502.json) scored 1.42924 BPB. The preceding five periodic scores ranged from 1.41964 to 1.45709. Investigate two consecutive observations over 1.45783 (+2%) or a domain over its baseline by 5%. Stop for two consecutive pooled observations over 1.50071 (+5%). Use paired document differences before judging recovery. Investigate a sustained 5% synchronized slowdown, stop at 10% without a measured compensating gain. Use matched stream and depth after first compiled calls. Record the full charge too.

The [exploratory baseline](figures/ii-controls-71502.json) scored 0/128 on supplied crossed addition and 0/64 in each transfer stratum. Pool adjacent, low-bit, same-sign, binary and decimal pairs as a descriptive magnitude diagnostic. The 80 directions reuse eight roots. Baseline margin was +0.01808 nats per response and digit fidelity 23/224. Report swap-induced margin changes separately. Never pool sign reversal into this measure. Report exact responses, integer validity, sign, termination and digit accuracy with denominators. For unseen-value uncertainty resample 32 paired roots together across checkpoints, including both directions. Keep the original 28-scenario transfer estimator unchanged.

At two hours require healthy systems, no sustained language regression, no loss of more than four familiar register pairs' base values (28/28 originally), and no rise above 4/16 false calls (1/16 originally) for promotion. Report 6/16 original required calls, 6/32 exact answers and 0, 1 and 0 autonomous paired computations for register, expiry and chain respectively as separate references. Investigate any loss in these small panels. Require at least one substantive numerical signal to reach six hours.

* Four new exact supplied answers across at least two roots in the crossed panel, corroborated by an exact answer on new decompositions or better pooled same-sign margin.
* Or a rise of at least 0.05 nats per direction in the pooled magnitude margin with at least five percentage points better digit fidelity and a positive improvement in correct-versus-swapped margin on the new decomposition panel.

These are engineering thresholds for allocating compute. They are not significance tests. Improvement in sign alone, repeated variants of a single root, lower natural loss or fewer calls alone cannot qualify. A pass permits continued observation to six cumulative hours only. Stop if evidence is inconclusive. A claim of numerical transfer requires actual improvement on reserved values. Record failures without changing thresholds.

### Supplementary two-hour audit

The [registered criteria](#ii1-decision-rules-frozen-before-its-first-update) still determine eligibility. Score the registered protocols on authenticated pins under a common clean revision first. Run the same crossed, places, signal, resolution, message and numerical controls at Standard on both pins. The successor also needs `--verify-outgoing --language --events 32`. Pair the two control receipts with `scripts/ii-compare.py --refined ii-2h --controls --before ID --after ID`. Compare the correct-minus-swapped sequence margin, resampling both directions of each root together. Cells in the crossed table share roots. A single cell with two exact answers proves at least two distinct roots. Sums across cells cannot in general establish that.

**Exploratory only.** A separate clean evaluator adds `--execution --supplement --language --events 32 --depth 2` on each pin. Require outgoing parity on the successor. [The diagnostic](../src/cahokia/eval/ii_supplement.py) scores the same 64 frozen independent Python repositories after checking the complete 24-part overlap audit. It independently regenerates the original, transfer, temporal, crossed, binding and rotation prompts to capture the joint event of a necessary call, a generated marker, a successful execution with the correct value and an exact terminated answer. Recheck all original counts. Report exact answers after a wrong result, failed call, omitted call or unnecessary execution separately. A numerical coincidence can count as a correct value. Report canonical, proven shorter minimum, finite agreement and observed counterexample separately. Repeated presentations are descriptive.

[Action and value protocol](../src/cahokia/eval/ii_support.py) `ii-action-and-value-v1` fixes eight operand roots, two opaque keys, four layouts and four clock conditions. Each pair changes just the requested key. Both answers have the same sign and length. The two instructions and two key assignments vary independently. Compare both queried actions, both calls, neither call and reversed decisions, plus marker probabilities. The distinct roots supply the independent units.

Use the two-hour training cutoff for both panels. For each of eight roots, compare two observed one-step decompositions with the same values from unseen operands. Select separate pairs of adjacent novel signed three-digit and five-digit targets within the observed range with each digit observed at its place. Compare these with adjacent values in the reserved 70,000s. Exclude known numerical answer labels through the cutoff, including pre-intervention events, from novel sets. This cannot exclude undocumented writer returns or natural-text occurrences. Check all new prompts against the consumed procedural text and known development panel. The reserved stratum is a separate extrapolation check, never a substitute for the frozen places panel.

Measure greedy readout and forced sequence loss with the checked result and a same-metadata swap. Report magnitude agreement without sign, sign on valid integers, exact termination and missing digits. Right-aligned place accuracy uses actual target places and counts absent predictions as misses. The primary digit estimator remains left-aligned, with the longer string as denominator. Compare marker-conditioned gradients on the 28 edited reductions with a verified shorter minimum and a deliberately invalid empty program. These interventions measure sensitivity to execution metadata and missing content. They are not observed writer error rates. The supplied-prefix timing diagnostic reports ten synchronized median batch times after two warmups. It excludes prefill of a generation cache and the subsequent autoregressive answer.

**Operational limit.** Window order and spent seconds are enforced by the managed worker. No scientific review receipt is required by the current admission code. Keep D closed unless all conditions actually pass. A future enforcement change should bind an explicit review decision to the incoming manifest and digest, both ledger-backed paired comparisons, criterion revision and remaining authorization. Require it at launch and again under the compute lock. This would change authenticated supervisor and window-policy files, so it needs a separate source migration before use.

### Matched temporal development

The [frozen panel](../src/cahokia/eval/temporal.py) uses 48 classification and 48 record scenarios, each with eleven variants. Within each scenario the UTF-8 prompt, tokenization, entities and operands stay fixed. Six elapsed offsets (−16, −2, −1, 0, +1, +16 seconds) span three threshold bands and both strict-below and at-least rules. Equality is in the latter interval. Missing elapsed time requires unknown. Two UTC-only and two event-index-only perturbations test invariance near the threshold. The second panel revision counterbalances queried name against record position before any model scoring. The first draft remains in commit `5a54a49`. The historical 32 examples are unchanged.

Score exact terminated answers, three disjoint across-threshold pairs, before/equal transitions with both answers right or a change with at least one error, unchanged or missing predictions, boundary accuracy, missing accuracy and first-instruction operand pairs over required cases. Report nuisance invariance alongside both correct, since a constant can be invariant. Empty or unterminated predictions cannot earn invariance. The [baseline table](figures/ii-procedures.json) includes a best in-sample constant and heuristics with access to availability, prompt parsing and arithmetic. Use 2,000 deterministic percentile draws over whole scenarios per family. The 1,056 rows are dependent.

## Cahokia I and shared infrastructure

The training corpus has a fixed source-language split of 72 documents, 24 from each stratum. Its next-token loss and bits per byte track broad training. Broad extensions leave those documents and their digests alone. The optimizer pilots used a separate qualification split.

The independent capability panel pairs a short version of each auction or inventory case with versions sized for 1K, 2K, 4K, and 8K including the answer allowance. Distractors are entries in the same synthetic log with other lot or SKU identifiers. The development and final panels use different generator families, wording, and numeric ranges. Cases cover current facts, corrections, negation, missing fields, simple limits, and totals from separated entries. The final set is procedurally reserved for the frozen checkpoint and prompt configuration. Training and tuning artifacts must use other generator families and seeds. Reserve the final output files outside Git and keep answers separate from prompts.

```sh
uv run cahokia freeze-eval
uv run cahokia verify-eval
uv run cahokia score-record RESPONSE.json GOLD.json
```

The default is eight generator families per split and 12 independent cases per family. Each case has one gold answer and five prompt lengths. The verifier checks checksums, tokenizer identity, evidence citations, generator-family disjointness, and complete pairing. Save the local generator source revision and manifest when recording results. Use the development set for threshold selection and diagnosis. Run the final set after freezing the checkpoint, prompt, decoding settings, and depth and tool comparisons.

A useful 8K result requires at least 70% exact answer accuracy and at least 85% of paired short accuracy. Report format, facts, evidence, missing fields, arithmetic, rule and decision separately, with family-level uncertainty. Include evidence position and context sizes alongside answers. Report the Fast-to-Standard and Fast-to-Deep changes in both directions. Tool comparisons use the same checkpoint and prompts with independently verified function results.

This is a synthetic, procedurally reserved record-reasoning panel. Source-language loss and broad capability claims require their own evidence.

The first frozen private panels contain 96 development and 96 final cases, each with five paired prompts. A single short development prompt was decoded from broad pretraining update 261 at all three depths to verify the measurement path. It is an interface smoke test of an early base checkpoint. Keep final results reserved until the candidate, prompt, and decode settings are frozen.

To score a verified local generation on the entire development panel, use `uv run cahokia evaluate-panel GENERATION`. The optional `--context 0 --cases 1 --max-new-tokens 12` settings reproduce a small development smoke test. The final option requires the whole frozen panel. Output stays in the local private artifact directory and records checkpoint, panel, and chat-template digests.

Use `uv run cahokia summarize-panel RECEIPT.jsonl` for per-family Wilson intervals, paired depth outcomes, latency, token count, and peak memory. The complete 8K report pairs each long answer with its short counterpart, and applies the absolute and retention thresholds independently for each depth. Add `--paired-against PLAIN_RECEIPT.jsonl` to an assisted receipt to compare tool outcomes on the same checkpoint, panel, prompts, and decode budget. Incomplete depth pairs are rejected, and newly generated complete-panel receipts declare the expected prompt count.

## Language modeling metrics

The language holdout reports mean negative log-likelihood in nats per target, tokenizer perplexity (`exp(mean nats per target)`), and bits per original UTF-8 byte, overall and by source. Use the same tokenizer and evaluation split when comparing perplexity across checkpoints. Capability-panel results measure task performance separately.

## Paired recurrent depth on the language holdout

Use a released compute slot. Routine training validation continues to score Standard only. The scheduled review uses the [frozen evaluator commit](https://github.com/lukifer23/Cahokia-98M-MLX/commit/0c587ae) to qualify the extra diagnostics on the established panels.

```sh
uv run cahokia measure-checkpoint PINNED_GENERATION --paired-depths subset --verify-standard
uv run cahokia measure-checkpoint PINNED_GENERATION --paired-depths full --verify-standard --check-forward-precision
```

The subset freezes four documents per source, selected by the smallest opaque source-document hashes. Both panels bind the original validation files and tokenizer before scoring. Each depth uses the same document order, token and context chunk boundaries, and BF16 precision. The opt-in Standard check reruns the routine evaluator on the same passages and requires equal counts and agreement within one millionth of a nat per target. Routine Standard-only training validation keeps its existing cadence.

The local receipt stores summed per-document loss, byte and target counts, checkpoint digest, training and evaluation revisions, and panel fingerprint. Reported differences are additional depth minus baseline, so negative values indicate a reduction in loss. Stratified paired bootstrap intervals measure document variation within this campaign. Treat the 12-document panel as exploratory and keep its curve separate from the 72-document panel.

Use `uv run cahokia run-report RUN --export DIRECTORY` to export milestone and performance CSVs and the compact Markdown research log. A paired receipt needs its original run lineage to enter the export. Performance rows group attempted updates by segment, depth, context, and window. Complete post-warmup depth cycles stay separate from the first updates after resume and partial cycles. The ledger log keeps these costs in total active time. Peak allocation is the process high-water value observed in each group. Historical fields without evidence stay empty. Routine evaluations remain in the milestone CSV when their exact checkpoint was unsaved or pruned. These rows retain their observed update and metrics and have a blank checkpoint digest.

The next-review evaluator computes an equal-domain sensitivity estimate by averaging the three paired domain effects. The pooled estimate continues to weight by original bytes. Both estimates report stratified document-bootstrap intervals. The optional Standard audit uses FP32 logsumexp minus the target logit on the same BF16 logits. The optional precision check holds the BF16-rounded checkpoint weights fixed and uses FP32 forward computation on one frozen document per source.

The extended milestone CSV derives paired deltas and confidence intervals again from complete per-document receipts. Standard and Deep rows carry comparisons against Fast, and Deep also carries the comparison against Standard. The CSV retains phase-local and cumulative applied targets in separate columns. Older lineage without evidence stays blank. The exporter preserves each observation by source event, including before, periodic, and after observations at the same update. The per-run provenance JSON resolves its metadata IDs. Pooled rows include 70/20/10 source-weighted NLL when counts exist for all three sources. The public elapsed evaluation column remains empty until a warmed, audit-disabled timing protocol is run at all depths. Raw receipts keep whole-panel times, which can include reference loss calculation and synchronization for Standard. Routine Standard-only measurements have no paired values.

## Next review

The first-hour run improved Standard held-out loss while passing none of the three informal prompts. Keep the original broad recipe and repeat the prompts after more exposure. The batch-two pilot is closed for broad training because it gained under 1% and raised peak allocation. The first paired review measured [three early checkpoints](progress.md#same-weight-depth-comparison) on the frozen subset. The next scheduled review adds the full language panel and repeats the informal prompts. A separately trained single-pass control would be required for a claim about training efficiency.

## Base document completions

The next scheduled review also runs two fixed document prefixes, one prose and one Python, at all depths. Document mode uses the training document delimiter and terminates at the end-document token or the token limit. Reports include repetition, termination, and FP32 next-token likelihood of the supplied reference continuation. These are diagnostic probes. Existing chat checks stay separate.

```sh
uv run cahokia generate PINNED_GENERATION --document-prefix --prompt-file PREFIX.txt \
  --reference-file REFERENCE.txt --depth 1 --depth 2 --depth 3 --max-new-tokens 64
```

## Record-edit development challenge

Neither challenge has reported model scores yet.

```sh
uv run cahokia freeze-challenge
uv run cahokia evaluate-challenge PINNED_GENERATION
```

The separate v1 challenge contains 24 scenarios across auction and inventory. Each has the original, a single relevant edit that reverses the decision, and a single irrelevant edit that preserves it. Records share the same format, and the evidence position is balanced across three locations. Reports group pairwise exact success, correct decisions, evidence correctness, and whether the predicted decision changed as intended. These runs do not read or amend the reserved final panel.

Challenge v2 is frozen separately with 96 rows across 24 scenarios. The records use equal-width entity IDs, near-threshold amounts, randomized evidence positions, matched edit magnitudes, and an entity-swap variant that changes only the requested ID. Its longest canonical gold response takes 48 tokens including termination against a 128-token limit. Select v2 with `--version 2` on both challenge commands. Challenge v1 and the reserved final panel retain their original digests.

The 48-hour fact-edit comparison uses the day-one and 48-hour broad pins, the existing frozen v2 development deck, and all three recurrent depths. For each original, relevant-edit and irrelevant-edit prompt, score the same two full answers teacher-forced under the model. The candidates are the original and relevant-edit gold records serialized in the declared Answer field order as compact JSON, including end-turn. Record token counts, sequence NLL and NLL per token. Rank by total sequence probability and count exact ties separately. Positive edited-answer log odds favor the relevant-edit answer. Report the paired change in these odds and how often both preferences are correct. Score ordinary greedy generations independently using the existing 128-token cap and component verifier. The existing entity-swap condition contributes to the free-generation results. All case-level receipts stay local.

## Separating recurrent direction from residual magnitude

Freeze **third-pass-factorial-v1** before scoring day one and the 48-hour checkpoint. A third invocation can change the direction of a token state and its magnitude. Even with RMS-normalized sublayers, the magnitude sets the balance between the skip path and the next residual branch. Does the third invocation contain useful directional information masked by an increase in residual magnitude?

Use the fixed 72 documents at 1,024, reset positions for each scoring window and keep all suffix blocks unchanged. At each token take the states A and B after the second and third applications of the shared pair. Feed the five-block suffix either A, B, B rescaled to the RMS of A, A rescaled to the RMS of B, or the midpoint (A + B) / 2. Compute transformations in FP32, round to BF16 and reuse the original output head. Each intervention is causal and label independent. These are full-window experiments without cache changes. Each transformed arm needs all three model passes. Shared work in this diagnostic cannot establish serving latency.

The primary estimand is pooled BPB of the direction-only arm minus Standard. Require a decrease of at least .001 BPB and a paired 95% interval wholly below zero at both checkpoints before considering a separate serving test. Interpret this as masking only if ordinary Deep is worse than the direction-only arm. The radius-only and midpoint effects, the cosine between successive displacements, and step RMS are exploratory. Average geometry per target, resample documents within domain 4,000 times and report the endpoint differences. Successive checkpoints reuse the same panel and are dependent. Stop after five minutes per pin or at a resource guard. No optimizer updates or new parameters.

Run `uv run --frozen python scripts/probe-recurrence.py GENERATION VERIFIED_FULL_RECEIPT` in an exclusive slot. Standard and Deep must reproduce the verified full receipt to within 1e-6 nats per target for every document. Keep document rows private.

## Decision sensitivity without numerical copying

The separate **bare-decision-v1** diagnostic uses the identical v2 user prompt and assistant marker. Its only candidates are the two lower-case decision labels followed by end-turn. This deliberately scores a partial response to a JSON request. Its value is the within-scenario contrast with fixed candidate strings. It cannot establish free generation competence. Use `uv run --frozen python scripts/decision-probe.py GENERATION` after the primary `evaluate-challenge GENERATION --version 2` measurement at day one and 48 hours. It binds the original local v2 manifest and regenerates all cases for comparison.

Orient log odds toward the decision correct under the relevant edit. The primary contrast for this diagnostic is relevant minus irrelevant log odds, averaged over 24 scenarios. The two variants change the same numerical value at different positions. Length and unconditional label biases cancel in this difference. Report raw sign changes, reversals in the wrong direction and ties separately. Compare original versus entity swap to test subject selection. Resample whole scenarios within each domain for uncertainty and reuse the same draws across depths and checkpoints. Seek a positive interval and more correct than incorrect flips before interpreting a positive mean as decision sensitivity. A favorable full-answer contrast alone can reflect copying the selected number twice.

`uv run --frozen python scripts/score-edits.py DAY_ONE_PRIMARY DAY_ONE_PROBE LATER_PRIMARY LATER_PROBE` reads the private receipts and emits scenario means, checkpoint and adjacent-depth contrasts with paired intervals. Binary measures are fractions of the 24 scenarios. Multiply them by 24 for counts within one variant. Repetition uses generated token trigrams and is omitted if any answer contains fewer than three content tokens. Termination includes an end marker on the last allowed step. These two metrics require the new greedy receipts. Sequence NLL averages equally across scenarios, and the per-target measure averages each scenario's mean NLL.

## Interim decision after the post-transport restore

Select the first managed boundary immediately following the first periodic evaluation after update 89,333. Fix the selection by event order regardless of score. This additional diagnostic responds to the small recent median loss change. The 48-hour review remains a separate event. Use the six-hour and day-one pins for language controls and day one for the v2 factual-edit and third-pass diagnostics. Preserve the 48-hour decision criteria. The intervention and edit protocols above were frozen before the interim scores.

The primary interim comparison is Standard versus day one on the full language panel. Treat a pooled reduction of at least 0.5% with a paired interval wholly below zero as material for this screen. Check agreement in mixture-weighted NLL, domain BPB and the 64-repository confirmation panel. Inspect a disagreement before granting further broad time. Repetition and task-level results are independent gates for claims about capability. A zero exact score cannot distinguish failure to follow the chat schema from failure to identify the relevant fact. Compare likelihood and the bare decision contrast on the unchanged prompts. The ten-event routine monitor resumes after this diagnostic, retaining the first event.

Run `uv run --frozen python scripts/compare-language.py AUDIT --pair EARLY_PIN EARLY_FULL --pair DAY_ONE DAY_ONE_FULL --pair LATER_PIN LATER_FULL` with the exposure audit and private full-panel receipts. The script checks the stored endpoints and independently scores the same 64 Python documents at all depths. Each is from a different repository. The Python bootstrap uses seed 10629, 4,000 draws with replacement, and the historical ordering by descending byte count. Whole-document changes on the original language panel retain the original stratified bootstrap. All comparisons describe one lineage. The diagnostic timing includes loading, scoring and analysis.

### Does the model use information beyond the last 64 tokens?

For the interim comparison, freeze `matched-history-v1` on the day-one and interim pins. Use the first 512 IDs of each eligible full-panel document. Predict IDs 480–511, indexing from zero. Each condition scores the same 32 targets with teacher forcing. Feed the original 480-ID prefix, only its last 64 IDs, or the first 416 IDs from another same-domain document followed by the correct last 64. Choose the next eligible document in sorted frozen-ID order, wrapping within each domain. The donor controls input length but can introduce a disruptive discontinuity. The shorter input resets the position origin under relative RoPE.

Use `uv run --frozen python scripts/history-probe.py EARLIER_PIN LATER_PIN`. Primary effects are local minus full and donor minus full nats per target at Standard. Require both paired 95% intervals above zero to support use of coherent history. Evaluate the change in those effects separately. The other depths and domains are exploratory. A shared donor chain limits independence of document draws. Positive effects could reflect topic or repeated strings. This experiment cannot demonstrate 8K retrieval, reasoning or a training advantage from recurrence.

### Local checkpoint variation and weight averaging

The interim comparison showed a large Python loss increase alongside better prose. This **exploratory** follow-up is conditional on seeing that split. Use the two available neighboring pairs, the retained pre-update pins 85,513 and 86,267, then the rolling pair 90,218 and 90,668. Select no additional endpoints based on their scores. Score both raw endpoints and their equal-weight parameter midpoint at Standard. Average aligned FP32 master tensors before BF16 inference. Never publish the midpoint as a training generation, interpolate optimizer state, or resume it.

Use all 72 language documents and the same independent 64 Python repositories with unchanged target windows. Compare the midpoint separately with each endpoint and their mean loss. The mean-loss control is the expected loss from choosing one endpoint uniformly at random. It is different from a prediction ensemble. Report mixture NLL, source BPB and paired intervals. Verify the newest endpoint against both prior receipts. As an engineering screen, require at least 0.5% lower pooled BPB than **each** endpoint in both pairs and an upper paired bound below zero, with no increase in mixture NLL or independent Python BPB versus either endpoint. If it passes, repeat on a prospective pair at the next review before adopting any evaluation convention. Keep the raw checkpoint primary in every case. Charge at most six minutes. Dependence between checkpoints, post hoc selection of the question, and two gaps of different lengths limit inference.

### Reproducing the development aggregates

For the unaided short panel run `uv run --frozen cahokia evaluate-panel GENERATION --split development --context 0 --max-new-tokens 157` for both checkpoints. This chooses the short version of every development case. The shared structural audit checks disjointness and integrity of both splits. Only development prompts are scored. Version 2 of the separate edit test requires `uv run --frozen cahokia evaluate-challenge GENERATION --version 2`. Use each local receipt path in the commands below. Keep raw receipts and responses outside Git.

```sh
uv run --frozen python scripts/score-edits.py DAY_ONE_PRIMARY DAY_ONE_PROBE LATER_PRIMARY LATER_PROBE --csv
uv run --frozen python scripts/review-generation.py --edits DAY_ONE_PRIMARY LATER_PRIMARY --development DAY_ONE_SHORT LATER_SHORT
```

The edit table reports means and 95% paired intervals. `1`, `2` and `3` denote Fast, Standard and Deep. A depth difference subtracts the preceding depth. Change subtracts day one from follow-up. The generation table includes exact counts, average within-response repeat fractions, total latency, median first-token time, prefill throughput and decode throughput. Decode excludes the first emitted token and its elapsed time from both sums. Seconds per success divides all generation time by exact successes. It is absent for zero successes. This is an observed cost over the case mix, without any retry policy.

For weight averaging, use `uv run --frozen python scripts/checkpoint-midpoint.py PRIVATE_COMPARISON --pair EARLY_A EARLY_B --pair LATE_A LATE_B`. The comparison input is the local document-level record saved in `private/comparison-*.json` by the paired language script, including the final endpoint. Check the reported per-document reproduction error before interpreting any contrast.

### Exploratory decomposition of v2 answer loss

The interim Standard checkpoint assigned lower probability to correct answers than day one. After observing that change, we ask whether the difference is concentrated in the changing numerical fields, decision text or the fixed parts of the response. Preserve both original candidates, all three primary prompts, both pins, and all depths. Recompute forced token losses and require sequence sums to reproduce every primary candidate receipt within 1e-5 nats per target.

Partition the canonical ASCII answer by the BPE tokens touching the first amount, repeated computed amount, evidence string or decision value. Classify remaining text as template and the final control separately. A token crossing a boundary contributes its full loss to the touched value. Reject tokens touching two fields. Compare the sums of losses per answer and the contributions to relevant-minus-irrelevant log odds, with unit weight per scenario. Only the original prompt is used for the primary loss decomposition. Use the same stratified paired bootstrap as the edit protocol. Do not interpret a decision after a forced amount, evidence and rule as unaided selection. A repeated amount can be copied from earlier **answer** tokens. The contrast is descriptive, without any change to the primary score. Limit the extra evaluation to two charged minutes.

Run `uv run --frozen python scripts/edit-components.py DAY_ONE DAY_ONE_PRIMARY LATER_PIN LATER_PRIMARY`. The first and third arguments are local generation directories. The second and fourth are the private primary v2 receipts. Summing mean components should recover the primary sequence NLL and full-answer edit contrast up to floating-point reduction error.

### Single-token counterfactual stress test

After both structured development panels failed, freeze a separate exploratory test on the six-hour, day-one and interim pins. Use plain document prefixes with no chat roles, sampling or tools. Force two candidate alternatives that are each exactly one token in context. The two versions of each prefix reverse the correct preference. Every candidate is correct equally often within each pair. Score both using the identical final logit vector. Report strict wins, ties, both correct, both reversed and the logit contrast, together with top-1 accuracy across the full allowed document vocabulary. Count ties as failures. A fixed preference can reach 50% on individual items and zero on pairs.

Use direct agreement and agreement across a modifier, exact digit copying, retrieving one of two values by name with and without unrelated filler, Python bindings, Python conditional expressions and small positive sums. Each family contains 32 pairs except addition with 16 disjoint pairs of equations. Use the same lexical items across corresponding near and far conditions. The short and long retrieval conditions jointly vary interference and distance. These are controlled probes of completion behavior, with no claim to unseen facts, broad reasoning or independence across templates. Treat whole pairs as units, bootstrap 4,000 times and compare the same pairs across checkpoints. The primary descriptive statistic is both-correct rate at Standard. Check whether changes exceed ten percentage points with a paired interval excluding zero before describing a material gain on any family. No family or depth selection on the final holdout. Use at most three charged minutes and preserve all failures.

Use `uv run --frozen python scripts/stress-completions.py --freeze` once to bind the generated token IDs, tokenizer and evaluator outside the repository. Then supply `SIX_HOUR DAY_ONE INTERIM` generation paths to the same script without the flag. Repeated freezes refuse to overwrite an identity. The frozen evaluation contains 240 pairs, or 480 plain next-token judgments per depth and pin. First-pair margins in each family must agree with independent forced losses. The top-1 vocabulary excludes non-document controls. A two-way win is a strict logit preference, and top-1 follows the greedy decoder's tie rule. The aligned quantity called contrast sums the two correct-minus-incorrect logit margins. The addition probe uses each ordered equation at most once, with a shared first operand in each pair. No extrapolation to multi-digit arithmetic is intended.

### Checks after the checkpoint midpoint result

The large two-pair gain motivates an exploratory replication on the **same** examples. This provides an implementation check only. Keep the prospective test outstanding. Independently rebuild the latest raw endpoint and its two-checkpoint mean in a new model from FP32 state trees, then round once. Use explicit log-sum-exp on all positions. Match both original receipts within 1e-4 nats per target per document.

At Standard on both panels compare the latest direction with each tensor rescaled to the average model's norm, and the average direction rescaled to the latest tensor norms. Include all trainable tensors, with one scalar norm per tensor. For raw weights report a post hoc calibration comparison allowing a global logit multiplier in {0.80, 0.85, ..., 1.20} and report the best grid value on the same observations as optimistic. Also test a fixed equal-weight average of **all four** endpoints as an exploratory span check. No selection of subsets, optimizer changes, stored composite weights or changes to the deployed model. Cap this check at six minutes.

Use `uv run --frozen python scripts/check-averaging.py PRIVATE_MIDPOINT A B C D` with the four chronologically ordered generations. The first input is the local `private/midpoint-*.json` containing document-level endpoint and midpoint observations. Keep development and final data separate.

### Does weight averaging help behavior?

After observing the raw completion test and the language gains, evaluate both two-pin averages and the four-pin average on the unchanged completion deck at all depths. Use the most recent member of each average as the intended reference. Only the latest raw checkpoint has a matched single-token receipt among those endpoints, so treat the older average as descriptive. Compare the two latest averages with raw 90,668 by whole pairs. The primary descriptive test remains both-correct at Standard, including all eight families. Repeat the original 96 greedy v2 prompts at Standard for each average, with the identical 128-token limit and scoring rules. Any valid exact answer would break the observed floor, but a single success would not establish competence. Keep the final evaluation sealed. Stop at four charged minutes.

Run `uv run --frozen python scripts/stress-averages.py PRIVATE_COMPLETIONS CONTROLS A B C D`. Use the private `completion-*.json` paired observations from the single-token test, the aggregate JSON from the independent replication, and the same four pins in chronological order. The comparison reuses the frozen evaluator, the independently reconstructed weight means and the original v2 generator.

## II.2 causal readout protocol

**Frozen before scoring, December 13.** Keep the [II.1 decision](research-report.md#two-hour-decision) and register no further training. Use only the authenticated 76,804 pin. Charge the whole diagnostic including failed sessions to `ii22-diagnostic`, maximum 1,800 seconds, with an internal margin for closure. Estimated costs are 20–60 s for historical and CPU audits, 120–420 s for supplied decoding and traces, 30–120 s for gradients, cache checks and depths, and 15–90 s for offline curriculum validation. Reuse authenticated language and temporal scores. Retain each failed charge. No optimizer step or competing model.

1. **Scale hypothesis.** Use 32 seeded roots. Each has a familiar program and operands, a new decomposition of the same result and an in-range unseen target. Keep reserved extrapolation, zero and carries separate. Compare numerical payload gains 0, 1, 4 on coordinates 0–29 only. Swap each verified return with a second verified same-metadata return at the same prefix. Score both candidate sequences through end-turn. Discrimination is the target-over-foil margin under the true return minus that margin under the swap. Analyze root means with 2,000 paired bootstrap resamples. The primary set is the 96 familiar, recomposed and novel presentations at Standard. Never pool reserved or zero cases into it.
2. **Decision.** Require higher mean discrimination, plus either four net new exact terminated answers across at least three improved roots or a gain of at least ten percentage points in fixed-target place accuracy together with at least +0.10 nats mean natural margin change. Require positive discrimination change on new decompositions with more exact answers or better fixed-place accuracy there. Sign, digit length and termination rates may each lose at most three points. Require unchanged writer and unmarked path. A pass merits qualification only. Negative or inconclusive evidence rejects a gain intervention now.
3. **Serialization hypothesis.** On the same novel roots give an operand-free user prefix with the same verified result and a supplied marker. Test native, swapped, magnitude removed and unavailable returns. Compare with a separate visible-number copy prompt. These are diagnostic conditions only. Failure even to echo visible values weakens an explanation confined to the projection. Measure teacher-forced token ranks, probabilities and stop timing separately from greedy generation. Preserve the historical 31-token answer cap. Verify cached prefixes against full re-evaluation and check the existing causal contract on the real model.
4. **Depth and supervision hypotheses.** Use identical novel pairs at all depths. Analyze marker activation, recurrent differences, suffix and tied logits. Compare marker, tape, sign, magnitude, continuation and stop gradients with the model restored and the optimizer untouched. Scope cost comparisons to the measured path. Zero gains imply no finite cost per additional success. Candidate data remain outside the worker.

All observations here are exploratory. Never infer II.1 improvement from a new denominator or infer autonomous success from a supplied answer condition.

The [input digest](../src/cahokia/eval/ii_readout_panel.py) is `8c6c4d261e2742018b1bfecaa420a8963f2da7dfdec2a01c3042cb9991c61573`. There are 168 presentations, including 32 reserved, 32 carry or borrow, and eight zero controls. Hold sign and zero fixed for all primary pairs. Zero-to-nonzero contrasts necessarily change the zero flag. The first input-generation attempt hit the strict rejection of a comma followed by three digits. Spelling out the separator resolved this before any scoring. No parser change.

**Post hoc sign follow-up, before its own scoring.** The first gain panel exposed a strong negative-sign preference. On each of its 32 novel roots, negate both operands and independently execute again. On the neutral Standard prefix keep only pairs differing in coordinate 31. Measure the change in minus probability and negative-over-positive sequence preference, greedy sign changes and correct switches. This is a diagnostic of a discovered bias. It cannot rescue a failed primary gain criterion.

## II.2 screen evaluation

The [predeclared gates](training-plan.md#proposed-single-window-and-frozen-gates) apply to the single screen from 76,804 to 77,604. Ledger 270 and 275 used `4b27881`, the same 16-key solver and Standard as primary. The [loader](../scripts/ii22.py) checks model and optimizer digests before and after. The [paired evaluator](../src/cahokia/eval/ii22_review.py) binds the language windows, action pairs, crossed clocks, transfer order and temporal protocol. Readout SHA-256 is `8c6c4d261e2742018b1bfecaa420a8963f2da7dfdec2a01c3042cb9991c61573`. Each pin has 232 numerical comparisons including the extra Fast and Deep scores on the same 32 novel roots. No sealed panel is used.

For each of 32 roots, average the change in true-minus-swapped sequence margin over its familiar, recomposed and novel examples. Bootstrap 2,000 whole-root draws with the version seed and report percentile bounds. Preserve end-turn in the likelihood. A switch requires correct terminated replies under both supplied values. A joint success instead requires the autonomous call, checked correct value and exact terminated answer on one required example. Report a perturbation counterexample separately even if this frozen joint statistic counts it. One transfer success requires both members of a base/edit scenario to meet that joint condition. Matched language units are the same ordered documents and independent repository controls.

After primary scoring, rows 277 and 278 at `c57dde1` replayed the 32 novel roots with the ordinary prompt, the held-out neutral prompt and each of the three training phrasings. Compare native, same-sign swap and removed magnitude. The last condition zeros only columns 0–29 and checks that the two resulting payloads coincide. Repeated phrasings do not increase the number of independent roots. Native and swap scores on shared prompts must exactly reproduce the original observations. These controls are exploratory. The [results](research-report.md#ii2-serialization-screen) and [reproduction instructions](figures/README.md#ii2-serialization) preserve the primary decision.

## II.3 causal protocol

This is a completed, exploratory read-only study. The [registration and gates for II.2](#ii2-screen-evaluation) remain unchanged. No sealed inputs were used. The review compared the II.1 pin at 76,804 and II.2 pin at 77,604 using 16-key solves. Neither the 32-key historical results nor a new training branch enter the comparison.

- The [runner](../scripts/ii23.py) checks a clean revision, two prior authenticated reviews, their ledger rows and hashes, tokenizer, source-bound state, full saved tensor digest, all three optimizer counters and the frozen numerical panel. Only one retained model is materialized at once. Inspect the [public report](figures/ii23-audit.json) by pin. The receipt index supplies task, revision, SHA-256, seconds and model peak bytes. The underlying records are private.
- For copy, intercept the actual cached argmax sequence under both decoders. Never remove a control token and restart. Control 5 ends the turn and control 6 requests execution in the ordinary decoder. The restricted decoder cannot make another request. Report zero-based positions. The [token classifier](../src/cahokia/eval/ii23_audit.py) partitions 16,384 ByteLevel entries into 10 single digits, 168 other canonical integer starts, 16 leading-zero continuations, 239 whitespace-prefixed numbers, separate plus and minus, 10 controls, 142 entries decoding with a replacement character and 15,797 other entries. Canonical answers have no leading whitespace or plus. Partial bytes do not count as numbers. We checked conservation of full-vocabulary probability. Tied ranks use the lowest token ID.
- On the 96 primary supplied cases compare verified, same-sign swap, sign only flipped, numerical coordinates 0–29 removed, unavailable and zero-feature states. Only the verified arm is a genuine return for this prompt. Every foil is independently executed. Score the first different target token at an identical preceding prefix, allowing turn to compete. There are 85 equal-token-length contrasts. Jensen–Shannon divergence and sequence differences use natural logs. A 2,000-draw percentile bootstrap samples whole roots, averaging variants inside each root first. The subset already sharing numerical tokens uses the roots represented there. A degenerate interval means no sample variation was observed.
- Cached rollouts supply zero tokens, a minus where applicable, through the first numerical token, or the common prefix. A canonical positive answer has no sign token. Count only the remaining target digits from the right, with missing digits wrong. Exclude empty suffixes. Teacher-forced log probabilities, forced-prefix generation and free autonomous outcomes are separate. Repeating the projected return after the marker is a full-sequence teacher-forced probe only, bounded to one supplied call with no subsequent control. Check pre-marker hidden states, writer, marker and repeated-zero parity exactly.
- The action controls use the first populated clock at each of eight roots and four layouts. Change one factor at a time, including switching both signs, increasing both magnitudes by one, substituting trained key names, exchanging the operator or changing the linking verb. Compare marker scores before any response. Word similarity is maximum set Jaccard over alphabetic words against the consumed four-key instructions. It is descriptive. The tape challenge varies each semantic literal independently over zero, its successor and its negated successor, excluding identity. Keep the doubling constant and threshold fixed. Recognize a canonical tape or the proven shorter MIN. A single discrepancy refutes equivalence. Passing a finite test proves no general identity.

### Depth and support audit

The runner regenerated the verified II.2 prefix and checked the two session logs, cursor, step, depth, targets and active fields on every admitted batch. Two integrated batches needed one retry. The same event-cycle integer drove both depth modulo four and generation. The [offline alternative](../src/cahokia/eval/ii23_audit.py) gives each modulo-eight stratum one Fast, two Standard and one Deep assignment in each 32-batch block. Independently seeded placements reverse Fast/Deep clock parity between successive blocks. It changes no historical receipt.

| Applied → reassigned, same rows | Fast | Standard | Deep |
|---|---:|---:|---:|
| Batches | 40 → 40 | 80 → 80 | 40 → 40 |
| Four-key | 160 → 80 | 160 → 160 | 0 → 80 |
| Structured | 0 → 80 | 160 → 160 | 160 → 80 |
| Below | 160 → 80 | 160 → 160 | 0 → 80 |
| At least | 0 → 80 | 160 → 160 | 160 → 80 |
| Neutral groups containing zero | 40 → 10 | 0 → 20 | 0 → 10 |

The JSON contains full contingency counts and descriptive Cramér's V. Family .250, threshold direction .707 and neutral zero .311 become zero. Neutral sign falls from .220 to .005. The template proxy is the first word, sometimes an entity. Carry/borrow is defined only for literal single-step addition and subtraction. The alternative retains sampling variation, including structured subtype V .274 and neutral length .137. All core cells are represented. On the original zero-only clock subtable only Fast exists, so the convention V=0 for a constant margin conveys no evidence of independence. Use the zero-vs-nonzero table instead.

### Reproduction boundary

Inspect the aggregate with `jq '.["ii22-screen"].prefix.decisions' docs/figures/ii23-audit.json`. In an authorized, clean checkout, after the four operational checks, `uv run --frozen python scripts/ii23.py report` rebuilds from the exact private input set, writes a fresh private ledger receipt and never touches a milestone. Compare its `.result` with the published JSON. New machine-specific receipt IDs cannot silently replace the pinned set. The original receipt modes are audit, copy, prefix, programs, pairs, qualify, sensitivity and late. Model modes take a suffix such as `-ii-2h`. The investigation is closed. Do not rerun these modes under spent authority.

## II.3 screen review

Use the [predeclared gates](training-plan.md#frozen-proposed-gates) as written. The read-only diagnostic and the trained screen have distinct receipts. Row 314 used the same authenticated 16-key scoring implementation, tokenizer, inputs and panel as the 76,804 reference in row 270. The [paired exporter](../scripts/ii23-report.py) verifies the private checksums, operator decision, logged batches and ledger before using the calibrated II.2 reduction functions. Inspect the [public evidence](figures/ii23-screen.json) without running MLX. No final evaluation cases were used.

For the primary outcome, score the correct answer and an alternative including turn on the original prefix. Subtract alternative log likelihood from correct log likelihood. Subtract the resulting margin under a substituted same-sign payload from its genuine counterpart. Average the three variants per root and then compare the 32 matched roots. Use 2,000 whole-root bootstrap draws. Count a swap-following root only if a single contrast produced both exact terminated responses. Report correct decimal places right-aligned against target length. Extra or missing characters still disqualify exact answers. Separate autonomous, supplied-marker, supplied-result and visible-copy conditions.

Two **exploratory** checks followed the registered comparison. They cannot change the decision.

- Row 315 used real greedy generation for 96 arithmetic presentations at each depth, alternating ascending and descending depth by root. Compare Standard calls and correct computations against row 290. Also repeat the 32 novel payloads under five instructions and genuine, swapped and magnitude-removed returns. Removal disables the late route through its presence check. It cannot isolate individual features of the learned route. Four consumed batches (1, 171, 342, 512) give a descriptive Standard fit check. The same 64 examples are scored regardless of their original training depth.
- Row 317 matched token sequences and prefixes from row 290. Verify identical teacher-forced probabilities to row 314 and invariant writer scores. At the first differing token, score binary preferences and full-vocabulary winners under both returns. For the continuation check, provide the sign when negative and the first magnitude token, then count only the remaining digits and turn. Exclude the 33 single-magnitude-token cases. The new analysis in `supplement` also groups outcomes by target digits and BPE tokens. Parity and place response average the gain on each of the two target strings under its own payload versus its partner. None of these supplementary counts is an autonomous answer.

The matched action panel has 128 pairs but only eight numerical roots. Group layouts and clock variants by root. Report call separation separately from computational success. The historical direct numerical score counts exact responses on no-call tasks regardless of actual action. The additional `direct_numeric_uncalled` count requires no generated request. A joint success always requires a required task, generated call, valid correct execution, exact reply and proper termination on one presentation.

## II.3b matched serialization

**Prospective and closed.** This protocol and the clean Git revision are bound by the proposed [operator receipt](qualification.md#ii3b-admission). Preserve the existing II.3 review above, including the fixed panel SHA-256 `8c6c4d261e2742018b1bfecaa420a8963f2da7dfdec2a01c3042cb9991c61573`. Use the calibrated 16-key II.1 baseline at 76,804 and its authenticated review 270 and prefix receipt 290. Keep the 32-key historical observations separate. The frozen selective screen at step 512 remains a descriptive reference. There is no opportunity to change B after seeing A.

### Matched estimand

The independent unit is a root. Standard is primary. Evaluate A and B on identical prompts, clocks, operations, verified results and substitutions after the same 512 batches and [ordered examples](data.md#ii3b-paired-data). A uses canonical BPE labels. B spells each digit separately. Keep the minus and terminator. **Credit exact decoded text plus end-turn regardless of which token sequence produced it.** Retain the original greedy failure policy and all ordinary vocabulary competitors. Do not strip spaces, supply digits for credit, repair invalid controls or expose execution text during generation.

For each of 32 roots keep familiar, recomposed and novel trials together. Report gains, losses and ties by root, counts by presentation and stratum, and paired 95% percentile intervals from 2,000 whole-root draws using the existing deterministic procedure. Also retain reserved, decimal boundary and zero panels. Check both values under the same prompt. Report true-minus-foil sequence log probability for native and swapped payloads. Their difference is discrimination. Use the historical BPE path for the gate. Score **both** target policies on both arms, reporting within-policy likelihood, rank, first magnitude accuracy, suffixes after the supplied first magnitude token, subsequent hits, end-turn, binary and unrestricted two-way decisions and saturation. Each tokenization defines its own sequence event. A different segmentation can move the first divergence, change the turn competitor, and reweight the mean cross-entropy.

Keep sign-only, magnitude-removed, neutral, missing-return, visible-copy, direct, supplied-marker and autonomous evidence separate. Report magnitude, fixed places, parity, length and actual termination, including internal and trailing zeros and repeated digits. Separate genuine changes from responses that correctly follow **both** verified alternatives. The new held sample has 64 paired roots scored once under the locked protocol. Never select settings against it. The fit audit samples four consumed presentations in every length × training depth × chronological quarter stratum, 240 total including 192 multidigit. Score all at Standard, cluster fit resampling by source batch and report the batch-mean interval alongside raw counts. Fit is an estimate of memorization on consumed inputs.

### Absolute requirements

- **Reader** requires ≥4/96 exact across ≥3 roots, ≥1 recomposed and ≥1 novel, and ≥2 roots following both values in the same contrast. Require ≥0.10 nats gain over the calibrated parent with lower 95% bound above zero, ≥55/290 places, ≥60/96 signs with ≥24 of each polarity, ≥44/96 lengths and ≥91/96 terminations. Reject success confined to training wording. Require exact unaffected pathways, stable resources and verified recovery.
- **Retention** requires ≥11/16 required calls, ≤3/16 unnecessary calls, ≥2/12 direct numerical retrievals and ≥60/128 crossed lookups. Report direct accuracy both including and excluding unnecessary calls. Preserve ≥26/28 register bases, ≥22/28 autonomous and ≥26/28 supplied-marker register pairs. Require zero regressions on original clock cases, pooled and Python BPB ≤1.02 times their full-precision calibrated baselines and independent repository corroboration. Exact document, repository, uncalled reply, pre-return score, writer and execution checks for the frozen path are stricter.
- **Integration** additionally requires ≥2/16 autonomous joint successes, ≥2/84 complete base/edit scenarios, ≥4/128 separated action pairs, ≥2/4 original clock answers and ≥2 net genuine temporal transitions among 96 with no increase in false calls. A joint hit has the required call, valid correct execution, exact answer and turn on the same case. Report canonical program matches separately. The frozen pre-call path already misses the action gate. A reader pass cannot promote the system.
- **Depth** pairs Fast, Standard and Deep on the same 96 autonomous cases with counterbalanced order and the registered 32 supplied novel cases. Report corrections and regressions, latency and extra seconds per net joint success where positive. Retain the historical supplied net-two and autonomous lower-bound checks separately. For a positive claim here require both at the same deeper setting and measured cost. Additional invocations cannot revise the initial program at fixed prefix.

### Matched decisions

These additional prospective rules interpret B versus A. They cannot change historical outcomes. Require ≥4 net additional primary exact strings, ≥3 net-improved roots and a strictly positive paired lower bound. Material multidigit fitting requires ≥20 net additional exact fits out of 192 with positive lower bound. Additional transfer support requires ≥4/64 exact and ≥2 roots following both values in B with a positive paired lower bound for B−A exact. These are engineering screens. The reused development roots and single seed preclude claims about seed variance. A tie or an interval spanning zero is inconclusive about attribution.

| Outcome | Decision |
|---|---|
| A. B clears reader, retention, primary advantage, fit and independent transfer | Request a separate bounded integration test of matched routing, program edits and temporal use. |
| B. B improves multidigit fit but misses novel transfer | Audit diversity, position coverage and relative loss weight. Keep broad training closed. |
| C. Both fail to fit multidigit targets | Inspect length-conditioned position selection and bounded saturation first. Isolate one mechanism before considering a different learned readout. |
| D. Both qualify similarly | Credit observed capability, leave the cause unresolved. |
| E. Controls, integrity, stability or resources fail | Stop, preserve evidence and investigate before further work. |

Unclassified or underpowered outcomes stay inconclusive. No outcome grants another window.
