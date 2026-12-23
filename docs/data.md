# Data and tokenizer

## Cahokia IV

The [IV data record](iv/DATA.md) describes the pinned sources, rights and attribution decisions, cross-split exclusions, fresh 16,384-entry byte BPE and linked procedural worlds. Reproduce the [public counts](figures/README.md#iv-assembly) without weights or source downloads. Use the [selected exposure](iv/BUILD.md#native-qualification) to distinguish available labels from the scheduled trajectory.

Earlier data plans below are archival. [Historical cleanup](iv/BUILD.md#retirement-and-fresh-inputs) removed earlier derived training sets and tokenizer builds.

## Cahokia III.3

The [III data contract](iii/DATA.md) and [realized successor curriculum](iii/COMPOSITIONAL_DATA.md) govern this comparison. It retains the tokenizer, text batches in their original order and recurring depth schedule. The changed procedures use one update in ten. The signed [distribution](figures/iii-compositional-material.json) separates labels from presentations, counts the four remaining members of the inherited situation once and accounts for endings at full instruction capacity. The earlier corpus and schedules below belong to other lineages.

## Cahokia II

The base corpus and BPE below are reused in place. All 24 parts passed startup verification. The [event generator](../src/cahokia/data/events.py) derives per-example randomness from the generator version, split and index. It produces arithmetic, register, expiry, variable binding, lookup, clock, conditional and chained programs locally. Some families share underlying skills across splits. Distinct templates and seed spaces support development checks, not proof of generalization to unseen algorithms. No sealed examples enter training.

One of each 20 broad-phase updates is procedural. Each has 16 separately masked padded 128-token rows. Only assistant tokens and active instruction fields are supervised. Event terms use separate denominators. Natural updates retain four 1,024-token sequences. Report counts by stream because the procedural fraction of updates differs greatly from its fraction of target tokens. Training time is synthetic and reproducible. Correct values are checked against WASM plus host arithmetic before learning.

At [update 532](progress.md#cahokia-ii-first-review) the 24-part stream held 1,000,007,423 stored IDs and 1,000,005,632 usable targets in complete 4,096-target updates. Subtracting 2,002,944 natural targets leaves 998,002,688. The event stream does not advance this cursor. An unchanged opening charged rate would consume about 229M text targets in the first 24 hours. Recheck the actual slope after periodic evaluations. The [16K allocation](long-context.md#disjoint-ii-windows) uses this same data and changes its length and source distribution.

### II.1 verified returns

The [versioned generator](../src/cahokia/data/ii_places.py) begins at global fresh cursor **57,184**. The seed domain is `ii-verified-places-v1/train` with batch index (cursor − 57,184)/16. Keep the existing stream permutation and 16 × 128 shape. Every batch contains four unused original events, four serialization rows, four rule rows and four variants of one timed scenario. Related rows share context, so 16 examples do not imply 16 independent units.

* The original quarter advances beyond the mixed prefix's original indices. Irrelevant clocks can be missing. Time-dependent examples keep their intended evidence.
* Serialization asks for the same result from two decompositions and a related result with one operand fixed. It includes direct reads, signs, carries and binary boundaries. Training reserves absolute results 70,000–79,999 from these canonical calls. The holdback does not imply absence from pretraining text.
* Paired rules vary operand order, equality, reductions, intermediate registers and implicit constants. Read and compute questions can share records. Independent time availability changes preserve their answers.
* The timed records use elapsed time one second before, at and after a threshold, plus a missing case. Directions include strict and inclusive comparisons. A missing elapsed reading requires abstention on that task. The same absence can coexist with a definite answer on unrelated tasks.

The [prospective audit](figures/ii-verified-places.json) used the actual tokenizer, strict operand agreement, independent reference arithmetic and Wasmtime on 1,024 batches. It counted 52,590 assistant targets, 49,802 fields, 8,704 calls and 3,117 distinct return vectors. Maximum length was 59. Among 3,072 serialization calls, 920 results were distinct, 1,484 negative and 44 zero. No duplicate inputs or exact matches to 8,994 checked development prompts were found. Exact disjointness leaves semantic overlap possible.

Diversity is uneven. The top ten tapes cover 62.34% of calls, with 126 distinct tapes, Shannon effective count 30.02 and 62 opcode sequences. A words-only classifier still made 6,513/8,192 call decisions correctly. This curriculum prioritizes legible returns and temporal contrasts over tape breadth. The audit is a prospective prefix. Use the actual consumed batch count for exposure claims.

**Delivered through 76,804.** The [265 actual batches](figures/ii-verified-places-76804.json) contained 4,240 rows, 13,565 assistant targets, 12,850 active fields and 2,251 verified returns. Independent reconstruction from cursor 57,184 to 61,424 matched all counts and the SHA-256 `be5d0d41c943c2750ac82cb2e4639d3fa178f8b867eb10e9c268c0e63374dfeb`. Longest length was 59. There were no duplicate inputs or exact matches to the 8,994 checked prompts. The top ten of 100 tapes accounted for 63.08% of calls. A words-only predictor achieved 1,580/2,128 held-out call decisions against a 1,129 majority count. Template information remains available.

The [support table](figures/ii-assessment-76804.json) counts 646 distinct signed values and 1,099 distinct complete vectors. Of these values, 340 occurred with more than one combination of tape and ordered literals. The 2,251 presentations included 1,104 negative, 1,088 positive and 59 zero. Counts by digit length one through five were 384, 1,018, 553, 182 and 114. Only 33 of the first 544 calls had five digits. No absolute value exceeded 64,999. Ten-thousands digits one through six occurred 30, 12, 24, 12, 15 and 21 times. Seven through nine never occurred at this place. The 70,000s test therefore probes an unseen leading digit at that place in addition to new results.

Across 2,559 addition or subtraction instructions including intermediates, the audit recorded 523 carries and 534 borrows into tens, but only four carries and eight borrows into ten-thousands. These counts can overlap across columns. Full parity, presence, final operation, length and decomposition distributions are in `exposure.consumed`. No training after this cutoff contributed to the analysis.

### Procedural audit and candidate curriculum

Run `nice -n 18 uv run --frozen python scripts/ii-procedures.py --output docs/figures/ii-procedures.json` to reproduce the [aggregate table](figures/ii-procedures.json). This uses the actual tokenizer and verified WASM on 8,192 examples each from the original train, development and candidate training generators. The first half of each split fits four simple majority-vote rules. The second half scores the same rules. Counts are deterministic descriptions of templates. Never use these results as a final evaluation.

| Feature available to a call predictor | Original development hits / 4,096 | Candidate training hits / 4,096 |
|---|---:|---:|
| Majority only | 2,048 | 2,110 |
| Family | 4,096 | 2,110 |
| Prompt token count | 3,252 | 2,110 |
| Number of literals | 3,501 | 2,110 |

The [paired generator](../src/cahokia/data/procedural.py) was inactive through 24 hours. Versioned training-only seeds create paired requests across inventory, services, shipping and water allocation. Bindings introduce revisions, links, similar names and distractors. Registers progress from short tapes to eight instructions, including reverse operands and earlier registers. In these families the requested quantity switches between initial and final while the records stay fixed. Temporal and dispatch pairs change the external reading only. Dispatch chooses a revised time-valid record, applies a change and converts a comparison to a binary decision. The generator independently checks addressed values or executes the tape against a calculated answer. Rows include signed values and zero. Reject the entire pair on overflow or length failure.

The sample contained 6,144 distinct prompts and 2,048 intentional time pairs, no repeated full events, no prompt overlap with the two original samples and 22 rejected pair draws. The maximum accepted input length was 128. Distinct templates can still share semantic structure. The dispatch tape has a fixed operator sequence and missing time itself predicts abstention. The audit does not establish generalization or guarantee future uniqueness. The [temporal development protocol](evaluation.md#matched-temporal-development) has separate templates, seed space and scenario identities. Neither generator reads the sealed panel.

### Mixed procedural continuation

At the [24-hour boundary](checkpoints.md#compatibility-and-stage-boundaries) the procedural mix changes alongside a [reset correction](qualification.md#day-one-qualification). The natural corpus and sampling order stay fixed. The [versioned sampler](../src/cahokia/data/ii_mix.py) accepts absolute **fresh example** cursors. For cursor `51,680 + 16k` it emits the following 16 rows in one update, retaining the original stream positions, depth and even/odd return policy.

* Eight v1 rows continue at index `51,696 + 8k`, one per family. The separate opening batch accounts for the offset of 16.
* Four rows hold numbers, order and time fixed, crossing two operations with a direct read or a computed quantity. A changed operation must change the computed result and leave the direct answer unchanged. Blocks rotate among implicit multipliers with distractors, list reductions and validity switches. The second record takes effect at equality.
* Four rows use candidate pairs `2k` and `2k+1`. Pair admission preserves both sides on resampling. Each 256-pair interval increases difficulty up to level two. This includes integrated record selection, updates, expiry, arithmetic and decisions.

The [CPU audit](figures/ii-curriculum.json) replayed 4,096 prospective batches without advancing any cursor. All 32,497 calls agreed with host-checked Wasmtime execution. The audit found 2,017 programs and 1,388 opcode sequences. Forty-eight pair draws were rejected. Accepted rows fit 128 positions. The 65,536 unique prompt-plus-clock inputs include 57,881 distinct tokenized prompts. None matched the 7,977 distinct prompts from 8,192 original development rows and both matched panels. This exact overlap check does not exclude semantic shortcuts. Reproduce with `uv run --frozen python scripts/ii-procedures.py --mixed-batches 4096`. Keep these counts separate from actual exposure.

### Program coverage

The [periodic exporter](../scripts/ii-evidence.py) checks the training generator digest and tokenizer, regenerates the original training indices and reconciles each batch's assistant and field counts. Through update 59,068 it accounted for **47,248 indices** (the opening 16 plus 47,232 fresh examples), 149,136 assistant targets and 176,783 supervised program fields. The repeated opening contributes to target counts once per update. The [audit](../src/cahokia/eval/ii_transfer.py) independently runs the canonical program for each of the 23,624 program-bearing indices through Wasmtime and the host verifier. This checks the labels. The writer can select different programs during training.

For coverage, a program is an ordered list of opcodes and operand addresses. The same addresses can refer to different numbers on different examples. Six arithmetic programs, one register program, two expiry programs and seven sum lengths exhaust the **16** sequences observed by update 248. We also check instruction order without addresses and whether each individual target has previously occurred at its slot and head, including HALT when space remains and omitting LOAD's unused operand.

| Original development task | Demonstrated pattern | New demand |
|---|---|---|
| Arithmetic | Six operations with the same two addresses | The four prompts use familiar minimum and comparison programs |
| Registers | Add, then multiply by a third literal | Subtract, then double via an initialized register |
| Expiry | Select by time, then add | Select by time, then subtract |
| Chain | Load, then repeatedly add | Load, then repeatedly take a minimum |

For the [frequency-weighted audit](research-report.md#which-instructions-received-supervision), classify each reference program as familiar when the exact opcode and address tape has occurred, recombined when every slot/head/label has occurred individually, and unsupported otherwise. A reference program can be unseen even when its opcode sequence and its address pattern have each appeared. In the [snapshot](figures/ii-exposure-65551.json), occurrence totals sum training frequencies over evaluated cases, so a tape shared by 28 prompts contributes 28 times its frequency. The frequency counters omit zeros. Return-schedule counts identify the source supplied to training. The worker retained no writer-selected values. Use the frozen checkpoint diagnostics for new observations of that distribution.

See the [coverage figure](figures/ii-programs.png) and [matched program protocol](evaluation.md#matched-program-transfer). The new panel stays separate from both training generators. Its reference programs were all executed and verified before scoring. The longest case needs 31 shifted input positions.

### Offline availability candidate

The [delivery audit](research-report.md#what-the-numerical-channel-can-distinguish) exposed a clock shortcut. [Candidate v3](../src/cahokia/eval/ii_candidate.py) is a reproducible development proposal with a separate training seed namespace, no live cursor mapping and no worker registration. Regenerate the [audited prefix](figures/ii-availability.json) with `uv run --frozen python scripts/ii-procedures.py --availability`. Keep the held-out panels and training indices separate.

Each 16-row batch contains six pairs of time-independent questions and one four-way temporal record. Paired lookup and computation use the same rule table. Vary irrelevant time availability independently of the queried rule position and preserve the answer across alternate readings. Balance equality and both inequalities for signed comparisons. Target carries around zero, decimal and binary boundaries with additions and subtractions. Cover reductions from one through eight instructions. Time-dependent prompts include a distractor and test before, equal, after and missing elapsed time, with both directions. Only missing required evidence warrants unknown.

The 384-batch audit verified 6,144 cases, 2,304 required programs, a 58-position maximum, no duplicate input-plus-clock pairs and no exact tokenized prompt matches against 8,866 known development prompts. Each of four clock states had 576 calls and 576 direct invariant questions. All 48 cells crossing task, rule position, availability and alternating schedule parity balanced those labels. Each parity had 128 CMP examples per outcome. Both temporal directions occurred 768 times. Independent references and actual bounded execution check the labels. This does not certify absence of semantic overlap.

**Keep this bank offline.** Temporal rows here are direct only. A wholesale substitution would reduce the overall call fraction to 37.5% and introduce new template cues. If the paired review identifies a deficit, qualify just the relevant matched stratum at a verified boundary, preserving active call and field exposure where possible. Require predefined transfer and retention checks, a versioned cursor and a recovery plan before any promotion.

## Cahokia I and shared infrastructure

## Engineering qualification corpus

```sh
uv run cahokia prepare-fineweb --documents 4096
uv run cahokia verify-data
```

The preparation command reads a pinned FineWeb-Edu 10BT sample via Parquet range reads, with a 64 MiB accepted UTF-8 cap and 25,000-document limit. The dataset card identifies the release's database license as ODC-BY-1.0. Source text and derived local artifacts stay outside Git. [FineWeb-Edu revision and dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

Document IDs determine the split and shuffle order before tokenization. A SHA-256 of whitespace-collapsed, case-folded text removes exact normalized duplicates. Tokenizer input uses the unmodified training text. Validation is a local language-model loss split from the same source. Near-duplicate exclusion, the final reserved holdout, and multidomain sampling are separate campaign gates.

The 16,384-entry byte-level BPE is trained locally with no normalizer. Ten reserved IDs cover document delimiters, roles, turn ends, tool call delimiters, and tool results. Literal text is encoded through the byte-level model even when it resembles a reserved delimiter. The preparation run verifies a reversible whitespace, Unicode, arithmetic and JSON encoding before publishing.

Each split stores little-endian uint16 IDs. The binary index gives start token, token count, source row cursor, and original byte count per document as little-endian `<QQQI` records. Both boundary tokens are included in the token count. The manifest records hashes, source revision, source cursor, shuffle seed and split statistics. The CLI publishes a new corpus by renaming the completed directory and validates checksums and file sizes.

The first local qualification build produced 4,012 training documents with 4,437,621 IDs and 84 validation documents with 114,930 IDs. Training text averaged about 4.30 original UTF-8 bytes per ID including boundary tokens. This single-source sample is for engineering qualification. The main-run tokenizer and source schedule require a stratified corpus and cross-source leakage checks before freeze.

## Campaign data targets

The implemented broad mixture uses approximately 70% educational web text, 20% English Wikipedia, and 10% license-filtered Python code. Continuation draws coherent windows from these sources. The instruction phase adds separate evidence-grounded questions and worked transformations.

Training and selection use distinct document or problem-family assignments. Final evaluation reserves its generator families and wording, combinations, and numeric ranges before model selection. The record tasks use synthetic auction-style and inventory or scheduling examples. No employer exports, customer records, or operational purchase data enter the corpus. Evaluation answers and source text stay local.

## Pinned source candidates for the first campaign mixture

| Stratum | Source | Selection |
| --- | --- | --- |
| Educational | [SmolLM-Corpus FineWeb-Edu-Dedup](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/tree/3ba9d605774198c5868892d7a8deda78031a781f) | Deduplicated educational web text. Dataset card lists ODC-BY-1.0. |
| Encyclopedic | [Wikimedia Wikipedia English snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en) | Complete English articles from the November 2023 snapshot. Dataset card lists CC BY-SA 3.0 and GFDL. |
| Code | [CodeParrot Clean Parquet conversion](https://huggingface.co/datasets/codeparrot/codeparrot-clean/tree/9456261576d61e16b127fc97699663d6bf75b52a/default/partial-train) | Non-generated Python files with a row license tagged Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT, ISC, Unlicense, or CC0-1.0. The source revision and original row cursor preserve attribution lookup. |

The builder uses range requests for Parquet and discards raw text after encoding. Code is split by repository and prose by source document ID. Whitespace-normalized exact digests and a bottom-hash five-word-shingle filter screen incoming documents across sources. This near-duplicate filter is approximate. Training-only tokenizer strata share the filter, and candidate validation documents are screened against the tokenizer sample. Full final evaluation remains procedurally reserved.

The broad BPE is a separate candidate from the engineering qualification tokenizer. The campaign binds the original broad BPE digest and keeps it across recovery and subsequent phases. Broad shards retain the same index format. The top byte of the source cursor is a one-based source number, and the lower bytes encode shard number and source row.

## First broad tranche

```sh
uv run cahokia prepare-mixture --train-ids 16000000
uv run cahokia verify-data --mixture
```

The verified generation contains 16,017,038 training IDs across 11,236 documents and 72 reserved documents, 24 per source. The training shares are 69.93% educational, 20.07% encyclopedic, and 10.00% code. The three strata contain approximately 4.14, 4.04, and 3.47 original UTF-8 bytes per stored ID, respectively, inclusive of document controls. The resulting tokenizer SHA-256 is `51664427093e04fc68966cb4a9ab7a5889d82c3633403d4c46e5fe89e0929e41`.

## Corpus harness and audits

The published tranche carries a versioned manifest with pinned paths, source cursors, split counts, original byte totals, duplicate counts, and SHA-256 digests. Run `uv run cahokia audit-data --mixture` to inspect every token range and document boundary, confirm source IDs are unique across both splits, reconcile per-source statistics, and verify the frozen tokenizer on Unicode, whitespace, numbers, code, and JSON. The audit preserves original case and formatting. Whitespace collapse and case folding apply to duplicate fingerprints only. The builder filters bounds and source metadata, and preserves complete documents. It records approximate duplicate decisions as counts without copying discarded text into logs.

The first tranche passed the independent audit across 16,277,769 IDs. The number probe was 15 tokens for 41 original UTF-8 bytes, code 21 for 50, JSON 24 for 54, and the whitespace and Unicode probe 18 for 27. These are exact results only for the included probe strings. Corpus-average measurements by source are listed above.

Expansion needs a persisted or deterministically replayed duplicate index, a resumable cursor per source and row group, and an immutable tranche inventory. Track rejection reasons including size, source metadata, exact and approximate overlap, and train/holdout overlap. Before each tranche is attached, verify source sample and validation provenance, packed token integrity, and tokenizer identity. Formatting preservation, duplicate quality, and source diversity are measured separately.

## Append-only tranches and retention

The broad worker first consumed part zero at update 1 and the 80M-ID extension at update 3,911. The 200M-ID extension is registered from absolute cursor 96,019,358. Its first target was consumed at update 23,443 and first included in a saved generation at update 24,076. The staged run report derives first exposure from the token cursor and the worker's registered manifest digests. Part registration and first use are distinct events.

`cahokia extend-mixture --train-ids N` publishes a numbered training-only extension. It resumes each pinned source after its last cursor, independently audits the ID and source ranges, and saves no raw documents. It reconstructs the initial duplicate index from reversible tokenized documents, then imports compact fingerprints saved by later extensions. These fingerprints retain no raw content. The original tokenizer, its 16,384 IDs, and the 72 reserved language documents remain fixed.

Run data preparation while the training worker is paused at a checkpoint or waiting for more corpus. The campaign lock serializes substantive work. Resume verifies the original manifest and all extension digests and reads the same logical token stream across physical boundaries. Checkpoints store which prefix was available. Added verified suffixes can extend the run while a missing or changed prefix is rejected.

Use `uv run cahokia extend-mixture --train-ids 200000000 --dry-run` to check a proposed extension against the staging allowance and current disk usage. The dry run can run while training holds the campaign lock. Launch the extension after the worker pauses and the live disk check admits it. The builder verifies the new tranche before publication and resumes from the last pinned source cursors.

Keep `train.uint16`, indexes, tokenizer, manifests, and duplicate receipts for the retained training history. Range reads do not leave full source downloads. The builder removes its temporary SQLite stage after publication or a handled failure. The private development and final capability sets serve a different purpose from the source-language split. [Evaluation protocol](evaluation.md)

The first extension added 80,002,320 IDs from 65,706 training documents after excluding 112 exact or approximate duplicate candidates. Including the original tranche, the verified stream then contained 96,019,358 training IDs. The tokenizer and validation files are unchanged. The extension's temporary database was removed after publication.

### Completed 200M-ID append

The second extension added 200,003,509 IDs, bringing the three-part corpus to 296,022,867 stored training IDs. It accepted 161,740 documents after rejecting 581 duplicates. The corpus audit passed and the original prefix, tokenizer, and 72-document language holdout matched their original hashes. See the [pause and resume record](progress.md#performance-pause-and-corpus-expansion) for timing and cursor details.

### Source-row forecast before the 200M-ID append

Before the 200M-ID append, the preceding extension ended in shard zero for all three pinned sources. A metadata-only check of those exact Parquet files gave the row counts below. The estimated rows needed apply the observed accepted training IDs per traversed source row to the 70/20/10 quota.

| Stratum | Rows in shard zero | Last committed row | Observed IDs per traversed row | Estimated rows for next quota |
| --- | ---: | ---: | ---: | ---: |
| Educational | 812,684 | 60,033 | 1,119 | 125,100 |
| Encyclopedic | 156,289 | 16,258 | 1,182 | 33,850 |
| Code | 49,985 | 10,292 | 933 | 21,440 |

At that cursor, each first shard had enough rows at the observed yield to project the next quota. This table records the forecast made before the append.

### Source-row forecast for the remaining broad run

After the 200M-ID append, about 628M additional targets were projected for the full 86-hour broad allocation. The estimate applies the 70/20/10 quota and uses the lower realized token yield per traversed source row from the two completed extensions. The available rows below were verified from the Parquet footers at the same pinned source revisions.

| Stratum | Further quota | Estimated rows needed | Remaining rows checked | Pinned shards needed |
| --- | ---: | ---: | ---: | --- |
| Code | 62.8M | 42,312 | 74,759 | 0 and 1 |
| Educational | 439.4M | 390,668 | 631,447 | 0 |
| Encyclopedic | 125.5M | 109,987 | 261,276 | 0 and 1 |

Shard numbers are zero-based. Shard zero contributes only rows after the last committed cursor. The Wikipedia and code forecasts reach shard one of their existing pinned source lists. Accepted token counts still depend on document filters and deduplication. The [storage forecast](campaign.md#post-append-storage-and-time-forecast) governs how much can be staged in one build.

### Staging headroom after the performance review

The campaign cap was then 20 GiB and is now 25 GiB. After the 200M-ID append and Metal capture, the project used 13.58 GiB, including the local trace. A 2 GiB checkpoint write allowance still fit. At that snapshot, the unchanged conservative staging formula admitted about 118M IDs in one extension. Retaining another independent full checkpoint would lower that estimate to about 98M. Check again before preparing a tranche because checkpoints and corpus shards accumulate.

The 200M-ID build raised project allocation by about 0.56 GiB at its observed high-water point. The staging guard still uses its larger planning allowance. The dry run also reports the largest request that fits that allowance at the current storage snapshot. Use the live dry run when sizing the next append. The operator approved retirement of this capture on December 11 after inspection found no embedded timing profile. The 4,767 replay pin, local file inventory and profiling code remain available.

### Day-one extension

The day-one pause added 250,004,956 training IDs across 11 sequential parts. The full audit counted 546,027,823 stored training IDs. All original prefix digests, the tokenizer, and the frozen validation split were preserved. See the [staging and resume record](progress.md#day-one-corpus-extension-and-verified-resume) for accepted counts by source, duplicate rejections, and physical storage.

### Prefix costs during extension

When part 14 added 6,003,429 IDs, a live sample saw 494 MiB of temporary SQLite files before any new token data. The previous request-dependent term reserved only 240 MB. The builder was exclusive and stayed within the cap, but temporarily drew on the checkpoint allowance. New dry runs add 2 KiB per prior indexed training and validation document to the 40 bytes per requested ID and 2 GiB write allowance. This is a conservative estimate for rebuilding exact and shingle indexes, including journaling. Admission now checks actual allocation during fingerprint reload and staging with the full write allowance. Sampled peaks can miss transient allocations.

Starting with part 15, per-source rows scanned reconcile to metadata rejects, size rejects, held-out rows, exact duplicates, near duplicates and accepted documents. Exact means case-folded and whitespace-normalized. Near duplicates use the existing bottom-shingle threshold and can miss overlap. Held-out rows skipped during appends never join the original evaluation set. Earlier duplicate counters combine rejection types. The source revisions, split, tokenizer, acceptance rules and interleaving are unchanged.

### Billion-ID expansion on December 11

Ten training-only appends added 453,979,600 stored IDs. The builder spent 1,420.84 seconds inside the ten preparation calls. The final 24-part chain contains 1,000,007,423 IDs. One ID is needed for the initial input and the final partial update is unavailable. The worker can apply 244,142 complete updates or 1,000,005,632 targets. At update 89,333 it had already applied 365,907,968 of these. [Per-part allocation and yield](figures/corpus-extension.csv) · [Verified prefix and exposure](figures/exposure-89333.json)

| Source | Training documents | Stored IDs | Shifted targets through 89,333 | Median / p95 document IDs | Documents longer than 8,192 IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Educational | 607,783 | 699,924,411 | 256,118,614 | 666 / 3,518 | 8,174 |
| Wikipedia | 175,973 | 200,007,715 | 73,193,266 | 654 / 3,616 | 1,741 |
| Python | 37,437 | 100,075,297 | 36,596,088 | 1,274 / 9,468 | 2,336 |

The following counts cover **parts 15–23 only**. Part 14 has 26 combined duplicate rejections. Rows reaching the duplicate test have already passed the size and split gates.

| Source | Scanned | Metadata rejected | Size rejected | Held out | Exact rejected | Near rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Educational | 278,156 | 0 | 72 | 2,697 | 0 | 125 |
| Wikipedia | 82,945 | 0 | 438 | 802 | 1 | 141 |
| Python | 32,855 | 13,448 | 21 | 165 | 68 | 2,203 |

The local `uv run --frozen python scripts/audit-exposure.py 365907968` pass rechecked eligibility from pinned Parquet metadata. The 21,641 training repositories had zero overlap with the 23 original or 64 confirmation repositories. The largest supplied 0.31% of Python IDs. We checked training signatures against both panels and found no matches under the exact or bottom-shingle rules. For extensions this scan uses the checksummed stored fingerprints, with independent decoding of a reproducible sample. This does not exclude shared snippets, forks, unmarked licensing exceptions or paraphrases.

The sample takes documents for which the first byte of SHA-256 over the little-endian 64-bit source cursor is below two. We verified byte counts and fingerprints. Of 4,786 educational documents, three contained a replacement character and seven matched a small HTML tag list. Neither marker appeared in 1,376 Wikipedia documents. Of 301 Python files, 38 failed Python 3.12 AST parsing and 94 had at least ten nonempty lines with more than 20% repeated stripped lines. Repetition can reflect syntax, and parser failures can reflect version differences. Keep the reference mixture and test any filter separately. This screen measures specific artifacts and cannot certify language, subject coverage or instructional quality. [Long-window inventory](long-context.md#inventory-after-part-23)

## II.2 serialization candidate

[Code](../src/cahokia/eval/ii_serialization.py) · [Measurements](figures/ii-readout-76804.json) · [Proposed cap](training-plan.md#ii2-qualification-proposal)

The tokenizer round-tripped every integer from −99,999 through 99,999. The vocabulary has ten single-digit and 100 two-digit strings. Each negative used a separate minus. Whole-token positive coverage was 90/90 two-digit, 31/900 three-digit, 46/9,000 four-digit and 1/90,000 five-digit values. In the positive five-digit range 4,036 adjacent steps changed token count. Across 298,795,008 shifted natural targets, 4,221,541 decoded entirely to ASCII digits, including 286,890 of 20,631,552 in II.1. These counts exclude tokens mixing digits and whitespace or punctuation. The 2,251 computed labels contained 3,101 digit-only tokens and 1,104 minus tokens. Target lengths are measured before end-turn.

The reconstructed 4,240 rows yielded 646 distinct signed results and 100 tapes. Ten tapes supplied 63.08% of calls, effective Shannon count 29.02. Of 114 five-digit calls, 106 contained a literal within 100 of the absolute result by absolute magnitude, 51 by signed distance. Copying the largest absolute literal's leading digit would match 102/114, its first three digits 47/114, its entire signed value only 2/114. Across all 2,251 calls first, last and largest absolute literal copying gave 62, 121 and 90 exact. Fitting one answer, length or sign on the chronological first half gave 41, 498 or 565 matches on the following 1,129 calls. Always-call and never-call get 2,251 and 1,989 of 4,240. Word cues gave 1,580/2,128 calls and 713/1,129 initial non-LOAD operations against 1,129 and 573 by majority. These are opportunities for shortcuts. They cannot tell us what any specific prediction used.

**Original offline audit.** See [applied exposure](#ii2-applied-exposure) for the admitted subset. Each index in 0–255 independently reconstructs sixteen rows. Eight neutral rows comprise two quartets. Each quartet fixes clock, prompt, operation and execution metadata across different values. The checked source program and operands remain invisible. We supply the marker, mask its target and all program fields, and score only the executed signed integer and turn. Each prompt is compatible with several distinct answers. The payload is required to distinguish them. The other eight rows use ordinary integrated processing, including marker and tape supervision when applicable. Four cover matched retrieval and arithmetic or structured chains with registers, constants and reductions. Four cover threshold−1, equality, threshold+1 and missing time, with both directions and competing records. Only genuine missing elapsed evidence warrants unknown.

The first 24 batches emphasize one to three places with carry transitions, then cycle five lengths below 70,000. Operand generation mixes cancellation and comparable contributions. The same quartet contrasts neighbors and usually opposite signs. Small values repeat across independently generated decompositions. The initial generator balanced availability across neutral rows overall, but every one of 64 neutral zero targets had both clocks. We rejected that version. Version two preserves the draw sequence and rotates clock assignment each eight quartets. It supplies 16 neutral zeros under each availability condition and 10 per condition within the proposed window. Explicit exclusions cover the original development families, matched and rotated controls, transfer prompts and this readout panel. Exclude previously unseen transfer targets and foils, retain the 70,000s reservation and never consult sealed examples. For prospective evaluation, distinguish novelty at the original pin from novelty after the selected training prefix. Recompute the latter on the actual cursor before reporting transfer.

The audit replayed 256 batches twice by index, checked the two literal parsers and independently computed expected values against Wasmtime, reread direct rules and timing, and rejected repeated model inputs or overlapping prompts. All 4,096 rows passed. The longest used 58 of 128 positions. There were 2,048 neutral, 896 integrated program and 1,152 direct rows, 1,411 distinct computed results, 12,999 assistant targets and 4,536 fields. Zero of 385 five-digit executions met the within-100 shortcut. These are **generated** exposures. No campaign cursor advanced.

## II.2 applied exposure

Only indices 0–159 of [version 2](../src/cahokia/eval/ii_serialization.py) were admitted, through the explicit II.2 path in [training](../src/cahokia/training/ii.py). The module was originally offline. Its historical docstring describes that development phase. The candidate prefix digest was `7ad32e733947bd98fa3abbd46b4d42557eee8adac0729afc6b556bac9934451d`. The bounded window used 1,280 neutral supplied results, 560 integrated calls and 720 direct examples. These gave 1,840 verified returns covering 935 distinct values, 8,073 assistant targets and 2,822 active program fields. Direct and integrated cases retained the normal target mask. Neutral cases had only answer and end-turn supervision. Their operands never entered the visible prompt.

The [receipt replay](figures/ii-serialization.json) independently reconciled every batch denominator with the logs. Neither side of any novel or reserved readout pair was an answer in the applied prefix. Twenty-two recomposition presentations shared a value with this window, as permitted for familiar values. No recomposed tape and ordered operand pair matched. This audit does not exclude incidental occurrences in ordinary text. The unchanged 24-part corpus supplied 1,835,681 educational, 524,864 encyclopedic and 260,895 code targets, with shifted document controls counted. Remaining usable natural targets equal 698,589,184.

## II.3 paired exposure

The late readout consumed exactly indices 0–511 of [the paired generator](../src/cahokia/eval/ii23_pairs.py). Each batch has two sign, four magnitude and two stopping contrasts with two examples each. A neutral prompt hides operands. The same operation, clock and execution metadata apply to both members. The first differing token can be the end of the answer. Cross-entropy covers every answer token and turn, plus a separate two-way loss at the first divergence. Only training labels contain the desired tokens.

The [audit](figures/ii23-screen.json) counted 8,192 presentations, 3,865 distinct signed values, 4,135 positive, 4,036 negative and 21 zero. One through five decimal places had 902, 2,317, 2,579, 1,431 and 963 examples. There were 26,830 ordinary labels and 8,192 contrast decisions. Fast, Standard and Deep received 128, 256 and 128 batches with identical contrast proportions. Executable references agreed with independent integer calculations. No novel or reserved target, novel foil or protected recomposed, novel or reserved decomposition overlapped the consumed training prefix. Repeated values elsewhere remain possible by design. Neither the natural nor the broad event stream advanced.

## Candidate data for a clean start

This is a feasibility assessment. No source was added, sampled from the network, retokenized or registered for III. Preserve the current training, tokenizer and evaluation identities. The [70/20/10 reference](#first-broad-tranche) supplied substantial ordinary language learning. The pre-200M table above reports 1,119 educational, 1,182 encyclopedia and 933 Python IDs per traversed row. These are old-tokenizer estimates. The present store still has 698,589,184 available shifted targets at the II.2 cursor. Repeated artificial tasks, weak transfer and the response to changing an irrelevant input make contrast quality a higher priority than adding raw volume.

The following is an illustrative mid-stage **share of accepted natural targets**. Millions assume 1.129B shifted targets in the [seven-day middle case](training-plan.md#cahokia-iii-feasibility). The amounts are ceilings to seek, not claims of measured usable yield. Cardinalities quoted from the source cards use their own tokenizers or row units.

| Share and target | Source candidate and rationale | Admission and fallback |
|---|---|---|
| 50%, 564.5M | [SmolLM-Corpus FineWeb-Edu-Dedup](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus). Broad explanations. About 505k rows at the historical yield. | ODC-By database notice. Preserve URL and snapshot, rate-limit hosts, remove navigation and corrupted markup, inspect subject concentration. |
| 15%, 169.4M | [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia). Definitions, entities and long documents. About 143k historical rows. | Keep the existing CC BY-SA 3.0 and GFDL attribution trail. Split article families before extraction. Avoid cross-language copies and list-only pages. |
| 12%, 135.5M | [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean). Algorithms, parsable Python and explicit tests. About 145k rows. | Keep the existing per-file license allowlist and repository holdouts. Track forks, generated headers, credentials and copied solutions. Parse untrusted source offline. Execute only locally authored bounded algorithms. |
| 10%, 112.9M | [FineMath-3+](https://huggingface.co/datasets/HuggingFaceTB/finemath/blob/main/README.md), about 34B source tokens. Mathematical explanations and worked examples. | ODC-By database. A 0.33% share of the advertised pool before filtering is only a scale comparison. Preserve equations, drop answer farms, detect evaluation-question paraphrases and check arithmetic. |
| 7%, 79.0M | [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/blob/main/README.md), over 39M synthetic documents including textbook-like material generated by Mixtral. | ODC-By database notice. Treat as synthetic exposition, not authoritative facts. At 1k accepted tokens per retained document this needs 79k documents. Audit science coverage, citation hallucinations and generator repetition. Avoid bulk ingest of books without edition-specific permissions. |
| 4%, 45.2M | Original records, tables, explanatory algorithms, relational inference, calendar and unit transformations. [Reasoning Gym](https://github.com/open-thought/reasoning-gym) supplies Apache-2.0 examples of generator/verifier separation. | At 256 natural labels per explanation about 177k distinct records. Use original domains and separately implemented reference functions. Preserve provenance for any reused code or assets. Cap repeated template skeletons. Keep assistant-masked examples out of this denominator. |
| ≤2%, ≤22.6M | [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/main/README.md) lists Apache-2.0 and 161,443 multilingual messages. [SQuAD 1.1](https://huggingface.co/datasets/rajpurkar/squad/blob/main/README.md) lists CC BY-SA 4.0 and over 100k Wikipedia-derived QA pairs. | English, high-quality deduplicated trees only, screen personal data and moderation flags. Keep whole conversations together. Use QA train articles only after grouping against all Wikipedia and respecting attribution. If used for training, retire the corresponding benchmark claims. Expect a shortfall. Fill it with verified educational prose, never duplicate conversations to meet quota. |

A card license does not establish rights to every underlying document. For all new inputs freeze a commit, file digests, license and provenance manifest, permitted uses and exclusion reasons before acceptance. [GSM8K](https://github.com/openai/grade-school-math) has a [repository MIT notice](https://github.com/openai/grade-school-math/blob/master/LICENSE). Prefer keeping its problem families out of the mixture to avoid losing a useful external comparison. Use internal checked worked examples instead. No new dependency is required.

**Admission experiment for a separately authorized campaign.** Pin train-only shards, use byte ranges and one bounded staging area. Count a fixed first 10k rows per source where available, separating raw rows, rejects, deduplicated documents, retained bytes and shifted targets. Report topic and document-length tails, accepted tokens per traversed row, tokenizer expansion for code and numerals and lower-quartile yield by shard. Stop or reduce a quota if that bound times remaining rows is insufficient. Do not shuffle around rejected data without recording the cursor. Extend normalized exact and shingle matching across all sources, tokenizer samples, source families and tranches. Group mirrors, repositories, wiki article IDs, problem skeletons and dialogue trees before assignment. Use precommitted exclusion hashes for protected material, never unpack sealed cases for tuning. Maintain disjoint generators, seeds, structural edit families and unseen value/decomposition strata.

Start near the existing proportions on admitted sources, blend toward the table while rehearsing all domains and let new sources replace only verified good tokens. Treat the first and last sixth as gradual ramps. In the last sixth shift at most five percentage points from educational toward checked math or records if language retention and contamination audits pass. Measure actual whole-run shares, which will differ from the mid-stage illustration. New standalone digit tokenization would require rebuilding and remeasuring the entire ID stream. The old prefix is immutable.

## II.3b paired data

The [renderer](../src/cahokia/data/ii23b.py) accepts canonical signed int32 text. It rejects aliases, fractions, non-ASCII numerals and out-of-range strings. The registered tokenizer SHA-256 is `51664427093e04fc68966cb4a9ab7a5889d82c3633403d4c46e5fe89e0929e41`. Each glyph was checked by token lookup, standalone encoding and decoding. Minus is ID 22, the ordered digits use IDs 25 through 34, end-turn 5 and call 6. Runtime checks the explicit table, all controls, and byte equality per target. There is no change to the tokenizer, chat syntax or inference.

The [private builder](../src/cahokia/data/ii23b_stream.py) defines `ii23b-paired-v1`. Reproduce the original cumulative 512 and 1,024 batch hashes with the old BPE acceptance predicate. Rebuild prior program identities from the historical curricula through II.2 and prior neutral contexts through II.3. Protect the development prompt IDs, reserved range and known novel targets and foils. Reserve 64 additional pairs before selecting training examples, using a separate seed per root, unseen signed answers, adjacent same-sign foils, four and five places, addition and subtraction, two signs and four clock states. Protect both members' computations and messages. This sample also changes wording. A transfer miss cannot separate wording from size. The final holdout stays sealed.

| Nominal indices 512–1023 | Count from [cumulative tables](figures/ii23-audit.json) |
|---|---:|
| Presentations, 16 per update | 8,192 |
| One to five magnitude digits, respectively | 928 / 2,291 / 2,533 / 1,416 / 1,024 |
| Magnitude digits / minus signs / terminators | 23,893 / 4,038 / 8,192 |
| A labels / B labels | 26,843 / 36,123 |
| Excess cumulative contexts / computations | 4 / 1 |

Those excess counts cannot identify cross-window overlap, within-window duplicates, or the number of affected pairs. Count these separately under the historical raw clock key. Also reject collisions on the model-visible key of neutral user IDs, FP32 clock features and verified return vector, and on tape plus ordered operands. Repeated numerical values alone are permissible. For each rejected pair re-decompose both members, retaining prompt, operation, contrast class, sign and length of each member and clock availability. When a value is protected choose an eligible same-stratum BPE-accepted pair from indices 1,024–1,535 first. Fail on exhaustion. Run the actual executor and independent arithmetic for every row. Require 8,192 new contexts and computations and exactly 36,123 B labels. Recount A after replacements.

Use local update indices 0–511 for the original counterbalanced 8/16/8 depth schedule per 32. Each batch includes two sign, four magnitude and two BPE stop pairs. Both arms use the same private file. Freeze its SHA-256, semantic order, transfer identities, rejected slots, fit indices and histograms before either arm. Publish only hashes and counts, including digit patterns, boundaries, clocks, labels, padding, offsets and stop changes. The [registered release](figures/ii23b-aggregate.json) records the following realized counts in `support`.

### Realized II.3b exposure

The historical raw key found one prior-window context collision and three within-window duplicates. The one duplicate computation crossed the historical window. Broader training exclusions and model-visible context checks rejected 13 pairs in total, five for contexts, two for computations and six for protected values. Replacement retained the signed length counts and produced 8,192 distinct contexts and computations covering 3,916 distinct results. Numerical value repetition was intentional.

| Realized measure | Both arms unless specified |
|---|---:|
| Negative / positive / zero | 4,038 / 4,135 / 19 |
| Addition / subtraction | 4,148 / 4,044 |
| Fast / Standard / Deep | 2,048 / 4,096 / 2,048 |
| Both clocks / elapsed only / UTC only / neither | 2,002 / 2,042 / 2,150 / 1,998 |
| Boundary / internal zero / trailing zero / repeated digits, overlapping | 202 / 853 / 773 / 2,417 |
| A / B active labels including end-turn | 26,844 / 36,123 |

Digit supervision moved the first divergent token in 1,997 of 4,096 pairs. Four additional pairs became turn contrasts. Therefore the experiment changes the positions and weighting of supervision even with identical semantic exposure. The ordered semantic SHA-256 is `4810dbfc4299aea9a5562a40b513e39dc11f1c7caf24e4a00c540e4a37217a3f`. The table also binds private dataset bytes, transfer roots and fit indices. The two arms share the same 8,192 examples. Do not count the second presentation stream as additional unique data or advance the event cursor.
