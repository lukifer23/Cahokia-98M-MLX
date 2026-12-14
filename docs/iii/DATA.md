# III data contract

Run commands from the checkout with `uv run --frozen python -m cahokia.iii`. All campaign artifacts live in a separate `$CAHOKIA_HOME/iii`. No historical shard, tokenizer, evaluation artifact or native executable supplied in data is loaded. `tests/iii/support.py` creates a complete small public catalog from authored ASCII word combinations and Python definitions, with a real JSONL file, Parquet file, attribution and reserved splits. It exercises the wire format. It is unsuitable as a language quality corpus.

## Approved local sources

Place an operator-reviewed `catalog.json` and immutable local JSONL and/or Parquet files inside `iii/input/NAME/`. Use one lowercase slug per immutable build. The catalog has exactly these keys.

| Key | Contract |
|---|---|
| version | `iii-sources-v1` |
| seed | Positive integer for grouping, constant across related releases |
| train_targets | Positive number of shifted targets including document boundaries, normally divisible by 4,096 |
| sample_bytes | Minimum UTF-8 training sample bytes per domain, rounded up to whole accepted documents. All samples together have a nominal maximum of 256 MiB. Start small and profile BPE memory. |
| development_groups | Number of independent held-out groups per domain. Use at least 24 for scientific review. |
| peak_bytes | Bound for staging and published files including the transient duplicate index. Files already in the campaign home count too. The guard adds a separate 2 GiB checkpoint reserve. |
| mix | Positive integer percentages summing to 100. Required domains are educational and python. Also available are encyclopedic, math, science, records and dialogue. |
| shards | Ordered list of local source descriptors. Freeze origin, license, exclusion scope and permitted use before admission. |
| final_commitment | Optional SHA-256 commitment from the [independent final custodian](EVALUATION.md#protected-final-tier). Without it the protected tier remains unavailable. |
| exclude | Three arrays named groups, documents and anchors. Lowercase hex SHA-256 group and normalized text hashes and 8-byte shingle hashes from protected set custodians. Do not reveal sealed material to derive exclusions. |

Each shard supplies `name` (unique slug), `domain`, `path` (relative, no redirection), `uri` (attribution, no credentials), `revision` (immutable upstream release), `license`, `allow_training` (true only following rights review), `sha256` and `fields`. Map fields named `text`, `group` and `id` to flat source columns. Include `license` and boolean `generated` for Python, which requires an allowed per-file license and parseable syntax. Group mirrors, forks, translations, Wikipedia-derived QA, templates and dialogue trees under the same canonical family identifier **before** ingestion. No code execution. Rights, privacy and domain labels still require human review. Automatic filtering detects only some risks.

Use `data-plan NAME --seconds N` to check the catalog, space, ledger boundary and proposed limits. After separate operator approval of the exact digest use `build-data NAME --seconds N --approve DIGEST`. Preparation runs exclusively on the campaign ledger. It verifies opened files before and after streaming, checks bounds between source batches and publishes atomically. Individual library calls, including a BPE fit, are synchronous. Reserve time and memory for them. Failure before publication leaves the name free for a newly authorized attempt. After publication use `inspect-data NAME` to verify every member. Do not overwrite a name. No data approval or build is implicit in a training command.

## Representation and leakage boundaries

Training-only documents teach two byte-complete 16,384-ID vocabularies. The production pre-tokenizer isolates single digits before byte splitting. The reference uses ordinary byte BPE. Validate both controls and Unicode bytes, including literal strings that resemble controls. The minus and digit ID mapping must agree with the model. The reference never reaches model embeddings. Preserve inflation by source on both the tokenizer sample and held-out groups. Treat pooled growth above 10% as a failed admission and investigate outlier domains.

Hash normalized group IDs into 98 training, one development and one withheld bucket per 100. The withheld bucket supplies no text to the tokenizer, stream or development scorer. Maintain one cross-domain exact and bottom-shingle index including withheld representatives. The first representative owns the cluster. Block any protected hash match. This heuristic can miss paraphrases. The catalog defines one complete release. A new release needs cumulative exclusions and a new review. There is no automatic appending into a bound release.

The first sixth ramps from a blend of 80% historical 70/20/10 shares and 20% requested shares toward the requested mixture when the three original domains are present. Otherwise use requested shares throughout. Choose the largest cumulative target deficit at each document boundary. Insert DOC before each document. Each shifted pair occurs once. Predictions of DOC close the previous document. DOC as input resets attention, convolution and delta state. Truncate only the final training document. Development uses complete documents and UTF-8 byte counts. The binary indexes bind offset, length, original bytes, source, row, attribution, group and document fingerprints. Replay starts from the exact next shifted input. The source cursor and rejection counts include extra scans to fill disjoint review groups. Inspect effective token shares independently of procedural updates, active labels and loss weights.

## Procedural sources

`events.py` defines 12 families and separate training, development and transfer identities. A root contains four dependent presentations. Copying, binding, conditional choice and record updates require ordinary answers. Action twins preserve the same visible operands, answer type and clock. Operation edits and register chains change the operation, address order, constant or dependency. Reduction chains include explicit HALT. Time uses seconds with a closed "at least" boundary and unavailable age as unknown. Invariance crosses the four clock-availability combinations. Integrated quantity questions combine rate updates, a time-dependent choice and multiplication, with an appropriate unknown case. The clock adds sine/cosine pairs at 60 and 4,096 seconds to the earlier 12 inputs. No random time is inferred from the machine clock.

Echo conditions deliberately supply the marker and independently computed return on a neutral prompt. The decomposition is private. There is no marker or program target for that row. Other computation prompts supervise the call and tape, and all numerical teacher returns come from the verified reference execution. No model-selected wrong result is paired with a gold answer. The generated answer must pass through the tied vocabulary. Place roles label the next sign, occupied digit in least-significant-index notation, or end. The role target is absent from the causal inputs.

The training generator excludes absolute 70,000 through 79,999 and values of at least 100 ending in 57 or 58, including operands. Transfer echo and copying deliberately test those values. This exclusion covers generated numerical tasks only. Natural documents can contain the same strings. Wordings, names, domains and seeds vary by split. Formal final data stay sealed. Every execution uses the strict integer parser when operands are visible, a digest-checked fuel-bounded Wasmtime module and independent per-instruction host arithmetic. The independently derived task answer must agree with execution. A contradiction fails preparation. Size or holdout exclusions replace the entire group with a deterministic retry.

At the default shape each 16-batch period contains 256 presentations. Independently permute the depth multiset (1,2,2,3) within four batches. Keep a common bag of families across them and independently permute order and generate values. Thus each family receives the same depth proportions after successful replenishment. The `audit-events NAME` check verifies realized cell counts and reports actual signs, digits, operations, lengths, addressing classes, replacements and fingerprints. Finite-sample imbalances in other attributes remain possible. The repeated opening and regular foundation both include calls and direct tasks. Later stages broaden the supervised operations and dependencies. Rehearsal remains at least a quarter in later bags. A stage counter only advances after a separate review.

## Foundation and cross-family partition · version 2

The foundation bag now has six echo groups, three copy, three binding and four matched actions. Each action group pairs two direct decisions with addition and subtraction over distinct signed nonzero operands of magnitude at most 19. This gives **32 positive and 128 negative decisions**, 128 supervised program fields including HALT, and 128 verified returns per 256 presentations. The non-call majority is deliberate. A 20% call fraction introduces action discrimination and preserves every prior return presentation. It is a design choice before learning. Subsequent elementary groups rotate operation pairs across all depths. Every complete period checks direct and positive decisions, position labels, positive and negative returns, function-specific opcodes, explicit stops and family counts across depths. Partial counters survive restart. A phase transition begins a fresh period.

For copying and supplied echo, foundation base widths 1, 2 and 3 each receive 3/11 of nominal draws. Widths 4 and 5 each receive 1/11. Zero, carry and replenishment affect actual lengths. Of 3,072 public foundation copies in 1,024 batches, 540 had more than three digits. Of 6,144 echoes, 1,104 did. Width and performance on ordinary lengths must still be examined separately from the longer challenge.

The action families draw pairs of distinct values in −83 through 83. Reserve both orders of the development and transfer hash partitions across **all** procedural training instructions, including hidden echo arithmetic, intermediate register results and implicit constants. The exclusion is assessed on concrete input values. Reject and regenerate the entire four-example group, keeping depth, family and assigned operation stratum. Bound retries at 128. This does not exclude the individual numbers, arithmetic operations or equivalent content in natural language. Numerical value holdouts are another axis.

### Reproduction from public inputs

Use `uv run --frozen python -m tests.iii.study --stage 1 --batches 1024` and repeat with stages 0, 2 and 3. The public authored tokenizer is a wire-format test. These are generated exposures, never consumed training data. The census uses execution traces to reconstruct the actual operands independently of the pre-admission predicate.

| Stage | Fresh rows | Routed calls / decisions | Verified returns | Program fields | Accepted / proposed roots | Largest total rejected in a batch | Dev / transfer action pairs reused |
|---|---:|---:|---:|---:|---:|---:|---:|
| Foundation | 16,384 | 2,048 / 10,240 | 8,192 | 8,192 | 4,096 / 4,395 | 5 | 0 / 0 |
| Elementary | 16,384 | 5,056 / 13,312 | 8,128 | 20,224 | 4,096 / 4,585 | 6 | 0 / 0 |
| Composition | 16,384 | 7,500 / 14,336 | 9,548 | 53,610 | 4,096 / 7,115 | 41 | 0 / 0 |
| Integrated | 16,384 | 7,964 / 14,336 | 10,012 | 43,814 | 4,096 / 6,320 | 23 | 0 / 0 |

At `90fce4b`, the first regular foundation period gave 836 assistant labels, 428 numerical role labels and **zero** call or field targets. That is distinct from the repeated opening. The revised first period gives 949 assistant and 447 role labels. At 1.128 billion planned natural targets, the 10–15% band would expose roughly 20–30 thousand negative decisions in either recipe. The repair adds roughly 5–7.5 thousand positive decisions. This projection confers no budget. Stage-one v1 had seven of 60 distinct development action pairs and four of 62 transfer pairs present in other families, with one exact primary ordered computation per split and two per split counting both action directions. The earlier family-only exclusion could not establish global arithmetic novelty.

## Input bounds

A proposal reports the source size, validation groups per domain, tokenizer sample bound, protected commitment status and output staging limit. Require existing regular files, distinct JSON fields and unambiguous mapped Parquet columns. Use a stable attribution URI with a scheme and no user information or query parameters. Pin physical content with SHA-256. For JSONL, discard a record longer than 1.5 MiB in bounded reads and count exactly one physical row and one `oversize_record` rejection. The 192 KiB text limit still applies inside otherwise eligible records.

Sample the time and resource guards during file hashing, long-line disposal, tokenization input, packing, and comparison. Limit SQLite pages as well as checking total staging growth. Synchronous BPE merge learning, filesystem synchronization and individual Arrow decodes still need headroom. Recheck the source digests before publication. An incomplete build cannot satisfy the independent preparation receipt at qualification.

## Production acquisition

`uv run --frozen python -m cahokia.iii.acquire NAME SOURCES... --seconds N` resolves only the named public shard pins in `acquire.py`. Check the exact revision, per-file LFS SHA-256, expected growth and cumulative preparation budget. Repeating the command with `--approve DIGEST` acquires the shared locks, charges `iii-acquire`, verifies any retained inputs and publishes each completed file atomically outside Git. The decision and ledger row identify the acquisition. A failed row never admits a catalog. Repeat from a new proposal if needed. These are source archives. Row-level eligibility, attribution and split checks remain necessary before use.

### Source selection for the first production build

Use traceable, openly licensed material in place of a web crawl with undetermined rights per page. The [Common Pile](https://arxiv.org/abs/2506.05209) provides education from [LibreTexts](https://huggingface.co/datasets/common-pile/libretexts_filtered), [Pressbooks](https://huggingface.co/datasets/common-pile/pressbooks_filtered), [OER Commons](https://huggingface.co/datasets/common-pile/oercommons_filtered) and [open-access books](https://huggingface.co/datasets/common-pile/doab_filtered). [Stack Exchange](https://huggingface.co/datasets/common-pile/stackexchange) threads provide applied problems and explanations. Retain original post-level license metadata and authors under the [applicable version](https://stackoverflow.com/help/licensing). Use the [20231101 English Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia) under the card's CC BY-SA 3.0 terms. [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) is a mixed-license collection. Only eligible files enter training.

Use is local training and analysis. Preserve the immutable upstream file, associated credit, URLs, revision and physical row so attribution can be recovered. Keep all text private. Review [attribution](https://creativecommons.org/licenses/by/4.0/), [share-alike](https://creativecommons.org/licenses/by-sa/4.0/) and file notices again before any distribution. Source metadata does not certify every embedded quotation or contribution.
