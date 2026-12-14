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
| exclude | Three arrays named groups, documents and anchors. Lowercase hex SHA-256 group and normalized text hashes and 8-byte shingle hashes from protected set custodians. Do not reveal sealed material to derive exclusions. |

Each shard supplies `name` (unique slug), `domain`, `path` (relative, no redirection), `uri` (attribution, no credentials), `revision` (immutable upstream release), `license`, `allow_training` (true only following rights review), `sha256` and `fields`. Map fields named `text`, `group` and `id` to flat source columns. Include `license` and boolean `generated` for Python, which requires an allowed per-file license and parseable syntax. Group mirrors, forks, translations, Wikipedia-derived QA, templates and dialogue trees under the same canonical family identifier **before** ingestion. No code execution. Rights, privacy and domain labels still require human review. Automatic filtering detects only some risks.

Use `data-plan NAME --seconds N` to check the catalog, space, ledger boundary and proposed limits. After separate operator approval of the exact digest use `build-data NAME --seconds N --approve DIGEST`. Preparation runs exclusively on the campaign ledger. It verifies opened files before and after streaming, checks bounds between source batches and publishes atomically. Individual library calls, including a BPE fit, are synchronous. Reserve time and memory for them. Failure before publication leaves the name free for a newly authorized attempt. After publication use `inspect-data NAME` to verify every member. Do not overwrite a name. No data approval or build is implicit in a training command.

## Representation and leakage boundaries

Training-only documents teach two byte-complete 16,384-ID vocabularies. The production pre-tokenizer isolates single digits before byte splitting. The reference uses ordinary byte BPE. Validate both controls and Unicode bytes, including literal strings that resemble controls. The minus and digit ID mapping must agree with the model. The reference never reaches model embeddings. Preserve inflation by source on both the tokenizer sample and held-out groups. Treat pooled growth above 10% as a failed admission and investigate outlier domains.

Hash normalized group IDs into 98 training, one development and one withheld bucket per 100. The withheld bucket supplies no text to the tokenizer, stream or development scorer. Maintain one cross-domain exact and bottom-shingle index including withheld representatives. The first representative owns the cluster. Block any protected hash match. This heuristic can miss paraphrases. The catalog defines one complete release. A new release needs cumulative exclusions and a new review. There is no automatic appending into a bound release.

The first sixth ramps from a blend of 80% historical 70/20/10 shares and 20% requested shares toward the requested mixture when the three original domains are present. Otherwise use requested shares throughout. Choose the largest cumulative target deficit at each document boundary. Insert DOC before each document. Each shifted pair occurs once. Predictions of DOC close the previous document. DOC as input resets attention, convolution and delta state. Truncate only the final training document. Development uses complete documents and UTF-8 byte counts. The binary indexes bind offset, length, original bytes, source, row, attribution, group and document fingerprints. Replay starts from the exact next shifted input. The source cursor and rejection counts include extra scans to fill disjoint review groups. Inspect effective token shares independently of procedural updates, active labels and loss weights.
