# Assembly data

[Current status](BUILD.md) · [Immutable source list](../../configs/iv-sources.json) · [Acquisition](../../src/cahokia/iv/acquire.py) · [Eligibility](../../src/cahokia/iv/sources.py) · [Deduplication](../../src/cahokia/iv/curate.py)

This campaign independently downloaded 49 public files, including some collections used by earlier generations. It starts at physical row one with a new grouping, selection, tokenizer and order. No earlier token stream or trained merges enter IV.

## Source decisions

| Material | What qualifies | Private attribution and exclusions |
| --- | --- | --- |
| [LibreTexts](https://huggingface.co/datasets/common-pile/libretexts_filtered), [Pressbooks](https://huggingface.co/datasets/common-pile/pressbooks_filtered), [OER Commons](https://huggingface.co/datasets/common-pile/oercommons_filtered), [DOAB](https://huggingface.co/datasets/common-pile/doab_filtered) | English expository material with per-record public domain, CC0, CC BY or CC BY-SA metadata | Work or page group, title, URL, contributor when available, license and source row. Reject missing rights, fragments and unsupported variants. |
| [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Selected November 2023 snapshot files under the CC BY-SA 3.0 option | Stable page ID, title and page URL with contributor history. Exclude stubs and historical validation groups. |
| [Gutenberg](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered) and [Hansard](https://huggingface.co/datasets/common-pile/uk_hansard) | English book text marked public domain and parliamentary debates under OPL | Group book sections by normalized title, speeches by debate record. Retain book URLs, source IDs, section numbers and rights. Remove sections with detected distribution notices. [Gutenberg terms](https://www.gutenberg.org/policy/license.html) distinguish US book rights from branding. |
| [Common Pile Stack Exchange](https://huggingface.co/datasets/common-pile/stackexchange) | Technical and quantitative threads with author lists, canonical question links and allowlisted licenses across replies | Keep [contribution-specific CC BY-SA versions](https://stackoverflow.com/help/licensing). The text field combines replies and comments. Use this field for natural language only. |
| [CodeParrot clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) | Python files from repositories labeled MIT, ISC, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0 or Unlicense | Keep repository, path, rights, original comments and provenance. Group same-name repository mirrors. Require Python syntax and reject generated, vendored, suspect secret-bearing or conflicting-license files. Repository tags are evidence with limits. |
| [OpenAssistant 2](https://huggingface.co/datasets/OpenAssistant/oasst2) | English, reviewed, non-synthetic first turns from the Apache-2.0 training file | Store linked question and response IDs. Check quality, rank, spam, toxicity, suitability and disclosure labels. |
| [Stack Exchange preferences](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) | Disjoint sites for instruction tuning. Require a unique accepted answer with score at least three, explicit author and answer ID. | Match the thread URL and normalized prompt and answer prefixes to the separate attribution snapshot. Retain both row IDs, answer identity, source license list and author records. Strip HTML and reject material dependent on images or links. |

Contains Parliamentary information licensed under the [Open Parliament Licence v3.0](https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/).

The source catalog, per-record attributions, changes and rejection counters travel with the private data. Keep original inputs, model output and attributions private. The filters reduce risk but cannot prove that every source label is correct or detect all personal information. Do not infer redistribution rights for an exported model from the rights for source text.

## Material boundaries

Each source has a physical cursor. The first pass checks the complete compressed file against the pinned upstream size and SHA-256. The curator verifies input hashes again at closure. A digest of the historical deny list binds 336 group hashes, 336 document hashes and 1,995 shingle exclusions without reading protected examples. The old group hash partition and earlier Wikipedia and code validation reservations also exclude matches.

Assign whole work or thread hashes to 97% training, 2% development and 1% blind buckets. Actual bytes vary by work size. Filter normalized SHA-256 duplicates, repeated instruction questions and cross-split near duplicates using at least eight shared hashes among the twelve lowest hashes of five-word shingles. The first retained document owns a cluster. Reserve instruction pairs before selecting natural text. This heuristic can miss paraphrases and cannot establish semantic independence by itself.

Interleave source files within a domain by accepted training bytes, preserve physical row IDs after rejection and write bounded compressed blocks with verified identities. On interruption resume the published block list and restore deduplication from its retained fingerprints. The byte budgets are curation limits. Token targets and shifted training exposure require separate measurement.

Run `uv run --frozen python -m cahokia.iv.campaign` first. Acquisition and curation use `uv run --frozen python -m cahokia.iv.acquire` and `uv run --frozen python -m cahokia.iv.curate` on the authorized private host. Check the current status before running either. Keep the protected exclusions in place.

## Verified material

The [public aggregate](../figures/iv-corpus.json) binds 49 verified input files, 228 curated blocks, 1,079,582 retained records before token-length filtering and a 50,629,065-byte tokenizer sample. After the work split and exact document checks, the five natural training streams contain 1,017,637 records and 1,547,509,683 positions including boundaries. A balanced prefix supplies 1,199,964,160 shifted targets over 292,960 updates. This is available capacity. Realized exposure depends on the optimizer journal.

| Natural domain | Train records | Packed positions | Targets in balanced prefix | Targets in its last 5% |
| --- | ---: | ---: | ---: | ---: |
| Explanatory and general prose | 373,245 | 483,463,435 | 359,989,248 | 17,993,728 |
| Narrative and dialogue | 38,858 | 319,578,487 | 239,992,832 | 12,001,280 |
| Technical Q&A | 210,296 | 220,782,587 | 179,994,624 | 9,003,008 |
| Python | 131,322 | 283,195,028 | 239,992,832 | 12,001,280 |
| Scientific and quantitative | 263,916 | 240,490,146 | 179,994,624 | 8,998,912 |

Of the Python records, 38,125 match the test or assertion pattern and 84,899 match the docstring pattern. These are coverage indicators. The sources skew toward books, parliamentary speech and public discussion threads. There is little direct technical manual coverage. A rights label, syntax check or word match cannot establish correctness. The content filters rejected 710 exact duplicates and 46,450 near duplicates outside earlier exclusions.

The separate instruction collection retains 30,310 training pairs with 10,293,134 positions and 6,623,156 answer targets over 7,196 response updates. Development and blind partitions contain 633 and 327 pairs. Another 101 pairs exceeded the 1,024-position training limit. Among training prompts, 21,673 have no detected numbers, 3,073 have supported numerical occurrences and 5,564 have unsupported forms. These statuses survive serialization, including the reason for rejecting a number. Stack Exchange accounts for most of the collection. This limits what tuning can establish about everyday chat.

Recheck the public totals and each ordered position with `uv run --frozen python -m scripts.iv_material_report`. The private build uses `python -m cahokia.iv.corpus` after curation and `python -m scripts.iv_material_report --build corpus` after instruction packing. It rechecks the actual file identities. Never copy token streams, source records or panel examples into Git.

## Vocabulary and ordering

[Byte BPE](../../src/cahokia/iv/tokenizer.py) fits a domain-weighted sample of training documents spread across the curated blocks. It starts with the complete byte alphabet and learns 16,384 entries including the reserved controls. ASCII digits and signs are isolated before byte splitting. A load-time check binds the minus and digit IDs used by the reader. Text that spells out a control name is encoded as ordinary bytes. The [packer](../../src/cahokia/iv/corpus.py) checks exact decoding of every text and reply, preserves leading space, tabs and newlines, and checks the reloaded vocabulary. The fit uses no earlier merge files.

The training streams use little-endian 16-bit token IDs with a separate fixed-width index for source row, work, partition, byte count and assistant boundary. Pack and index by whole document. Within each domain shuffle with a seeded independent permutation. Each 80-application tile contains 24 prose, 16 narrative, 12 technical, 16 Python and 12 science batches. Depths one, two and three occur in a 1:2:1 ratio within each domain. Each application shifts one stream by one token for 4,096 targets. The next batch reuses only the last input boundary and preserves order. A document control resets causal state. The longest windows can add an earlier unscored prefix from the same document.

Instruction examples use a separate training split. Only the assistant reply and its turn boundary receive ordinary language targets. Only a prompt with an unambiguous empty operand set receives a no-call label from these unannotated answers. No answer defines a tool program. The supervised order uses each retained training pair once, including partially filled buckets. Each group of up to eight response updates also revisits one previously seen procedural batch and one previously seen natural batch. Record these separately from unique exposure.

## The procedural pool

The [checked material](../figures/iv-events.json) holds 62,056 event batches, or 248,224 linked worlds with four requests each, sized for the maximum trajectory. Qualification selected the maximum exposure, so the schedule uses all five prepared phases once before supervised rehearsal. [The builder](../../src/cahokia/iv/material.py) validates occurrences, exact answer and turn positions, reference addresses, every host-computed intermediate and the independent bounded WASM execution. A rejected request removes the whole world. There were 54,403 replacements for historical exclusions, 1,888 for length and 307 for duplicate requests. Check the release aggregates with `python -m scripts.iv_material_report`.

Of 992,896 prepared presentations, 915,070 train routing and 77,826 receive a supplied result without gate or action labels. There are 440,456 computational requests. Their 732,957 writes have 726,517 legal halt decisions because the first decision must write and an eighth write terminates implicitly. The 6,440 full programs end in addition, ordered subtraction, minimum or maximum. Temporal calculations include 22,282 multiplications, alongside 11,495 additions, 11,431 subtractions, 11,525 minima and 11,393 maxima. The clock inputs are observations. Selecting the predicate, source and action remains a learned task.

In [linked worlds](../../src/cahokia/iv/worlds.py) a shared fact display and directive serve both lookups and computations. Original and current answers can concern one corrected entity or an untouched one. A reduction can use a prefix of a list and adjust it by another reading. Prompts specify nonstandard reduction order since checked sums can overflow at different intermediate steps. Realistic scenarios cover inventory, charges, cases per shipment and corrections. Long structured prompts interleave additional office context. This expansion is templated and can be repetitive. A 1,024-position bucket does not demonstrate 1,024-token reasoning.

Five-fold majority classifiers assign all siblings to one fold. The no-call majority, opening, availability, last sign and literal count classifiers each scored 51.87% across routing labels. Length bins scored 56.82%, joint opening, count, time, length and sign 58.33%, and arithmetic vocabulary 62.73%. In the previous [III.3 pool](../iii/COMPOSITIONAL_DATA.md#realized-material), literal count alone scored 74.81% under that study's probe. A remaining skew comes from missing answers and the no-operand reading control. For reductions, literal count still has legitimate information about length (37.58% versus a 17.95% majority). Phase and depth alone match the majority. These are properties of the material. A classifier at the majority rate can still conceal conditional associations.

A [main review audit](REVIEW.md#investigation-of-remaining-failures) on the first 83,162 computational presentations found a residual association. All 1,569 initial loads occurred with the words “the result”. That phrase accompanied 674 multiplications and no first-step subtraction. The audit used case-folded decoded user turns, whole words for phrases and a prefix match for “deduct”. Counts describe only the actual exposure through update 81,068. The registered dataset remains unchanged.

Keep calibration (128 roots), development (320) and blind (400) on separate keys. Private prompts and their companion controls have distinct split identities. Calibration uses familiar operation expressions. Development and blind use reserved entity pools, correction wording and grammatical variants. Registers include held-out compositions. Blind reductions change their direction. The disjoint practical set contains 47 prospectively selected requests. A [separately frozen set](REVIEW.md#separate-practical-development-set) adds 48 practical requests. Split protection does not establish independence from every natural-language paraphrase.

## Prospective change after 100,356 applications

The [managed stop](BUILD.md#current-execution) fixed the first 15,191 event batches. For each remaining batch the [builder](../../src/cahokia/iv/repair_material.py) recovers the actual accepted training worlds from the sealed records and deterministic draw keys. It keeps the original natural order, event order, contexts, depths, families, routing labels and write counts. It stores the changed records separately, beginning partway through a pack at phase 1, event index 10,589. Rehearsals still address the records actually used.

* The [language changes](../../src/cahokia/iv/reframe.py) use common frames for all seven initial operations. Two requests can change direction or operation within a shared frame. A length rejection keeps the original wording for the whole quartet.
* Known fact boundaries supply exact token spans for the name that owns each literal. These labels are private training targets. The prompt interface remains unchanged. Paired alternatives distinguish operation, direction, version, entity and clock-dependent selection. A valid commutative swap never counts as a rival.
* Most clock worlds preserve both original inputs. Some complete worlds hold the relevant value fixed and vary the other clock, with the same lookup and program on both sides. Missing-clock requests retain their original behavior.
* In each reading group, two successful supplied results remain. The third lane pairs a valid request with an unavailable payload or the real executor's rejection of an empty program. It teaches “unknown” and a turn boundary after the marker, with no routing, program or decimal-place target. One independent direct absence request remains.

The original event manifest and all reserved panel hashes stay intact. Modified named requests use the disjoint training identifiers. The builder checks both private practical sets and never reads the blind questions. It rechecks extraction, executor results, teacher shifts, full-batch mask counts, label balances, round-trip serialization and whole-world routing shortcuts.
