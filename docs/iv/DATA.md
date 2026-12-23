# Assembly data

[Current status](BUILD.md) · [Immutable source list](../../configs/iv-sources.json) · [Acquisition](../../src/cahokia/iv/acquire.py) · [Eligibility](../../src/cahokia/iv/sources.py) · [Deduplication](../../src/cahokia/iv/curate.py)

This campaign independently downloaded 46 public snapshots, including some collections used by earlier generations. It starts at physical row one with a new grouping, selection, tokenizer and order. No earlier token stream or trained merges enter IV.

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
