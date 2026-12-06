# Qualification corpus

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

The proposed broad mixture allocates useful targets approximately 70% to educational and expository prose, 20% to curated narrative or textbook-style material, and 10% to code or worked technical examples. The continuation mixture adds coherent long documents, evidence-grounded questions, and worked transformations. Final proportions depend on source permissions, held-out leakage checks, and measured token capacity.

Training and selection use distinct document or problem-family assignments. Final evaluation reserves its generator families and wording, combinations, and numeric ranges before model selection. The record tasks use synthetic auction-style and inventory or scheduling examples. No employer exports, customer records, or operational purchase data enter the corpus. Evaluation answers and source text stay local.
