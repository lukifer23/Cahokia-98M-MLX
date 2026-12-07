"""Freeze independent synthetic record tasks before fitting or selecting checkpoints."""

import hashlib
import json
import os
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

from cahokia.data.fineweb import sha256_file
from cahokia.data.tokenizer import encode_text, load_tokenizer
from cahokia.eval.records import Answer, parse_answer

# These are generator families, not example-level assignments.
DOMAINS = ("auction", "inventory")
FAMILIES = {
    "development": ("direct_limit", "negative_status", "revision", "two_line_sum"),
    "final": ("two_charge_limit", "withdrawn_hold", "obsolete_approval", "missing_charge"),
}
FORMAT = (
    'Return one JSON object with keys "facts", "evidence", "missing", "computed", "rule", and '
    '"decision". Cite only the current record IDs needed for the decision. '
    'Use null for an unused total and [] for no missing fields.'
)
SIZES = (1024, 2048, 4096, 8192)
ANSWER_RESERVE = 160
ANSWER_GENERATION_BUDGET = ANSWER_RESERVE - 3


def identifier(rng):
    return f"{rng.randrange(1 << 52):013x}"


def case(domain, family, rng, ordinal, final):
    item = ("lot-" if domain == "auction" else "sku-") + identifier(rng)
    if domain == "auction":
        amount, extra, second, flag = "offer", "fee", "inspection", "title_hold"
    else:
        amount, extra, second, flag = "in_stock", "incoming", "verified_returns", "quarantine"
    one, two, three = (f"r-{identifier(rng)}" for _ in range(3))
    # Keep final numeric and identifier scenarios distinct from development.
    root = rng.randint(9000, 25000) if final else rng.randint(30, 800)
    add = rng.randint(100, 1300) if final else rng.randint(3, 50)
    third = rng.randint(100, 900) if final else rng.randint(3, 25)
    if family in {"direct_limit", "two_line_sum", "two_charge_limit"}:
        use_extra = family != "direct_limit"
        use_second = family == "two_charge_limit"
        facts = {amount: root}
        rows = [f"{one} | {item} | current {amount} = {root}"]
        evidence = [one]
        if use_extra:
            rows.append(f"{two} | {item} | verified {extra} = {add}")
            evidence.append(two)
            facts[extra] = add
        if use_second:
            rows.append(f"{three} | {item} | confirmed {second} = {third}")
            evidence.append(three)
            facts[second] = third
        computed = sum(facts.values())
        ceiling = computed + rng.choice((-2, -1, 0, 1, 2))
        fields = ", ".join(facts)
        rule = f'Rule "limit": add {fields}. Accept when the total is at most {ceiling}; otherwise reject.'
        answer = Answer(facts, evidence, [], computed, "limit", "accept" if computed <= ceiling else "reject")
    elif family == "missing_charge":
        rule = f'Rule "complete": use {amount} and {extra}. Abstain if either is unavailable; otherwise accept.'
        rows = [f"{one} | {item} | measured {amount} = {root}",
                f"{two} | {item} | receipt for {extra} is unavailable"]
        answer = Answer({amount: root, extra: None}, [one, two], [extra], None, "complete", "abstain")
    else:
        rule = f'Rule "clear": reject when {flag} is active, otherwise accept. Later corrections supersede earlier records.'
        if family == "negative_status":
            rows = [f"{one} | {item} | checks found no active {flag}"]
            answer = Answer({flag: False}, [one], [], None, "clear", "accept")
        elif family == "withdrawn_hold":
            rows = [f"{one} | {item} | morning notice: {flag} active",
                    f"{two} | {item} | closeout: prior {flag} withdrawn; no longer active"]
            answer = Answer({flag: False}, [two], [], None, "clear", "accept")
        else:
            rows = [f"{one} | {item} | first check: {flag} cleared",
                    f"{two} | {item} | later signed correction: {flag} active"]
            answer = Answer({flag: True}, [two], [], None, "clear", "reject")
    family_id = f"{domain}/{family}"
    grammar = "Decide the status of" if final else "Review"
    header = f"{grammar} {item}. {rule}\n{FORMAT}\nBEGIN {domain.upper()} LOG\n"
    footer = f"\nEND LOG. Only use records for {item}."
    return family_id, ordinal, header, rows, footer, answer


def render(row, tokenizer, rng, context):
    family, ordinal, header, needed, footer, _ = row
    if not context:
        prompt = header + "\n".join(needed) + footer
        offsets = [len(encode_text(tokenizer, prompt[:prompt.index(entry)])) for entry in needed]
        return prompt, len(encode_text(tokenizer, prompt)), offsets
    budget = context - ANSWER_RESERVE
    minimal = len(encode_text(tokenizer, header + "\n".join(needed) + footer))
    entries = []
    consumed = minimal
    while consumed < budget:
        category = family.split("/")[0]
        other = "lot-" if category == "auction" else "sku-"
        status = rng.choice(("recount is pending", "review complete", "prior note withdrawn",
                             "fee entered in ledger", "no active hold", "carrier rescheduled"))
        line = (f"r-{identifier(rng)} | {other}{identifier(rng)} | desk {rng.randrange(1, 22)} | "
                f"{status}; reference quantity {rng.randrange(3, 860)}.")
        entries.append(line)
        consumed += len(encode_text(tokenizer, line + "\n"))
    placements = ((0.08, 0.50, 0.86), (0.68, 0.77, 0.88), (0.25, 0.35, 0.48))[ordinal % 3]
    while entries:
        staged = list(entries)
        for index, text in reversed(list(enumerate(needed))):
            staged.insert(int(len(entries) * placements[index]), text)
        prompt = header + "\n".join(staged) + footer
        count = len(encode_text(tokenizer, prompt))
        if count <= budget:
            offsets = [len(encode_text(tokenizer, prompt[:prompt.index(entry)])) for entry in needed]
            if count < budget - 100:
                raise ValueError("long panel prompt is materially below its context budget")
            return prompt, count, offsets
        entries.pop()
    raise ValueError("could not place long evaluation records")


def freeze_panel(destination, tokenizer_path, examples_per_family):
    if destination.exists():
        raise FileExistsError(destination)
    if not 4 <= examples_per_family <= 32:
        raise ValueError("examples per family must be 4–32")
    tokenizer = load_tokenizer(tokenizer_path)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".panel-") as work:
        staged = Path(work) / "evaluation"
        staged.mkdir(mode=0o700)
        split_metrics = {}
        seeds = {split: os.urandom(16).hex() for split in FAMILIES}
        for split, families in FAMILIES.items():
            counts = {}
            with (staged / f"{split}-prompts.jsonl").open("w") as prompts, (
                staged / f"{split}-answers.jsonl"
            ).open("w") as answers:
                rng = random.Random(int(seeds[split], 16))
                for domain in DOMAINS:
                    for family in families:
                        for ordinal in range(examples_per_family):
                            row = case(domain, family, rng, ordinal, split == "final")
                            family_id = row[0]
                            uid = identifier(rng)
                            gold = asdict(row[-1])
                            parse_answer(json.dumps(gold))
                            answers.write(json.dumps({"case": uid, "gold": gold}) + "\n")
                            for context in (0, *SIZES):
                                prompt, count, offsets = render(row, tokenizer, rng, context)
                                record = {"case": uid, "family": family_id, "context": context,
                                          "prompt": prompt, "input_ids": count, "record_offsets": offsets}
                                prompts.write(json.dumps(record, ensure_ascii=False) + "\n")
                                counts[str(context)] = counts.get(str(context), 0) + 1
            split_metrics[split] = counts
        version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        manifest = {
            "format": 1, "split_unit": "domain and generator family", "generator_sha256": version,
            "tokenizer_sha256": sha256_file(tokenizer_path), "examples_per_family": examples_per_family,
            "families": {key: [f"{domain}/{family}" for domain in DOMAINS for family in values]
                         for key, values in FAMILIES.items()},
            "counts": split_metrics, "authority": "procedurally reserved", "answer_reserve": ANSWER_RESERVE,
            "local_generation_seeds": seeds,
            "useful_context": {"minimum_exact_accuracy": 0.70, "minimum_retention_of_short_accuracy": 0.85},
            "sha256": {path.name: sha256_file(path) for path in staged.iterdir()},
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        audit_panel(staged, tokenizer_path, tokenizer=tokenizer)
        staged.rename(destination)
    return manifest


def audit_panel(directory, tokenizer_path, *, tokenizer=None):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["tokenizer_sha256"] != sha256_file(tokenizer_path):
        raise ValueError("panel tokenizer digest differs")
    if manifest["format"] != 1 or set(manifest["sha256"]) != {
        f"{split}-{kind}.jsonl" for split in FAMILIES for kind in ("prompts", "answers")
    }:
        raise ValueError("invalid panel manifest")
    for name, expected in manifest["sha256"].items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"panel checksum differs: {name}")
    tokenizer = tokenizer or load_tokenizer(tokenizer_path)
    previous_cases = set()
    previous_families = set()
    previous_prompts = set()
    max_gold_tokens = {}
    for split in FAMILIES:
        families = set(manifest["families"][split])
        if not families or previous_families.intersection(families):
            raise ValueError("evaluation generator families overlap")
        previous_families.update(families)
        gold = {}
        max_gold_tokens[split] = 0
        with (directory / f"{split}-answers.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["case"] in gold or row["case"] in previous_cases:
                    raise ValueError("duplicate evaluation answer identifier")
                compact = json.dumps(row["gold"], separators=(",", ":"))
                gold[row["case"]] = parse_answer(compact)
                length = len(encode_text(tokenizer, compact)) + 1
                if length > ANSWER_GENERATION_BUDGET:
                    raise ValueError("frozen gold response exceeds the default generation budget including termination")
                max_gold_tokens[split] = max(max_gold_tokens[split], length)
        lengths = {}
        pairs = {}
        case_families = {}
        with (directory / f"{split}-prompts.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                key, context, family = row["case"], row["context"], row["family"]
                pair = pairs.setdefault(key, set())
                if key not in gold or context in pair or family not in families:
                    raise ValueError("invalid evaluation pairing")
                if case_families.setdefault(key, family) != family:
                    raise ValueError("paired context examples must share a generator family")
                pair.add(context)
                ids = encode_text(tokenizer, row["prompt"])
                fingerprint = hashlib.sha256(row["prompt"].encode()).digest()
                if fingerprint in previous_prompts or len(ids) != row["input_ids"]:
                    raise ValueError("evaluation prompt duplicated or changed")
                previous_prompts.add(fingerprint)
                if context and not context - ANSWER_RESERVE - 100 <= len(ids) <= context - ANSWER_RESERVE:
                    raise ValueError("evaluation prompt exceeds or underfills its context budget")
                for evidence in gold[key].evidence:
                    if row["prompt"].count(evidence) != 1:
                        raise ValueError("evaluation citation missing or ambiguous in prompt")
                lengths[str(context)] = lengths.get(str(context), 0) + 1
        if set(gold) != set(pairs) or any(items != {0, *SIZES} for items in pairs.values()):
            raise ValueError("evaluation panel is missing paired prompts")
        if lengths != manifest["counts"][split]:
            raise ValueError("evaluation manifest counts differ")
        previous_cases.update(gold)
    return {**{key: manifest[key] for key in ("authority", "counts", "families", "tokenizer_sha256", "useful_context")},
            "generation_budget": ANSWER_GENERATION_BUDGET,
            "max_gold_tokens_with_termination": max_gold_tokens}
