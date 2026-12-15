"""Read-only CPU preparation and reporting. No operation can start a model."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from cahokia.campaign import artifact_home
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import exclusive
from cahokia.iii.admission import run_path, stored_review
from cahokia.iii.artifacts import read_json, root, sha, sign
from cahokia.iii.batch import arithmetic, event_batch
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.manager import history, receipts
from cahokia.iii.protocol import Review, panel as registered, metadata
from cahokia.iii.provenance import validate_run
from cahokia.iii.schedule import Cursor
from cahokia.iii.snapshots import head, inspect
from cahokia.iii.state import opening_batch
from cahokia.iii.tokenizer import load

from .binding import VERSION, panel, verify_action
from .curriculum import audit, example_id
from .scoring import routing


BOUNDARIES = frozenset(x for i in range(1, 11) for x in (10**i - 1, 10**i))


def manifest(config, tok, engine):
    ids = []
    roots = set()
    clocks = Counter()
    count = 0
    for name, plan in panel(config, tok, engine):
        ids.append([name, plan.identity])
        roots.add(plan.events[0].root)
        clocks[plan.events[0].clock.availability] += 1
        count += len(plan.requests)
    return dict(
        protocol=VERSION,
        panel=fingerprint(ids),
        roots=len(roots),
        scenarios=len(ids),
        presentations=count,
        clock_scenarios=dict(clocks),
    )


def cue(text):
    return bool(re.search(r"\b(plus|minus)\b", text))


def route_audit(config, tok, engine, run, digest):
    # Only an existing, committed development assessment. Never construct a final panel.
    r = stored_review(run, digest)
    groups = routing(r)
    counts = Counter()
    strata = {}
    plans = registered(config, tok, engine, Review(**r["settings"]))
    for plan, z in zip(plans, r["roots"], strict=True):
        if any(z[k] != v for k, v in metadata(plan).items()):
            raise ValueError("routing root changed")
        agree = []
        for (j, mode, _), x in zip(plan.requests, z["rows"], strict=True):
            if mode != "autonomous":
                continue
            present = cue(plan.events[j].text)
            agree.append(present == x["called"])
            kind = "required" if x["required"] else "direct"
            key = kind + ("/cued" if present else "/uncued")
            cell = strata.setdefault(key, Counter())
            cell["rows"] += 1
            cell["calls"] += x["called"]
            cell["deficit_at_least_one"] += x["margin"] <= -1
            counts["rows"] += 1
            counts["cued"] += present
            counts["needed_with_cue"] += present and x["required"]
            counts["call_with_cue"] += present and x["called"]
            counts["agreement"] += agree[-1]
        if agree:
            counts["roots"] += 1
            counts["all_decisions_match"] += all(agree)
    return dict(report=digest, groups=groups, cues=dict(counts), strata=strata)


def return_counts(event):
    """Single-instruction foundation calls. Count carries/borrows on signed magnitudes."""
    ((op, a, b),) = arithmetic(event)
    if op not in (2, 3):
        raise ValueError("unexpected foundation return")
    digits = event.answer.lstrip("-")
    n = int(event.answer)
    counts = Counter(rows=1)
    counts["negative" if n < 0 else "positive" if n > 0 else "zero"] += 1
    counts[f"width{len(digits)}"] += 1
    counts["repeated"] += len(set(digits)) < len(digits)
    counts["internal"] += "0" in digits[1:-1]
    counts["boundary"] += abs(n) in BOUNDARIES
    if op == 3:
        b = -b
    x, y = sorted((abs(a), abs(b)), reverse=True)
    if a * b >= 0:
        counts["carry"] += any(x // 10**i % 10 + y // 10**i % 10 >= 10 for i in range(10))
    else:
        counts["borrow"] += any(x // 10**i % 10 < y // 10**i % 10 for i in range(10))
    return counts


def prospective(config, tok, engine, run, name):
    if not re.fullmatch("[a-z][a-z0-9-]{0,62}", name):
        raise ValueError("invalid pin label")
    home = run_path()
    with exclusive(home / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        state = inspect(home / "pins" / name, config, run)
        inspect(head(home / "checkpoints"), config, run, expected=state["identity"])
        p = state["progress"]
        cursor = Cursor(**p["cursor"])
        if cursor.stage != 0 or not cursor.in_band(config, run["targets"]):
            raise ValueError("not an eligible foundation parent")
        paths, committed, _, attempted = history(home, state, run)
        if len(committed) != attempted:
            raise ValueError("uncovered work needs separate review")
        opening = opening_batch(config, tok, engine)
        seen = set()
        tests = {
            fingerprint(event.text)
            for _, plan in panel(config, tok, engine)
            for event in plan.events
        }
        index = 0
        cues = Counter()
        actions = Counter()
        directions = defaultdict(set)
        returns = defaultdict(Counter)
        for path in paths:
            for row in receipts(path):
                if row["identity"] not in committed:
                    raise ValueError("uncommitted step")
                if row["stream"] != "event":
                    continue
                fresh = row["update"] > p["opening"]
                batch = event_batch(config, tok, engine, 0, index) if fresh else opening
                if row["work"] != batch.identity or row["exposure"] != dict(batch.exposure()):
                    raise ValueError("unverified event history")
                index += int(fresh)
                for x in batch.examples:
                    if fingerprint(x.event.text) in tests:
                        raise ValueError("binding panel prompt occurred in training")
                    seen.add(example_id(x))
                    if fresh and x.event.family == "action":
                        verify_action(x, tok)
                        actions["checked"] += 1
                        if x.event.required:
                            ((op, left, right),) = x.event.program
                            facts = tuple(re.findall(r"([a-z]+)=(-?[0-9]+)", x.event.text))
                            directions[facts, op].add((left, right))
                            actions[f"op{op}/first{left}"] += 1
                    if fresh and x.position >= 0:
                        returns[x.event.family].update(return_counts(x.event))
                    if fresh and x.decision >= 0:
                        cues["decisions"] += 1
                        cues["positive"] += x.event.required
                        cues["matches"] += cue(x.event.text) == x.event.required
        if index != cursor.event_steps:
            raise ValueError("missing exposure")
        result = audit(
            config,
            tok,
            engine,
            cursor,
            run["targets"],
            p["opening"],
            consumed=seen,
            forbidden=tests,
        )
        return dict(
            parent=state["identity"],
            tensors=state["tensors"],
            chain=state["chain"],
            actions=dict(
                actions,
                unique=len(directions),
                both=sum(len(v) == 2 for v in directions.values()),
            ),
            returns=returns,
            cues=dict(cues),
            prospective=result,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("panel")
    commands.add_parser("routing").add_argument("report")
    commands.add_parser("candidate").add_argument("--pin", required=True)
    args = parser.parse_args()
    config = Config.load()
    run = validate_run(config, read_json(run_path() / "lineage.json"))
    f = root("data", run["data_name"]) / "tokenizer.json"
    if sha(f) != run["tokenizer"]:
        raise ValueError("wrong tokenizer")
    tok = load(f)
    engine = DecimalEngine()
    if args.cmd == "panel":
        result = manifest(config, tok, engine)
    elif args.cmd == "routing":
        result = route_audit(config, tok, engine, run, args.report)
    else:
        result = prospective(config, tok, engine, run, args.pin)
    sources = {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}
    print(
        json.dumps(
            sign(
                dict(
                    run=run["identity"],
                    tokenizer=run["tokenizer"],
                    scripts=sources,
                    result=result,
                )
            ),
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
