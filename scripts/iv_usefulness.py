"""Additional private development requests. Validate now and generate only on final exports."""

from collections import Counter, defaultdict
from dataclasses import asdict
import argparse
import ast
import json
import os
from pathlib import Path
import time

import numpy as np

from cahokia.compute.decimal import DecimalEngine
from cahokia.data.mixture import signature
from cahokia.iii.accounting import locked
from cahokia.iii.config import fingerprint
from cahokia.iii.execution import Clock
from cahokia.iv.batch import check_tape
from cahokia.iv.campaign import file_hash, home, put, read, session, ROOT
from cahokia.iv.corpus import INDEX
from cahokia.iv.features import request
from cahokia.iv.scoring import strict, count, paired, by
from scripts.iv_review import language
from cahokia.iv.tokenizer import load
from cahokia.iv.worlds import Case, DIRECTIVES
from scripts.iv_progress import FIGURES, checked

DOMAINS = dict(language=6, records=6, calculation=8, correction=6, unsupported=6, time=10, python=6)
PANEL = "additional-practical.json"
SUMMARY = FIGURES / "iv-practical-extra.json"


def clock(row):
    return Clock(row["utc"], row["elapsed"])


def check_training(corpus, tokenizer, prompts):
    """Check normalized whole documents and every separate instruction prompt."""
    root = home() / "corpus"
    exact = np.frombuffer(b"".join(sorted(prompts)), dtype="V32")
    scanned = Counter()
    for name, part in corpus["corpora"].items():
        filename = root / f"{name}-train.idx"
        hashes = part["train"]["files"]
        if file_hash(filename) != hashes[filename.name]:
            raise ValueError("wrong training index")
        idx = np.memmap(filename, dtype=INDEX, mode="r")
        if np.isin(idx["exact"], exact).any():
            raise ValueError("duplicate training document")
        if name == "instruction":
            path = filename.with_suffix(".bin")
            if file_hash(path) != hashes[path.name]:
                raise ValueError("instruction checksum")
            blocks = np.memmap(path, dtype="<u2", mode="r")
            for item in idx:
                start = int(item["start"])
                ids = blocks[start + 1 : start + int(item["boundary"]) - 1]
                text = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
                if signature(text)[0] in prompts:
                    raise ValueError("duplicate training question")
            scanned["instruction_prompts"] += len(idx)
        else:
            scanned["natural_documents"] += len(idx)
    return dict(scanned)


def validate(path):
    line = checked(home() / "lineage.json")
    corpus = checked(home() / "corpus/manifest.json", line["corpus"])
    original = home() / "practical.json"
    bpe = home() / "corpus/tokenizer.json"
    if file_hash(original) != line["practical"] or file_hash(bpe) != corpus["bpe"]["sha256"]:
        raise ValueError("original reservation or tokenizer changed")
    prior = {signature(t["text"])[0] for t in read(original)["examples"]}
    tokenizer = load(bpe)
    engine = DecimalEngine()
    data = read(path)
    cases = data["cases"]
    if (
        data["version"] != "assembly-practical-extra-1"
        or Counter(c["domain"] for c in cases) != DOMAINS
    ):
        raise ValueError("unrecognized practical panel")
    prompts = {}
    roots = defaultdict(list)
    seen = set()
    paths = Counter()
    lengths = []
    # All generated cases use one of these directive openings. The two 'what'
    # contractions in worlds.phrase can omit the directive. Exclude both as well.
    forbidden = tuple(x.casefold() + " " for x in (*DIRECTIVES, "what remains", "what’s left"))
    for item in cases:
        text = item["text"]
        digest = signature(text)[0]
        key = (digest, clock(item))
        if (
            key in seen
            or digest in prior
            or prompts.get(digest, item["root"]) != item["root"]
            or any(x in " ".join(text.casefold().split()) + " " for x in forbidden)
        ):
            raise ValueError("non-independent practical request")
        seen.add(key)
        prompts[digest] = item["root"]
        roots[item["root"]].append(item)
        req = request(tokenizer, text, clock(item))
        if tokenizer.decode(list(req.tokens[1:-2]), skip_special_tokens=False) != text:
            raise ValueError("prompt changed on the wire")
        lengths.append(len(req.tokens))
        if item["mode"] not in {"chat", "complete"}:
            raise ValueError("unknown generation mode")
        if item["domain"] in ("language", "python"):
            if (
                len(item["rubric"]) != 2
                or not all(item["rubric"])
                or "answer" in item
                or (item["domain"] == "python" and item["mode"] != "complete")
            ):
                raise ValueError("invalid rubric")
            paths["rubric"] += 1
            continue
        if item["mode"] != "chat" or req.extraction.status != item["status"]:
            raise ValueError("unsupported practical wire")
        values = req.extraction.values
        tape = tuple(map(tuple, item["program"]))
        if tape:
            trace = check_tape(tape, values)
            result = engine.run(tape, values)
            if (
                result.status != "ok"
                or result.trace != trace
                or str(result.value) != item["answer"]
            ):
                raise ValueError("incorrect calculation key")
            paths["computation"] += 1
        elif item["answer"] == "unknown":
            paths["unknown_" + item["status"]] += 1
        elif int(item["answer"]) in values:
            paths["lookup"] += 1
        else:
            raise ValueError("unobserved direct answer")
    for group in roots.values():
        if group[0]["domain"] == "time":
            if (
                len(group) != 2
                or group[0]["text"] != group[1]["text"]
                or group[0]["answer"] == group[1]["answer"]
                or sum(group[0][k] != group[1][k] for k in ("elapsed", "utc")) != 1
            ):
                raise ValueError("unmatched time scenario")
        elif len(group) != 1:
            raise ValueError("non-independent root")
    return dict(
        version=data["version"],
        sha256=file_hash(path),
        lineage=line["identity"],
        prior=line["practical"],
        domains=DOMAINS,
        requests=len(cases),
        roots=len(roots),
        labels=dict(paths),
        max_prompt_tokens=max(lengths),
        checked=check_training(corpus, tokenizer, prompts),
        policy=dict(depth=2, greedy=True, short=16, open=96),
    )


def generate(owner, model_name, extra):
    """Run one frozen bundle. The prompt and explicit clocks alone enter generation."""
    from cahokia.iv.inference import Options
    from cahokia.iv.serve import runtime
    from cahokia.iv.training import memory

    def tick():
        if owner.tick(memory(), training=True, margin=30):
            raise InterruptedError(owner.pause)

    root = home()
    folder = root / "exports" / model_name
    meta = checked(folder / "export.json")
    pin = checked(root / "pins" / model_name / "state.json", meta["generation"])
    if (
        meta["purpose"] != model_name
        or meta["lineage"] != extra["lineage"]
        or pin["lineage"] != meta["lineage"]
        or pin["files"]["model.safetensors"] != meta["files"]["model.safetensors"]
    ):
        raise ValueError("not a retained endpoint")
    for name, digest in meta["files"].items():
        if name.startswith("src/") and file_hash(ROOT / name) != digest:
            raise ValueError("inference source diverged from the active lineage")
    out = root / (model_name + "-practical-extra.private.json")
    if out.exists():
        previous = checked(out)
        if (
            previous["panel"] != extra["sha256"]
            or previous["export"] != meta["identity"]
            or len(previous["results"]) != extra["requests"]
        ):
            raise ValueError("different prior practical outputs")
        return previous["identity"]
    service, loaded = runtime(folder, tick)
    if loaded != meta:
        raise ValueError("model changed under verification")
    policy = meta["policy"]
    generation = extra["policy"]
    outputs = []
    for i, row in enumerate(read(root / PANEL)["cases"]):
        tick()
        text = row["text"]
        opts = Options(
            depth=generation["depth"],
            temperature=policy["temperature"],
            threshold=policy["threshold"],
            max_new=generation["open" if "rubric" in row else "short"],
        )
        start = time.monotonic()
        if row["mode"] == "complete":
            continuation = service.complete(text, opts)
            result = dict(continuation=continuation)
            if row["domain"] == "python":
                try:
                    ast.parse(text + continuation, mode="exec")
                except SyntaxError as error:
                    result["syntax_error"] = error.msg
                else:
                    result["syntax_error"] = None
        else:
            reply = service.answer(text, clock(row), opts)
            result = asdict(reply)
            if "answer" in row:
                q = request(service.tokenizer, text, clock(row))
                case = Case(
                    row["domain"],
                    text,
                    q.extraction.values,
                    (),
                    clock(row),
                    row["answer"],
                    tape=tuple(map(tuple, row["program"])),
                    wording=row["domain"],
                )
                result["judgment"] = strict(service.engine, case, reply, i, 0)
        outputs.append(dict(index=i, seconds=time.monotonic() - start, reply=result))
    body = dict(
        results=outputs,
        panel=extra["sha256"],
        export=meta["identity"],
        job=owner.id,
        source=owner.rev,
    )
    put(out, dict(body, identity=fingerprint(body)))
    return checked(out)["identity"]


def evaluate():
    root = home()
    if not (root / "delivered.json").exists() or locked(root / "supervisor.lock"):
        raise RuntimeError("requires completed delivery and released supervisor")
    with session("practical-development", seconds=1800) as owner:
        if owner.dirty:
            raise ValueError("require clean reporting checkout")
        extra = read(SUMMARY)
        if (
            validate(root / PANEL) != extra
            or checked(root / "delivered.json")["lineage"] != extra["lineage"]
        ):
            raise ValueError("unmatched development panel")
        from cahokia.iv.training import device

        device()
        reports = {name: generate(owner, name, extra) for name in ("pretrained", "supervised")}
        owner.show(state="delivered", practical=reports)
        return reports


def development_result(stage, extra, cases):
    """Only pass through development measurements. Never expose the native blind results."""
    folder = home()
    candidate = "pretrained" if stage == "pretrained" else "supervised"
    record = checked(folder / "reviews" / (stage + ".json"))
    report = checked(folder / (candidate + "-practical-extra.private.json"))
    native = record["results"]
    if (
        record["lineage"] != extra["lineage"]
        or record["name"] != stage
        or report["panel"] != extra["sha256"]
        or report["export"] != native["export"]
    ):
        raise ValueError("different evaluation inputs")
    dev = native["dev"]["autonomous"]
    roots = {name: i for i, name in enumerate(sorted({c["root"] for c in cases}))}
    scores = []
    for i, (item, output) in enumerate(zip(cases, report["results"], strict=True)):
        if output["index"] != i:
            raise ValueError("wrong practical order")
        if "answer" in item:
            r = output["reply"]["judgment"]
            if (r["family"], r["root"], r["needed"]) != (item["domain"], i, bool(item["program"])):
                raise ValueError("changed practical labels")
            scores.append(dict(r, root=roots[item["root"]], index=i))
    temporal = defaultdict(list)
    for score in scores:
        if score["family"] == "time":
            temporal[score["root"]].append(score["ok"])
    if len(temporal) != DOMAINS["time"] // 2 or any(len(v) != 2 for v in temporal.values()):
        raise ValueError("temporal practical pairing")
    return dict(
        export=native["export"],
        generation=record["generation"],
        language=record["language"],
        development={
            k: dev[k]
            for k in ("strict", "clean_retrieval", "false_calls", "recall", "first", "registers")
        },
        reading=native["dev"]["reader"]["verified"]["faithful"],
        retention=native["familiar"]["retention"],
        practical=native["practical"],
        additional=dict(
            by_family=by(scores, "family", "ok"),
            clean=count(scores, "clean", lambda s: not s["needed"]),
            strict=count(scores, "strict", lambda s: s["needed"]),
            both_clock_answers=sum(all(g) for g in temporal.values()),
            clock_pairs=len(temporal),
        ),
    ), scores


def compare():
    extra = read(SUMMARY)
    if file_hash(home() / PANEL) != extra["sha256"]:
        raise ValueError("practical reservation changed")
    cases = read(home() / PANEL)["cases"]
    before, a = development_result("pretrained", extra, cases)
    after, b = development_result("final", extra, cases)
    native = checked(home() / "reviews" / "final.json")["results"]["supervised_changes"]
    return dict(
        pretrained=before,
        supervised=after,
        development_changes=native,
        relative_bpb_change=language(before["language"], after["language"]),
        additional_changes=paired(a, b),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("verify", "evaluate", "reserve", "compare"))
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.operation == "compare":
        print(json.dumps(compare(), sort_keys=True, indent=2, allow_nan=False))
        return
    if args.operation == "evaluate":
        print(json.dumps(evaluate(), sort_keys=True))
        return
    path = home() / PANEL
    if args.operation == "reserve":
        if not args.source or path.exists() or path.is_symlink() or SUMMARY.exists():
            raise ValueError("requires new unpublished private reservation")
        receipt = validate(args.source)
        os.umask(0o077)
        with path.open("xb") as writer:
            writer.write(args.source.read_bytes())
            writer.flush()
            os.fsync(writer.fileno())
        if receipt["sha256"] != file_hash(path):
            raise ValueError("changed reservation")
        print(json.dumps(receipt, indent=2, sort_keys=True))
    elif validate(path) != read(SUMMARY):
        raise ValueError("practical evidence drift")
    else:
        print("Verified private development panel")


if __name__ == "__main__":
    main()
