"""Data-only syntax control. Reuse both existing scorers and vary role wording only."""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import re
import sys

from cahokia.iii.artifacts import sha, sign
from cahokia.iii.batch import encode, operands
from cahokia.iii.config import CALL, TURN, canonical, fingerprint
from cahokia.iii.protocol import intervals
from cahokia.iii.schedule import rng
from scripts.iii_analysis.pointer import ends
from scripts.iii_foundation.binding import _available, _pairs
from scripts.iii_probe import study
from scripts.iii_probe.data import draw, edge, rows, oracle_positions
from scripts.iii_probe.metrics import score, comparison
from scripts.iii_probe.study import home, endpoint_path
from scripts.iii_select import __main__ as earlier
from scripts.iii_select import material

VERSION = "iii-role-wording-v1"
ORIGIN = "5894bb76b3878682d9105e443f64ae4cad1d9129"
STEMS = (
    "{x} minus {y}",
    "subtract {y} from {x}",
    "{x} reduced by {y}",
    "{y} subtracted from {x}",
    "{x} decreased by {y}",
    "{y} deducted from {x}",
)
NEW = (
    "cedarwood",
    "garnet",
    "lemon",
    "thyme",
    "clove",
    "olive",
    "zinc",
    "copper",
    "linen",
    "silk",
    "velvet",
    "poppy",
)
KINDS = ("categorical", "pool")
TESTS = {"ordinary": 0, "subtract": 1, "decreased": 4, "deducted": 5}
JOBS = {
    **earlier.JOBS,
    "fit-role-seal": (study.DIAG, 180),
    "fit-roles": (study.TRAIN, 900),
    "fit-role-check": (study.FINAL, 570),
}


def change(row, s, j):
    """Rendering operation only. Never called by a scorer or a decoder."""
    e = row.event
    x, y = (s["names"][q] for q in row.roles)
    before = STEMS[0].format(x=x, y=y) + "."
    if e.program[0][0] != 3 or not e.text.endswith(before):
        raise ValueError("expected a directed subtraction")
    text = e.text[: -len(before)] + STEMS[j].format(x=x, y=y) + "."
    return replace(row, event=replace(e, text=text))


def verify(row, cfg, tok, engine):
    """Recover the references from text independently of the rendering and any model."""
    e = row.event
    ex = encode(e, tok, engine, cfg.training.event_length)
    facts = re.findall(r"([a-z]+)=(-?[0-9]+)", e.text)
    keys = [k for k, _ in facts]
    query = re.split(r"\. Find |; (?![a-z]+=)", e.text)[-1].removesuffix(".")
    bits = query.split()
    if len(bits) == 3 and bits[1] in ("minus", "plus"):
        x, y = bits[0], bits[-1]
    elif len(bits) == 4 and bits[1:3] in (["reduced", "by"], ["decreased", "by"]):
        x, y = bits[0], bits[3]
    elif len(bits) == 4 and bits[1:3] in (["subtracted", "from"], ["deducted", "from"]):
        x, y = bits[3], bits[0]
    elif len(bits) == 4 and bits[0] == "subtract" and bits[2] == "from":
        x, y = bits[3], bits[1]
    else:
        raise ValueError("unrecognized relation")
    a, b = keys.index(x), keys.index(y)
    op = 2 if bits[1] == "plus" else 3
    if (
        e.program != ((op, a, b),)
        or (a, b) != row.labels
        or ex.position >= 64
        or ex.x[ex.position] != CALL
        or ex.y[ex.decision + sum(ex.mask) - 1] != TURN
        or ex.fields[:2] != [(op, a, b), (0, -1, -1)]
        or len(ends(tok, e.text)) != len(keys)
        or tuple(int(v) for _, v in facts) != operands(e)
    ):
        raise ValueError("incorrect role or label alignment")
    return ex.x[: ex.position + 1]


def training(specs, n):
    # Same index, label, display, names, and clock as row 394. Use four
    # constructions on each consecutive block of four displays in shuffled phases.
    chosen = [s for s in specs if s["split"] == "fit" and len(s["values"]) == n]
    phases = list(range(4)) * (len(chosen) // 4)
    rng(VERSION, n).shuffle(phases)
    for s, phase in zip(chosen, phases, strict=True):
        for i in range(2):
            v = dict(s, names=s["alternate"] if i else s["names"])
            for row in material.variants(v, "train"):
                if row.event.program[0][0] == 3 and row.roles[0] != row.roles[1]:
                    display = int(row.event.member.split("/")[1])
                    j = (phase + display + 2 * i) % 4
                    yield change(row, v, j)
                else:
                    yield row


def fresh(cfg, tok, engine, all_specs):
    pool = {p for p in _available(cfg, tok, engine) if max(map(abs, p)) > 19}
    pool.difference_update(pair for _, pair in _pairs(cfg, tok, engine))
    for s in all_specs:
        for k in ("values", "extra", "wide"):
            if s.get(k):
                pool.difference_update(edge(a, b) for a, b in combinations(s[k], 2))
    seed = rng(VERSION, cfg.seed)
    v = draw(pool, 3, 64, seed)
    source = [q for q in all_specs if q["split"] == "fresh" and len(q["values"]) == 3]
    seed.shuffle(source)
    return [
        dict(
            s,
            values=x,
            root=fingerprint([VERSION, i]),
            alternate=seed.sample(NEW, 3),
            split="roles",
            wide=None,
        )
        for i, (s, x) in enumerate(zip(source, v, strict=True))
    ]


def tests(groups):
    for tag, j in TESTS.items():
        for mode in (0, 1):

            def cases():
                for s in groups:
                    v = dict(s, names=s["alternate"] if mode else s["names"])
                    for row in rows(v, controls=False):
                        yield change(row, v, j)

            yield tag + ("_names" if mode else ""), list(cases())


def seal(cfg, tok, engine, old, aux, guard):
    specs = aux["specs"]
    groups = fresh(cfg, tok, engine, old["specs"] + specs)
    before = dict(material.batches(specs))
    h = sha256()
    seen = set()
    counts = Counter()
    for name, data in [
        ("train2", list(training(specs, 2))),
        ("train3", list(training(specs, 3))),
        *tests(groups),
    ]:
        for i, r in enumerate(data):
            if not i % 128:
                guard()
            if name.startswith("train"):
                base = before[name][i]
                if replace(r, event=replace(r.event, text=base.event.text)) != base:
                    raise ValueError("changes beyond wording")
            if r.event.text in seen:
                raise ValueError("duplicate prompt")
            seen.add(r.event.text)
            prompt = verify(r, cfg, tok, engine)
            h.update(canonical([name, asdict(r), prompt]))
            counts[name] += 1
    if counts["train2"] != 1536 or counts["train3"] != 8640 or len(seen) != 28608:
        raise ValueError("unmatched display experiment")
    return dict(groups=groups, counts=counts, digest=h.hexdigest(), order=aux["order"])


def readout(old, learned, norms, f, events, key, tok, guard):
    import mlx.core as mx
    from scripts.iii_select.model import addresses, attention, raw, replace_literals
    from scripts.iii_probe.fit import shuffled

    variants = {"original_" + k: (k, old[0][k], old[1]) for k in KINDS}
    variants.update({k: (k, learned[k], norms) for k in KINDS})
    predictions = {}
    focus = {}
    n = events[0].n
    for label, (kind, params, stats) in variants.items():
        chosen = []
        control = []
        positions = []
        for i in range(0, len(events), 96):
            guard()
            part = {k: v[i : i + 96] for k, v in f.items()}
            v = raw(kind, params, part, stats)

            def decode(logits):
                return addresses(replace_literals(part["base"], logits), n).tolist()

            chosen.extend(decode(v))
            if kind == "pool":
                # Oracle annotations are produced after predictions and used for attribution only.
                q, a = attention(params, part)
                positions.extend(
                    zip(q.argmax(axis=-1).tolist(), a.argmax(axis=-1).tolist(), strict=True)
                )
                if label == "pool":
                    control.extend(
                        decode(
                            shuffled(v.swapaxes(-1, -2), material.SEED, key + str(i)).swapaxes(
                                -1, -2
                            )
                        )
                    )
        predictions[label] = chosen
        if control:
            predictions["shuffled"] = control
        if positions:
            tally = Counter()
            for r, p, (q, a) in zip(events, chosen, positions, strict=True):
                keys, queries = oracle_positions(tok, r.event.text)
                swapped = key.split("_")[0] in ("deducted", "subtract")
                tally.update(
                    n=1,
                    keys=int(keys == a),
                    mentions=int(q == queries),
                    roles=int(q == (queries[::-1] if swapped else queries)),
                    reversed=int(tuple(p) == r.labels[::-1]),
                )
            focus[label] = tally
    predictions["native"] = addresses(f["base"], n).tolist()
    return {k: score(events, v) for k, v in predictions.items()}, focus


def combine(groups, key):
    # Both versions must succeed for the same pair of surface mentions under a display.
    # Reverse-query members lie in each complete 6-query display.
    scores = {}
    for arm in groups[key]:
        cells = [groups[k][arm] for k in (key, key.replace("decreased", "deducted"))]
        if len({v["order"] for v in cells}) != 1 or any(v["width"] != 36 for v in cells):
            raise ArithmeticError("misaligned unseen grammatical contrasts")
        hits = [a + b for a, b in zip(cells[0]["hits"], cells[1]["hits"], strict=True)]
        scores[arm] = dict(
            width=72, order=cells[0]["order"], roots=len(hits), hits=hits, complete=hits.count(72)
        )
    return scores


def decision(results):
    controls = ("native", "categorical", "original_pool")
    comparisons = {}
    checks = {}
    for suffix in ("", "_names"):
        key = "decreased" + suffix
        panel = combine(results, key)
        comparisons[key] = {
            k: comparison(panel["pool"], panel[k], [VERSION, key, k])
            for k in (*controls, "shuffled")
        }
        checks[key] = all(
            v["delta"] >= 0.10 and v["interval"][0] > 0 for v in comparisons[key].values()
        )
        checks["complete" + suffix] = all(
            panel["pool"]["complete"] >= panel[k]["complete"] + 4 for k in controls
        )
        # A ceiling on the ordinary form cannot be traded for getting the reverse form right.
        checks["retained" + suffix] = all(
            results[tag + suffix]["pool"]["accuracy"]
            >= results[tag + suffix]["original_pool"]["accuracy"] - 0.02
            for tag in ("ordinary", "decreased")
        )
        checks["directions" + suffix] = all(
            sum(results[tag + suffix]["pool"][m] for tag in ("decreased", "deducted"))
            > sum(results[tag + suffix][k][m] for tag in ("decreased", "deducted"))
            for k in controls
            for m in ("forward", "reverse", "left", "right")
        )
    checks["two"] = (
        results["short"]["pool"]["accuracy"] >= results["short"]["original_pool"]["accuracy"] - 0.02
    )
    return dict(checks=checks, passed=all(checks.values()), comparisons=comparisons)


def train(model, tok, aux, data, older, scope, context, guard):
    import mlx.core as mx
    from scripts.iii_select import learn

    observed = dict(material.batches(aux["specs"]))
    inputs = {}
    validation = {}
    targets = {}
    for n in (2, 3):
        for name, bucket, events in (
            ("train", inputs, list(training(aux["specs"], n))),
            ("validation", validation, observed["validation" + str(n)]),
        ):
            bucket[n] = learn.gather(model, tok, events, guard)
            targets[name, n] = mx.array([list(r.labels) for r in events])
    stream = list(material.order({n: len(targets["train", n]) for n in inputs}))
    if fingerprint(stream) != data["order"]:
        raise ValueError("changed schedule")
    norms = learn.statistics(inputs)
    params = {}
    curves = {}
    for kind in KINDS:
        params[kind], curves[kind] = learn.train(
            model, kind, inputs, validation, targets, norms, stream, guard
        )
    del inputs, validation
    meta = learn.archive(context, params, norms, scope)
    learned, norms = learn.load(meta)
    old = learn.load(older["parameters"])
    results = {}
    attention = {}
    for key, events in [*tests(data["groups"]), ("short", observed["short2"])]:
        f = learn.gather(model, tok, events, guard)
        results[key], attention[key] = readout(old, learned, norms, f, events, key, tok, guard)
        del f
    return dict(
        parameters=meta,
        arms=curves,
        decision=decision(results),
        results=results,
        attention=attention,
    )


def verify_end_to_end(model, corpus, engine, aux, old, data, trained, guard):
    from scripts.iii_select import integrated, learn

    two = [s for s in aux["specs"] if s["split"] == "short"][:16]
    original = learn.load(old["parameters"])
    params, stats = learn.load(trained["parameters"])
    results = {}
    for name in ("native", "categorical", "original_pool", "pool"):
        arm = "pool" if name == "original_pool" else name
        fitted = original if name == "original_pool" else (params, stats)

        def ask(event, mode):
            return integrated.match(
                model, corpus.tokenizer, engine, event, mode, arm, *fitted, guard
            )[0]

        results[name] = {}
        for tag in ("known", "names", "short"):
            calls = []
            direct = []
            for i, s in enumerate(two if tag == "short" else data["groups"]):
                if tag == "names":
                    s = dict(s, names=s["alternate"])
                examples = list(rows(s))
                display = list(permutations(range(3)))[i % 6]
                reads = {}
                for row in examples:
                    if tag != "short" and (row.order != display or 2 in row.roles):
                        continue
                    if not row.event.required:
                        reads[row.order, row.roles[0]] = ask(row.event, "autonomous")
                direct.extend(reads.values())
                for row in examples:
                    if (
                        not row.event.required
                        or row.event.program[0][0] != 3
                        or len(set(row.roles)) != 2
                    ):
                        continue
                    if tag != "short" and (row.order != display or 2 in row.roles):
                        continue
                    for j in ((0,) if tag == "short" else (4, 5)):
                        revised = change(row, s, j)
                        e = revised.event
                        calls.append(
                            (
                                revised,
                                reads[row.order, row.roles[0]],
                                ask(e, "autonomous"),
                                ask(e, "marker"),
                            )
                        )
            results[name][tag] = dict(
                integrated.group_score(calls), direct=integrated.totals(direct)
            )
    comparisons = {}
    claims = []
    for name in ("native", "categorical", "original_pool"):
        for tag in ("known", "names", "short"):
            old, new = results[name][tag], results["pool"][tag]
            if old["order"] != new["order"] or new["size"] != 4:
                raise ValueError("unpaired syntax comparison")
            diffs = [(y - x) / 4 for x, y in zip(old["per_root"], new["per_root"], strict=True)]
            ci = intervals(diffs, [VERSION, name, tag])
            comparisons[name + "_" + tag] = ci
            claims.append(
                new["direct"]["call"] <= old["direct"]["call"]
                and new["direct"]["clean"] >= old["direct"]["clean"]
                and all(new["auto"][k] >= old["auto"][k] for k in ("stopped", "supported", "joint"))
            )
            if tag != "short":
                claims.append(
                    ci["delta"] >= 0.05
                    and ci["interval"][0] > 0
                    and all(
                        new[k] > old[k]
                        for k in ("forward", "reverse", "forward_pair", "reverse_pair")
                    )
                )
    retained = integrated.retention(model, corpus, engine, trained, ["pool"], guard)
    return dict(
        results=results,
        comparisons=comparisons,
        retention=retained,
        passed=all(claims) and retained["pool"]["passed"],
    )


def sources():
    return {**earlier.sources(), Path(__file__).name: sha(Path(__file__))}


def release(chain, prior, scope, revision, job):
    if job in earlier.JOBS or scope["panel"] != earlier.PANEL:
        raise PermissionError("closed decisions")
    for _, p, _ in chain[:4]:
        if p["revision"] != earlier.FROZEN or p["scripts"] != prior:
            raise ValueError("unmatched probes")
    for _, p, _ in chain[4:8]:
        if p["revision"] != ORIGIN or p["scripts"] != earlier.sources():
            raise ValueError("unmatched auxiliary study")
    remaining = list(JOBS.values())[len(chain) :]
    for phase in (study.TRAIN, study.FINAL, study.DIAG):
        needed = sum(seconds for pool, seconds in remaining if pool == phase)
        spent = sum(
            r["seconds"]
            for r, p, _ in chain
            if p["phase"] == phase or (p["phase"] == study.window.CPU and phase == study.DIAG)
        )
        if needed + spent > study.CAPS[phase]:
            raise PermissionError("insufficient room for complete role control")
    actual = sources()
    if any(p["revision"] != revision or p["scripts"] != actual for _, p, _ in chain[8:]):
        raise PermissionError("changed role release")
    previous = chain[5][2]
    if (
        previous["results"]["reverse_syntax3"]["pool"]["both"] != 0
        or not previous["decisions"]["pool"]["passed"]
        or any(previous["arms"][k]["steps"] != 512 for k in KINDS)
    ):
        raise ValueError("no evidence for this control")
    spec = dict(
        scope,
        experiment=VERSION,
        steps=512 if job == "fit-roles" else 0,
        seed=material.SEED,
        batch=material.BATCH,
        arms=list(KINDS),
        cumulative_per_family=1024,
        previous=previous["parameters"]["identity"],
        schedule=chain[4][2]["material"]["order"],
    )
    if len(chain) >= 9:
        spec.update(examples=chain[8][2]["panel"]["digest"])
    if len(chain) >= 10:
        result = chain[9][2]
        if not result["decision"]["passed"]:
            raise PermissionError("no transferable grammatical advantage")
        spec.update(parameters=result["parameters"]["identity"])
    return actual, spec


def proposal(job):
    return study.proposal(job, registered=JOBS, release=release)


def evaluate_choice(plan, model, corpus, engine, context, guard):
    scope = plan["scope"]
    job = plan["job"]

    def get(j):
        return study.receipt(j, JOBS)[2]

    aux = get("fit-seal")["material"]
    tok = corpus.tokenizer
    if job == "fit-role-seal":
        body = dict(panel=seal(model.config, tok, engine, get("prepare-probe"), aux, guard))
    else:
        data = get("fit-role-seal")["panel"]
        old = get("fit-auxiliary")
        if job == "fit-roles" and plan["phase"] == study.TRAIN and scope["steps"] == 512:
            body = train(model, tok, aux, data, old, scope, context, guard)
        elif job == "fit-role-check" and plan["phase"] == study.FINAL:
            body = verify_end_to_end(model, corpus, engine, aux, old, data, get("fit-roles"), guard)
        else:
            raise ValueError("unexpected control")
    return sign(dict(body, scope=scope, binding=context))


if __name__ == "__main__":
    study.main(sys.modules[__name__])
