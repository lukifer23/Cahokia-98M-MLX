"""Sibling-only analysis. Validate the two experimental identities without replacing either."""

from collections import Counter, defaultdict
import math

from cahokia.iii.admission import run_path, stored_review
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.protocol import intervals, gates, verify_scope, validate
from cahokia.iii.provenance import binding, validate_run
from cahokia.iii.scoring import root_scores
from cahokia.iii.snapshots import inspect
from scripts.iii_foundation.binding import CONDITIONS
from scripts.iii_foundation.diagnostic import check_scope, replay_presentations
from scripts.iii_foundation.scoring import paired_change
from scripts.iii_pair.exposure import ARMS, BASE, END, reconcile
from scripts.iii_pair.window import directory, decision, outcome, branch, SCIENCE
from scripts.iii_pair.reviews import verify_margins
from scripts.iii_pair.worker import verify_rolls

from .probes import record, addresses
from .scales import training, displacement


def credentials(arm, cfg, prod, parent, freeze):
    home = directory() / arm
    done = outcome(arm)
    p = decision(done["ledger"])
    run = branch(prod, arm, freeze, p["scripts"])
    check(read_json(home / "lineage.json"), run["identity"])
    if not (
        p["run"] == run["identity"]
        and p["parent"] == parent["identity"] == freeze["parent"]
        and p["start"] + p["updates"] == END
        and p["exposure"] == freeze["identity"]
    ):
        raise ValueError("unpaired ancestry")
    validate_run(cfg, run)
    pin = home / "pins" / "endpoint"
    state = inspect(pin, cfg, run, expected=done["result"])
    verify_rolls(home, cfg, run, state)
    ids = {}
    for f in (home / "steps").glob("*.jsonl"):
        row = int(f.stem)
        ticket = decision(row)
        if ticket["run"] != run["identity"] or ticket["job"] != arm:
            raise ValueError("foreign attempt")
        ids[row] = ticket["identity"]
    progress = reconcile(home, arm, freeze["order"], cfg, prod, parent, run, state, ids)
    if progress.update != END:
        raise ValueError("short arm")
    records = []
    for job in ("science-" + arm, "binding-" + arm):
        rec, plan = record(job)
        if (
            plan["scripts"] != p["scripts"]
            or plan["exposure"] != freeze["identity"]
            or plan["parent"] != parent["identity"]
            or any(rec["binding"][k] != v for k, v in binding(run, state).items())
        ):
            raise ValueError("mismatched endpoint assessment")
        proof = check(read_json(directory() / "restored" / f'{rec["binding"]["ledger"]}.json'))
        if (
            proof["probe"] != state["next"]
            or proof["tensors"] != state["tensors"]
            or proof["state"] != state["identity"]
        ):
            raise ValueError("missing restore evidence")
        if job.startswith("science"):
            verify_scope(rec, plan["scope"])
            validate(rec)
        else:
            if rec["binding"] != rec["report"]["binding"]:
                raise ValueError("wrong binding result")
            check_scope(rec["report"])
            verify_margins(rec["report"], rec["margins"])
        records.append(rec)
    return p, state, *records


def check_pair(x, y):
    if x["job"] != "control" or y["job"] != "paired" or x["run"] == y["run"]:
        raise ValueError("expected two ordered distinct successors")
    if x["start"] == y["start"] and x["start"] == BASE and x["tensors"] != y["tensors"]:
        raise ValueError("different model or optimizer")
    for key in (
        "revision",
        "parent",
        "exposure",
        "scripts",
        "window",
        "science",
        "binding",
        "preparation",
    ):
        if x[key] != y[key]:
            raise ValueError("changed paired factor " + key)


def science_pair(a, b):
    for k in ("panel", "documents_id", "protocol", "settings", "tier"):
        if a[k] != b[k]:
            raise ValueError("different science panels")
    if (a["rehearsal"] or {}).get("inputs") != (b["rehearsal"] or {}).get("inputs"):
        raise ValueError("different recurrent observations")
    for k in ("tokenizer", "data", "config", "evaluator", "stage"):
        if a["binding"][k] != b["binding"][k]:
            raise ValueError("different science provenance")
    samples = defaultdict(list)
    for u, v in zip(a["roots"], b["roots"], strict=True):
        if u["scenario"] != v["scenario"] or u["requests"] != v["requests"]:
            raise ValueError("unpaired presentation")
        left, right = [root_scores(r["family"], r["rows"]) for r in (u, v)]
        for key, value in left.items():
            samples[key].append(int(right[key]) - int(value))
    primary = {
        k: dict(intervals(x, k), gains=x.count(1), losses=x.count(-1), ties=x.count(0))
        for k, x in samples.items()
    }
    language = {}
    for name, stats in a["summary"]["language"].items():
        diffs = [
            (v["nll"] - u["nll"]) / u["bytes"] / math.log(2)
            for u, v in zip(a["documents"], b["documents"], strict=True)
            if name == "pooled" or u["domain"] == name
        ]
        language[name] = dict(
            relative=b["summary"]["language"][name]["bpb"] / stats["bpb"] - 1,
            worse=sum(x > 0 for x in diffs),
            group_mean=intervals(diffs, name),
        )
    return dict(primary=primary, language=language)


def numeric(rows):
    result = defaultdict(Counter)
    for r in rows:
        for o in r["rows"]:
            metric = o["numeric"]
            if not metric or (
                o["condition"] not in ("verified", "swapped") and r["family"] != "copy"
            ):
                continue
            scope = r["family"] if r["family"] in ("echo", "copy") else "visible"
            for issue in (metric["polarity"], "digits" + str(metric["width"]), "all"):
                result[f'{scope}/{o["condition"]}/{issue}'].update(
                    n=1,
                    exact=int(o["exact"]),
                    called=int(o["called"]),
                    terminated=int(o["stopped"]),
                    right_width=int(metric["length"]),
                    right_sign=int(metric["sign"]),
                    digits=len(metric["places"]),
                    positions=sum(metric["places"]),
                )
    return result


def direction(rows):
    """Require support on both questions. Changing programs alone does not qualify."""
    res = Counter()
    for r in rows:
        obs = {o["index"]: o for o in r["observations"] if o["condition"] == "marker"}
        if set(obs) != {1, 3, 5, 7}:
            raise ValueError("missing display contrast")
        for name, pairs in (("query", ((1, 3), (5, 7))), ("display", ((1, 5), (3, 7)))):
            for a, b in pairs:
                res[name + "_pairs"] += 1
                res[name + "_both"] += obs[a]["robust"] and obs[b]["robust"]
                res[name + "_same_tape"] += obs[a]["tape"] == obs[b]["tape"]
                res[name + "_same_output"] += obs[a]["output"] == obs[b]["output"]
        res["clean_but_inconsistent"] += (
            r["scores"]["direct"]["clean"] == 4
            and not r["scores"]["marker"]["all_four_supported"]
        )
    return res


def paired_rows(a, b, name):
    return {
        f"{mode}/{key}": paired_change(
            [r["scores"][mode] for r in a], [r["scores"][mode] for r in b], name, mode, key
        )[1]
        for mode, keys in (
            (
                "marker",
                ("all_four_supported", "forward_supported", "reverse_supported", "supported"),
            ),
            (
                "autonomous",
                ("all_four_supported", "all_four_supported_exact", "calls", "supported_exact"),
            ),
            ("direct", ("clean", "calls")),
            ("verified", ("exact",)),
        )
        for key in keys
    }


def binding_summary(reports, cfg, tok, engine, guard, *, arms=ARMS):
    replay = {
        arm: replay_presentations(cfg, tok, engine, report, guard=guard)
        for arm, report in zip(arms, reports, strict=True)
    }
    out = {}
    for j, name in enumerate(CONDITIONS):
        a, b = [rec["records"][j :: len(CONDITIONS)] for rec in reports]
        cell = dict(paired_changes=paired_rows(a, b, name))
        for arm, rows in zip(arms, (a, b), strict=True):
            totals = {
                mode: Counter() for mode in ("marker", "autonomous", "verified", "direct")
            }
            for r in rows:
                for mode, t in totals.items():
                    t.update(r["scores"][mode])
            m = totals["marker"]
            totals["order"] = dict(
                direction(rows),
                worse=min(m["forward_supported"], m["reverse_supported"]) / 128,
                balanced=m["supported"] / 256,
                vs_fixed=m["supported"] - 128 if name != "distractor" else None,
            )
            totals["execution"] = replay[arm][name]
            for mode in ("autonomous", "direct"):
                totals[mode]["mean_margin"] /= 64
            cell[arm] = totals
        out[name] = cell
    return out


def tests(bound, science, language):
    fam = bound["familiar"]
    a, b = fam["control"], fam["paired"]
    root = fam["paired_changes"]["marker/all_four_supported"]
    joint = fam["paired_changes"]["autonomous/supported_exact"]
    checks = dict(
        gain_eight=b["marker"]["all_four_supported"] - a["marker"]["all_four_supported"] >= 8,
        positive_lower=root["interval"][0] > 0,
        reverse_gain=b["marker"]["reverse_supported"] > a["marker"]["reverse_supported"],
        forward_retention=b["marker"]["forward_supported"] >= a["marker"]["forward_supported"],
        autonomous_gain=b["autonomous"]["supported_exact"] - a["autonomous"]["supported_exact"]
        >= 4,
        gains_three_roots=joint["improved"] >= 3,
        required_calls=b["autonomous"]["calls"] >= a["autonomous"]["calls"],
        clean_direct=b["direct"]["clean"] >= a["direct"]["clean"],
        false_calls=b["direct"]["calls"] <= a["direct"]["calls"],
    )
    for name in ("names", "range"):
        checks["transfer_" + name] = (
            bound[name]["paired"]["marker"]["all_four_supported"]
            > bound[name]["control"]["marker"]["all_four_supported"]
        )
    for key in ("copy", "echo", "substitution"):
        checks[key] = (
            science["paired"]["primary"][key]["hits"]
            >= science["control"]["primary"][key]["hits"]
        )
    for name in ARMS:
        checks[name + "_foundation"] = science[name]["gates"]["passed"]
    for source in ("control", "parent"):
        for key in ("python", "pooled"):
            checks[source + "_" + key] = (
                language[source + "_to_paired"]["language"][key]["relative"] <= 0.02
            )
    return checks


def analyze(cfg, prod, parent, freeze, tok, engine, guard):
    source = stored_review(prod, SCIENCE)
    left, right = [credentials(arm, cfg, prod, parent, freeze) for arm in ARMS]
    check_pair(left[0], right[0])
    science = {}
    train = {}
    for arm, (plan, state, review, diagnostic) in zip(ARMS, (left, right), strict=True):
        guard()
        training_data = training(arm)
        training_data["displacement"] = displacement(
            run_path() / "pins" / "foundation-band",
            directory() / arm / "pins" / "endpoint",
            guard,
        )
        train[arm] = training_data
        s = review["summary"]
        science[arm] = dict(
            assessment=review["identity"],
            snapshot=state["identity"],
            run=plan["run"],
            binding=diagnostic["report"]["identity"],
            margins=addresses(diagnostic["margins"]),
            language=s["language"],
            primary=s["primary"],
            autonomous=s["by_condition"]["all/autonomous"],
            joint=sum(r["joint"] and r["robust"] for x in review["roots"] for r in x["rows"]),
            gates=gates(review, 0),
            competency=s["competency"],
            numerical=numeric(review["roots"]),
            discrimination=s["discrimination"],
        )
    differences = dict(
        control_to_paired=science_pair(left[2], right[2]),
        parent_to_control=science_pair(source, left[2]),
        parent_to_paired=science_pair(source, right[2]),
    )
    bound = binding_summary([left[3]["report"], right[3]["report"]], cfg, tok, engine, guard)
    criteria = tests(bound, science, differences)
    return dict(
        training=train,
        science=science,
        changes=differences,
        binding=bound,
        criteria=criteria,
        registered_pass=all(criteria.values()),
    )
