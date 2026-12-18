"""Independent joins on retained read-only probes. No fitted weights or generation."""

from collections import Counter, defaultdict
from math import isclose, log

from cahokia.iii.protocol import intervals
from cahokia.iii.scoring import language_summary
from scripts import iii_deliberation_mechanism as mechanism
from scripts import iii_deliberation_objectives as objectives
from scripts import iii_deliberation_report as report
from scripts.binding import analysis
from scripts.confluence_analysis import completion, retention, supplement
from scripts.deliberation import custody as c, release


def docs(reference, other):
    """An equal weight for each document, regardless of the number of tokens or bytes."""
    delta = defaultdict(list)
    seen = set()
    for a, b in zip(reference, other, strict=True):
        if (
            any(a[k] != b[k] for k in ("group", "document", "bytes", "labels", "domain"))
            or (a["domain"], a["group"]) in seen
        ):
            raise ValueError("unmatched document or lengths")
        seen.add((a["domain"], a["group"]))
        for k in ("pooled", a["domain"]):
            delta[k].append((b["nll"] - a["nll"]) / a["bytes"] / log(2))
    return {
        k: dict(
            **intervals(v, ["deliberation-document", k]),
            better=sum(i < 0 for i in v),
            worse=sum(i > 0 for i in v),
            ties=v.count(0),
        )
        for k, v in delta.items()
    }


def language(probe, record):
    out = {}
    for depth, m in probe["language"].items():
        native = record["documents"]
        data = m["documents"]
        groups = docs(native, data)
        paired = retention.document_changes(native, data, identical=depth == "2")
        if any(m[k] != v for k, v in paired.items()) or m["language"] != language_summary(data):
            raise ValueError("different depth comparison")
        out[depth] = dict(seconds=m["seconds"], domains=m["language"], versus_native=groups)
    return out


def practical(probe, expected):
    cuts = probe["continuations"]
    out = completion.summarize(cuts["rows"], expected)
    if out != cuts["summary"]:
        raise ValueError("different continuation counts")
    x = probe["practical"]
    first = Counter()
    for doc in cuts["rows"]:
        for domain in (doc["domain"], "pooled"):
            first[domain] += doc["cuts"][0]["score"]["controls"]
    repetition = {
        k: report.fields(v, "n controls turn triple_1 triple_2 triple_3 triple_4")
        for k, v in x["repetition"].items()
    }
    for domain, hits in first.items():
        if hits != repetition[domain + "/generated"]["controls"]:
            raise ValueError("mismatched first-cut tokens")
    return dict(
        cuts=out,
        repetition=repetition,
        syntax=report.fields(x["syntax"], "documents reference substituted retained"),
    )


def routes(probe, record):
    # The reported probability and margin are measured before any call.
    replay = probe["routing"]["observations"]
    x = retention.summary(replay)
    if any(probe["routing"][k] != v for k, v in x.items()):
        raise ValueError("mismatched perturbations")
    source = {r["scenario"]: r for r in record["roots"] if r["family"] in retention.FAMILIES}
    for root in replay:
        native = source.pop(root["scenario"])
        rows = {r["member"]: r for r in native["rows"] if r["condition"] == "autonomous"}
        for m in root["members"]:
            obs = m["out"]["original"]
            actual = rows.pop(m["member"])
            if (actual["called"], actual["margin"], actual["required"]) != (
                obs["call"],
                obs["margin"],
                m["required"],
            ):
                raise ValueError("unmatched routing response")
        if rows:
            raise ValueError("missing original route")
    if source:
        raise ValueError("missing routing roots")
    return x


def arm(probe, record, ref, expected):
    analysis.check_probe(probe, ref)
    roles = {
        k: report.fields(v, "groups calls joint marker forward reverse")
        for k, v in probe["roles"]["summary"].items()
    }
    role_depth = {k: report.fields(v, "groups n calls joint") for k, v in probe["depth"].items()}
    return dict(
        checkpoint=probe["source"]["checkpoint"],
        review=probe["source"]["review"],
        language=language(probe, record),
        practical=practical(probe, expected),
        routing=routes(probe, record),
        depth=mechanism.depth(probe, record),
        role_depth=role_depth,
        role_change=probe["depth_effects"],
        roles=roles,
        clock=probe["clock"],
        verified=probe["numerical"],
        display=mechanism.reversal(record, ref, probe),
        programs=probe["programs"]["summary"],
        paths=mechanism.program_paths(probe, record),
    )


def paired_depth(left, right):
    """Join the exact prompt identities, retaining all routing and termination errors."""
    pairs = defaultdict(Counter)
    for a, b in zip(left["cases"]["rows"], right["cases"]["rows"], strict=True):
        if any(a[k] != b[k] for k in ("key", "root", "family", "depth", "required")):
            raise ValueError("different depth cases")
        for key in ("all", a["family"], "required" if a["required"] else "direct"):
            p = pairs[key + "/" + str(a["depth"])]
            p.update(
                n=1,
                before=int(a["success"]),
                after=int(b["success"]),
                gains=int(b["success"] and not a["success"]),
                losses=int(a["success"] and not b["success"]),
                new_calls=int(b["call"] and not a["call"]),
                dropped_calls=int(a["call"] and not b["call"]),
            )
    return dict(pairs)


def collect(x, d, dev):
    p = [release.evidence(x.history.done["probe-" + k])["data"] for k in objectives.ARMS]
    old, new = p
    check = release.ticket(x.history.done["probe-control"])["evaluation"]["completion"]
    if check != release.ticket(x.history.done["probe-candidate"])["evaluation"]["completion"]:
        raise ValueError("unmatched completion set")
    old_record = c.binding.control_source(x.control).review
    end = {
        name: arm(probe, record, ref, check)
        for probe, record, ref, name in zip(
            p, (old_record, dev), (x.control.review_data, d), objectives.ARMS, strict=True
        )
    }
    result = dict(
        models=end,
        language={
            k: docs(old["language"][k]["documents"], new["language"][k]["documents"])
            for k in ("1", "2", "3")
        },
        completion=check,
        matched=paired_depth(*p),
        objectives=objectives.collect(x, p),
        contrasts=completion.paired(old["continuations"]["rows"], new["continuations"]["rows"]),
    )
    verify(result, dev["binding"]["checkpoint"])
    return result


def domains(items):
    if set(items) != report.DOMAINS | {"pooled"}:
        raise ValueError("unmatched language domains")
    for k, v in items.items():
        n = 168 if k == "pooled" else 24
        if (
            v["n"] != n
            or v["better"] + v["worse"] + v["ties"] != n
            or not v["interval"][0] <= v["delta"] <= v["interval"][1]
        ):
            raise ValueError("inconsistent paired language estimate")


def verify_practical(p, check):
    summary = p["cuts"]
    completion.verify(summary, check)
    for d, v in summary.items():
        for sample in ("generated", "reference"):
            r = p["repetition"][d + "/" + sample]
            if (
                r["n"] != v["groups"]
                or not 0 <= r["turn"] <= r["controls"] <= r["n"]
                or any(not 0 <= r[f"triple_{n}"] <= r["n"] for n in (1, 2, 3, 4))
            ):
                raise ValueError("mismatched repetition support")
    s = p["syntax"]
    if s["documents"] != summary["python"]["groups"] or not max(
        0, s["reference"] + s["substituted"] - s["documents"]
    ) <= s["retained"] <= min(s["reference"], s["substituted"]):
        raise ValueError("wrong syntax denominator")


def verify(result, checkpoint):
    models = result["models"]
    objectives.verify(result["objectives"])
    for arm, expected in (("control", c.binding.CONTROL), ("candidate", checkpoint)):
        data = models[arm]
        if (
            data["checkpoint"] != expected
            or data["verified"]["all"]["n"] != 896
            or data["programs"]["all/marker"]["counts"]["n"] != 1408
        ):
            raise ValueError("wrong diagnostic source")
        verify_practical(data["practical"], result["completion"])
        mechanism.verify_paths(data["paths"], data["programs"])
        for key, n in supplement.SIZES.items():
            cell = data["roles"][key]
            if (
                not 0 <= cell["joint"] <= cell["calls"] <= cell["marker"]["counts"]["n"] == n
                or cell["groups"] != 32
            ):
                raise ValueError("unmatched operand query groups")
        for d in ("1", "2", "3"):
            item = data["language"][d]
            domains(item["versus_native"])
            if not item["seconds"] > 0 or item["domains"]["pooled"]["groups"] != 168:
                raise ValueError("unmatched language timing")
            for k, v in item["domains"].items():
                if (
                    not v["groups"] == (168 if k == "pooled" else 24)
                    or not isclose(v["bpb"], v["nll"] / v["bytes"] / log(2))
                    or not 0 < v["bpb"] < float("inf")
                    or (d == "2" and item["versus_native"][k]["ties"] != v["groups"])
                ):
                    raise ValueError("incorrect language measurement")
        for p in ("features", "1", "2"):
            for key in ("boundary", "above", "missing"):
                u = data["clock"][p][key]
                if (
                    u["n"] != 64
                    or not 0 <= u["aliased"] <= 64
                    or not 0 <= u["minimum"] <= u["median"] <= u["maximum"]
                ):
                    raise ValueError("unmatched time vectors")
        for n in ("sum", "difference"):
            for view in ("original", "swapped"):
                a = data["display"]["attribution"][n + "/" + view]
                if a["n"] != 64 or a["raw"] + a["repaired"] - a["harmed"] != a["selected"]:
                    raise ValueError("incorrect role changes")
    for d in ("1", "2", "3"):
        domains(result["language"][d])
    for k, t in result["matched"].items():
        a, b = (models[j]["depth"]["measured"][k] for j in ("control", "candidate"))
        if not (
            t["n"] == a["n"] == b["n"]
            and t["before"] == a["success"]
            and t["after"] == b["success"]
            and t["gains"] - t["losses"] == t["after"] - t["before"]
            and t["new_calls"] - t["dropped_calls"] == b["calls"] - a["calls"]
        ):
            raise ValueError("unmatched depth observations")
    if models["control"]["clock"]["features"] != models["candidate"]["clock"]["features"] or any(
        models["control"]["practical"]["repetition"][d + "/reference"]
        != models["candidate"]["practical"]["repetition"][d + "/reference"]
        for d in report.DOMAINS | {"pooled"}
    ):
        raise ValueError("different fixed inputs")
