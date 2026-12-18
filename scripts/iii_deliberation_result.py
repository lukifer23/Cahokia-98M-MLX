"""Reconcile the successor ledger, paired native decisions and strict research decision."""

from datetime import datetime
from math import isclose

from cahokia.campaign import iii_available, iii_budget
from cahokia.iii.accounting import budget
from cahokia.iii.artifacts import check, sign
from cahokia.iii.config import fingerprint
from scripts import iii_deliberation_report as core
from scripts.iii_deliberation_review import clean_numeric
from scripts import iii_deliberation_diagnostics as diagnostic
from scripts import iii_deliberation_panel as panel
from scripts.deliberation import custody as c, judgement, release, spec

NAME = "deliberation-result-v1"


def account(rows, x):
    post = []
    prefix = {}
    items = []
    for row in rows:
        i = row["id"]
        if i <= c.TAIL:
            continue
        p = release.ticket(i)
        if (
            p["prior"] != prefix
            or p["budget"] != budget([r for r in rows if r["id"] < i])
            or row["outcome"] != "completed"
        ):
            raise ValueError("missing receipt, changed prior, or charge needs reconciliation")
        prefix[str(i)] = x.history.chain[str(i)]
        if p["job"] in release.POST:
            post.append(core.closed(rows, i))
        items.append(
            dict(
                ledger=core.fields(row, "id phase start_utc finish_utc seconds outcome"),
                prior=fingerprint(p["prior"]),
                approval=p["identity"],
                result=prefix[str(i)],
            )
        )
    return dict(post=post, items=items, after=budget(rows))


def gather(rows, w, x):
    i = x.history.done["verify"]
    signed = release.evidence(i)["data"]
    review = core.public("review")
    training = core.public("training")
    primary = training["proof"]
    if (
        not signed["complete"]
        or i != rows[-1]["id"]
        or signed["manifest"] != fingerprint(x.prepared)
        or signed["order"] != training["work"]
        or signed["checkpoint"] != primary["checkpoint"]
        or signed["chain"] != primary["continuity"]
    ):
        raise ValueError("unverified checkpoint or training order")
    d, dev, held = judgement.records(x)
    observed = judgement.compare(x, d, dev, held)
    if c.wire(observed) != signed["decision"]:
        raise ValueError("decision does not replay")
    record = dict(
        version=NAME,
        window=w["identity"],
        run=training["run"],
        checkpoint=primary["checkpoint"],
        training=training["identity"],
        native=review["identity"],
        work=signed["order"],
        material=signed["manifest"],
        ledger=account(rows, x),
        complete=signed["complete"],
        eligible=signed["eligible"],
        decision=core.fields(
            observed, "outcome draws standard transfer parent records states display arithmetic"
        ),
        transition=core.fields(observed["transition"], "standard transfer display"),
        diagnostics=diagnostic.collect(x, d, dev),
        research=panel.collect(x, signed["independent"]),
    )
    return sign(c.wire(record))


def money(data, train, native):
    before = core.prior()["budget"]
    ledger = data["ledger"]
    after = ledger["after"]
    post = ledger["post"]
    prior = {}
    tickets = [core.public(k)["attempt"] for k in ("preparation", "baseline", "migration")]
    tickets.extend(train["attempts"])
    tickets.extend(post)
    if (
        [a["job"] for a in post] != list(release.POST)
        or post[0] != native["attempt"]
        or len({a["approval"] for a in tickets}) != len(tickets)
    ):
        raise ValueError("duplicated or incomplete tickets")
    rows = []
    prev = before["digest"]
    available = dict(before)
    for i, (a, m) in enumerate(zip(tickets, ledger["items"], strict=True), c.TAIL + 1):
        name = a["job"]
        row = m["ledger"]
        core.verify_attempt(a, name, i)
        if (
            row["id"] != i
            or a["seconds"] > iii_available(row["phase"], available)
            or a["seconds"] + a["reserve"] > available["remaining_seconds"]
            or row["phase"] != release.JOBS[name].phase
            or row["outcome"] != "completed"
            or (row["start_utc"], row["finish_utc"], row["seconds"])
            != (a["start"], a["finish"], a["charged"])
            or m["prior"] != fingerprint(prior)
            or a["before"] != prev
            or m["approval"] != a["approval"]
            or m["result"] != a["result"]
        ):
            raise ValueError("ledger or decision chain changed")
        release.clock(
            rows, datetime.fromisoformat(row["start_utc"]).timestamp(), a["seconds"], a["reserve"]
        )
        prior[str(i)] = m["result"]
        prev = a["after"]
        rows.append(row)
        used = iii_budget(rows)
        for pool in ("", "broad_", "other_", "data_"):
            key = pool + "remaining_seconds"
            available[key] = before[key] - used[(pool or "ledger_") + "seconds"]
    cost = iii_budget(rows)
    end = datetime.fromisoformat(rows[-1]["finish_utc"]).timestamp()
    clock = release.clock(rows, end)
    if (
        prev != after["digest"]
        or after["tail"] != rows[-1]["id"]
        or min(clock["left"], clock["elapsed_left"]) < 0
        or not isclose(clock["spent"], cost["ledger_seconds"])
    ):
        raise ValueError("inconsistent expense or release limit")
    for key in ("ledger", "broad", "other", "data"):
        k = key + "_seconds"
        rem = "remaining_seconds" if key == "ledger" else key + "_remaining_seconds"
        if not isclose(before[k] + cost[k], after[k], rel_tol=0, abs_tol=1e-6) or not isclose(
            before[rem] - cost[k], after[rem], rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError("changed campaign budget")
    return dict(
        active=clock["spent"],
        elapsed=end - spec.RECEIVED,
        training=train["charged"],
        post=sum(a["charged"] for a in post),
        remaining=clock["left"],
        elapsed_left=clock["elapsed_left"],
        peak=max(a["memory"]["peak"] for a in tickets),
    )


def decision(actual, base, native, probe):
    """Rebuild published thresholds from the counts, keeping challenge failures distinct."""
    dev, held = (native["panels"][k]["candidate"] for k in ("standard", "transfer"))
    control = base["panels"]["standard"]["control"]
    pair = native["comparisons"]["standard"]["control"]["pairs"]
    n = dev["counts"]
    r = native["records"]
    fam = dev["families"]
    foreign = held["families"]
    arithmetic = native["arithmetic"]["counts"]
    rates = [arithmetic[f"autonomous/width/{i}"] for i in (5, 6)]
    if [r["n"] for r in rates] != [128, 272]:
        raise ValueError("changed long arithmetic denominator")
    five, six = [r["supported_exact"] for r in rates]
    roles = probe["models"]["candidate"]["roles"]
    time = native["patterns"]["time"]
    state = native["state"]["development"]
    focus = native["focus"]
    old = native["previous"]
    display = native["display_and_clock"]["display"]
    primary = {k: v["roots"]["interval"][0] > 0 for k, v in pair.items()}
    recovery = dict(
        numeric_direct=clean_numeric(dev) >= 651,
        current=fam["records"]["joint"] >= 90,
        zero_false=n["false"] == 0,
        zero_transfer_false=held["counts"]["false"] == 0,
        sums=display["sum"]["both"] >= 32,
        differences=display["difference"]["both"] >= 54,
    )
    preserved = dict(
        transfer_numeric=clean_numeric(held) >= 538,
        transfer_joint=held["counts"]["joint"] >= 870,
        joint=n["joint"] >= 816,
        register=fam["register"]["joint"] >= 252,
        edit=fam["edit"]["joint"] >= 252,
        transfer_register=foreign["register"]["joint"] >= 252,
        transfer_edit=foreign["edit"]["joint"] >= 252,
        crossed=arithmetic["autonomous/all"]["supported_exact"] >= 888,
        long=five + six >= 396,
        verified=dev["verified"]["exact"] >= 1470,
    )
    original = {k: native[k]["passed"] for k in ("foundation", "elementary", "companion")}
    targets = dict(
        clean=n["clean"] >= 700,
        false_calls=n["false"] == 0,
        computations=n["joint"] >= 600,
        records=fam["records"]["joint"] >= 60,
        edits=fam["edit"]["joint"] >= 230,
        three_digits=native["companion"]["verified_long"] == 264,
        long_results=five + six >= 300,
    )
    for k in ("pooled", "python"):
        ratio = dev["language"][k]["bpb"] / control["language"][k]["bpb"] - 1
        if ratio != actual["standard"]["language"][k]["pooled_relative"]:
            raise ValueError("unmatched language comparison")
        preserved[k] = ratio <= 0.01
        targets[k] = old["corrected"]["language"][k]["pooled_relative"] <= 0.02
    evidence = dict(
        clean=old["elementary"]["rates"]["direct/clean"]["interval"][0] > 0,
        records=r["computations"]["interval"][0] > 0,
    )
    safeguards = dict(
        changed=r["changed"]["after"] >= 32,
        other=r["other"]["after"] >= 32,
        both=r["both"]["after"] >= 24,
        history=state["original_changed"] + state["original_other"] >= 64,
        current_sum=r["sum_joint"]["after"] >= 20,
        current_difference=r["difference_joint"]["after"] >= 20,
        repeats=focus["same3"]["counts"]["joint"] >= 150,
        distinct_equal=roles["equal"]["joint"] >= 96,
        invariant=fam["invariance"]["joint"] >= 144
        and native["patterns"]["invariance"]["identical"] >= 48,
        ordinary=focus["base3"]["counts"]["pairs"] >= 2100,
        renamed=focus["names3"]["counts"]["pairs"] >= 1600,
        five=five >= 80,
        six=six >= 180,
        register=fam["register"]["joint"] >= 32,
        transfer=held["counts"]["clean"] >= 680
        and held["counts"]["joint"] >= 540
        and held["counts"]["false"] == 0,
    )
    challenges = dict(
        transitions=time["all_present"] >= 8,
        missing=time["missing_correct"] >= 48,
        deducted=roles["deducted"]["joint"] >= 39,
        away=roles["away"]["joint"] >= 39,
    )
    matched = all(all(x.values()) for x in (original, targets, evidence))
    inherited = dict(
        original=original,
        targets=targets,
        paired=evidence,
        safeguards=safeguards,
        challenges=challenges,
        matched=matched,
        extended=matched and all(safeguards.values()),
        composition=False,
    )
    result = dict(
        historical=inherited,
        primary=primary,
        recovery=recovery,
        preserved=preserved,
        passed=inherited["extended"]
        and all(all(x.values()) for x in (primary, recovery, preserved)),
        composition=False,
    )
    if (
        result != actual["outcome"]
        or actual["draws"] != 2000
        or actual["records"]["computations"] != pair["current"]["roots"]
    ):
        raise ValueError("registered native decision differs from independent recount")
    return result["passed"]


def verify(record):
    z = check(record)
    training = core.public("training")
    native = core.public("review")
    baseline = core.public("baseline")
    if (
        z["version"] != NAME
        or z["window"] != core.WINDOW
        or not z["complete"]
        or z["run"] != training["run"]
        or z["checkpoint"] != training["proof"]["checkpoint"]
        or z["training"] != training["identity"]
        or z["native"] != native["identity"]
        or z["work"] != training["work"]
        or z["material"] != core.MATERIAL
    ):
        raise ValueError("unmatched closing evidence")
    money(z, training, native)
    for arm, source in (("control", baseline), ("candidate", native)):
        previous = source["panels"]["standard"][arm]
        model = z["diagnostics"]["models"][arm]
        origin = z["diagnostics"]["objectives"][arm]["origin"]
        if (
            model["checkpoint"] != previous["checkpoint"]
            or model["review"] != previous["identity"]
            or origin != (c.binding.PARENT if arm == "control" else training["origin"])
            or model["language"]["2"]["domains"] != previous["language"]
            or z["research"]["observed"][arm] != previous["checkpoint"]
        ):
            raise ValueError("different native and diagnostic endpoints")
    diagnostic.verify(z["diagnostics"], z["checkpoint"])
    panel.verify(z["research"])
    eligible = (
        decision(z["decision"], baseline, native, z["diagnostics"])
        and z["research"]["registered"]["passed"]
    )
    if z["eligible"] != eligible:
        raise ValueError("different successor outcome")
    return check(z, "f214f84dcc60817f19c377647e03811e5f23ffc37be0aec71418b1beeb5364a0")
