"""First native, unrestricted measurements on the prospective development prefix."""

from collections import Counter, defaultdict

from cahokia.iii.admission import item
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.protocol import TOKENS, intervals
from cahokia.iii.scoring import grade
from scripts.iii_pair.window import directory, outcome, decision
from .curriculum import prepare, VERSION
from .routing import FIVE

COUNTS = dict(choice=120, visible=96, order=120)


def scope():
    receipt = outcome("audit")
    plan = decision(receipt["ledger"])
    if plan["scope"]["policy"] != VERSION:
        raise ValueError("unknown practice corpus")
    return dict(
        audit=receipt["result"],
        depth=2,
        roots=COUNTS,
        policy=VERSION,
        presentations=8 * COUNTS["choice"] + 12 * (COUNTS["order"] + COUNTS["visible"]),
    )


def measure_dev(model, tok, engine, binding, expected, guard):
    from cahokia.iii.inference import intervention

    if expected != scope():
        raise ValueError("development prefix changed")
    sample = []

    def collect(family, i, rows):
        if i < COUNTS[family]:
            sample.append((family, rows))

    signed = check(
        read_json(item(directory() / "evidence", expected["audit"])), expected["audit"]
    )
    if prepare(model.config, tok, engine, guard, collect=collect) != signed["candidate"]:
        raise ValueError("prospective admission changed")
    results = []
    counts = defaultdict(Counter)
    pairs = []
    for family, rows in sample:
        observations = []
        actions = []
        for row in rows:
            guard()
            e = row.event
            if family == "choice":
                split = "cue" if FIVE.search(e.text) else "paraphrase"
            elif family == "visible":
                split = "width" + str(len(e.answer.lstrip("-")))
            else:
                split = "steps" + str(len(e.program))
            for mode in (
                ("autonomous", "marker", "verified") if e.required else ("autonomous",)
            ):
                obs = grade(
                    e,
                    intervention(
                        model, tok, engine, e, mode, depth=2, limit=TOKENS, guard=guard
                    ),
                    engine,
                )
                observations.append(obs)
                if mode == "autonomous":
                    actions.append(obs["called"])
                for condition in ("all", split):
                    counts[f"{family}/{condition}/{mode}"].update(
                        n=1,
                        required=int(e.required),
                        calls=int(obs["called"] and e.required),
                        false=int(obs["called"] and not e.required),
                        clean=int(obs["clean"]),
                        exact=int(obs["exact"]),
                        supported=int(obs["robust"]),
                        joint=int(obs["robust"] and obs["joint"]),
                    )
        if family == "choice":
            if [ex.event.required for ex in rows] != [False, True, False, True]:
                raise ValueError("lost semantic reversal")
            pairs.append(sum(not actions[i] and actions[i + 1] for i in (0, 2)))
        results.append(dict(root=rows[0].event.root, family=family, rows=observations))
    if (
        sum(len(x["rows"]) for x in results) != expected["presentations"]
        or len(pairs) != COUNTS["choice"]
    ):
        raise ValueError("incomplete baseline")
    return sign(
        dict(
            binding=binding,
            scope=expected,
            records=results,
            counts=counts,
            choices=dict(
                all_four=pairs.count(2),
                pairs=sum(pairs),
                bootstrap=intervals([n / 2 for n in pairs], VERSION),
            ),
        )
    )
