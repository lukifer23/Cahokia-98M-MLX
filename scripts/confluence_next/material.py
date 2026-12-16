"""Seal and later recheck the exact matched correction, including accepted examples."""

from collections import Counter, defaultdict
from itertools import combinations

from cahokia.iii.batch import arithmetic, check_period
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, panel
from cahokia.iii.schedule import Cursor
from scripts.confluence import practice, release
from scripts.confluence_analysis import retention
from scripts.confluence_analysis.material import Distribution
from scripts.iii_pair import window
from scripts.iii_probe.data import edge
from scripts.iii_refine import study, panels
from scripts.iii_select.material import variants
from . import identifiers, rehearsal, visible


def reservations(cfg, tok, engine, arithmetic_audit, diagnostic, guard):
    blocked = {tuple(v) for v in release.evidence("seal")["blocked"]}
    blocked.update(tuple(v) for v in arithmetic_audit["crossed"]["edges"])
    excluded = set()

    def reserve(e):
        excluded.add(fingerprint(e.text))
        blocked.update(edge(a, b) for _, a, b in arithmetic(e))

    for split in ("development", "transfer"):
        plans = panel(cfg, tok, engine, Review(split=split))
        if split == "development":
            meta, texts = retention.material(plans)
            if meta != diagnostic["material"]:
                raise ValueError("changed retention panel")
            excluded.update(texts)
        for root in plans:
            for e in root.events:
                reserve(e)
            if root.index % 32 == 0:
                guard()
    for g in study.prior()["fit-seal"]["material"]["specs"]:
        if g["split"] not in ("fresh", "short", "validation"):
            continue
        for k in ("values", "extra", "wide"):
            values = g.get(k)
            if values:
                blocked.update(edge(a, b) for a, b in combinations(values, 2))
        for mode in (
            ("base", "direct", "names", "same")
            if g["split"] == "fresh"
            else ("base", "direct")
        ):
            for row in variants(g, mode):
                reserve(row.event)
        guard()
    fresh = study.result("fit-grammar")["groups"]
    for form in ("ordinary", "deducted", "away", "equal", "repeat"):
        for row in panels.cases(fresh, 3, form):
            reserve(row.event)
        guard()
    return blocked, excluded


class EventAudit:
    def __init__(self):
        self.distribution = Distribution()
        self.visible = visible.Coverage()
        self.identifiers = identifiers.Coverage()
        self.period = Counter()
        self.totals = Counter()
        self.annotations = Counter()
        self.exposures = []
        self.layouts = defaultdict(set)

    def add(self, batch, tok, engine, blocked, forbidden, *, expected=None):
        if len(self.exposures) >= 256:
            raise ValueError("event window exceeded")
        self.annotations.update(practice.audit_batch(batch, tok, forbidden))
        self.distribution.add(tok, engine, batch, expected=expected)
        observed = batch.exposure()
        self.exposures.append(fingerprint(dict(observed)))
        self.period.update(observed)
        self.totals.update(observed)
        if not len(self.exposures) % 16:
            check_period(0, self.period)
            self.period.clear()
        actions = []
        for ex in batch.examples:
            e = ex.event
            self.identifiers.add(tok, e)
            if not practice.safe(e, blocked):
                raise ValueError("reserved arithmetic in accepted material")
            if e.family == "visible":
                self.visible.add(e, batch.depth)
            if e.family == "action":
                actions.append(e)
                if e.required:
                    self.layouts[e.root].add(e.member)
        if (
            len(actions) != 4
            or len({(e.root, e.clock) for e in actions}) != 1
            or sum(e.required for e in actions) != 2
        ):
            raise ValueError("missing paired named examples")

    def finish(self):
        report = self.distribution.report()
        routes = {k: v for k, v in report["cells"].items() if k.startswith("routes/")}
        if (
            self.period
            or report["batches"] != 256
            or self.totals["rows"] != 4096
            or Counter(map(len, self.layouts.values())) != {6: 64, 2: 64}
        ):
            raise ValueError("incomplete accepted curriculum")
        if routes != {
            "routes/copy": {"direct": 512},
            "routes/echo": {"supplied": 640},
            "routes/binding": {"direct": 512},
            "routes/action": {"direct": 512, "required": 512},
            "routes/records": {"direct": 96, "required": 96},
            "routes/conditional": {"direct": 320},
            "routes/edit": {"required": 128},
            "routes/visible": {"required": 512},
            "routes/register": {"required": 64},
            "routes/time": {"direct": 64},
            "routes/contrast": {"direct": 128},
        }:
            raise ValueError("incorrect training balance")
        charts = report["tables"]
        if (
            any(
                not charts["name_role"][name].get(key)
                for name in charts["name_role"]
                for key in ("lhs", "rhs")
            )
            or set(charts["family_direction"]["action"])
            != {"forward", "reverse", "same"}
            or set(charts["operation_sign/action"]) != {"2", "3"}
            or not all(
                charts["clock_route"][str(clock)][k] > 0
                for clock in range(4)
                for k in ("direct", "required", "supplied")
            )
            or self.totals["calls"] != 1312
            or self.totals["routing"] != 3456
        ):
            raise ValueError("missing supervised contrast")
        return dict(
            distribution=report,
            training=dict(self.totals),
            events=self.exposures,
            visible=self.visible.verify(),
            identifiers=self.identifiers.report(),
            stats=dict(self.annotations),
        )


def build(cfg, source, corpus, engine, arithmetic_audit, diagnostic, guard):
    tok = corpus.tokenizer
    prior = release.evidence("seal")
    schedule = window.trial()
    blocked, forbidden = reservations(
        cfg, tok, engine, arithmetic_audit, diagnostic, guard
    )
    audit = EventAudit()
    cursor = Cursor(**source.state["progress"]["cursor"])
    work = []
    natural = []
    for n, r in enumerate(schedule["order"]):
        if not n % 16:
            guard()
        stream, index, d = cursor.next(cfg)
        if (stream, index, d) != (r["stream"], r["index"], r["depth"]):
            raise ValueError("different control order")
        if stream == "event":
            batch = rehearsal.examples(cfg, tok, engine, index, blocked, forbidden)
            if batch.depth != d:
                raise ValueError("changed recurrent depth")
            audit.add(batch, tok, engine, blocked, forbidden)
            key = batch.identity
        else:
            key = fingerprint([d, *corpus.batch(cursor.text_steps * 4096, 4096, 1024)])
            if key != r["work"][0] or key != prior["work"][n]:
                raise ValueError("natural training schedule divergence")
            natural.append(key)
        work.append(key)
        cursor = cursor.applied(cfg)
    if (
        len(natural) != 2816
        or fingerprint(natural) != schedule["natural"]
        or schedule["natural"] != prior["natural"]
        or (cursor.text_steps, cursor.event_steps, cursor.stage) != (25879, 2352, 0)
    ):
        raise ValueError("incorrect matched exposure")
    return dict(
        **audit.finish(),
        work=work,
        natural=schedule["natural"],
        control_rate=prior["control_rate"],
        blocked=sorted(blocked),
        forbidden=sorted(forbidden),
        version=rehearsal.VERSION,
        visible_version=visible.VERSION,
    )
