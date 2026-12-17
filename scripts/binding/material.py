"""Seal the realized intervention against every recorded work item from rows 446–448."""

from collections import Counter, defaultdict
import re

from cahokia.iii.batch import fields_for, operands, period
from cahokia.iii.config import CALL, TURN, fingerprint
from cahokia.iii.protocol import Review, scenario_plan
from cahokia.iii.state import verify_boundary
from scripts.confluence_analysis import audit
from scripts.confluence_next import identifiers
from scripts.retention import contrast, curriculum as old, material as original, runway
from . import curriculum as policy

START, END = 40783, 76369
NATURAL = "bed5c3dd112a41d6f8392684a66f67f1b15d3cab112c01bcbc14163372411b99"
ORDER = "c4c70c62282ba8475bdaaf5dd645eb412baec4760017660c929915e4eda9c8cb"


def locks(cfg, tok, engine, baseline, control, guard):
    """Reconstruct exclusions, including prior interventions, without opening protected data."""
    locked = original.exclusions(cfg, tok, engine, baseline.old, guard)
    if fingerprint(locked) != control.prepared["summary"]["reserved"]:
        raise ValueError("historical exclusion manifest mismatch")
    extra = []
    for k in range(64):
        if k % 8 == 0:
            guard()
        plan = scenario_plan(cfg, tok, engine, Review(), "records", k)
        extra.extend(fingerprint(contrast.reversed_display(e).text) for e in plan.events)
    if fingerprint(extra) != control.review_data["contrasts"]["swapped"]:
        raise ValueError("unverified counterfactual exclusions")
    return dict(locked, forbidden=sorted(set(locked["forbidden"]).union(extra)))


def record(e):
    """Reconstruct the world from the delivered text, without reading the generator's indices."""
    original.state_target(e)
    facts = [(k, int(v)) for k, v in original.REVISED.findall(e.text)]
    keys = [k for k, _ in facts[:-1]]
    if len(keys) not in (2, 3) or len(set(keys)) != len(keys) or facts[-1][0] not in keys:
        raise ValueError("unclear revision")
    first = dict(facts[:-1])
    current = dict(facts)
    changed = facts[-1][0]
    query = e.text.rsplit(". ", 1)[-1].split(" ", 1)[-1].rstrip(".")
    named = [k for k in query.split() if k in first]
    if e.required:
        code = 3 if " minus " in query else 2
        if query == "current sum":
            named = keys
        elif code == 2 and " plus " not in query:
            raise ValueError("unknown arithmetic")
        if len(named) != 2 or len(set(named)) != 2:
            raise ValueError("unbound operand")
        a, b = named
        value = current[a] + current[b] if code == 2 else current[a] - current[b]
        addresses = tuple(len(keys) if k == changed else keys.index(k) for k in named)
        if e.program != ((code, *addresses),) or str(value) != e.answer:
            raise ValueError("incorrect operation, current address or arithmetic answer")
        role = "irrelevant" if changed not in named else ("left" if a == changed else "right")
    else:
        (asked,) = named
        value = (first if query.startswith("original ") else current)[asked]
        if str(value) != e.answer:
            raise ValueError("incorrect recalled value")
        code, role = 0, "changed" if asked == changed else "other"
    return tuple(facts), query, code, role, tuple(named)


CONDITION = re.compile(
    r"If (\w+) is (positive|negative|below -?\d+|at least -?\d+) pick (\w+) else (\w+)\. "
    r"(\w+)=(-?\d+)\."
)


def branch(e):
    m = CONDITION.search(e.text)
    if not m:
        raise ValueError("unknown conditional")
    flag, test, yes, no, key, raw = m.groups()
    pairs = original.REVISED.findall(e.text.split(". If ", 1)[0])
    table = dict(pairs)
    if flag != key or yes == no or set(table) != {yes, no} or table[yes] == table[no]:
        raise ValueError("ambiguous branches")
    v = int(raw)
    if test in ("positive", "negative"):
        hit = v > 0 if test == "positive" else v < 0
        limit = 0
    else:
        limit = int(test.split()[-1])
        hit = v < limit if test.startswith("below ") else v >= limit
    chosen = yes if hit else no
    if e.required or e.answer != table[chosen]:
        raise ValueError("incorrect branch")
    return tuple(pairs), flag, value_order(v, limit), test, yes, hit, chosen


def value_order(x, y):
    return "lt" if x < y else "gt" if x > y else "eq"


def check_world(f, groups, counts):
    """Four-member roots stay intact inside one larger, jointly accepted fact set."""
    if set(groups) != set(range(len(groups))) or any(len(g) != 4 for g in groups.values()):
        raise ValueError("missing world member")
    items = [e for i in range(len(groups)) for e in groups[i]]
    if len({e.root for e in items}) != len(groups):
        raise ValueError("invalid root multiplicity")
    if f == "records":
        rows = [record(e) for e in items]
        origins = {tuple(sorted(facts[:-1])) for facts, *_ in rows}
        if len(origins) != 1 or len({facts[-1][1] for facts, *_ in rows}) != 1:
            raise ValueError("unmatched world values")
        n = len(next(iter(origins)))
        pairs = defaultdict(set)
        directions = defaultdict(set)
        edits = Counter()
        for e, (facts, query, code, role, named) in zip(items, rows, strict=True):
            initial = tuple(k for k, _ in facts[:-1])
            changed = facts[-1][0]
            edits[changed] += 1
            pairs[changed, query, e.answer, e.clock].add(initial)
            if code:
                counts[f"role/{code}/{role}"] += 1
                counts[f"slot/{code}/{initial.index(changed)}"] += 1
                if code == 3:
                    directions[changed].add(named)
            else:
                period_ = "historical" if "original" in query else "current"
                counts[f"direct/{period_}/{role}"] += 1
        if (
            len(edits) != n
            or len(set(edits.values())) != 1
            or any(len(p) != 2 for p in pairs.values())
            or len(pairs) * 2 != len(items)
            or len(directions) != n
            or any(len(v) != (2 if len(groups) > 4 else 1) for v in directions.values())
        ):
            raise ValueError("unmatched display, revision or direction")
        if n == 3:
            counts["irrelevant_worlds"] += 1
        counts["matched_displays"] += len(pairs)
    elif f == "conditional":
        all_cases = set()
        for group in groups.values():
            cases = [branch(e) for e in group]
            if (
                len({c[:3] for c in cases}) != 1
                or len({c[3:5] for c in cases}) != 4
                or sum(c[5] for c in cases) != 2
                or sorted(Counter(e.answer for e in group).values()) != [2, 2]
            ):
                raise ValueError("conditional shortcuts solve a group")
            for e, (facts, flag, relation, test, yes, hit, chosen) in zip(
                group, cases, strict=True
            ):
                counts["flag/" + relation] += 1
                counts["branch/" + str(int(hit))] += 1
                counts["display/" + str(int(chosen == facts[1][0]))] += 1
                all_cases.add((facts, flag, test, yes, chosen, e.clock))
        if len(all_cases) != 8 or len({(a, b, c, d, k) for a, b, c, d, _, k in all_cases}) != 4:
            raise ValueError("flag change did not switch the correct branch")
    elif f == "time":
        for g in groups.values():
            original.timing(g)
        for a, b in zip(groups[0], groups[1], strict=True):
            if (
                a.clock != b.clock
                or a.text.replace(" below ", " at least ") != b.text
                or (a.answer == b.answer) != (a.member == "missing")
            ):
                raise ValueError("broken quantitative clock contrast")
    elif f in ("invariance", "contrast", "action"):
        if {e.required for e in items} != {False, True}:
            raise ValueError("missing direct-computation contrast")
        if len({tuple(sorted(original.REVISED.findall(e.text))) for e in items}) != 1:
            raise ValueError("changed routing facts")
        if f == "invariance" and {e.clock for e in groups[0]} != {e.clock for e in groups[1]}:
            raise ValueError("different irrelevant clock controls")
    elif f == "binding":
        for e in items:
            original.state_target(e)
        if len({tuple(sorted(original.REVISED.findall(e.text)[:3])) for e in items}) != 1:
            raise ValueError("unmatched binding world")
    counts["worlds"] += 1
    counts["roots"] += len(groups)


def check_labels(cfg, batch):
    """Use the native MLX constructor, including normalization over the entire update."""
    from cahokia.iii.objectives import event_work
    import mlx.core as mx

    work = event_work(batch, cfg.training.event_microbatch)
    expected = batch.counts
    denom = [max(1, expected[k]) for k in ("assistant", "fields", "places")]
    if len(work.batches) != 4 or len(batch.examples) != 16 or work.counts != dict(batch.exposure()):
        raise ValueError("changed microbatch or supervised exposure")
    mx.eval(work.batches)
    for tensors in work.batches:
        if tensors[0].shape != (4, 128) or tensors[-1].tolist() != denom:
            raise ValueError("training geometry or objective normalization")
    for ex in batch.examples:
        e = ex.event
        active = [i for i, value in enumerate(ex.mask) if value]
        if (
            not active
            or active != list(range(active[0], active[-1] + 1))
            or ex.y[active[-1]] != TURN
            or (ex.decision < 0) != bool(e.supplied)
            or (ex.position >= 0) != bool(e.program)
            or (ex.y[active[0]] == CALL) != e.required
            or (ex.decision >= 0 and ex.decision != active[0])
            or ex.fields != fields_for(e.program if e.required else ())
            or e.program
            and (
                ex.position != active[0] + int(e.required)
                or ex.x[ex.position] != CALL
                or ex.counts["places"] != len(active) - int(e.required)
            )
        ):
            raise ValueError("wrong teacher mask, marker, label or halt field")
    return work.identity


class Shortcuts:
    """Descriptive marginal and held-block rules. No learned parameters or inference use."""

    def __init__(self):
        self.cues = defaultdict(lambda: defaultdict(Counter))
        self.conditional = Counter()
        self.lengths = Counter()
        self.numeric = Counter()
        self.positions = Counter()
        self.repeat = Counter()

    def add(self, batch):
        conditional = defaultdict(list)
        for ex in batch.examples:
            e = ex.event
            self.lengths[sum(ex.mask) + next(i for i, v in enumerate(ex.mask) if v)] += 1
            if e.supplied:
                continue
            text = e.text
            x = operands(e)
            cues = {
                "literals": str(len(x)),
                "placement": str(text.startswith(("Give", "Find"))),
                "revision": str("now" in text or ". Set " in text),
                "keyword": str(bool(re.search(r"\b(plus|minus|sum|times|add|subtract)\b", text))),
                "quotation": str("'" in text),
                "clock": str(e.clock.availability),
                "length": str(ex.decision // 4),
                "family": e.family,
            }
            for name, key in cues.items():
                self.cues[name][key]["call" if e.required else "direct"] += 1
            if e.family == "conditional":
                conditional[e.root].append(e)
            if e.family in ("records", "binding") and not e.required:
                self.numeric.update(
                    n=1,
                    first=int(e.answer == str(x[0])),
                    newest=int(e.answer == str(x[-1])),
                    largest=int(e.answer == str(max(x))),
                    smallest=int(e.answer == str(min(x))),
                )
            if e.required:
                op, left, right = e.program[0]
                if e.family == "records":
                    self.positions[f"{op}/{left}/{right}"] += 1
                if left == right:
                    self.repeat["same"] += 1
                elif x[left] == x[right]:
                    self.repeat["distinct_equal"] += 1
        for group in conditional.values():
            self.conditional["roots"] += 1
            replies = Counter(e.answer for e in group)
            self.conditional["best_constant"] += max(replies.values())
            self.conditional["constant_complete"] += int(len(replies) == 1)
            for e in group:
                a, b = operands(e)[:2]
                for label, value in dict(
                    first=a, last=b, largest=max(a, b), smallest=min(a, b)
                ).items():
                    self.conditional[label] += int(str(value) == e.answer)

    def report(self):
        return dict(
            routing={
                name: dict(
                    total=sum(sum(v.values()) for v in groups.values()),
                    hits=sum(max(v.values()) for v in groups.values()),
                    cells=dict(groups),
                )
                for name, groups in self.cues.items()
            },
            conditional=dict(self.conditional),
            retrieval=dict(self.numeric),
            repeat=dict(self.repeat),
            address=dict(self.positions),
            max_tokens=max(self.lengths),
            lengths={str(k): v for k, v in self.lengths.items()},
        )


def realize(stream, batch, index, pending, coverage):
    """Reassociate shuffled rows by family. Require all promised members across updates."""
    families = defaultdict(list)
    for ex in batch.examples:
        families[ex.event.family].append(ex.event)
    changed = set()
    for f, j in old.placements(index):
        v = policy.assignments().get((f, j))
        if v is None:
            continue
        changed.add(f)
        entry = pending[f, v.world]
        part = families[f]
        if v.variant in entry or len(part) != 4 or len({e.member for e in part}) != 4:
            raise ValueError("missing or duplicate scheduled four-member group")
        expected, _ = stream.bundle(f, v.world, v.count, None)
        if set(part) != {x.event for x in expected[v.variant]}:
            raise ValueError("unrelated presentation")
        entry[v.variant] = part
        if len(entry) == v.count:
            check_world(
                f, {k: sorted(g, key=lambda e: e.member) for k, g in entry.items()}, coverage[f]
            )
            del pending[f, v.world]
    return changed


def order_changes(items, rows):
    changed = []
    for j, (work, ref) in enumerate(zip(items, rows, strict=True)):
        if ref["update"] != START + j + 1 or ref["lr_fraction"] != 1.0:
            raise ValueError("changed control coordinates")
        if work != ref["work"]:
            if ref["stream"] != "event":
                raise ValueError("changed natural batch")
            changed.append(ref["update"])
    return changed


def verify_schedule(prepared, progress, control):
    data = prepared["summary"]
    if (
        data["version"] != policy.VERSION
        or data["start"] != vars(progress.cursor)
        or data["carry"] != fingerprint(progress.period_exposure)
        or progress.period_exposure["rows"] != 80
        or data["validation_seconds"] != progress.validation_seconds
        or data["first"] != control.parent.state["next"]
        or data["targets"] != 944656384
        or data["added_targets"] != 131182592
        or data["steps"] != END - START
        or data["update"] != END
        or data["work"] != fingerprint(prepared["work"])
        or len(prepared["work"]) != END - START
        or prepared["work"][0] != data["first"]["work"]
        or data["events"] != fingerprint(prepared["events"])
        or len(prepared["events"]) != 3559
        or data["reserved"] != fingerprint(prepared["reserved"])
        or data["partial"] != fingerprint(prepared["remaining"])
        or data["natural"] != NATURAL
        or data["control"] != ORDER
        or data["order"] != control.prepared["summary"]["order"]
        or data["end"] != control.prepared["summary"]["end"]
        or data["counts"]["rows"] != 56944
        or data["changed"][0] != 40787
    ):
        raise ValueError("different matched material or cursor")
    expected = runway.coordinates(progress.cursor, data["targets"], prepared["work"])
    if any(data[k] != value for k, value in expected.items()):
        raise ValueError("changed training order, depth or duration")
    if order_changes(prepared["work"], control.trail.rows) != data["changed"]:
        raise ValueError("incorrect procedural change set")


def build(b, control, guard, show):
    from cahokia.compute.decimal import DecimalEngine

    cfg = control.parent.config
    engine = DecimalEngine()
    corpus = b.corpus
    initial = verify_boundary(cfg, control.parent.run, control.parent.state)
    cursor = initial.cursor
    if (
        cursor.next(cfg) != ("text", 11283, 3)
        or initial.exposure["natural"] != 152215552
        or cursor.event_steps - cursor.start_event != policy.FIRST
        or initial.period_exposure["rows"] != 80
    ):
        raise ValueError("incorrect supervised period at fork")
    identifiers.validate()
    reserved = locks(cfg, corpus.tokenizer, engine, b, control, guard)
    stream = policy.Stream(cfg, corpus.tokenizer, engine, reserved)
    old_reserved = control.matched.seal["data"]["reserved"]
    blocked, forbidden = set(map(tuple, old_reserved["blocked"])), set(old_reserved["forbidden"])
    audit_data = original.Audit()
    audit_data.partial.update(initial.period_exposure)
    audit_data.last.update({f: j for j in range(policy.FIRST) for f, _ in old.placements(j)})
    pending, coverage = defaultdict(dict), defaultdict(Counter)
    before, after = Shortcuts(), Shortcuts()
    items, changes, natural, groups = [], [], [], Counter()
    show("material", planned=0)
    for k, ref in enumerate(control.trail.rows):
        if k % 32 == 0:
            guard()
        if k % 1024 == 0:
            show("material", planned=k)
        stream_name, j, d = cursor.next(cfg)
        if (ref["update"], ref["stream"], ref["depth"], ref["lr_fraction"]) != (
            START + k + 1,
            stream_name,
            d,
            1.0,
        ):
            raise ValueError("control differs from the registered schedule")
        if stream_name == "text":
            key = fingerprint([d, *corpus.batch(cursor.text_steps * 4096, 4096, 1024)])
            if key != ref["work"] or ref["exposure"] != {"natural": 4096}:
                raise ValueError("natural targets differ from the applied control")
            natural.append(key)
        else:
            old_batch = old.examples(cfg, corpus.tokenizer, engine, j, blocked, forbidden)
            if old_batch.identity != ref["work"] or dict(old_batch.exposure()) != ref["exposure"]:
                raise ValueError("historical event failed regeneration")
            batch = stream.batch(j)
            before.add(old_batch)
            after.add(batch)
            revised = realize(stream, batch, j, pending, coverage)
            groups.update(revised)
            if [e for e in old_batch.examples if e.event.family not in revised] != [
                e for e in batch.examples if e.event.family not in revised
            ]:
                raise ValueError("unplanned rehearsal change")
            key = check_labels(cfg, batch)
            if bool(revised) != (key != ref["work"]) or batch.depth != d:
                raise ValueError("incorrect event change or depth")
            if revised:
                changes.append(ref["update"])
            audit_data.add(
                cfg, corpus.tokenizer, engine, batch, j, stream.blocked, stream.forbidden
            )
        items.append(key)
        cursor = cursor.applied(cfg)
    if pending:
        raise ValueError("incomplete counterfactual schedule")
    show("natural-index", planned=len(items))
    domains = audit.natural(corpus, initial.exposure["natural"], cursor.text_steps * 4096, guard)
    expected = control.prepared["summary"]
    if (
        domains["windows"]["matched"] != expected["domains"]
        or fingerprint(natural) != NATURAL
        or fingerprint(control.prepared["work"]) != ORDER
    ):
        raise ValueError("natural corpus or control changed")
    a = audit_data
    for f in a.last:
        a.gap[f] = max(a.gap[f], policy.STOP - 1 - a.last[f])
    if (
        len(a.roots) != 14236
        or max(a.gap.values()) > 32
        or a.partial["rows"] != (policy.STOP % period(cfg)) * 16
        or {f: v["rows"] for f, v in a.labels.items()}
        != {f: v["rows"] for f, v in expected["labels"].items()}
        or not 0.34 <= a.counts["calls"] / a.counts["routing"] <= 0.43
        or any(
            a.widths[m][str(w)] < minimum
            for m, minimum in (("supplied", 1450), ("executed", 450))
            for w in (5, 6)
        )
        or any(
            not a.cells["sign_by_width"][m + "/" + str(w)][s]
            for m in ("supplied", "executed")
            for w in range(1, 7)
            for s in ("pos", "neg")
        )
        or a.temporal != Counter(yes=1318, no=1318, unknown=788)
        or groups != Counter(v.family for v in policy.assignments().values())
        or after.conditional["constant_complete"]
        or after.conditional["best_constant"] != 2848
        or not all(after.repeat[k] for k in ("same", "distinct_equal"))
    ):
        raise ValueError("counterfactual balance or historical retention floor")
    for op in ("2", "3"):
        if dict(a.cells["record_op_revision"][op]) != dict(left=668, right=668, irrelevant=92):
            raise ValueError("unbalanced operation or change")
    distribution = a.data.report()
    visible = distribution["tables"]["operation_sign/visible"]
    if visible["2"] != visible["3"] or any(not visible["2"][s] for s in ("pos", "neg", "zero")):
        raise ValueError("lost operation-sign controls")
    common = dict(
        version=policy.VERSION,
        control=ORDER,
        start=vars(initial.cursor),
        first=control.parent.state["next"],
        targets=control.parent.run["targets"],
        added_targets=len(natural) * 4096,
        steps=len(items),
        update=END,
        work=fingerprint(items),
        events=fingerprint(a.exposure),
        changed=changes,
        reserved=fingerprint(reserved),
        carry=fingerprint(initial.period_exposure),
        validation_seconds=initial.validation_seconds,
        partial=fingerprint(a.partial),
        labels=dict(a.labels),
        counts=dict(a.counts),
        gaps=dict(a.gap),
        widths=dict(a.widths),
        signs=dict(a.cells["sign_by_width"]),
        slots=dict(a.slots),
        temporal=dict(a.temporal),
        operators=dict(a.operators),
        rejected=dict(a.data.retries),
        roots=len(a.roots),
        domains=expected["domains"],
        coverage=dict(coverage),
        prompts=fingerprint(a.prompts),
        unique_prompts=len(set(a.prompts)),
        independent=len(a.roots)
        - sum(groups.values())
        + sum(c["worlds"] for c in coverage.values()),
        shortcuts=dict(control=before.report(), candidate=after.report()),
        distribution=distribution,
        identifiers=dict(a.names),
        timings=dict(a.clock_bins),
        **runway.coordinates(initial.cursor, control.parent.run["targets"], items),
    )
    data = dict(
        summary=common, work=items, events=a.exposure, remaining=dict(a.partial), reserved=reserved
    )
    verify_schedule(data, initial, control)
    return data
