"""Observe the actual cached dispatch. This module neither repairs nor replaces its scores."""

from collections import Counter, defaultdict
from statistics import median

from cahokia.iii.batch import operands
from cahokia.iii.config import END, OPS, ADDRESSES, fingerprint
from cahokia.iii.protocol import Review, TOKENS, panel
from cahokia.iii.scoring import grade, INTEGER
from scripts.iii_refine import panels, study


class Observe:
    def __init__(self, model):
        self.model = model
        self.logits = model.logits
        self.new_cache = model.new_cache
        self.selected = None
        self.native = None
        self.roles = []
        self.details = None

    def forward(self, *args, **kwargs):
        dispatch = kwargs.get("execute")
        if dispatch is not None:
            trace = []
            kwargs["trace"] = trace

            def capture(scores):
                self.selected = scores[0, 0].tolist()
                return dispatch(scores)

            kwargs["execute"] = capture
        result = self.model.forward(*args, **kwargs)
        if dispatch is not None:
            self.native = result.writer[0, 0].tolist()
            cache = kwargs["cache"]
            if hasattr(cache, "address_prefix"):
                self.details = self.mixture(
                    cache.address_prefix, trace[0]["output"][:, 0]
                )
        if result.places is not None:
            self.roles.append(result.places[0, -1].argmax().item())
        return result

    def mixture(self, prefix, marker):
        """Read only the causal prefix tensors used at this call."""
        import mlx.core as mx
        from cahokia.iii.model import norm
        from scripts.confluence.model import sketch, boundaries, SEED
        from scripts.iii_select.model import attention

        ids, first = prefix
        last = mx.array([ids.shape[1] - 3])
        valid, at = boundaries(ids, last)
        emb = norm(self.model.embedding[ids].astype(mx.float32))
        h = norm(first.astype(mx.float32))
        features = mx.concatenate([sketch(emb, SEED + 2), sketch(h, SEED + 3)], axis=-1)
        features = mx.where(valid[..., None], features, 0)
        q, k = attention(
            self.model.selector, dict(context=features, last=last, at=at, valid=valid)
        )
        query = mx.concatenate(
            [
                sketch(norm(marker.astype(mx.float32)), SEED + 3),
                mx.mean(q @ features[:, :, 32:], axis=1),
            ],
            axis=-1,
        )
        g = mx.tanh(query @ self.model.blend.T)
        logits = (12.0 / emb.shape[-1]) * ((q @ emb) @ (k @ emb).swapaxes(-1, -2))
        return dict(gate=g[0].tolist(), alternative=logits[0].tolist())


def margin(values, index, eligible):
    if index not in eligible or len(eligible) < 2:
        raise ValueError("unscorable program field")
    return values[index] - max(values[k] for k in eligible if k != index)


def run(net, tok, engine, event, guard, *, depth=2, mode="autonomous"):
    from cahokia.iii.inference import intervention

    view = Observe(net)
    reply = intervention(
        view, tok, engine, event, mode, depth=depth, limit=TOKENS, guard=guard
    )
    score = grade(event, reply, engine)
    if reply.execution is None:
        return score, None
    program = reply.execution.program
    op, a, b = event.program[0]
    chosen, x, y = program[0] if program else (-1, -1, -1)
    literals = len(operands(event))
    allowed = (*range(literals), *range(32, 40))
    detail = dict(
        operation=chosen == op,
        left=x == a,
        right=y == b,
        ordered=(x, y) == (a, b),
        duplicate=chosen >= 2 and x == y,
        repeated=a == b,
        swapped=a != b and (x, y) == (b, a),
        selected_op=chosen,
        expected_op=op,
        instruction_count=len(program),
        tape=program,
        margin=score["margin"],
        called=score["called"],
        valid=score["valid"],
        supported=score["robust"],
        exact=score["exact"],
        supported_exact=score["robust"] and score["exact"],
        wrong_value=score["valid"] and not score["computed"],
        accidental=score["equivalent"] == "accidental",
        op_margin=margin(view.selected, op, range(OPS)),
        stopped=score["stopped"],
        roles=view.roles,
        response_id=score["output"],
    )
    if event.family == "records":
        detail.update(
            updated=2 in (x, y),
            expected_update=2 in (a, b),
            forgot_update=2 in (a, b) and 2 not in (x, y),
        )
    if event.family == "register":
        detail["uses_intermediate"] = any(32 in pair[1:] for pair in program[1:])
    value = reply.execution.result.value
    if value is not None:
        target = str(value)
        out = reply.text
        canonical = INTEGER.fullmatch(out) is not None
        digits = out.removeprefix("-")
        expected = target.removeprefix("-")
        detail.update(
            read_exact=score["stopped"] and target == out,
            read_width=len(expected),
            malformed=not canonical,
            short=canonical and len(digits) < len(expected),
            prefix_short=canonical
            and len(digits) < len(expected)
            and expected.startswith(digits),
            selected_end=bool(view.roles) and view.roles[-1] == END,
            read_sign=canonical and target.startswith("-") == out.startswith("-"),
        )
    for j, (role, intended) in enumerate((("lhs", a), ("rhs", b))):
        start = OPS + j * ADDRESSES
        old = view.native[start : start + ADDRESSES]
        new = view.selected[start : start + ADDRESSES]
        pre = max(allowed, key=old.__getitem__)
        post = max(allowed, key=new.__getitem__)
        detail[role] = dict(
            pre=pre,
            post=post,
            original=pre == intended,
            final=post == intended,
            changed=pre != post,
            margin=margin(new, intended, allowed),
            pre_margin=margin(old, intended, allowed),
        )
        if view.details is not None and literals >= 2:
            alt = view.details["alternative"][j]
            detail[role].update(
                gate=view.details["gate"][j],
                alternative=max(range(literals), key=alt.__getitem__) == intended,
            )
    return score, detail


def summarize(rows):
    counts = Counter(n=len(rows))
    numbers = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if type(value) is bool:
                counts[key] += int(value)
            if key in ("op_margin", "margin"):
                numbers[key].append(value)
        if "read_exact" in row:
            counts["returned"] += 1
            counts["read_wrong_result_faithfully"] += int(
                row["read_exact"] and row["wrong_value"]
            )
            counts["short_end"] += int(row["short"] and row["selected_end"])
        for role in ("lhs", "rhs"):
            v = row[role]
            for k in ("original", "final", "changed"):
                counts[role + "/" + k] += int(v[k])
            for k in ("margin", "pre_margin"):
                numbers[role + "/" + k].append(v[k])
            if "gate" in v:
                counts[role + "/eligible"] += 1
                counts[role + "/alternative"] += int(v["alternative"])
                counts[role + "/negative"] += int(v["gate"] < 0)
                numbers[role + "/gate"].append(v["gate"])
    return dict(counts=dict(counts), medians={k: median(v) for k, v in numbers.items()})


def development(net, tok, engine, record, guard):
    plans = panel(net.config, tok, engine, Review())
    groups = defaultdict(list)
    details = []
    for i, (plan, stored) in enumerate(zip(plans, record["roots"], strict=True)):
        if plan.identity != stored["scenario"]:
            raise ValueError("changed development root")
        by_key = {(r["condition"], r["member"]): r for r in stored["rows"]}
        for e in plan.events:
            if not e.required:
                continue
            auto = by_key["autonomous", e.member]
            mode = "autonomous" if auto["called"] else "marker"
            expected = by_key[mode, e.member]
            row, detail = run(net, tok, engine, e, guard, mode=mode)
            if any(
                row[k] != expected[k]
                for k in (
                    "output",
                    "tape",
                    "valid",
                    "robust",
                    "exact",
                    "margin",
                    "writer",
                )
            ):
                raise ValueError("cached replay differs from Standard")
            details.append(dict(root=i, member=e.member, trace=detail))
            for k in ("all", e.family, "op/" + str(e.program[0][0])):
                groups[k + "/marker"].append(detail)
                if auto["called"]:
                    groups[k + "/autonomous"].append(detail)
    if len(details) != 1408:
        raise ValueError("missing development computations")
    return dict(
        summary={k: summarize(v) for k, v in groups.items()}, observations=details
    )


def roles(net, tok, engine, guard):
    material = study.result("fit-grammar")["groups"]
    groups = [s for s in material if len(s["values"]) == 3]
    if len(groups) != 32:
        raise ValueError("changed independent role groups")
    summaries, records = {}, {}
    for form, rename in (
        ("ordinary", False),
        ("ordinary", True),
        ("deducted", False),
        ("deducted", True),
        ("away", False),
        ("equal", False),
        ("repeat", False),
    ):
        name = form + ("_renamed" if rename else "")
        rows = [
            x
            for x in panels.cases(groups, 3, form, rename)
            if x.order in ((0, 1, 2), (2, 1, 0))
        ]
        if len(rows) != dict(equal=128, repeat=96).get(form, 384):
            raise ValueError("changed role diagnostic geometry")
        samples = []
        for idx, r in enumerate(rows):
            score, info = run(net, tok, engine, r.event, guard)
            if not score["called"]:
                _, info = run(net, tok, engine, r.event, guard, mode="marker")
            samples.append(
                dict(
                    group=r.event.root,
                    order=r.order,
                    roles=r.roles,
                    called=score["called"],
                    joint=score["joint"] and score["robust"],
                    trace=info,
                )
            )
        records[name] = samples
        hits = Counter()
        for s in samples:
            hits[s["group"]] += int(s["joint"])
        if len(hits) != 32:
            raise ValueError("missing role group")
        summaries[name] = dict(
            groups=len(hits),
            group_order=fingerprint(list(hits)),
            hits=list(hits.values()),
            calls=sum(x["called"] for x in samples),
            joint=sum(hits.values()),
            marker=summarize([x["trace"] for x in samples]),
            forward=summarize([x["trace"] for x in samples if x["order"] == (0, 1, 2)]),
            reverse=summarize([x["trace"] for x in samples if x["order"] == (2, 1, 0)]),
        )
    return dict(summary=summaries, observations=records)


def depth_probe(net, tok, engine, guard, observed):
    """Recurrent depth changes on the first eight whole groups, two extreme displays."""
    groups = [
        s for s in study.result("fit-grammar")["groups"] if len(s["values"]) == 3
    ][:8]
    result = {}
    for form in ("ordinary", "deducted", "away"):
        rows = [
            r
            for r in panels.cases(groups, 3, form)
            if r.order in ((0, 1, 2), (2, 1, 0))
        ]
        for d in (1, 2, 3):
            stats = Counter()
            by_group = Counter()
            for row, known in zip(rows, observed[form][: len(rows)], strict=True):
                if (known["group"], known["order"], known["roles"]) != (
                    row.event.root,
                    row.order,
                    row.roles,
                ):
                    raise ValueError("depth comparison misalignment")
                if d == 2:
                    call, ok = known["called"], known["joint"]
                else:
                    actual, _ = run(net, tok, engine, row.event, guard, depth=d)
                    call, ok = actual["called"], actual["joint"] and actual["robust"]
                stats.update(n=1, calls=int(call), joint=int(ok))
                by_group[row.event.root] += int(ok)
            result[f"{form}/{d}"] = dict(
                stats, groups=len(by_group), hits=list(by_group.values())
            )
    return result
