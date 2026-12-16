"""Compare repeated gradients on the real first application with all tensors fixed."""

from collections import Counter
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.snapshots import digests, tensor_digest
from . import custody as c

FAILED = "bedbcf8d3f544e518854f61ecb270ec1aa78b7761eee9fee9daae8b12e8b41ef"
REPEATS = 4


def prior(h, t):
    if h.chain.get("433") != FAILED or t.rows or t.pending or t.state["tensors"] != c.TENSORS:
        raise ValueError("diagnosis only before an accepted application, after row 433")
    a = check(read_json(c.home() / "control-cover" / "433.json"))
    p = check(a["comparison"])
    u = check(a["publication"])
    if (
        a["ledger"] != 433
        or a["decision"] != h.attempts[433]["identity"]
        or p["chain"] != u["chain"]
        or u["state"] == p["identity"]
        or p["parent"] != c.CORRECTION
    ):
        raise ValueError("missing authenticated discrepancy")
    return dict(repeated=REPEATS, witness=a["identity"], expected=u["state"], actual=p["identity"])


def differences(first, other, counts):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    result = {}
    for (k, x), (key, y) in zip(tree_flatten(first), tree_flatten(other), strict=True):
        if k != key or x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("different gradient inventory")
        if tensor_digest({k: x}) == tensor_digest({k: y}):
            continue
        delta = mx.abs(x.astype(mx.float32) - y.astype(mx.float32))
        d = dict(
            values=x.size,
            changed=int(mx.sum(delta > 0).item()),
            maximum=mx.max(delta).item(),
            relative_l2=(mx.linalg.norm(delta.reshape(-1)) / mx.linalg.norm(x.reshape(-1))).item(),
        )
        if k == "embedding":
            affected = [j for j, hit in enumerate(mx.any(delta > 0, axis=1).tolist()) if hit]
            d["changed_rows"] = len(affected)
            d["max_within_batch_multiplicity"] = dict(Counter(str(counts[j]) for j in affected))
        result[k] = d
    return result


def observe(plan, b, stepper, practice, p, guard):
    work = practice.work(p)
    if work.identity != b.rows[0]["work"] or work.stream != "text" or work.depth != 2:
        raise ValueError("different first work")
    counts = Counter()
    for tokens, _, _ in work.batches:
        counts |= Counter(tokens.reshape(-1).tolist())
    stepper.model.train()
    first = None
    checks = []
    for _ in range(plan["diagnostic"]["repeated"]):
        guard()
        gradients, _, r = stepper.gradients(work, guard=guard)
        if first is None:
            first = gradients
            delta = {}
        else:
            delta = differences(first, gradients, counts)
        fields = {
            k: r[k]
            for k in ("loss", "losses", "gradient_norm", "gradient_groups", "clip_multiplier")
        }
        checks.append(
            dict(
                digest=tensor_digest(gradients),
                differences=delta,
                fields=fields,
                matches_record={k: v == b.rows[0][k] for k, v in fields.items()},
            )
        )
    if (
        digests(stepper.model, stepper.opt) != c.TENSORS
        or practice.proof(stepper, p) != plan["inputs"]["first"]
    ):
        raise ArithmeticError("diagnosis changed state")
    return dict(
        checks=checks,
        unchanged=c.TENSORS,
        work=work.identity,
        updates=0,
        diagnostic=plan["diagnostic"],
    )


DIAGNOSTIC = "7cc3b0fd7cffae8656ba3174611736a7134402ee447a93111866633555950cec"


def opening(history):
    from . import book

    if history.done.get("diagnose-cover") != 434 or history.chain.get("434") != DIAGNOSTIC:
        raise ValueError("missing gradient evidence")
    d = book.evidence(434)["data"]
    checks = d["checks"]
    if (
        d["updates"] != 0
        or d["unchanged"] != c.TENSORS
        or len(checks) != REPEATS
        or any(not all(z["matches_record"].values()) for z in checks)
        or any(set(z["differences"]) != {"embedding"} for z in checks[1:])
    ):
        raise ValueError("different source of variation")
    return dict(
        diagnostic=DIAGNOSTIC,
        maximum=128,
        witness=d["diagnostic"]["witness"],
        expected=d["diagnostic"]["expected"],
    )


def validate_opening(row, p):
    """Verify the successful preview and the independently checked live result."""
    i = row["ledger"]
    spec = p["opening"]
    w = check(read_json(c.home() / "opening" / f"{i}.json"), row["opening_proof"])
    first = check(read_json(c.home() / "control-cover" / f"{i}.json"))
    observed = w["observed"]
    expected = spec["expected"]
    if (
        spec["diagnostic"] != DIAGNOSTIC
        or w["diagnostic"] != DIAGNOSTIC
        or not 1 <= len(observed) <= spec["maximum"]
        or not w["matched"]
        or any(r["state"] == expected for r in observed[:-1])
        or w["work"] != row["work"]
        or observed[-1]["state"] != expected
        or observed[-1]["tensors"] != row["opening_digests"]
        or first["ledger"] != i
        or w["ledger"] != i
        or first["decision"] != p["identity"]
        or w["decision"] != p["identity"]
        or w["expected"] != expected
        or check(first["publication"])["state"] != expected
        or check(first["comparison"])["identity"] != expected
        or first["comparison"]["tensors"] != row["opening_digests"]
        or row["matched_cover"] != expected
    ):
        raise ArithmeticError("unverified historical cover")
    return w
