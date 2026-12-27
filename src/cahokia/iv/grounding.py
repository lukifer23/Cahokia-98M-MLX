"""Label-only supervision for the unconsumed event stream. No inference dependencies."""

from collections import Counter
import numpy as np

from .batch import supervision


def balanced(eligible, positive):
    """Unit mean across the entire application, including single-class applications."""
    n = int(eligible.sum())
    k = int((eligible & positive).sum())
    if not 0 < k < n:
        return eligible.astype(np.float32)
    weights = np.where(positive, n / (2 * k), n / (2 * (n - k)))
    return np.where(eligible, weights, 0).astype(np.float32)


def distinct(left, right):
    """A swapped commutative pair is an acceptable action, never a negative."""
    op, a, b = left
    return right != left and not (op in (2, 4, 6, 7) and right == (op, b, a))


def contrasts(rows):
    """The other request in a linked pair supplies a rival, never a model input."""
    if len(rows) % 4:
        raise ValueError("expected complete linked worlds")
    rivals = np.full((len(rows), 3), -1, np.int32)
    kind = np.zeros(len(rows), np.int32)
    for start in range(0, len(rows), 4):
        group = rows[start : start + 4]
        name = group[0].family
        if any(r.family != name for r in group):
            raise ValueError("broken alignment between requests and worlds")
        if name not in ("operations", "revision", "comparison", "temporal"):
            continue
        for computation in (False, True):
            pair = [
                (start + j, r)
                for j, r in enumerate(group)
                if (bool(r.program) if computation else r.direct >= 0)
            ]
            if len(pair) != 2:
                continue  # missing clock with no applicable source
            (i, a), (j, b) = pair
            if a.entities != b.entities:
                raise ValueError("inconsistent counterfactual addresses")
            if computation:
                x, y = a.program[0], b.program[0]
                if not distinct(x, y):
                    continue
                rivals[i], rivals[j] = y, x
                # Distinguish an opcode change from a pure ordered reversal.
                key = 1 if x[0] != y[0] else (2 if x[1:] == y[:0:-1] else 3)
            else:
                if a.direct == b.direct:
                    continue
                rivals[i, 0], rivals[j, 0] = b.direct, a.direct
                key = 4 if a.entities[a.direct] == a.entities[b.direct] else 5
            if name in ("temporal", "comparison"):
                key = (6 if name == "temporal" else 8) + int(computation)
            kind[[i, j]] = key
    return rivals, kind


CONTRASTS = (
    "opcode",
    "direction",
    "operands",
    "version",
    "entity",
    "clock_read",
    "clock_write",
    "numeric_read",
    "numeric_write",
)


def grounded(rows, context, *, depth):
    """Compute every weight *before* splitting the update for device memory."""
    data, counts = supervision(rows, context, depth=depth)
    prev = data["previous"]
    version = data["version"]
    eligible = prev >= 0
    linked = eligible & (prev != 32)
    changed = eligible & (version == 0).any(axis=-1)
    anchors = np.full((*prev.shape, 2), -1, np.int32)
    for i, r in enumerate(rows):
        if r.names:
            n = len(r.names)
            if n != int(eligible[i].sum()) or not eligible[i, :n].all():
                raise ValueError("incomplete fact-name annotations")
            for j, (start, stop) in enumerate(r.names):
                span = r.request.extraction.spans[j]
                if not 1 <= start < stop <= r.request.decision - 1 or not (
                    stop <= span.token_start or span.token_end <= start
                ):
                    raise ValueError("fact-name target outside the prompt or on a literal")
                anchors[i, j] = (start, stop)
    rival, kind = contrasts(rows)
    named = anchors[..., 0] >= 0
    k = int(named.sum())
    data.update(
        prior_weight=balanced(eligible, linked),
        version_weight=balanced(eligible, changed),
        anchors=anchors,
        name_scale=np.full((len(rows),), counts["same"] / k if k else 0, np.float32),
        rival=rival,
        contrast=kind,
        failure=np.array(
            [
                0
                if not r.result or r.result.status == "ok"
                else 1
                if r.result.status == "unavailable"
                else 2
                for r in rows
            ],
            np.int32,
        ),
    )
    counts.update(
        linked=int(linked.sum()),
        singleton_or_first=int((prev == 32).sum()),
        revised=int(changed.sum()),
        unchanged=int((eligible & ~changed).sum()),
        named=k,
        unavailable=int((data["failure"] == 1).sum()),
        invalid=int((data["failure"] == 2).sum()),
        read_ok=sum(r.result is not None and r.result.status == "ok" for r in rows),
        direct_address=int((data["role"][:, 0] >= 0).sum()),
        ordered_first=int(np.isin(data["tape"][:, 0, 0], (3, 5)).sum()),
    )
    counts.update(Counter("contrast_" + CONTRASTS[x - 1] for x in kind if x))
    if (
        counts["linked"] + counts["singleton_or_first"] != counts["previous"]
        or 2 * (counts["revised"] + counts["unchanged"]) != counts["version"]
        or counts["read_ok"] + counts["unavailable"] + counts["invalid"]
        != counts["calls"] + counts["supplied"]
        or not all(
            np.isclose(data[n].sum(), counts["previous"])
            for n in ("prior_weight", "version_weight")
        )
    ):
        raise ValueError("misnormalized assignment masks")
    return data, counts
