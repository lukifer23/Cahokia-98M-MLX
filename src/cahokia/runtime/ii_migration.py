"""One audited change to the numerical columns on one authenticated II parent."""

import hashlib

from cahokia.data.ii_places import START

UPDATE = 71_502
MANIFEST = "d2ee82114380465f543c61a876e4b9665c206aae036fc7fa34212b01a89ba79a"
DIGEST = "47ce776190930affce5a2c69f8d6fced99a1431c240940d382227af8ec834f30"
PARENT = "ii-pre-refinement"
OBJECTIVE = "canonical-verified-assistant-fields-v1"
SEED = 20261213
COLUMNS = 31
CHANGED = {"model/reader.weight", "optimizer/states.2.reader.weight.m", "optimizer/states.2.reader.weight.v"}


def authenticate(state, manifest):
    if (manifest != MANIFEST or state["state_digest"] != DIGEST or state["update"] != UPDATE
            or state["next_event_cursor"] != START or state["next_source_cursor"] != 278_163_456
            or state["mastery_updates"] != 17 or not state["mastered"] or state["ledger_row_id"] != 211
            or state["source_dirty"] or state["source_commit"] != "45b294df42332592c7737fbfafc731255fe29a55"):
        raise ValueError("not the authenticated II.1 parent")


def audit_leaves(model, optimizer):
    """Hash all unaffected bytes and each changing part in a stable order, including step counts."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    kept, changed = hashlib.sha256(), {}
    steps = []
    for name, tree in (("model", model.trainable_parameters()), ("optimizer", optimizer.state)):
        for key, value in sorted(tree_flatten(tree)):
            label = name+"/"+key
            if key.endswith(".step"):
                steps.append(value.item())
            kept.update(repr((label, value.shape, str(value.dtype))).encode())
            if label in CHANGED:
                if value.shape != (768, 48) or value.dtype != mx.float32:
                    raise ValueError("reader schema changed")
                changed[label] = hashlib.sha256(memoryview(mx.contiguous(value[:, :COLUMNS]))).hexdigest()
                value = value[:, COLUMNS:]
            kept.update(memoryview(mx.contiguous(value)).cast("B"))
    if steps != [UPDATE]*3 or set(changed) != CHANGED:
        raise ValueError("wrong optimizer or reader inventory")
    return dict(unchanged=kept.hexdigest(), columns=changed, steps=steps)


def migrate(model, optimizer, state, manifest):
    """Only after strict restore. A new-code ordinary restart never enters this function."""
    import mlx.core as mx
    from cahokia.training.ii import state_digest

    authenticate(state, manifest)
    if state_digest(model, optimizer) != DIGEST:
        raise ArithmeticError("full state differs from parent or already migrated")
    before = audit_leaves(model, optimizer)
    w = model.reader.weight
    # Retain semantic sign in column 31, all metadata, and their moments. Initialize
    # the decimal channels at unit column RMS to survive BF16 addition to the trained anchor.
    values = mx.random.normal((768, COLUMNS), key=mx.random.key(SEED))
    model.reader.weight = mx.concatenate([values, w[:, COLUMNS:]], axis=1)
    moments = optimizer.state
    group = moments["states"][2]["reader"]["weight"]
    for k in ("m", "v"):
        group[k] = mx.concatenate([mx.zeros_like(values), group[k][:, COLUMNS:]], axis=1)
    optimizer.state = moments
    mx.eval(model.state, optimizer.state)
    after = audit_leaves(model, optimizer)
    if (before["unchanged"] != after["unchanged"] or
            any(before["columns"][k] == after["columns"][k] for k in CHANGED)
            or any(mx.any(optimizer.state["states"][2]["reader"]["weight"][k][:, :COLUMNS]).item()
                   for k in ("m", "v"))):
        raise ArithmeticError("unintended state migration")
    return dict(parent=manifest, original=DIGEST, transformed=state_digest(model, optimizer),
                seed=SEED, first_columns=COLUMNS, before=before, after=after)
