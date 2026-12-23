"""Native engineering checks on actual Assembly tensors. Run with the IV owner and a real BPE."""

import json
import math

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map
import numpy as np

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import CALL, MINUS
from cahokia.iv.batch import Example, supervision, assistant
from cahokia.iv.campaign import session
from cahokia.iv.corpus import directory
from cahokia.iv.decoder import decode, tape, joint, nll, fields, number
from cahokia.iv.features import request, prompt_inputs, Clock
from cahokia.iv.material import build_world
from cahokia.iv.model import Assembly
from cahokia.iv.optimize import Hybrid, validate
from cahokia.iv.spec import MODEL
from cahokia.iv.tokenizer import load
from cahokia.iv.training import device, memory
from cahokia.iv.worlds import FAMILIES
from collections import Counter


def close(a, b, atol=0.0001):
    np.testing.assert_allclose(
        np.asarray(a.astype(mx.float32)), np.asarray(b.astype(mx.float32)), rtol=0.0001, atol=atol
    )


def exact_action(weights, state, bank, allowed):
    """Independent scalar enumeration of every legal continuation."""
    w = {n: np.asarray(v).astype(float) for n, v in weights.items()}
    h = np.asarray(state).astype(float)
    z = np.asarray(bank).astype(float)
    p = w["op"] @ h
    q = w["query"] @ h
    keys = z @ w["key"].transpose(0, 2, 1)
    pairs = z @ w["pair"].transpose(0, 2, 1)
    gate = np.tanh(w["gate"] @ h)
    expected = np.full(9640, -1e9)
    for op in range(1, 8):
        for a in allowed:
            val = p[op - 1] + np.dot(q[op - 1], keys[0, a]) / 8 - math.log(len(allowed))
            if op == 1:
                expected[a] = val
            else:
                for b in allowed:
                    logit = val + np.dot(q[op + 5], keys[1, b]) / 8 - math.log(len(allowed))
                    logit += np.dot(pairs[0, a] * gate[op - 2], pairs[1, b]) / math.sqrt(32)
                    expected[40 + (op - 2) * 1600 + a * 40 + b] = logit
    return expected


def actions(model):
    hs = model.embedding[:3, :512]
    bank = model.embedding[32:152, :512].reshape(3, 40, 512)
    occupied = mx.array([0, 2, 32])
    legal = (mx.arange(40)[None, :] < occupied[:, None]) | (mx.arange(40)[None, :] >= 32)
    y = joint(model.action, hs[:, None], bank[:, None], legal)
    for i, n in enumerate((0, 2, 32)):
        expected = exact_action(model.action, hs[i], bank[i], [*range(n), *range(32, 40)])
        np.testing.assert_allclose(np.asarray(y["logits"][i, 0]), expected, atol=2e-5, rtol=2e-5)
    # Equal evidence should put equal probability mass on each opcode, including LOAD.
    z = joint(model.action, mx.zeros_like(hs[:, None]), bank[:, None], legal)
    p = mx.softmax(z["logits"][:, 0], -1)
    mass = mx.concatenate(
        [p[:, :40].sum(-1, keepdims=True), p[:, 40:].reshape(3, 6, -1).sum(-1)], 1
    )
    np.testing.assert_allclose(np.asarray(mass), 1 / 7, atol=1e-6)
    all_ids = mx.arange(9640)
    wire = fields(all_ids)
    assert mx.array_equal(number(*[wire[:, i] for i in range(3)]), all_ids).item()
    assert mx.all(wire[:40, 2] == 32).item()
    raw = y["logits"][2:3]
    for op in range(2, 8):
        a = mx.array([[[op, 1, 2]]])
        b = mx.array([[[op, 2, 1]]])
        if op in (2, 4, 6, 7):
            close(nll(raw, a), nll(raw, b))
        else:
            assert (nll(raw, a) != nll(raw, b)).item()
    return np.asarray(mass).tolist()


def causal(model, t, engine, owner):
    cases = []
    examples = []
    for index, family in enumerate(FAMILIES):
        c, pack = build_world(
            t, engine, "train", ("check", index), family, 2, 256, set(), Counter()
        )
        cases.extend(c)
        examples.extend(pack)
    for item in examples:
        assert Example.restore(json.loads(json.dumps(item.record()))) == item
    batch, counts = supervision(examples, 256)
    assert counts["presentations"] == 32
    assert counts["halt"] == sum(min(len(r.program), 7) for r in examples)
    assert np.count_nonzero(batch["halt"] == 1) + counts["eighth"] == counts["calls"]
    for row, case in zip(examples, cases, strict=True):
        assert row.request.extraction.values == case.values
        for s in row.request.extraction.spans:
            assert (
                t.decode(row.request.tokens[s.token_start : s.token_end])
                == case.text[s.start : s.end]
            )
    q = request(
        t,
        "A13 started with −7. A13 now has $18. B has 7. What’s left after B is deducted from A13?",
        Clock(1800000001, 1),
    )
    assert q.extraction.values == (-7, 18, 7)
    from cahokia.iii.config import TURN

    for question in (
        "Who owns this story?",
        "How did prices change by 2.5%?",
        "What did 12 people ask?",
    ):
        instruction = assistant(request(t, question), [*t.encode("I need more details.").ids, TURN])
        recovered = Example.restore(json.loads(json.dumps(instruction.record())))
        assert recovered == instruction
        wire, counts_sft = supervision([recovered], 128)
        assert counts_sft["route"] == int(instruction.request.extraction.status == "empty")
        assert wire["answer"][0, len(instruction.answer) - 1] == TURN
    p = tree_map(mx.array, prompt_inputs([q]))
    ids = mx.array([q.tokens], mx.int32)
    raw = engine.run(((3, 1, 2),), q.extraction.values)
    alt = engine.run(((3, 2, 1),), q.extraction.values)
    payload = mx.array([raw.features()])
    poison = mx.array([alt.features()])
    suffix = [CALL, *t.encode(str(raw.value)).ids]
    entire = mx.array([[*q.tokens, *suffix]])
    rep = []
    for depth in (1, 2, 3):
        owner.tick(memory())
        out = model.event(entire, depth, prompt=p, returns=payload, dtype=mx.float32)
        cached = model.new_cache(depth, 256)
        initial = model.event(ids, depth, prompt=p, cache=cached, dtype=mx.float32)
        close(initial["memory"]["slots"], out["memory"]["slots"], 0.0005)
        close(initial["hidden"][:, -1], out["hidden"][:, q.decision], 0.0005)
        marker = model.event(
            mx.array([[CALL]]), depth, returns=payload, cache=cached, dtype=mx.float32
        )
        close(marker["writer"], out["writer"], 0.0005)
        close(marker["hidden"][:, 0], out["hidden"][:, q.decision + 1], 0.0005)
        for step, x in enumerate(suffix[1:]):
            incremental = model.event(mx.array([[x]]), depth, cache=cached, dtype=mx.float32)
            close(incremental["hidden"][:, 0], out["hidden"][:, q.decision + 2 + step], 0.0008)
        diff = mx.array([[*q.tokens, CALL, MINUS, MINUS]])
        other = model.event(diff, depth, prompt=p, returns=poison, dtype=mx.float32)
        close(out["writer"], other["writer"])
        close(out["memory"]["route"], other["memory"]["route"])
        close(out["memory"]["slots"], other["memory"]["slots"])
        close(out["hidden"][:, : q.decision + 1], other["hidden"][:, : q.decision + 1])
        if depth >= 2:
            ablated = model.event(
                entire, depth, prompt=p, returns=payload, dtype=mx.float32, carry=False
            )
            assert mx.max(mx.abs(ablated["memory"]["slots"] - out["memory"]["slots"])).item() > 1e-6
        rep.append(len(out["history"]))
    assert rep == [1, 2, 2]
    owner.tick(memory())
    return out, counts


def sequence(model, event):
    m = event["memory"]
    marker = event["writer"]
    teacher = mx.array(
        [
            [
                [1, 1, 32],
                [3, 32, 0],
                [4, 33, 2],
                [2, 32, 34],
                [5, 35, 2],
                [6, 34, 35],
                [7, 36, 37],
                [3, 38, 0],
            ]
        ],
        mx.int32,
    )
    a = decode(model, m, marker, forced=teacher, diagnostics=True)
    b = decode(model, m, marker, forced=teacher, incremental=True, diagnostics=True)
    for k in ("states", "banks", "halt", "logits", "compatible"):
        close(a[k], b[k], 0.0004)
    for i in range(8):
        # Keep the modified prefix legal even when changing the last literal address.
        changed = mx.where(
            (mx.arange(8) == i)[None, :, None], mx.array([[[2, 0, 1]]], mx.int32), teacher
        )
        c = decode(model, m, marker, forced=changed, diagnostics=True)
        close(c["logits"][:, : i + 1], a["logits"][:, : i + 1])
        if i < 7:
            for k in ("banks", "states", "logits"):
                assert mx.max(mx.abs(c[k][:, i + 1] - a[k][:, i + 1])).item() > 1e-5
    for length in range(1, 9):
        shifted = mx.where((mx.arange(8) < length)[None, :, None], teacher, 0)
        d = decode(model, m, marker, forced=shifted)
        assert sum(d["live"].tolist()[0]) == min(8, length + 1)
        assert len(tape(d["actions"].tolist()[0], 3)) == length
    predicted = decode(model, m, marker, incremental=True, compact=True)
    return len(tape(predicted["actions"].tolist()[0], 3))


def main(owner):
    host = device()
    model = Assembly()
    opt = Hybrid(model)
    mx.eval(model.parameters(), opt.state)
    validate(opt, [0, 0, 0, 0])
    assert len(tree_flatten(opt.state)) == 352
    assert sum(x.size for _, x in tree_flatten(model.parameters())) == 98939487
    data = dict(device=host, inventory=MODEL.summary(), masses=actions(model))
    owner.tick(memory())
    print("inventory and exact action enumeration passed", flush=True)
    out, counts = causal(model, load(directory() / "tokenizer.json"), DecimalEngine(), owner)
    data.update(causal=counts, selected_length=sequence(model, out))
    owner.tick(memory())
    owner.show(state="native checks passed", results=data)
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    with session("native-checks", reserve=26 * 3600, seconds=1500) as owner:
        main(owner)
