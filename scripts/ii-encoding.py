"""Rebuild historical numerical inputs and compare exact codecs and authenticated leaves."""

import argparse
import hashlib
import json
import runpy
import time
from pathlib import Path

import numpy as np

from cahokia.campaign import artifact_home, compute_session
from cahokia.compute.decimal import VERSION
from cahokia.compute.integers import strict_literals
from cahokia.compute.program import ProgramEngine
from cahokia.data.events import event
from cahokia.eval.ii_encoding import CODES, decode, encode
from cahokia.runtime.resources import ResourceGuard

HERE = Path(__file__).resolve().parent
reader = runpy.run_path(str(HERE / "ii-reader.py"))
inspect = runpy.run_path(str(HERE / "ii-state.py"))["inspect"]


def day_one():
    engine = ProgramEngine()
    rows = []
    # 17 opening repetitions. Canonical returns on even fresh batches only.
    for base in [0]*17 + list(range(16, 51680+16, 32)):
        for i in range(base, base+16):
            c = event("train", i)
            if c.program:
                out = engine.run(c.program, strict_literals(c.text))
                if out.status != "ok" or str(out.value) != c.answer:
                    raise ArithmeticError("canonical support mismatch")
                rows.append((out.value, tuple(out.features()[32:])))
    if len(rows) != 13056 or len(set(rows)) != 5297:
        raise ArithmeticError("day-one return support changed")
    return rows


def sign_fraction(X, negative):
    values = X.astype(np.float64)
    center = values.mean(axis=0)
    between = sum(mask.sum()*np.sum((values[mask].mean(axis=0)-center)**2)
                  for mask in (negative, ~negative))
    return float(between/np.sum((values-center)**2))


def distribution(X, values):
    summary = dict(sign_fraction=sign_fraction(X, values < 0), groups={})
    for name, mask in (("negative", values < 0), ("positive", values > 0), ("zero", values == 0)):
        part = X[mask].astype(np.float64)
        centered = part-part.mean(axis=0)
        # Nonzero eigenvalues of the covariance equal squared singular values / n.
        cov = centered.T @ centered/len(part)
        eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.)
        p = eig[eig > 0]/eig.sum()
        summary["groups"][name] = dict(n=len(part), rms=float(np.sqrt(np.mean(part**2))),
            centered_rms=float(np.sqrt(np.mean(centered**2))), covariance_leading=eig[:5].tolist(),
            energy_rank=float(np.exp(-p @ np.log(p))) if len(p) else 0.)
    return summary


def effects(x, rows):
    """Only naturally present one-step additions, including distance correlations within sign."""
    lookup = {v: i for i, (v, meta) in enumerate(rows) if meta[2] and meta[-4:] == (1., 0., 0., 0.)}
    def pairs(ids):
        return reader["distances"](x[[lookup[l] for l, r in ids]], x[[lookup[r] for l, r in ids]])
    out = {}
    for name, side in (("positive", sorted(v for v in lookup if v > 0)),
                       ("negative", sorted(v for v in lookup if v < 0))):
        i, j = np.triu_indices(len(side), 1)
        a = x[[lookup[v] for v in side]].astype(np.float64)
        gram = a @ a.T
        d = np.sqrt(np.maximum(0., gram[i, i]+gram[j, j]-2*gram[i, j]))
        delta = np.asarray(side)[j]-np.asarray(side)[i]
        out[name+"_pearson"] = float(np.corrcoef(d, delta)[0, 1])
        out[name+"_adjacent"] = pairs([(v, v+1) for v in side if v+1 in lookup and v != -1])
    out["opposite"] = pairs([(v, -v) for v in lookup if v > 0 and -v in lookup])
    for step in (1, 10, 100):
        out[f"place_{step}"] = pairs([(v, v+step) for v in lookup if v > 0 and v+step in lookup
                                      and (v//step)%10 < 9])
    out["decimal_carry"] = pairs([(v, v+1) for v in lookup if v > 0 and v+1 in lookup and v%10 == 9])
    return out


def raw(rows, kind):
    started = time.perf_counter()
    z = [encode(v, kind)+list(metadata) for v, metadata in rows]
    elapsed = time.perf_counter()-started
    x = np.asarray(z, dtype=np.float32)
    if any(decode(line[:32], kind) != v for line, (v, _) in zip(x.tolist(), rows, strict=True)):
        raise ArithmeticError("inexact input encoding")
    if len(np.unique(x, axis=0)) != len(set(rows)):
        raise ArithmeticError("encoding collision")
    return x, dict(seconds_with_metadata=elapsed, distinct=len(set(rows)),
                   **distribution(x, np.asarray([v for v, _ in rows])), effects=effects(x, rows))


def projection(x, rows, weight):
    y = x @ weight.T
    z = reader["bf16"](y)
    indices = np.unique(x, axis=0, return_index=True)[1]
    units = reader["bf16"](z / np.sqrt(np.mean(z*z, axis=1, keepdims=True)+np.float32(1e-5)))
    return dict(**reader["spectrum"](weight), l2=float(np.linalg.norm(weight.astype(np.float64))),
                columns=np.linalg.norm(weight, axis=0).tolist(), effects=effects(z, rows),
                collisions=[reader["collisions"](a[indices]) for a in (y, z, units)],
                **distribution(z, np.asarray([v for v, _ in rows])))


def analyze(pin):
    import mlx.core as mx
    from cahokia.model import Linear
    base = artifact_home() / "milestones/cahokia-ii"
    state, leaves = inspect(base/pin, None)
    saved = json.loads((base/pin/"state.json").read_text())
    if saved["mlx"] != mx.__version__:
        raise ValueError("initialization MLX mismatch")
    mx.set_default_device(mx.cpu)
    key = mx.random.split(mx.random.key(saved["model"]["seed"]), 16)[15]
    initial = np.asarray(Linear(48, 768, key, residual=True).weight)
    weight = np.frombuffer(leaves["reader.weight"], dtype=np.float32).reshape(768, 48)
    rows = day_one()
    data, inputs = {}, {}
    for kind in CODES:
        inputs[kind], data[kind] = raw(rows, kind)
    fmt = saved.get("representation", "twos")
    actual = projection(inputs[fmt], rows, weight)
    before = projection(inputs["twos"], rows, initial)
    receipt = dict(update=state["update"], digest=state["state_digest"], version=fmt, mlx=mx.__version__,
                   rows=len(rows), numpy=np.__version__, initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                   initial=before, inputs=data, actual=actual)
    if fmt == VERSION:
        previous, old = inspect(base/"ii-pre-refinement", None)
        prior = np.frombuffer(old["reader.weight"], dtype=np.float32).reshape(768, 48)
        receipt["previous"] = previous["state_digest"]
        receipt["change_from_parent"] = np.linalg.norm(weight-prior, axis=0).tolist()
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True, choices=("first-2m", "broad-24h", "ii-pre-refinement", "ii-2h", "ii-6h"))
    args = parser.parse_args()
    with compute_session("ii-reader-analysis") as remaining:
        guard = ResourceGuard(artifact_home(), interval=0, power_telemetry_only=True)
        if guard.sample()[1] or remaining < 120:
            raise RuntimeError("insufficient analysis resources")
        print(json.dumps(analyze(args.pin), allow_nan=False, separators=(",", ":")))
