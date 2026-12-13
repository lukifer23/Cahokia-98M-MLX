"""CPU-only linear algebra for verified FP32 reader and clock leaves. No model construction."""

import numpy as np

from cahokia.config import WIDTH
from cahokia.eval import temporal

GROUPS = dict(low=slice(0, 15), extension=slice(15, 32), opcode=slice(32, 40),
              status=slice(40, 44), length=slice(44, 48))


def bf16(x):
    """Nearest-even BF16, widened back to FP32 for summaries."""
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ArithmeticError("expected finite FP32 projections")
    u = x.view(np.uint32)
    return ((u+0x7fff+((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def distances(x, y):
    d = np.linalg.norm(x-y, axis=1)
    cosine = np.sum(unit(x)*unit(y), axis=1)
    return dict(pairs=len(x), median_l2=float(np.median(d)), min_l2=float(d.min()),
                median_cosine=float(np.median(cosine)), identical=int((d == 0).sum()))


def collisions(rows):
    # Distinct observed feature vectors only. Canonicalize signed zero before byte equality.
    rows = np.ascontiguousarray(rows+np.float32(0))
    packed = rows.view(np.dtype((np.void, rows.shape[1]*rows.itemsize)))
    return len(rows)-len(np.unique(packed))


def spectrum(matrix):
    s = np.linalg.svd(matrix.astype(np.float64), compute_uv=False)
    p = s**2
    p /= p.sum()
    nonzero = p[p > 0]
    return dict(singular_values=s.tolist(), first_energy=float(p[0]),
                effective_energy_rank=float(np.exp(-(nonzero*np.log(nonzero)).sum())))


def geometry(weight, initial, support):
    # Same canonical support at all checkpoints, including values learned after the opening pin.
    columns = weight.T
    x = np.array(list(support), dtype=np.float32)
    y = x @ columns
    b = bf16(y)
    # Condition on sign using actual presentation frequencies, including the repeated opening.
    f = np.asarray(list(support.values()), dtype=np.float64)
    values = b.astype(np.float64)
    center = np.average(values, axis=0, weights=f)
    total = np.sum(f[:, None]*(values-center)**2)
    between = 0.
    for negative in (0, 1):
        mask = x[:, 31] == negative
        mean = np.average(values[mask], axis=0, weights=f[mask])
        between += f[mask].sum()*np.sum((mean-center)**2)
    del values
    normed = bf16(b/np.sqrt(np.mean(b*b, axis=1, keepdims=True)+np.float32(1e-5)))
    high = unit(columns[15:32].astype(np.float64))
    cos = (high @ high.T)[np.triu_indices(17, 1)]
    groups = {}
    for name, section in GROUPS.items():
        contrib = (x[:, section] @ columns[section]).astype(np.float64)
        groups[name] = dict(squared_weight_share=float((columns[section]**2).sum()/(weight**2).sum()),
                            projected_rms=float(np.sqrt(np.mean(contrib**2))),
                            centered_rms=float(np.sqrt(np.mean((contrib-contrib.mean(axis=0))**2))))
    # Compare only actual ADD, status ok, single-instruction inputs from the observed support.
    lookup = {}
    for i, vector in enumerate(support):
        if vector[34] and vector[40] and vector[44:] == (1, 0, 0, 0):
            value = sum(z << j for j, z in enumerate(vector[:31])) - (vector[31] << 31)
            lookup[value] = i
    pairs = {"adjacent_positive": [], "adjacent_negative": [], "opposite": [], "cross_zero": []}
    for v, i in lookup.items():
        if v+1 in lookup:
            key = "cross_zero" if v == -1 else "adjacent_positive" if v >= 0 else "adjacent_negative"
            pairs[key].append((i, lookup[v+1]))
        if v > 0 and -v in lookup:
            pairs["opposite"].append((i, lookup[-v]))
    effects = {}
    for label, indices in pairs.items():
        ia, ib = np.array(indices).T
        effects[label] = distances(b[ia], b[ib])
    positive = [i for v, i in lookup.items() if v > 0]
    negative = [i for v, i in lookup.items() if v < 0]
    for label, ix in (("positive", positive), ("negative", negative)):
        effects[label+"_rms"] = float(np.sqrt(np.mean(b[ix]**2)))
    return dict(l2=float(np.linalg.norm(weight.astype(np.float64))), **spectrum(weight),
                column_l2=np.linalg.norm(columns, axis=1).tolist(),
                column_change_from_opening=np.linalg.norm((weight-initial).T, axis=1).tolist(),
                sign_extension_cosine=dict(min=float(cos.min()), median=float(np.median(cos)), max=float(cos.max())),
                groups=groups, distinct=len(x), between_sign_fraction=float(between/total),
                duplicate_projections=dict(fp32=collisions(y), bf16=collisions(b),
                    isolated_bf16_rms_proxy=collisions(normed)), observed_add=effects)


def time_projection(weight):
    """One-second resolution before the residual, on the frozen temporal scenario inputs."""
    scenarios = list(temporal.scenarios())
    def inputs(label):
        return np.array([[0, 0, 1, *s.variants[label].clock.features()] for s in scenarios], dtype=np.float32)
    output = {}
    for left, right in (("before", "equal"), ("equal", "after")):
        a, b = inputs(left), inputs(right)
        y, z = a @ weight.T, b @ weight.T
        output[left+"_"+right] = dict(features=distances(a, b), fp32=distances(y, z),
                                      bf16=distances(bf16(y), bf16(z)))
    return output


def inspect_weights(tensors, support, reference_inputs, observed):
    if set(observed) != {532, 64622} or not observed.keys() <= tensors.keys() or len(reference_inputs) != 8:
        raise ValueError("both archived Standard profiles are required")
    result = {}
    initial = np.frombuffer(tensors[532]["reader.weight"], dtype=np.float32).reshape(WIDTH, 48)
    previous = None
    for update, state in sorted(tensors.items()):
        reader = np.frombuffer(state["reader.weight"], dtype=np.float32).reshape(WIDTH, 48)
        clock = np.frombuffer(state["clock.weight"], dtype=np.float32).reshape(WIDTH, 15)
        result[update] = dict(reader=geometry(reader, initial, support), clock=time_projection(clock))
        if previous is not None:
            result[update]["column_change_from_prior"] = np.linalg.norm((reader-previous).T, axis=1).tolist()
        previous = reader
        if update in observed:
            projected = bf16(np.asarray(reference_inputs, dtype=np.float32) @ reader.T)
            rms = np.sqrt(np.mean(projected**2, axis=1))
            target = np.asarray(observed[update])
            if rms.shape != target.shape or not np.allclose(rms, target, rtol=.002):
                raise ArithmeticError("CPU projection disagrees with archived marker magnitudes")
            result[update]["archive"] = dict(n=len(rms), max_relative_rms_error=float(np.max(abs(rms/target-1))))
    x = np.asarray(list(support), dtype=np.float64)
    return dict(numpy=np.__version__, input_rank=int(np.linalg.matrix_rank(x)), snapshots=result)
