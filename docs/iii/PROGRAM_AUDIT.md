# Testing the support check for reductions

**An incorrect program can earn `probed` support.** For example, on the public test inputs (−10, 4, 9), a program that loads the first literal agrees with a full minimum reduction. It also agrees when the registered checker perturbs one input by one or replaces it with zero. Move the minimum to the second address with (5, −7, 9) and the programs return 5 and −7 respectively. The mirrored maximum example returns −5 instead of 7. Both failures reproduce under the bundled bounded WASM engine.

## Scope of the reproduced result

The [stress test](../../scripts/iii_reduction_audit.py) exercises the deterministic [scenario generator](../../src/cahokia/iii/events.py) at its first rendering in each research namespace. Each of 64 roots contributes a minimum and a maximum. These are deliberately incorrect programs evaluated against public generator outputs. **No trained model participates.** Admission can replenish a whole evaluation root, so this test makes no claim about the exact inputs on any checkpoint.

| Generator and operation | Load winner scored `probed` | At least one omission scored `probed` | Omission programs scored `probed` |
| --- | ---: | ---: | ---: |
| Standard minimum | 18/64 | 59/64 | 134/192 |
| Standard maximum | 17/64 | 62/64 | 142/192 |
| **Standard combined** | **35/128** | **121/128** | **276/384** |
| Transfer minimum | 21/64 | 60/64 | 141/190 |
| Transfer maximum | 14/64 | 61/64 | 138/191 |
| **Transfer combined** | **35/128** | **121/128** | **279/381** |

The first test loads the first occurrence of the winning value. The second drops one strictly nonwinning address at a time, retaining all others in order and rebuilding legal register references. The second column of results counts each request at most once. The final column counts every attempted omission. List lengths vary and one transfer minimum has a tie. The two namespace totals coincide for the request-level figures, but the constituent cases differ.

The [supplemental check](../../scripts/iii_program_audit.py) found a counterexample for **1,021/1,021** incorrect tapes, including those already rejected by the registered method. It proved structural equivalence for **256/256** reversed complete reductions. These controls test specific failure modes. They do not establish the sensitivity of the audit to arbitrary incorrect programs.

## A second classification alongside the registered one

The original [support function](../../src/cahokia/iii/execution.py), [scoring rules](../../src/cahokia/iii/scoring.py) and [Binding criteria](BINDING.md) retain their registered meanings. A registered supported exact answer still needs success on the same request. Never silently replace any registered result with a supplemental count.

| Supplemental finding | Evidence and limits |
| --- | --- |
| Reference | The invoked instructions exactly match the valid reference. |
| Structural | The normalized result and ordered overflow checks agree for all signed 32-bit inputs at the given arity. |
| Counterfactual | All tested statuses and values agree. Each referenced input has an isolated, valid change of result in the test set. This is finite support. |
| Unresolved | No witness of disagreement, but the finite check did not establish the required input effects. Missing tapes are reported separately. |
| Inequivalent | A concrete input gives a different status or signed value. A missing or invalid instruction sequence cannot substitute for a legitimate zero. |

The proof expands every register read at its actual instruction, accounting for initial constants and later overwrites. A pure minimum or maximum subtree is a set of its normalized terms. Reordering, regrouping and repeating an address preserve that extremum. Different literal addresses remain distinct even when their original values match. Nested extrema of the opposite kind stay separate. Addition and multiplication may exchange arguments. Reassociation could alter intermediate overflow, so every potentially overflowing write, including unused ones, must agree in order. Subtraction and comparison remain ordered. This is a sufficient proof method for equality of status and integer value. Equivalent programs may have different tapes, costs, intermediate traces, final opcodes and return features.

If the proof is inconclusive, the checker runs both tapes with the real [WASM executor](../../src/cahokia/compute/program.py). Challenges include moving each address to a unique minimum and maximum against equal competitors, moving the old winner, altering omitted inputs, rotations, reversal, ties, signed limits and zeros. It compares overflow in either direction. Each demonstrated disagreement has an executable witness. Finite testing cannot prove general equivalence.

## Reproduction

The [public aggregate](../figures/iii-reduction-audit.json) contains counts, public identities and no individual tapes. The [regression suite](../../tests/iii/test_program_audit.py) also covers mixed operations, offset arithmetic, invalid and missing instructions, identical values at distinct addresses, unused overflowing writes, an overwritten register and alternate valid trees.

```sh
set -e -o pipefail
uv run --frozen python -m unittest tests.iii.test_program_audit
uv run --frozen python -m scripts.iii_reduction_audit | cmp - docs/figures/iii-reduction-audit.json
```
