"""Use the real preparation state, save/reload the actual origin, run a bundled CLI and discard the test copies."""

import gc
from pathlib import Path
import tempfile
import subprocess

import mlx.core as mx

from cahokia.iii.config import fingerprint
from cahokia.iv.campaign import session, home
from cahokia.iv.checkpoint import Store, checked, exact
from cahokia.iv.course import Course, inputs, provisional, environment
from cahokia.iv.delivery import assemble, clean_process
from cahokia.iv.journal import Journal
from cahokia.iv.model import Assembly
from cahokia.iv.optimize import Hybrid
from cahokia.iv.schedule import Cursor, phases
from cahokia.iv.training import device, memory
from cahokia.iv.worker import preflight, frozen
from cahokia.iv.instruction import next_post


def verify(owner, root):
    def tick():
        if owner.tick(memory(), training=True):
            raise InterruptedError(owner.pause)

    host = device()
    corpus, material, schedule = inputs(tick)
    checks = checked(home() / "engineering.json")
    course = Course(corpus, schedule, checks["capacity"])
    target = provisional(corpus)["target"]
    c = Cursor(target, sum(phases(target)))
    while item := next_post(c, target, schedule):
        c = c.advance(item)
    assert c.instruction == len(schedule["units"]) and c.replay == (c.instruction + 7) // 8
    print("checked supervised cursor", c, flush=True)
    store = Store(
        owner, fingerprint(["integration", host, environment(), material["identity"]]), root=root
    )
    with Journal(root, owner.id) as journal:

        def open_fresh():
            model = Assembly()
            opt = Hybrid(model)
            cursor, run, state = preflight(
                owner, model, opt, journal, store, course, provisional(corpus), tick
            )
            assert (
                cursor == Cursor() and state["next"]["work"] == course.prepare(cursor, run).identity
            )
            return model, opt, state

        model, opt, state = open_fresh()
        first = frozen(model, opt)
        del model, opt
        model, opt, loaded = open_fresh()
        assert loaded == state
        exact(frozen(model, opt), first)
        del first, model, opt
    policy = dict(temperature=1.0, threshold=0.5)
    assemble(owner, store, state, "engineering", policy)
    gc.collect()
    mx.clear_cache()
    try:
        traces = clean_process(
            owner,
            root / "exports" / "engineering",
            max_new=5,
            prompts=[
                "A box holds 24 spools. Return the count.",
                "I gave 7 of my 18 stamps away. What's left?",
                "What is the weather like?",
            ],
        )
    except subprocess.CalledProcessError as exc:
        print(exc.stderr, flush=True)
        raise
    assert len(traces["traces"]) == 3
    tick()
    owner.show(state="fresh export verified", requests=len(traces["traces"]))
    print("independent CLI startup and bounded traces passed", flush=True)


if __name__ == "__main__":
    with session("bundle-test", reserve=34 * 3600, seconds=600) as owner:
        with tempfile.TemporaryDirectory(dir=home(), prefix=".iv-serve-") as root:
            verify(owner, Path(root))
