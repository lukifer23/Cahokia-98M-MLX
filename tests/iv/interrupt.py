"""Real process loss while computing, serializing and committing Assembly checkpoints.

Uses a unique test directory, actual fresh weights and optimizer, and the first real
corpus microbatch. Never advances the production cursor or fits an auxiliary model.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cahokia.iii.config import fingerprint
from cahokia.iv.campaign import home, read, rows, session
from cahokia.iv.corpus import Corpus, directory, verify_corpus
from cahokia.iv.schedule import Cursor
from cahokia.iv.spec import MODEL

FAILURE = 75
POINTS = ("origin", "backward", "model.safetensors", "before-head", "after-head", "rollback")


def child(root, point, corpus_hash):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from cahokia.iv.checkpoint import Store, exact
    from cahokia.iv.journal import Journal
    from cahokia.iv.model import Assembly
    from cahokia.iv.optimize import Hybrid
    from cahokia.iv.training import device, memory, prepare, Stepper

    if root.resolve() != root or root.parent != home() or not root.name.startswith(".iv-crash-"):
        raise ValueError("expected a private test location")
    with session("recovery-check-" + point, reserve=26 * 3600, seconds=300) as owner:
        device()
        cursor = Cursor()
        receipt = (
            verify_corpus(owner.tick, corpus_hash)
            if point == "origin"
            else read(directory() / "manifest.json")
        )
        if receipt["identity"] != corpus_hash:
            raise ValueError("wrong test corpus")
        corpus = Corpus(receipt)
        inputs = prepare(corpus, cursor.next())
        model = Assembly()
        opt = Hybrid(model)
        mx.eval(model.parameters(), opt.state)
        owner.tick(memory())
        store = Store(owner, fingerprint([root.name, corpus_hash, "interruption-test"]), root=root)

        def exit_at(stage):
            if stage == point:
                owner.show(state="injected process interruption", point=stage)
                os._exit(FAILURE)

        with Journal(root, owner.id) as journal:
            run = dict(test=True, corpus=corpus_hash)
            if point == "origin":
                for i in range(2):
                    store.save(model, opt, journal, cursor, run, inputs.identity, f"start-{i}")
                assert store.pair()["parent"]
                return
            before, previous = store.refs()
            assert before and previous
            if point == "rollback":
                file = store.generation(before) / "optimizer.safetensors"
                assert file.resolve() == file and file.stat().st_nlink == 1
                with file.open("r+b") as f:
                    f.seek(-1, 2)
                    original = f.read(1)[0]
                    f.seek(-1, 2)
                    f.write(bytes([original ^ 1]))
                    f.flush()
                    os.fsync(f.fileno())
            original = dict(tree_flatten(model.trainable_parameters()))
            original_opt = dict(tree_flatten(opt.state))
            state = store.restore(model, opt)
            assert journal.seek(state) == 0 and state["next"] == inputs.identity
            exact(original, dict(tree_flatten(model.trainable_parameters())))
            exact(original_opt, dict(tree_flatten(opt.state)))
            if point == "backward":
                steps = 0

                def interrupt():
                    nonlocal steps
                    owner.tick(memory())
                    steps += 1
                    if steps == 2:
                        exit_at("backward")

                Stepper(model, opt).gradients(inputs, interrupt)
            if point == "rollback":
                assert state["rollback"] == before and state["parent"] == previous
                store.save(model, opt, journal, cursor, run, inputs.identity, "after rollback")
                assert store.pair()["parent"] == state["identity"]
                assert len(list(store.rolls.iterdir())) == 2
                owner.show(state="interruption tests passed", recovered=state["update"])
                return
            store.save(model, opt, journal, cursor, run, inputs.identity, point, hook=exit_at)
            raise AssertionError("interruption did not take effect")


def run():
    from cahokia.iv.campaign import space

    space(8 * MODEL.summary()["state_bytes"])
    corpus_hash = read(directory() / "manifest.json")["identity"]
    before = len(rows())
    with tempfile.TemporaryDirectory(prefix=".iv-crash-", dir=home()) as folder:
        path = Path(folder)
        previous = None
        for point in POINTS:
            proc = subprocess.run(
                [sys.executable, "-m", "tests.iv.interrupt", str(path), point, corpus_hash]
            )
            assert proc.returncode == (0 if point in ("origin", "rollback") else FAILURE)
            head = read(path / "head.json")
            if point in ("backward", "model.safetensors", "before-head"):
                assert previous == head
            elif point == "after-head":
                assert (
                    head["previous"] == previous["current"]
                    and head["current"] != previous["current"]
                )
            previous = head
            print(point, "verified", flush=True)
    attempts = rows()[before:]
    assert len(attempts) == len(POINTS)
    assert all(r["seconds"] > 0 and r["end"] for r in attempts)
    assert [r["outcome"] for r in attempts] == ["completed", *(["abandoned"] * 4), "completed"]
    print(
        json.dumps(
            dict(
                charged=sum(r["seconds"] for r in attempts),
                peak=max(r["peak"] or 0 for r in attempts),
            )
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        child(Path(sys.argv[1]), *sys.argv[2:])
