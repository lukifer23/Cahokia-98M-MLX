"""Reserve familiar expression and correction templates on new roots and identifiers."""

from collections import Counter
from dataclasses import asdict

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import fingerprint
from .campaign import home, read
from .checkpoint import checked, publish
from .material import build_world, location, prompt_hash


def retain(tokenizer, material, tick):
    path = home() / "familiar.json"
    if path.exists():
        data = checked(path)
        if data["material"] != material["identity"]:
            raise ValueError("different retention set")
        return data
    seed = read(location() / "salt.json")["value"]
    seen = {prompt_hash(item["text"]) for item in read(home() / "practical.json")["examples"]}
    for name in material["panels"]:
        seen.update(
            prompt_hash(case["text"])
            for group in read(location() / (name + ".json"))["groups"]
            for case in group
        )
    engine = DecimalEngine()
    metrics = Counter()
    groups = []
    for i in range(128):
        tick()
        family = "revision" if i % 2 == 0 else "register"
        rows, _ = build_world(
            tokenizer, engine, "calibrate", ("familiar", seed, i), family, 2, 256, seen, metrics
        )
        seen.update(prompt_hash(c.text) for c in rows)
        groups.append([asdict(c) for c in rows])
    return publish(
        path,
        dict(
            material=material["identity"],
            groups=groups,
            exclusions=metrics,
            prompts=fingerprint(sorted(seen)),
        ),
    )
