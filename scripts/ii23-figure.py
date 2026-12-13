"""Rebuild the II.3 paired outcome figure from the public aggregate only."""

import json
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[1]/"docs"/"figures"


def render(data):
    def counts(arm):
        r = arm["numerical"]["primary"]
        return [r["sign"], r["length"], r["place_hits"], r["exact"], r["follow_roots"],
                arm["original"]["joint"], sum(x["joint_pairs"] for x in arm["transfer"].values()),
                arm["actions"]["pairs"]]

    metrics = [
        ("Sign", 96), ("Decimal length", 96), ("Correct digit places", 290),
        ("Exact with turn", 96), ("Both genuine and swapped", 32),
        ("Original joint", 16), ("Complete base/edit pairs", 84), ("Separated actions", 128),
    ]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="536" viewBox="0 0 820 536" role="img" aria-labelledby="title desc">',
           '<title id="title">Cahokia II.3 • Numerical readout and autonomous behavior</title>',
           '<desc id="desc">Counts and share of each task denominator. The same frozen backbone before and after fitting the late readout.</desc>',
           '<rect width="820" height="536" rx="12" fill="#f7f9fa"/>',
           '<g font-family="system-ui,sans-serif" fill="#132f3c">',
           '<text x="25" y="38" font-size="22" font-weight="700">Cahokia II.3   /   Standard depth</text>',
           '<text x="25" y="64" font-size="14">Same 76,804 backbone  ·  16-key solve  ·  share of the denominator</text>',
           '<text x="25" y="101" font-weight="700">Supplied verified result</text>',
           '<text x="25" y="348" font-weight="700">Autonomous generation</text>']
    for j, (arm, color, label) in enumerate((("before", "#50657d", "Parent"),
                                            ("after", "#007663", "Step 512"))):
        out.append(f'<g fill="{color}"><text x="{635+85*j}" y="101" font-weight="700">{label}</text>')
        for i, ((metric, n), value) in enumerate(zip(metrics, counts(data[arm]), strict=True)):
            if not 0 <= value <= n:
                raise ValueError("invalid denominator")
            y = 128+43*i+(38 if i>=5 else 0)
            if j == 0:
                out.append(f'<text x="25" y="{y+6}" fill="#132f3c" font-size="15">{metric}</text>')
            top = y-10+j*12
            out.append(f'<rect x="244" y="{top}" width="360" height="9" fill="#e1e7ea"/>')
            out.append(f'<rect x="244" y="{top}" width="{360*value/n:.2f}" height="9"/>')
            out.append(f'<text x="{635+85*j}" y="{y+6}" font-size="15">{value}/{n}</text>')
        out.append('</g>')
    out.append('<text x="25" y="515" font-size="13">Three arithmetic cases per root. A swap success requires exact responses to both payloads within a case.</text></g></svg>')
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    (FIGURES/"ii23-screen.svg").write_text(render(json.loads((FIGURES/"ii23-screen.json").read_text())))
