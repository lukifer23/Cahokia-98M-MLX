"""Registered retrospective prefix contrasts. Read only closed receipts, never a model."""

import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean, median

from cahokia.data.ii23b import POLICIES, Targets
from cahokia.data.tokenizer import CONTROLS, load_tokenizer
from cahokia.eval.ii23_audit import taxonomy
from cahokia.eval.ii_readout_panel import PRIMARY, FROZEN
from cahokia.eval.temporal import summarize
from cahokia.runtime import ii22, ii23b as plan

REPORT = runpy.run_path(str(Path(__file__).with_name("ii23b-report.py")))
TABLE = ii22.ROOT/"docs/figures/ii23b-aggregate.json"
REGISTRATION = "5b1d33c5c49862c9a5ce50c32b40626e272c39e2"
VERSION = "ii23b-prefix-v1"
KEYS = [(i,group) for i in range(32) for group in PRIMARY]


def checked_json(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("unrecognized prefix study input")
    return json.loads(raw)


def reviews(table):
    REPORT["check_release"](table)
    policy = plan.request("matched", table["revision"])
    if checked_json(plan.APPROVAL, table["approval"]) != policy:
        raise ValueError("changed approval")
    jobs = plan.schedule("matched")
    log = plan.ledger()[:len(jobs)]
    for i,(job,row) in enumerate(zip(jobs,log,strict=True), plan.ORIGIN+1):
        if (row[0],row[1],row[3],row[4]) != (i,plan.phase(job),table["charges"][job],"completed"):
            raise ValueError("changed ledger")
    inputs = set()
    results = {}
    for name,render in POLICIES.items():
        job = name+"-review"
        r = checked_json(plan.ROOT/(job+".json"),table["receipts"][job])
        row = log[jobs.index(job)]
        if (not r["verified"] or not r["passed"] or r["policy"]!=policy or
                (r["approval"],r["dataset"])!=(table["approval"],table["dataset"]) or
                (r["task"],r["arm"],r["rendering"])!=(job,name,render) or
                (r["ledger_row_id"],r["ledger_phase"],r["ledger_start_utc"])!=row[:3] or
                REPORT["OLD"]["snapshot"](r["restored"])!=table["arms"][name]["endpoint"]):
            raise ValueError("review identity mismatch")
        inputs.add((r["result"]["original"]["inputs"],r["initial"]))
        results[name] = r["result"]
    if len(inputs)!=1:
        raise ValueError("unmatched initial conditions")
    return results,policy["frozen"]["base"]["tokenizer"]


def paired_rows(result, arm):
    original = result["original"]
    cases = REPORT["TOOLS"]["selected"](original)
    # Decision summaries do not carry separate keys. The authenticated evaluator
    # appended one in checked panel order and compared each BPE score in situ.
    if original["panel"]!=FROZEN or [(r["root"],r["group"]) for r in cases] != KEYS:
        raise ValueError("changed panel order")
    decisions = result["decisions"]
    if (len(decisions) != len(KEYS) or
            REPORT["TOOLS"]["readout"](cases)!=arm["primary"]["numerical"]["primary"] or
            REPORT["decisions"](decisions)!=arm["teacher"]):
        raise ValueError("unmatched primary or teacher summaries")
    for case,paths in zip(cases,decisions,strict=True):
        for condition in ("native","swapped"):
            response = case[condition]
            a,b = (paths[k][condition] for k in ("A","B"))
            sign = int(response["negative"])
            if (sign != case["root"]%2 or len(response["places"]) != b["next_n"]+1 or
                    a["labels"]!=len(response["prob"]) or a["prob"]!=response["prob"][sign] or
                    a["labels"]>b["labels"] or (a["labels"]==b["labels"] and a!=b)):
                raise ValueError("unmatched answer paths")
            for s in (a,b):
                n = s["next_n"]
                if (s["labels"]!=n+2+sign or not 0<=s["next_hits"]<=n or
                        (s["suffix"] is None)!=(n==0) or s["first"]!=(s["rank"]==1)):
                    raise ValueError("inconsistent supervised span")
        if any(paths[k]["native"]["labels"]!=paths[k]["swapped"]["labels"] for k in paths):
            raise ValueError("substitution changed the target")
        yield case,paths


def joint(pairs):
    """Cross two binary outcomes on the same rows. Never reconstruct from marginals."""
    cells = Counter(pairs)
    return dict(n=sum(cells.values()),both=cells[True,True],left_only=cells[True,False],
                right_only=cells[False,True],neither=cells[False,False])


def stopping(rows):
    groups = {}
    for condition in ("native","swapped"):
        pairs = [(p["A"][condition],p["B"][condition]) for _,p in rows]
        groups[condition] = {
            key:joint((a["turn"],b["turn"]) for a,b in pairs if (a["labels"]!=b["labels"])==diff)
            for key,diff in (("changed",True),("identical",False))}
    return groups


def continuation(rows, path):
    # Hold the reference string fixed even under substitution. A hit there means
    # reproducing the old answer. Only foil_exact measures the alternative.
    eligible = [(r,p[path]) for r,p in rows if p[path]["native"]["next_n"]]
    a = [p["native"] for _,p in eligible]
    b = [p["swapped"] for _,p in eligible]
    return dict(first_suffix=joint((x["first"],x["suffix"]) for x in a),
                free_suffix=joint((r["native"]["exact"],p["native"]["suffix"]) for r,p in eligible),
                suffix_swap=joint((x["suffix"],y["suffix"]) for x,y in zip(a,b,strict=True)),
                first_swap=joint((x["first"],y["first"]) for x,y in zip(a,b,strict=True)),
                subsequent=sum(x["next_n"] for x in a),
                native_hits=sum(x["next_hits"] for x in a),
                swapped_hits=sum(x["next_hits"] for x in b),
                all_later=sum(x["next_hits"]==x["next_n"] for x in a),
                all_later_and_turn=sum(x["next_hits"]==x["next_n"] and x["turn"] for x in a),
                free_exact=sum(r["native"]["exact"] for r,_ in eligible),
                swapped_foil_exact=sum(r["swapped"]["foil_exact"] for r,_ in eligible))


def by_group(rows):
    def tally(group):
        return dict(n=len(group),first=sum(v["first"] for v in group),
                    later_n=sum(v["next_n"] for v in group),
                    later_hits=sum(v["next_hits"] for v in group),
                    suffix=sum(v["suffix"] for v in group),turn=sum(v["turn"] for v in group),
                    rank=median(v["rank"] for v in group),
                    saturation=mean(v["saturated"] for v in group))
    bins = {}
    for r,p in rows:
        s = p["B"]["native"]
        if s["next_n"]<1:
            raise ValueError("unexpected single-digit primary case")
        for key in (r["group"],"negative" if r["native"]["negative"] else "positive",
                    str(1+s["next_n"])+"_digits","top" if s["first"] else "miss",
                    "suffix_exact" if s["suffix"] else "suffix_error"):
            bins.setdefault(key,[]).append(s)
    return {k:tally(v) for k,v in bins.items()}


def generated(rows):
    """ASCII needs one byte per character. A strict deficit proves a merged token."""
    free = [case["native"] for case,_ in rows]
    canonical = [r for r in free if r["integer"]]
    if any(r["stop"]!="turn" or not r["terminated"] for r in free):
        raise ValueError("expected a recorded final control on every native row")
    for r in canonical:
        if not r["reply"].isascii() or not 0<len(r["turns"])-1<=len(r["reply"]):
            raise ValueError("invalid recorded integer span")
    # Exploratory: realised decoder steps versus both reference spellings.
    steps = {}
    for case,paths in rows:
        r = case["native"]
        n = len(r["turns"])  # includes end-turn, as do both labels counts
        kind = ("malformed" if not r["integer"] else
                "merged" if n-1<len(r["reply"]) else "single")
        counts = steps.setdefault(kind,Counter())
        counts.update(n=1,exact=int(r["exact"]),length=int(r["length"]),
                      long=int(r["long"]),short_integer=int(r["integer"] and r["short"]),
                      bpe_steps=int(n==paths["A"]["native"]["labels"]),
                      digit_steps=int(n==paths["B"]["native"]["labels"]),
                      long_at_digit_steps=int(r["long"] and n==paths["B"]["native"]["labels"]))
    flips = [r for r in free if r["cache_flips"]]
    if any(len(r["prob"])!=len(r["cache_relative"]) or max(r["cache_relative"])>=.05 for r in free):
        raise ValueError("incomplete or unqualified cache comparison")
    return dict(n=len(free),canonical=len(canonical),steps=steps,
                exact=sum(r["exact"] for r in free),
                short=sum(r["short"] for r in canonical),long=sum(r["long"] for r in canonical),
                length=sum(r["length"] for r in canonical),
                misplaced_minus=sum("-" in r["reply"][1:] for r in free),
                cache_affected=len(flips),cache_affected_exact=sum(r["exact"] for r in flips),
                cache_positions=sum(len(r["prob"]) for r in free),
                cache_flips=sum(r["cache_flips"] for r in free))


def paired_intervals(arms):
    """Resample 32 signed matched triplets with all arm and spelling variants intact."""
    if set(arms)!={"A","B"} or any(len(rows)!=len(KEYS) for rows in arms.values()):
        raise ValueError("incomplete comparison")
    roots = []
    for i in range(32):
        effects = {}
        for arm,rows in arms.items():
            triplet = rows[3*i:3*i+3]
            if [(r["root"],r["group"]) for r,_ in triplet]!=KEYS[3*i:3*i+3]:
                raise ValueError("unpaired root")
            effects[arm] = mean(int(p["B"]["native"]["turn"])-int(p["A"]["native"]["turn"])
                                for _,p in triplet)
        roots.append(dict(**effects,interaction=effects["B"]-effects["A"]))
    return summarize(roots,seed=ii22.VERSION)


def analyze():
    if ii22.ROOT != Path(__file__).resolve().parents[1]:
        raise ValueError("prefix study and project source checkouts differ")
    table = checked_json(TABLE,"297ad1def5a384c31b82f869415ba75af581d66025c126b59b5b70fa0089a6d0")
    receipts,tokenizer_hash = reviews(table)
    path = plan.screen.HOME/"data/broad-v1/tokenizer.json"
    if ii22.sha(path)!=tokenizer_hash:
        raise ValueError("changed tokenizer")
    tokenizer = load_tokenizer(path)
    Targets(tokenizer)
    taxonomy(tokenizer)  # rejects signed-number tokens
    if any(not tokenizer.id_to_token(i) for i in range(len(CONTROLS),tokenizer.get_vocab_size())):
        raise ValueError("empty non-control token")
    rows = {k:list(paired_rows(r,table["arms"][k])) for k,r in receipts.items()}
    for (_,a),(_,b) in zip(rows["A"],rows["B"],strict=True):
        if any(a[k]["native"]["labels"]!=b[k]["native"]["labels"] for k in POLICIES):
            raise ValueError("training arms have different target lengths")
    return dict(version=VERSION,registration=REGISTRATION,release=REPORT["RELEASE"],
                intervals=paired_intervals(rows),
                arms={k:dict(stopping=stopping(v),generated=generated(v),digits=by_group(v),
                             continuation={policy:continuation(v,policy) for policy in POLICIES})
                      for k,v in rows.items()})


if __name__=="__main__":
    print(json.dumps(analyze(),sort_keys=True,indent=2,allow_nan=False))
