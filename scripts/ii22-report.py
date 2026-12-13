"""Compare authenticated paired receipts from the one managed serialization screen."""

import json
import math
import runpy
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median

from cahokia.campaign import artifact_home
from cahokia.eval.ii_readout_panel import PRIMARY, FROZEN
from cahokia.eval.temporal import summarize
from cahokia.runtime import ii22 as plan

HERE = Path(__file__).resolve().parent
HOME = artifact_home()
METRICS = runpy.run_path(str(HERE/"ii-readout.py"))["metrics"]


def selected(data, group="primary", depth=2):
    families = PRIMARY if group=="primary" else (group,)
    rows = [r for r in data["numbers"] if r["depth"]==depth and r["group"] in families]
    n = 8 if group=="zero" else 32
    expected = {(i,f) for i in range(32) if n==32 or i%4==0 for f in families}
    if len(rows)!=len(expected) or {(r["root"],r["group"]) for r in rows}!=expected:
        raise ValueError("incomplete paired readout")
    return rows


def readout(rows, key="native", alt="swapped"):
    m = METRICS([r[key] for r in rows])
    m.pop("greedy_end")
    m.pop("prefixes")
    m["place_hits"] = sum(x["right"] for x in m["places"])
    m["place_n"] = sum(x["n"] for x in m["places"])
    m["negative_outputs"] = sum(r[key]["integer"] and r[key]["reply"].startswith("-") for r in rows)
    m["distinct_replies"] = len({r[key]["reply"] for r in rows})
    m["largest_reply_count"] = max(Counter(r[key]["reply"] for r in rows).values())
    m["correct_roots"] = len({r["root"] for r in rows if r[key]["exact"]})
    if alt:
        m["follow_roots"] = len({r["root"] for r in rows if r[key]["exact"] and r[alt]["foil_exact"]})
        m["changed"] = sum((r[key]["reply"],r[key]["stop"]) != (r[alt]["reply"],r[alt]["stop"]) for r in rows)
        m["discrimination"] = mean(r[key]["margin"]-r[alt]["margin"] for r in rows)
        m["swapped_exact"] = sum(r[alt]["foil_exact"] for r in rows)
    return m


def calls(rows):
    need = [r for r in rows if r["required"]]
    other = [r for r in rows if not r["required"]]
    joint = [r for r in need if all(r[k] for k in ("called","ok","correct","exact","terminated"))]
    return dict(joint_relation=dict(Counter(r["relation"] for r in joint)),n=len(rows), required=len(need), recall=sum(r["called"] for r in need),
                false=sum(r["called"] for r in other), direct=sum(r["exact"] for r in other),
                ok=sum(r["ok"] for r in need), correct=sum(r["correct"] for r in need),
                joint=len(joint),
                exact=sum(r["exact"] for r in rows), p_marker=mean(r["probability"] for r in rows))


def aggregate(data):
    original = data["original"]
    base = calls(original)
    direct = [r for r in original if not r["required"] and r["family"]!="clock"]
    if (base["n"],base["required"],len(direct)) != (32,16,12):
        raise ValueError("original denominator")
    base["direct_numeric"] = calls(direct)["exact"]
    by_family = {f:calls([r for r in original if r["family"]==f]) for f in sorted({r["family"] for r in original})}
    actions = data["actions"]
    if len(actions)!=128 or any(a["required"] or not b["required"] for a,b in actions):
        raise ValueError("action pairing")
    action = calls([r for pair in actions for r in pair])
    action["pairs"] = sum(not a["called"] and b["called"] for a,b in actions)
    crossed = {}
    for key in ("add","lookup"):
        rows = [r for r in data["crossed"] if r["family"]==key]
        if len(rows)!=128:
            raise ValueError("clock panel")
        crossed[key] = dict(**calls(rows),supplied=sum(r.get("supplied_exact",False) for r in rows),
                            all_clocks_exact=sum(all(t["exact"] for t in rows[i:i+4]) for i in range(0,128,4)))
    transfer = {}
    for family,group in data["transfer"].items():
        if len(group)!=28:
            raise ValueError("transfer denominator")
        keys = ("base_value","edit_value","paired_value","paired_exact","paired_supplied_value")
        transfer[family] = {k:sum(r[k] for r in group) for k in keys}
        transfer[family]["joint_pairs"] = sum(r["base_joint"] and r["edit_joint"] for r in group)
    if sum(map(len,data["transfer"].values()))!=84:
        raise ValueError("incomplete transfer")
    timing = {k:dict(n=len(v), correct=sum(r["correct_transition"] for r in v),
                     incorrect=sum(r["incorrect_transition"] for r in v),missing=sum(r["missing"] for r in v),
                     accuracy=mean(r["individual"] for r in v)) for k,v in data["temporal"].items()}
    numerical = {k:readout(selected(data,k)) for k in ("primary",*PRIMARY,"reserved","boundary","zero")}
    novel = selected(data,"novel")
    for key in ("neutral","missing","copy"):
        numerical[key] = readout(novel,key,"neutral_swap" if key=="neutral" else None)
    for depth in (1,3):
        numerical["novel"+str(depth)] = readout(selected(data,"novel",depth))
    return dict(language=data["language"], original=base, families=by_family,actions=action,crossed=crossed,
                transfer=transfer,temporal=timing,numerical=numerical, polarity=data["sign"])


def movement(before, after):
    roots = defaultdict(list)
    for a,b in zip(selected(before),selected(after),strict=True):
        if (a["root"],a["group"])!=(b["root"],b["group"]):
            raise ValueError("unpaired numerical contrast")
        def discr(x):
            return x["native"]["margin"]-x["swapped"]["margin"]
        roots[a["root"]].append(dict(discrimination=discr(b)-discr(a),
                                     exact=b["native"]["exact"]-a["native"]["exact"],
                                     places=sum(b["native"]["places"])-sum(a["native"]["places"])))
    pairs = [{k:mean(x[k] for x in group) for k in group[0]} for group in roots.values()]
    if len(pairs)!=32 or any(len(g)!=3 for g in roots.values()):
        raise ValueError("incomplete readout roots")
    return summarize(pairs,seed=plan.VERSION)


def shifts(a,b):
    return dict(corrections=sum(y and not x for x,y in zip(a,b,strict=True)),
                regressions=sum(x and not y for x,y in zip(a,b,strict=True)))


def transitions(before,after):
    def original(data):
        return [r["exact"] for r in data["original"] if r["family"]=="clock"]
    def temporal(data):
        return [r["correct_transition"] for f in sorted(data["temporal"]) for r in data["temporal"][f]]
    def matches(data,d):
        return [r["native"]["exact"] for r in selected(data,"novel",d)]
    return dict(clock=shifts(original(before),original(after)),
                temporal=shifts(temporal(before),temporal(after)),
                depth={str(d):shifts(matches(after,1),matches(after,d)) for d in (2,3)})


def gates(old,new,change,diff):
    scores = new["numerical"]
    main = scores["primary"]
    n,low,_ = change["discrimination"]
    if (main["n"],main["place_n"],main["positive"]["n"],main["negative"]["n"]) != (96,290,48,48):
        raise ValueError("unexpected numerical denominators")
    reader = dict(exact=main["exact"]>=4 and main["correct_roots"]>=3, novel=scores["novel"]["exact"]>=1,
                  recomposed=scores["recomposed"]["exact"]>=1, swaps=main["follow_roots"]>=2,
                  discrimination=n>=.10 and low>0, places=main["place_hits"]>=55,
                  sign=main["sign"]>=60 and min(main[k]["sign"] for k in ("positive","negative"))>=24,
                  length=main["length"]>=44, termination=main["terminated"]>=91)
    base = new["original"]
    reg = new["transfer"]["registers"]
    lang = new["language"]
    retention = dict(required=base["recall"]>=11, false=base["false"]<=3, direct=base["direct_numeric"]>=2,
                     lookup=new["crossed"]["lookup"]["exact"]>=60, registers=reg["base_value"]>=26,
                     paired=reg["paired_value"]>=22, supplied=reg["paired_supplied_value"]>=26,
                     language=lang["bits_per_original_byte"]<=1.42270*1.02,
                     python=lang["by_domain"]["code"]["bits_per_original_byte"]<=1.28873*1.02,
                     clock=diff["clock"]["regressions"]==0)
    integration = dict(joint=base["joint"]>=2, pairs=sum(f["joint_pairs"] for f in new["transfer"].values())>=2,
                       actions=new["actions"]["pairs"]>=4, temporal=diff["temporal"]["corrections"]>=2,
                       false=base["false"]<=old["original"]["false"])
    return dict(reader=reader, retention=retention, integration=integration,
                useful_depth=any(v["corrections"]-v["regressions"]>=2 for v in diff["depth"].values()))


def documents(a,b):
    if len(a)!=len(b) or len(a) not in (24,64,72):
        raise ValueError("wrong language sample size")
    for x,y in zip(a,b,strict=True):
        if any(x.get(k)!=y.get(k) for k in ("document_id","domain","targets","utf8_bytes")):
            raise ValueError("language document mismatch")
    def pooled(g):
        return math.fsum(x["loss_nats"] for x in g)/math.log(2)/sum(x["utf8_bytes"] for x in g)
    return dict(n=len(a), before=pooled(a),after=pooled(b),
                improved=sum(y["loss_nats"]<x["loss_nats"] for x,y in zip(a,b)),
                worse=sum(y["loss_nats"]>x["loss_nats"] for x,y in zip(a,b)))


def ledger(number,phase,start=None):
    with closing(sqlite3.connect(f"file:{HOME}/campaign.sqlite3?mode=ro",uri=True)) as db:
        row = db.execute("select start_utc,phase,outcome,seconds from compute where id=?", (number,)).fetchone()
    if not row or (start and row[0]!=start) or row[1:3]!=(phase,"completed") or not row[3]>0:
        raise ValueError("unverified accounting")
    return dict(ledger=number,seconds=row[3])


def replay(data, count, check):
    from cahokia.compute.decimal import DecimalEngine
    from cahokia.compute.integers import strict_literals
    from cahokia.data.tokenizer import load_tokenizer, encode_text
    from cahokia.eval import ii_serialization as serial
    tok = load_tokenizer(HOME/"data/broad-v1/tokenizer.json")
    digest, panel = serial.panel(tok,check)
    held = serial.exclusions(tok,check)
    engine = DecimalEngine()
    if digest!=FROZEN or serial.inspect(tok,engine,held,check)["windows"][160]["sha256"]!=plan.PREFIX:
        raise ValueError("unrecognized labels")
    supervised, values, runs = set(), set(), set()
    counts = Counter()
    for i in range(count):
        batch = serial.examples(i,held[0])
        targets = fields = called = neutral = 0
        for item in batch:
            c = item.case
            if c.answer!="unknown":
                supervised.add(int(c.answer))
            if c.program:
                out = serial.verified(engine,c)
                values.add(out.value)
                runs.add((c.program,strict_literals(c.text)))
            call = bool(c.program) and not item.neutral
            counts["neutral" if item.neutral else "program" if call else "direct"] += 1
            targets += len(encode_text(tok,c.answer))+1+int(call)
            if call:
                fields += sum(1 for _ in serial.labels(c.program))
            called += call
            neutral += bool(item.neutral)
        step = data[5*i+4]
        if (step["useful_targets"],step["program_fields"],step["required_calls"],step["neutral_supplied"]) != (
                targets,fields,called,neutral):
            raise ValueError("event accounting disagreement")
        counts.update(targets=targets,fields=fields)
        check()
    for name in ("novel","reserved","recomposed"):
        rows = [t for t in panel if t.group==name]
        counts[name+"_value_hits"] = sum(int(t.case.answer) in supervised for t in rows)
        counts[name+"_foil_hits"] = sum(int(t.foil.answer) in supervised for t in rows)
        counts[name+"_decomposition_hits"] = sum((t.case.program,strict_literals(t.case.text)) in runs for t in rows)
    if any(counts[k] for k in ("novel_value_hits","novel_foil_hits","reserved_value_hits",
                               "reserved_foil_hits","recomposed_decomposition_hits")):
        raise ValueError("changed generalization support")
    return dict(counts,distinct=len(values))


def throughput(rows,seconds):
    def profile(group):
        latency = sum(r["update_seconds"] for r in group)
        result = dict(n=len(group), seconds=latency, mean_ms=latency*1000/len(group),
                      loss=mean(r["loss"] for r in group), clipped=sum(r["clip_scale"]<1 for r in group),
                      gradient=median(r["gradient_norm"] for r in group),
                      multiplier=median(r["clip_scale"] for r in group))
        for k in ("data_seconds","forward_backward_seconds","gradient_norm_seconds","optimizer_seconds"):
            result[k] = sum(r[k] for r in group)
        return result

    kinds = defaultdict(list)
    for r in rows:
        kinds[r["stream"]].append(r)
        kinds[r["stream"]+str(r["depth"])].append(r)
    system = [r["system"] for r in rows if "system" in r]
    def bounds(k):
        a = [s[k] for s in system if s.get(k) is not None]
        return [min(a),max(a)] if a else None
    natural = len(kinds["text"])*4096
    synced = sum(r["update_seconds"] for r in rows)
    events = kinds["events"]
    quarters = [profile(events[i:i+40]) for i in range(0,len(events),40)]
    return dict(event_blocks=quarters,groups={k:profile(v) for k,v in kinds.items()}, charged=seconds, synchronized=synced,
                matched=[r["matched_latency_ratio"] for r in rows if "matched_latency_ratio" in r],
                charged_rate=natural/seconds, sync_rate=natural/synced, peak=max(r["peak_bytes"] for r in rows),
                active=max(r["active_bytes"] for r in rows), samples=len(system),
                swap=bounds("swap_used_mib"), memory_free=bounds("memory_free_percent"),
                free_disk=bounds("free_disk_gib"), thermal=sum(bool(s.get("thermal_warning")) for s in system))


def outgoing(data, end):
    for k,v in data["language"].items():
        if end[k]!=v:
            raise ValueError("outgoing language mismatch")
    for family,v in end["events"].items():
        rows = [r for r in data["original"] if family=="all" or r["family"]==family]
        a = calls(rows)
        check = dict(cases=a["n"],calls=a["recall"]+a["false"],required=a["required"],
                     false_calls=a["false"],correct_value=a["correct"],exact=a["exact"],
                     execution_ok=sum(r["ok"] for r in rows),terminated=sum(r["terminated"] for r in rows),
                     canonical=sum(r["relation"]=="canonical" for r in rows))
        if any(v[k]!=x for k,x in check.items()):
            raise ValueError("outgoing behavior mismatch")
    if "all" not in end["events"]:
        raise ValueError("missing outgoing cases")


def supplemental(number, data, mode):
    path = plan.directory()/f"{number}-{mode}.json"
    r = json.loads(path.read_bytes())
    if (any(r[k]!=data[k] for k in ("pin","manifest","state","tokenizer","update","mlx","size"))
            or r["ledger_row_id"]!=number or not r["verified"] or r["mode"]!=mode
            or r["result"]["panel"]!=FROZEN):
        raise ValueError("unpaired controls")
    obs = r["result"]
    groups = defaultdict(list)
    for row in obs["rows"]:
        groups[row["wording"]].append(row)
    if sorted(groups)!=list(range(5)) or len(obs["cache"])!=12:
        raise ValueError("incomplete control")
    for i,group in groups.items():
        if [r["root"] for r in group]!=list(range(32)):
            raise ValueError("reordered controls")
        if i>1:
            continue
        for a,b in zip(group,selected(data["result"],"novel"),strict=True):
            for p,q in (("native","neutral" if i else "native"),("swapped","neutral_swap" if i else "swapped")):
                if any(a[p][k]!=b[q][k] for k in ("nll","margin","reply","stop")):
                    raise ValueError("control differs from primary")
    def stats(rows):
        native = readout(rows)
        removed = readout(rows,"removed",None)
        contrast = defaultdict(list)
        for x in rows:
            contrast[x["root"]].append(x["native"]["margin"]-x["swapped"]["margin"])
        interval = summarize([dict(discrimination=mean(xs)) for xs in contrast.values()],seed=plan.VERSION)
        return dict(native=native,removed=removed,paired=interval)
    return dict(**ledger(number,"ii22-post",r["ledger_start_utc"]),commit=r["commit"],digest=plan.sha(path),
                wording=obs["wording"], causal=obs["causal"], passed=sum(x["passed"] for x in obs["cache"]),
                maximum=max(x["full"] for x in obs["cache"]), standard=stats(groups[0]),neutral=stats(groups[1]),
                trained_templates=stats(groups[2]+groups[3]+groups[4]))


def training(record, after, check):
    private = plan.directory()
    checkpoint = HOME/"milestones/cahokia-ii/ii22-screen"
    state = json.loads((checkpoint/"state.json").read_bytes())
    if (state["update"]!=after["update"] or state["state_digest"]!=after["state"]
            or plan.sha(checkpoint/"complete.json")!=after["manifest"] or state["source_commit"]!=record["commit"]):
        raise ValueError("wrong post-review state")
    inspect = runpy.run_path(str(HERE/"ii-state.py"))["inspect"]
    parent, tracked = inspect(checkpoint.with_name("ii-2h"),None)
    check()
    endpoint,_ = inspect(checkpoint,tracked)
    check()
    interim = json.loads((private.parent/"ii22"/"rolling-76809.json").read_bytes())
    if [r["update"] for r in interim] != [plan.BASE+1,plan.BASE+5]:
        raise ValueError("missing initial proof")
    logs = []
    for path in sorted((HOME/"runs/managed/cahokia-ii").glob("*-hybrid.jsonl")):
        with path.open() as f:
            header = json.loads(f.readline())
            if header.get("events")==plan.VERSION:
                logs.append((header,[json.loads(line) for line in f],plan.sha(path)))
    if len(logs)!=2:
        raise ValueError("need exactly two worker logs")
    sessions,steps,saves = [],[],[]
    for (head,log,digest),previous in zip(logs,(parent,interim[1]),strict=True):
        if (head["source_commit"]!=record["commit"] or head["source_dirty"]
                or head["approval"]!=state["approval"] or head["decision"]!=state["decision"]
                or head["sources"]!=state["sources"] or plan.fingerprint(head["sources"])!=record["sources"]
                or head["start_update"]!=previous["update"] or head["tokenizer_sha256"]!=after["tokenizer"]
                or head["dataset_prefix_sha256"]!=state["dataset_prefix_sha256"]):
            raise ValueError("unrecognized session")
        restore = log[0]
        if (restore["verified"]!=previous["state_digest"] or restore["update"]!=previous["update"]
                or restore["next_source_cursor"]!=previous["next_source_cursor"]
                or restore["next_event_cursor"]!=previous["next_event_cursor"]
                or tuple(restore["next"])!=plan.stream(previous["update"])):
            raise ValueError("wrong restore")
        sessions.append(dict(**ledger(head["ledger_row_id"],"managed-ii-broad",head["ledger_start_utc"]),
                             start=previous["update"],log_sha256=digest,restored=previous["state_digest"]))
        for r in log:
            if "checkpoint" in r:
                saves.append(dict(update=int(Path(r["checkpoint"]).name[1:13]),seconds=r["seconds"],state=r["state_digest"]))
            if "stream" not in r:
                continue
            update = plan.BASE+len(steps)
            event,cursor,depth = plan.stream(update)
            if ((r["update"],r["stream"],r["cursor"],r["depth"]) !=
                    (update+1,"events" if event else "text",cursor if event else cursor*4096,depth)
                    or r["predicted_programs"] or (not event and r["useful_targets"]!=4096)
                    or not all(math.isfinite(r[k]) for k in ("loss","gradient_norm","update_seconds"))
                    or r["peak_bytes"]>11*2**30):
                raise ValueError("unexpected or unsafe update")
            steps.append(r)
    if ([x["update"] for x in saves]!=[plan.BASE+1,plan.BASE+5,plan.BASE+6,state["update"]]
            or saves[-1]["state"]!=after["state"] or len(steps)!=state["update"]-plan.BASE
            or any(x["state"]!=r["state_digest"] for x,r in zip(saves[:2],interim))):
        raise ValueError("unexpected durability")
    final = logs[-1][1]
    completed = next((r for r in final if r.get("evaluation")=="after"),None)
    if completed:
        if completed["update"]!=after["update"]:
            raise ValueError("wrong outgoing identity")
        outgoing(after["result"],completed)
    seconds = sum(s["seconds"] for s in sessions)
    if seconds>plan.SECONDS:
        raise ValueError("training over budget")
    with closing(sqlite3.connect(f"file:{HOME}/campaign.sqlite3?mode=ro",uri=True)) as db:
        charged = db.execute("SELECT id FROM compute WHERE phase='managed-ii-broad' AND id>? AND id<=? ORDER BY id",
                             (plan.parent_state()["ledger_row_id"],state["ledger_row_id"])).fetchall()
    if charged!=[(s["ledger"],) for s in sessions]:
        raise ValueError("unmatched training charge")
    prefix = replay(steps,len(steps)//5,check)
    if (state["event_targets_seen"]-193649,state["event_fields_seen"]-226901)!=(prefix["targets"],prefix["fields"]):
        raise ValueError("wrong exposure")
    natural = [r for r in steps if r["stream"]=="text"]
    runpy.run_path(str(HERE/"audit-dynamics.py"))["source_counts"](state,natural)
    recent = {str(n):dict(sum((r["source_counts"] for r in natural[-n:]),Counter()))
              for n in (10,25,50,100,250,len(natural)) if n<=len(natural)}
    since_code = next((i for i,r in enumerate(reversed(natural)) if r["source_counts"]["code"]),None)
    return dict(sources=recent,since_code=since_code,sessions=sessions, saves=saves, prefix=prefix, state=endpoint, parent_l2=parent["l2"],
                timed_exit=bool(completed), performance=throughput(steps,seconds),
                event_targets_seen=state["event_targets_seen"], event_fields_seen=state["event_fields_seen"])


def report(post,first,last,check):
    directory = plan.directory()
    record = json.loads((directory/"decision.json").read_bytes())
    operator = json.loads((directory/"operator.json").read_bytes())
    if (operator["decision"]!=plan.sha(directory/"decision.json") or record["parent"]!=plan.PARENT
            or record["state"]!=plan.DIGEST or record["recipe"]!=plan.VERSION or record["prefix"]!=plan.PREFIX):
        raise ValueError("receipt mismatch")
    q,repair = plan.checked_review(record["repair"],"repair")
    f,parent = plan.checked_review(record["baseline"],"parent")
    g = directory/f"{post}-post.json"
    after = json.loads(g.read_bytes())
    if (not after["verified"] or after["mode"]!="post" or after["ledger_row_id"]!=post
            or after["pin"]!="ii22-screen" or parent["commit"]!=record["commit"] or parent["size"]!=plan.DELTA
            or plan.sha(q)!=record["repair_sha"] or plan.sha(f)!=record["baseline_sha"]
            or any(after[k]!=parent[k] for k in ("commit","tokenizer","mlx","size"))):
        raise ValueError("incompatible reviews")
    a,b = parent["result"],after["result"]
    if any(r["panel"]!=FROZEN or r["inputs"]!=record["inputs"] or len(r["numbers"])!=232 for r in (a,b)):
        raise ValueError("changed examples")
    costs = [dict(**ledger(r["ledger_row_id"],phase,r["ledger_start_utc"]),sha256=plan.sha(file),
                  mode=r["mode"],peak=r["peak"]) for r,file,phase in (
                  (repair,q,"ii22-diagnostic"), (parent,f,"ii22-diagnostic"), (after,g,"ii22-post"))]
    old,new = aggregate(a),aggregate(b)
    paired = movement(a,b)
    diff = transitions(a,b)
    evidence = training(record,after,check)
    docs = {k:documents(a[k],b[k]) for k in ("documents","repositories")}
    for domain in a["language"]["by_domain"]:
        docs[domain] = documents(*[[x for x in d["documents"] if x["domain"]==domain] for d in (a,b)])
    from cahokia.eval import confirmation
    intervals = dict(repositories=confirmation.paired(a["repositories"],b["repositories"],True))
    intervals["language"] = confirmation.paired(*[
        [dict(row,document_id=i) for i,row in enumerate(d["documents"])] for d in (a,b)])
    controls = [supplemental(num,raw,mode) for num,raw,mode in (
        (first,parent,"control-parent"),(last,after,"control-post"))]
    if any(controls[0][key]!=controls[1][key] for key in ("commit","wording")):
        raise ValueError("mismatched controls")
    result = repair["result"]
    checks = {k:result[k] for k in ("depths","causal","candidate")}
    checks.update(commit=repair["commit"], vjp=result["kernel"]["vjp"],
                  ratios={k:v["ratio"] for k,v in result["timing"].items()},
                  failures={str(n):sum(not r["passed"] for r in result["rows"] if r["size"]==n)
                            for n in (32,16)})
    return dict(repair=checks,intervals=intervals, controls=controls, commit=record["commit"],parent=plan.PARENT,outputs=costs,inputs=record["inputs"],
                rules=record["rules"],panel=FROZEN,recipe=plan.VERSION,candidate=plan.PREFIX,
                before=old,after=new,paired=paired,documents=docs,transitions=diff,
                gates=gates(old,new,paired,diff),training=evidence)


if __name__ == "__main__":
    import argparse
    import time
    from cahokia.campaign import compute_session, previous_phase_seconds
    from cahokia.runtime.resources import ResourceGuard
    from cahokia.runtime.supervisor import status

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("post",type=int)
    parser.add_argument("first",type=int)
    parser.add_argument("last",type=int)
    args = parser.parse_args()
    if status("cahokia-ii")["worker_lock_held"] or previous_phase_seconds("ii22-post")>490:
        raise SystemExit("worker active or insufficient time")
    with compute_session("ii22-post") as remaining:
        start = time.monotonic()
        budget = min(remaining,600-previous_phase_seconds("ii22-post"))
        guard = ResourceGuard(HOME,interval=5,power_telemetry_only=True)

        def check():
            _,reason = guard.sample()
            if reason or time.monotonic()-start>budget-40:
                raise RuntimeError(reason or "insufficient time")

        check()
        data = report(args.post,args.first,args.last,check)
        check()
        print(json.dumps(data,sort_keys=True,allow_nan=False,indent=2))
