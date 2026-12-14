"""Finite admission for one operator decision. There is no approval or autostart command."""

import math
import sqlite3
from contextlib import closing, contextmanager

from cahokia.campaign import (BROAD_BUDGET_SECONDS, STORAGE_CAP_GIB, ledger_report,
                               previous_phase_seconds)
from cahokia.data.ii23b import POLICIES
from cahokia.runtime import ii22, ii23_screen as screen
from cahokia.runtime.resources import GIB

ORIGIN = 321
ROOT = screen.HOME/"runs/ii23b"
DATA = ROOT/"semantic.json"
APPROVAL = ROOT/"operator.json"
HISTORICAL = ii22.ROOT/"docs/figures/ii23-screen.json"
CAP = {"prepare":75, "report":45, "train":240, "assessment":600}
PHASE = "ii23b-assessment"
SCOPES = {"matched":("A","B"), "candidate-only":("B",)}


def schedule(mode):
    arms=SCOPES[mode]
    return (["prepare"]+[arm+"-qualify" for arm in arms]+
            [arm+"-"+job for arm in arms for job in ("proof","continue","review")]+["report"])


def bucket(task):
    if task in ("prepare","report"):
        return "", task
    arm,job=task.split("-")
    return arm, "train" if job in ("proof","continue") else "assessment"


def phase(task):
    return screen.TRAIN if bucket(task)[1]=="train" else PHASE


def budget(mode, task, rows, campaign, broad):
    """All rows since the closed study count. Failures, interruptions and gaps close admission."""
    path=schedule(mode)
    if len(rows)>=len(path) or path[len(rows)]!=task:
        raise ValueError("repeated, incomplete or out-of-order II.3b session")
    used={}
    for i,(number,label,_,seconds,outcome) in enumerate(rows):
        k=bucket(path[i])
        if (number!=ORIGIN+1+i or label!=phase(path[i]) or outcome!="completed"
                or seconds is None or not math.isfinite(seconds) or seconds<=0):
            raise ValueError("unexpected, failed or interrupted ledger row")
        used[k]=used.get(k,0)+seconds
        if used[k]>=CAP[k[1]]:
            raise ValueError("screen allowance exhausted")
    # Unused seconds never migrate between arms or accounting classes.
    pending={bucket(t) for t in path[len(rows):]}
    room={k:CAP[k[1]]-used.get(k,0) for k in pending}
    if (not all(math.isfinite(x) for x in (campaign,broad)) or campaign<sum(room.values())
            or broad<sum(x for k,x in room.items() if k[1]=="train")
            or sum(used.values())+sum(room.values())>1800+1e-6):
        raise ValueError("cannot fund the complete comparison")
    return room[bucket(task)]


def ledger():
    with closing(sqlite3.connect((screen.HOME/"campaign.sqlite3").as_uri()+"?mode=ro", uri=True)) as db:
        last=db.execute("select max(id) from compute where id<=?",(ORIGIN,)).fetchone()[0]
        if last!=ORIGIN:
            raise ValueError("missing ledger boundary")
        return db.execute("select id,phase,start_utc,seconds,outcome from compute where id>? order by id",
                          (ORIGIN,)).fetchall()


def request(mode, revision):
    if ii22.sha(HISTORICAL)!="003686735ed489014da852851b353918ef7f18e80c115613e489a267f7eefd2b":
        raise ValueError("historical evidence changed")
    reference=screen.read_json(HISTORICAL)
    old=reference["policy"]
    if old!=screen.policy(old["revision"]) or reference["reader_pass"] or reference["integrated_pass"]:
        raise ValueError("unrecognized II.3 release")
    return dict(scope=mode, arms={a:POLICIES[a] for a in SCOPES[mode]},
                frozen=old, historical=ii22.sha(HISTORICAL), revision=revision, ledger_origin=ORIGIN,
                approval="II.3b only, fresh adapter per arm in listed order, no backbone updates",
                caps=CAP, steps=512, seed=20261213, solver=16, last_adapter=reference["final"],
                protocol=ii22.sha(ii22.ROOT/"docs/evaluation.md"))


def authenticate(mode, token):
    decision=request(mode,ii22.revision())
    if (not APPROVAL.is_file() or APPROVAL.is_symlink() or ii22.sha(APPROVAL)!=token
            or screen.read_json(APPROVAL)!=decision):
        raise ValueError("requires a separate exact operator receipt")
    return decision


def receipts(mode, decision, token, rows):
    prior={}
    for job,row in zip(schedule(mode)[:len(rows)],rows,strict=True):
        r=screen.read_json(ROOT/(job+".json"))
        if (row[:3]!=(r["ledger_row_id"],phase(job),r["ledger_start_utc"])
                or row[4]!="completed" or not r["verified"] or r["task"]!=job
                or r["policy"]!=decision or r["approval"]!=token or not r["passed"]
                or r["previous"]!={k:ii22.sha(ROOT/(k+".json")) for k in prior}):
            raise ValueError("changed or unsuccessful prior session")
        prior[job]=r
    return prior


@contextmanager
def session(mode, task, token):
    decision=authenticate(mode,token)
    past=ledger()
    campaign=ledger_report()
    charged=sum(r[3] for r in past if r[1]==screen.TRAIN and r[3] is not None)
    if (campaign["open_session"] or
            abs(previous_phase_seconds(screen.TRAIN)-charged-103910.70574191801)>1e-5 or
            abs(previous_phase_seconds("managed-broad-pretraining")-119818.63793429504)>1e-5):
        raise ValueError("unexpected campaign boundary")
    broad=BROAD_BUDGET_SECONDS-sum(previous_phase_seconds(p) for p in
                                   ("managed-broad-pretraining",screen.TRAIN))
    seconds=budget(mode,task,past,campaign["remaining_budget_seconds"],broad)
    prior=receipts(mode,decision,token,past)
    if (ROOT/(task+".json")).exists() or (task=="prepare" and DATA.exists()):
        raise ValueError("existing screen artifacts")
    # Retain the normal temporary reserve plus 256 MiB for both readouts and receipts.
    if (screen.storage()>(STORAGE_CAP_GIB-2-.25)*GIB or
            any((ROOT/arm).exists() for arm in SCOPES[mode] if arm+"-proof" not in prior)):
        raise RuntimeError("insufficient room or existing arm artifacts")
    def register(revision):
        if decision["revision"]!=revision:
            raise ValueError("source changed")
        return decision
    train=phase(task)==screen.TRAIN
    with screen.guarded_session(task,phase(task),train,ROOT,lambda:seconds,register) as (record,check):
        if (ledger()[:-1]!=past or record["ledger_row_id"]!=ORIGIN+len(past)+1
                or record["available"]<seconds or authenticate(mode,token)!=decision):
            raise ValueError("campaign changed during admission")
        record.update(approval=token,previous={k:ii22.sha(ROOT/(k+".json")) for k in prior})
        if prior and ii22.sha(DATA)!=prior["prepare"]["dataset"]:
            raise ValueError("changed frozen prefix")
        yield record,check,prior
        if not record.get("passed") or ii22.sha(APPROVAL)!=token:
            raise ArithmeticError("unqualified result")
