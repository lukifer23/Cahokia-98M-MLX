"""Single-use, sequential routing test. No production worker or transition authority."""

import argparse
import json

from cahokia.iii.accounting import entries, exclusive, budget
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, write_json
from scripts.iii_pair.__main__ import run
from . import study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="cmd", required=True)
    subs.add_parser("status")
    subs.add_parser("results")
    subs.add_parser("propose").add_argument("job", choices=study.JOBS)
    subs.add_parser("run").add_argument("--approve", required=True)
    args = cli.parse_args()
    base = study.home()
    if args.cmd == "status":
        status = base / "routing" / "status.json"
        result = dict(
            training=check(read_json(status)) if status.exists() else None,
            budget=budget(entries()),
            completed=sorted(p.stem for p in (base / "completed").glob("*.json")),
        )
    else:
        with exclusive(run_path() / "run.lock"):
            if args.cmd == "propose":
                result, *_ = study.proposal(args.job)
                path = item(base / "plans", result["identity"])
                if not path.exists():
                    write_json(path, result)
                check(read_json(path), result["identity"])
            elif args.cmd == "run":
                plan = check(read_json(item(base / "plans", args.approve)), args.approve)
                result = run(args.approve, *study.proposal(plan["job"]), study=study)
            else:
                final = study.outcome("report-routing")
                rows = [r for r in entries() if r["id"] <= final["ledger"]]
                done, review = study.history(rows)
                report = study.evidence("report-routing")
                if (report["decision"] != final["decision"] or report["ledger"] != final["ledger"]
                        or report["checkpoint"] != study.outcome("routing")["result"]
                        or report["passed"] != all(report["gates"].values())):
                    raise ValueError("unverified decision")
                result = dict(report=report, charges=review, budget=budget(rows), receipts=done)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
