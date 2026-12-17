"""Build a local, offline order explorer from the two completed CSVs and reports."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def orders(root,folder):
    with (root/folder/"orders.csv").open() as table:
        rows = sorted(csv.DictReader(table),key=lambda x:int(x["index"]))
    result = []
    for row in rows:
        a,b = row["source"],row["destination"]
        r = read(root/folder/f"{a}_{b}"/"report.json")
        assert r["success"] and r["source_empty"] and r["final_supported"]==199
        item = dict(a=a,b=b,err=round(1000*r["destination_xy_error_mm"],2),
                    lift=round(r["lift_mm"],3),grip=round(r["max_grip_drift_mm"],4),
                    support=round(r["before_release"]["floor_normal_N"],3),
                    sim=round(r["sim_s"],2),divider=r["divider_ticks"])
        if "scan" in r:
            s = r["scan"]
            assert s["success"] and s["decoded"]==r["expected"]
            item.update(code=s["decoded"],angle=r["angle_deg"],scan=round(s["elapsed_s"],3),
                        turns=[v["relative_j6_deg"] for v in s["samples"]])
        result.append(item)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    args = p.parse_args()
    stats = read(args.root/"verify.json")
    records = {k:orders(args.root,s["suite"]) for k,s in stats.items()}
    template = Path(__file__).with_name("orders.template.html").read_text(encoding="utf-8")
    bundle = dict(stats=stats,rows=records)
    target = args.root/"orders.html"
    with target.open("x",encoding="utf-8") as handle:
        handle.write(template.replace("/* EVIDENCE */",json.dumps(bundle,separators=(",",":"))))
    print(target,target.stat().st_size)
