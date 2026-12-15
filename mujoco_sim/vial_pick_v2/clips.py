"""Render every first fault in bounded groups with the exact matching tool."""
import json
from pathlib import Path
import subprocess
import sys

from vial_task import model
from vial_robust import clips


def videos(root, groups):
    jobs = {}
    for group in groups:
        base = root / group
        for path in sorted(base.glob("*/result/report.json")):
            r = json.loads(path.read_text())
            case = path.parent.parent
            if not r["success"] and not (case/"motion.mp4").exists():
                jobs.setdefault(r["settings"].get("relief") or "slim", []).append(case)
    for asset, cases in jobs.items():
        for i in range(0,len(cases),6):
            subprocess.run(["timeout", "-k", "2", "55", sys.executable, "-m",
                            "vial_pick_v2.clips", "render", asset, *cases[i:i+6]], check=True)


if __name__ == "__main__":
    if sys.argv[1]=="render":
        if sys.argv[2]!="slim":
            model.SLIM_ASSET = Path(sys.argv[2]).resolve()
        del sys.argv[1:3]
        clips.main()
    else:
        videos(Path(sys.argv[1]), sys.argv[2:])
