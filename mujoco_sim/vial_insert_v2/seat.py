"""Matched constant seating allowance. This module runs in a dedicated process."""
import argparse
import hashlib
import json
from pathlib import Path

from . import trial


class Seat(trial.Insert):
    def wait(self, phase, commands):
        super().wait(phase, commands)
        if phase == "fine":
            # Only the final 1 mm segment uses the lower endpoint. The
            # controller has no access to the injected Z error or floor load.
            self.motion.bias[2] -= self.s.cfg.allowance_mm/1000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips", choices=["slim"], required=True)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    settings = json.loads((args.out/"case.json").read_text())
    settings["seat_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    trial.Insert = Seat
    raise SystemExit(int(not trial.execute(args.out/"result", args.tips, settings)))
