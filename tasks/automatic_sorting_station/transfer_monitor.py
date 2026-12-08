"""Nonterminal measurements during a native green-box simulation attempt."""

import json


class TransferMonitor:
    def __init__(self, output, report, clock):
        self.path = output / "transfer_events.jsonl"
        self.path.touch(exist_ok=False)
        self.clock = clock
        self.counts = {}
        report["transfer_monitor"] = {"mode": "record_and_continue", "file": self.path.name,
                                      "event_counts": self.counts}

    def record(self, kind, message, **measurements):
        self.counts[kind] = self.counts.get(kind, 0) + 1
        event = {"t_s": self.clock(), "kind": kind, "message": str(message), **measurements}
        with self.path.open("a") as stream:
            print(json.dumps(event, allow_nan=False), file=stream)


def record_or_raise(owner, kind, error, **measurements):
    monitor = getattr(owner, "transfer_monitor", None)
    if monitor is None:
        raise error
    monitor.record(kind, error, **measurements)
