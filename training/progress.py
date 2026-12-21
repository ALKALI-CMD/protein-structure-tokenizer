"""Summarize an uninterrupted initial window of training from the JSON log."""
import argparse
import json
from pathlib import Path
import statistics
import time


def summary(log, steps):
    updates = {}
    restored = False
    for line in log.read_text().splitlines():
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        restored |= item.get("restored") == 1
        if "grad" in item and item["step"] <= steps:
            updates[item["step"]] = item
    if set(updates) != set(range(1, steps + 1)):
        return None
    rows = [updates[i+1] for i in range(steps)]
    window = min(20, steps//2)
    first = statistics.mean(r["loss"] for r in rows[:window])
    last = statistics.mean(r["loss"] for r in rows[-window:])
    return dict(steps=steps, window=window, first_loss=first, last_loss=last,
                loss_decreased=last < first, restored=restored,
                min_codes=min(r["codes"] for r in rows),
                last_codes=rows[-1]["codes"], last_entropy_bits=rows[-1]["entropy"],
                max_grad=max(r["grad"] for r in rows),
                median_seconds=statistics.median(r["seconds"] for r in rows[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--timeout", type=int, default=0, help="Seconds to wait for updates")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("At least two steps required")
    deadline = time.monotonic() + args.timeout
    while True:
        result = summary(args.log, args.steps)
        if result:
            print(json.dumps(result, indent=2))
            break
        if time.monotonic() >= deadline:
            raise SystemExit("Incomplete training window")
        time.sleep(30)
