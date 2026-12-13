"""Run one isolated Planner per variant. Each planner has process-global catalogues."""

import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/hb/runs"
VARIANTS = ("original", "autodan-turbo", "tap", "flipattack")


def build(item):
    i, dataset = item
    ports = os.environ["PORTS"].split(",")
    for s in range(3):
        if (WORK / "build" / dataset / f"seed{s}" / "tree.json").exists():
            continue
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/hb_retry.py"),
                dataset,
                str(s),
                ports[i % len(ports)],
            ],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(build, enumerate(VARIANTS)))
