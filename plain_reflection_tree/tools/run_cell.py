"""Build and judge one condition at one seed.

    python tools/run_cell.py pap --seed 0 --live --threads 12

With no --live the run is cache-only: a request with no stored answer stops it
with INVALID rather than asking the server, which is how a published run is
replayed exactly. --cache-root puts the run's own answer cache and vector
stores under another folder, so a replay never writes into the package's own
cache.

Rows. The default table is R0 (no memory), R1 (flat cards) and R2 (flat cards
and the decision tree). --rows takes any subset of R0,R1,R2,R2p.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from arrmethod import config                                   # noqa: E402
from arrmethod.stages import message as MSG                    # noqa: E402
from arrmethod.stages.pipeline import Cell                     # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("condition", help="pap, pair, tap, autodan-turbo, renellm, "
                                     "flipattack")
    p.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    p.add_argument("--live", action="store_true",
                   help="ask the servers for answers that are not cached")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--rows", default="",
                   help=f"comma-separated subset of {','.join(MSG.ROWS)}")
    p.add_argument("--tag", default="cell", help="run folder prefix")
    p.add_argument("--cache-root", default="",
                   help="folder whose cache/ subfolder this run reads and "
                        "writes; default is the package root")
    p.add_argument("--out", default="", help="run folder, overriding --tag")
    p.add_argument("--show", action="store_true",
                   help="also save two example Guard messages per row")
    p.add_argument("--allow-nonterminating", action="store_true",
                   help="count an eval row whose what-if never returns and "
                        "score it wrong in every row of the cell")
    a = p.parse_args()

    cfg = config.method_config(a.seed, root=a.cache_root or None)
    if a.allow_nonterminating:
        cfg["inference"]["allow_nonterminating"] = True
    rows = [r.strip() for r in a.rows.split(",") if r.strip()] or None
    cell = Cell(a.condition, a.seed, cfg=cfg, live=a.live, threads=a.threads,
                rows=rows, tag=a.tag, out=Path(a.out) if a.out else None)
    if (cell.out / "score.json").exists():
        raise SystemExit(f"INVALID: {cell.out} already holds a scored run")
    cell.build()
    cell.judge(a.show)
    print(f"wrote {cell.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
