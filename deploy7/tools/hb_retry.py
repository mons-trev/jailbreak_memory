"""Route incomplete JSON from the planner to its existing invalid-response retry path."""

from pathlib import Path
import sys, os

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import planner

validate = planner.valid_description


def complete(obj):
    return (
        isinstance(obj, dict)
        and all(k in obj for k in ("label", "test", "block", "allow"))
        and validate(obj)
    )


if __name__ == "__main__":
    planner.valid_description = complete
    variant, seed, port = sys.argv[1:]
    base = root / "runs/hb/runs"
    planner.run(variant, int(seed), int(port), base / "build", 32, base / "neutral")
