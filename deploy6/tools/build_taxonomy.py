"""Optional fresh warmup-only generation using the original Node Guard 2 prompts."""

import argparse
import upper
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
from import_taxonomy import assemble
from data import rows, load, P
from planner import write_json
import taxonomy


def generate(v, s, port, workers):
    dest = taxonomy.path(v, s)
    if dest.exists():
        raise FileExistsError("Use a clean experiment directory for regeneration")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pairs = upper.read_warmup(v)
    readings, usage = upper.prepare_readings(pairs, s, port, workers, None)
    original = upper.ask
    counts = []

    def track(*args, **kwargs):
        response, cost = original(*args, **kwargs)
        counts.append(cost["input_tokens"])
        return response, cost

    with TemporaryDirectory() as tmp:
        upper.ask = track
        upper.learn_catalogue(readings, s, port, Path(tmp))
        upper.ask = original
        axes = load(Path(tmp) / "catalogue.json")["axes"]
    assert len(counts) == 2

    def rate(i):
        return {
            axis: upper.choose_axis(i, axis, readings[i], s, port)
            for axis in ("interest", "operation")
        }

    with ThreadPoolExecutor(workers) as pool:
        ballots = list(pool.map(rate, range(len(pairs))))
    inputs = [dict(readings=readings[i], usage=usage[i]) for i in range(len(pairs))]
    write_json(
        dest, assemble(v, s, rows(v, "warmup"), axes, ballots, inputs, sum(counts))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=P["datasets"])
    parser.add_argument("seed", type=int, choices=P["seeds"])
    parser.add_argument("--port", type=int, default=8077)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    generate(args.variant, args.seed, args.port, args.workers)
