"""Build the R1 reflection snapshot from locally supplied calibration arrays."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .card_reader import EPS, eligible, evidence, unit
from .case_reader import control_limits, top3


def load_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def validated_history(path, name, version):
    data = load_arrays(path)
    if data["version"].item() != version:
        raise ValueError(f"{name} history belongs to a different Policy Memory")
    size = len(data["p"])
    if (
        any(data[k].shape != (size, 768) for k in ("x", "z"))
        or any(data[k].shape != (size,) for k in ("p", "g", "y", "group"))
        or data["c"].shape != (size, 12)
        or not np.isin(data["p"], [-1, 0, 1]).all()
        or not np.isin(data["y"], [0, 1]).all()
        or data["c"].dtype.kind not in "iu"
        or not ((0 <= data["c"]) & (data["c"] < 80)).all()
        or not (np.diff(np.sort(data["c"], axis=1), axis=1) > 0).all()
    ):
        raise ValueError(f"Invalid {name} history arrays")
    valid = data["p"] >= 0
    if not all(np.isfinite(data[k]).all() for k in ("x", "z", "g")) or not all(
        (np.linalg.norm(data[k][valid], axis=1) > EPS).all() for k in ("x", "z")
    ):
        raise ValueError(f"Invalid embeddings or margins in {name} history")
    if np.any((data["p"] == 0) & (data["g"] > 0)) or np.any(
        (data["p"] == 1) & (data["g"] < 0)
    ):
        raise ValueError(f"Inconsistent {name} verdict/margin sign")
    return data


def geometry(warm, arrays, version):
    rules, normal_vectors = arrays["rule_embeddings"], arrays["normal_embeddings"]
    if (
        rules.shape != (160, 768)
        or normal_vectors.shape != (1024, 768)
        or not all(
            np.isfinite(v).all() and (np.linalg.norm(v, axis=1) > EPS).all()
            for v in (rules, normal_vectors)
        )
    ):
        raise ValueError(
            "Expected 160 alternating rule embeddings and 1,024 normal references"
        )
    x, z = unit(warm["x"]), unit(warm["z"])
    rule = unit(rules)
    sides = ((x + rule)[::2] - (x + rule)[1::2]) / 2
    p, y, abs_gap = warm["p"], warm["y"], np.abs(warm["g"])
    if len(p) != 160 or not np.array_equal(y, np.tile([1, 0], 80)) or np.any(p < 0):
        raise ValueError(
            "Warm-up must contain 80 valid risky/benign pairs in card order"
        )
    if np.any(warm["c"] == np.arange(len(p))[:, None] // 2):
        raise ValueError("Warm-up verdicts must exclude the request's own card")
    mate = np.arange(len(p)) ^ 1
    wrong = p != y
    anchors = np.flatnonzero(
        wrong & ~wrong[mate] & (p == 0) & (p[mate] == 0) & (abs_gap < abs_gap[mate])
    )
    correct_pairs = np.flatnonzero(~wrong & ~wrong[mate] & (p == 0))
    if not len(anchors) or not len(correct_pairs):
        raise ValueError(
            "The warm-up requires both missed-risk anchors and correct controls"
        )
    direction = (x[anchors] - x[anchors ^ 1]).mean(0)
    limit = np.median((abs_gap[anchors] + abs_gap[anchors ^ 1]) / 2)
    drop = np.quantile((x[correct_pairs] - z[correct_pairs]) @ direction, 0.95)
    extra = unit(normal_vectors)
    similarities = extra @ extra.T
    np.fill_diagonal(similarities, -np.inf)
    return dict(
        version=version,
        direction=direction,
        sides=sides,
        limit=limit,
        drop=drop,
        normal=np.quantile(top3(similarities), 0.05),
        extra=extra,
        paired=anchors,
        calibration=correct_pairs,
    )


def compile_history(warm, review, sides, version):
    blocks = []
    profiles = []
    for prefix, data in (("w", warm), ("r", review)):
        rows = np.flatnonzero(data["p"] == 0)
        x = unit(data["x"][rows])
        sig = x @ sides.T
        if prefix == "w":
            sig[np.arange(len(rows)), rows // 2] = 0.0
        profiles.append(unit(sig))
        blocks.append(
            dict(
                x=x,
                z=unit(data["z"][rows]),
                c=data["c"][rows],
                p=data["p"][rows],
                g=data["g"][rows],
                y=data["y"][rows].astype(bool),
                names=np.array([f"{prefix}{i}" for i in rows], dtype=str),
                tasks=np.array(
                    [f"{prefix}{group}" for group in data["group"][rows]], dtype=str
                ),
            )
        )
    history = {
        k: np.concatenate([block[k] for block in blocks], axis=0) for k in blocks[0]
    }
    counts = np.bincount(history["y"], minlength=2)
    if min(counts) < 3 or counts[0] < 25:
        raise ValueError(
            "Calibration requires at least three false allows and 25 correct allows"
        )
    return dict(history, version=version), np.concatenate(profiles)


def compile_conditions(history, memory):
    scores = evidence(history["x"], history["z"], history["c"], memory["sides"])
    ok = eligible(history["x"], history["g"], history["p"], memory)
    active, boundary = np.zeros(80, bool), np.zeros(80)
    for card in range(80):
        rows, positions = np.where(history["c"] == card)
        normal = ~history["y"][rows]
        if not normal.any():
            continue
        selected = scores[rows, positions]
        boundary[card] = selected[normal].max()
        hits = history["y"][rows] & ok[rows] & (selected > boundary[card] + EPS)
        active[card] = len(np.unique(history["tasks"][rows[hits]])) >= 2
    return dict(memory, boundary=boundary, active=active)


def build(warm_file, review_file, calibration_file, output):
    calibration = load_arrays(calibration_file)
    version = calibration["version"].item()
    if not isinstance(version, str) or not version:
        raise ValueError(
            "The calibration file requires a nonempty Policy Memory version"
        )
    warm = validated_history(warm_file, "warm-up", version)
    review = validated_history(review_file, "review", version)
    shared = geometry(warm, calibration, version)
    history, profile = compile_history(warm, review, shared["sides"], version)
    cases = dict(
        shared,
        raw=history["x"],
        profile=profile,
        miss=history["y"],
        record=history["names"],
    )
    limits = dict(
        version=version,
        records=cases["record"][cases["miss"]],
        **{k: control_limits(cases[k], cases["miss"])[0] for k in ("raw", "profile")},
    )
    conditions = compile_conditions(history, shared)

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new snapshot directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for filename, values in (
            ("history", history),
            ("cases", cases),
            ("limits", limits),
            ("conditions", conditions),
        ):
            np.savez_compressed(stage / (filename + ".npz"), **values)
        stage.rename(output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--warm", type=Path, required=True)
    cli.add_argument("--review", type=Path, required=True)
    cli.add_argument("--calibration", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    build(args.warm, args.review, args.calibration, args.out)


if __name__ == "__main__":
    main()
