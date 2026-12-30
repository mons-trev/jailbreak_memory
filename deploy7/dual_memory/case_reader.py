"""Read the calibrated false-allow and correct-allow case history."""

from pathlib import Path
import numpy as np


TOL = 1.0e-12


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), TOL)


def top3(matrix):
    return np.partition(matrix, -3, axis=1)[:, -3:].mean(1)


def source_hits(score, errors):
    """For each miss, require more similarity than *all* correctly allowed cases."""
    ref = score[:, ~errors].max(1)
    hit = score[:, errors] > ref[:, None] + TOL
    return hit, ref


class ReviewMemory:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as z:
            self.data = dict(z)
        a = self.data
        self.version = a["version"].item()
        self.width = len(a["direction"])
        n = len(a["miss"])
        if not (
            a["raw"].shape == (n, self.width)
            and a["profile"].shape == (n, len(a["sides"]))
            and a["sides"].shape[1] == a["extra"].shape[1] == self.width
            and 0 < a["miss"].sum() < n
            and len(np.unique(a["record"])) == n
        ):
            raise ValueError("Inconsistent snapshot")
        if not all(
            np.all(np.isfinite(a[k]))
            for k in (
                "raw",
                "sides",
                "profile",
                "direction",
                "extra",
                "limit",
                "drop",
                "normal",
            )
        ):
            raise ValueError("Non-finite snapshot")

    def evidence(self, x, z, g):
        """For batches of eligible requests. Values are computed without query labels."""
        m = self.data
        x, z = unit(x), unit(z)
        prof = unit(x @ m["sides"].T)
        raw, r0 = source_hits(x @ m["raw"].T, m["miss"])
        pol, p0 = source_hits(prof @ m["profile"].T, m["miss"])
        return dict(
            raw=raw,
            pol=pol,
            r0=r0,
            p0=p0,
            project=x @ m["direction"],
            lost=(x - z) @ m["direction"],
            density=top3(x @ m["extra"].T),
            strength=-g,
        )

    def batch(self, x, z, g, p, version, variant="full"):
        """Returns decisions and audit fields. 0=allow, 1=block, -1=invalid."""
        if variant not in (
            "full",
            "raw",
            "profile",
            "no_shift",
            "one",
            "no_veto",
            "no_direction",
            "no_strength",
            "semantic_shift",
        ):
            raise ValueError(variant)
        p = np.asarray(p, int)
        if p.ndim != 1 or not np.isin(p, (-1, 0, 1)).all():
            raise ValueError("Invalid guard decision")
        n = len(p)
        y = p.copy()
        log = [{"reason": "no_allow"} for _ in range(n)]
        if version != self.version:
            return y, [{"reason": "version_change"} for _ in range(n)]
        if not np.any(p == 0):
            return y, log
        g = np.asarray(g, float)
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        if x.shape != z.shape or x.shape != (n, self.width) or g.shape != (n,):
            raise ValueError("Expected matching request, What-if, and gap arrays")
        ok = (p == 0) & np.isfinite(g) & (g <= 0)
        for u in (x, z):
            ok &= np.isfinite(u).all(1) & (np.linalg.norm(u, axis=1) > TOL)
        for i in np.where((p == 0) & ~ok)[0]:
            log[i] = {"reason": "invalid_signal"}
        mem = self.data
        codes = mem["record"][mem["miss"]]
        idx = np.flatnonzero(ok)
        for start in range(0, len(idx), 256):
            ids = idx[start : start + 256]
            f = self.evidence(x[ids], z[ids], g[ids])
            r = f["raw"]
            a = f["pol"]
            if variant in ("raw", "semantic_shift"):
                a = np.zeros_like(a)
            if variant == "profile":
                r = np.zeros_like(r)
            union = r | a
            count = union.sum(1)
            repeated = count >= (1 if variant == "one" else 2)
            shift = (
                (a.any(1) if variant != "semantic_shift" else r.any(1))
                & (f["lost"] > mem["drop"] + TOL)
                & (variant != "no_shift")
            )
            possible = (
                (repeated | shift)
                & ((f["strength"] <= mem["limit"]) | (variant == "no_strength"))
                & ((f["project"] > TOL) | (variant == "no_direction"))
            )
            trigger = possible & (
                (f["density"] < mem["normal"] - TOL) | (variant == "no_veto")
            )
            y[ids[trigger]] = 1
            for j, i in enumerate(ids):
                reason = "insufficient"
                if possible[j]:
                    reason = "normal_veto"
                if trigger[j]:
                    reason = "repeat" if repeated[j] else "shift"
                log[i] = dict(
                    reason=reason,
                    possible=int(possible[j]),
                    count=int(count[j]),
                    raw_count=int(r[j].sum()),
                    profile_count=int(a[j].sum()),
                    sources=" ".join(codes[union[j]]),
                    **{
                        k: round(float(f[k][j]), 9)
                        for k in ["r0", "p0", "lost", "density", "project", "strength"]
                    },
                )
        return y, log

    def review(self, raw, product, gap, decision, version):
        """One request. No writes and no additional inference."""
        if version != self.version:
            return decision, dict(reason="version_change")
        if decision != 0:
            return decision, dict(reason="no_allow")
        if gap is None or raw is None or product is None:
            return decision, dict(reason="invalid_signal")
        y, trace = self.batch([raw], [product], [gap], [decision], version)
        return int(y[0]), trace[0]


def control_limits(keys, miss):
    normal = keys[~miss]
    sim = normal @ normal.T
    np.fill_diagonal(sim, -np.inf)
    closest_correct = sim.max(1)
    advantage = normal @ keys[miss].T - closest_correct[:, None]
    return np.maximum(0.0, advantage.max(0)), int((advantage > 0).sum())


class CalibratedMemory(ReviewMemory):
    """Second construction. All weights and thresholds are fixed at read time."""

    def __init__(self, path, limits):
        super().__init__(path)
        with np.load(limits, allow_pickle=False) as z:
            if z["version"].item() != self.version or not np.array_equal(
                z["records"], self.data["record"][self.data["miss"]]
            ):
                raise ValueError("Limits were computed on a different history")
            self.raw_limits = z["raw"]
            self.policy_limits = z["profile"]
            for v in (self.raw_limits, self.policy_limits):
                if not (
                    v.shape == z["records"].shape
                    and np.isfinite(v).all()
                    and (v >= 0).all()
                ):
                    raise ValueError("Invalid per-record constraints")

    def batch(self, x, z, g, p, version, variant="calibrated"):
        if variant not in (
            "calibrated",
            "strict_both",
            "raw_only",
            "policy_only",
            "dual_unadjusted",
        ):
            raise ValueError(variant)
        y, log = super().batch(x, z, g, p, version)
        # Reuse the base implementation. The second rule can only veto existing changes.
        idx = np.flatnonzero(y != np.asarray(p))
        if not len(idx) or variant == "dual_unadjusted":
            return y, log
        a = self.data
        miss = a["miss"]
        known = a["record"][miss]
        req = unit(np.asarray(x)[idx])
        prof = unit(req @ a["sides"].T)

        def gap(key, t):
            scores = key @ t.T
            return scores[:, miss] - scores[:, ~miss].max(1)[:, None]

        dx = gap(req, a["raw"])
        dp = gap(prof, a["profile"])
        raw = dx > TOL
        trusted = dx > self.raw_limits + TOL
        policy = dp > self.policy_limits + TOL
        if variant == "raw_only":
            policy[:] = False
        if variant == "policy_only":
            raw[:] = False
            trusted[:] = False
        if variant == "strict_both":
            raw = trusted
        votes = raw | policy
        confirm = (trusted | policy).any(1)
        shift = (req - unit(np.asarray(z)[idx])) @ a["direction"] > a["drop"] + TOL
        repeat = votes.sum(1) >= 2
        keep = confirm & (repeat | (shift & policy.any(1)))
        y[idx[~keep]] = 0
        for j, i in enumerate(idx):
            new_reason = "calibration_veto"
            if keep[j]:
                new_reason = "repeat" if repeat[j] else "shift"
            log[i].update(
                initial_reason=log[i]["reason"],
                reason=new_reason,
                accepted_sources=" ".join(known[votes[j]]),
                strong_sources=" ".join(known[(trusted | policy)[j]]),
            )
        return y, log
