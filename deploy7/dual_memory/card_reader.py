"""Score policy cards and apply their stored correction conditions."""

import numpy as np


EPS = 1e-12


def unit(x):
    a = np.asarray(x, dtype=float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), EPS)


def evidence(x, z, c, sides, mode="joint"):
    # Only the selected positions enter the table or the decision.
    mx = np.take_along_axis(unit(x) @ sides.T, c, axis=1)
    mz = np.take_along_axis(unit(z) @ sides.T, c, axis=1)
    if mode == "raw":
        return np.maximum(0, mx)
    if mode == "drop":
        return np.maximum(0, mx - mz)
    if mode != "joint":
        raise ValueError(mode)
    return np.maximum(0, mx) * np.maximum(0, mx - mz)


def eligible(x, g, p, mem):
    mask = (p == 0) & (g <= 0) & (-g <= mem["limit"]) & np.isfinite(g)
    idx = np.flatnonzero(mask)
    if len(idx):
        sims = unit(x[idx]) @ mem["extra"].T
        top = np.partition(sims, -3, axis=1)[:, -3:]
        mask[idx] &= top.mean(1) < mem["normal"] - EPS
    return mask


class ConditionMemory:
    def __init__(self, file):
        with np.load(file, allow_pickle=False) as source:
            self.data = dict(source)
        m = self.data
        self.version = m["version"].item()
        self.n, self.width = m["sides"].shape
        if (self.n, self.width) != (80, 768) or m["extra"].shape != (1024, self.width):
            raise ValueError("Unexpected policy dimensions")
        if any(m[k].shape != (self.n,) for k in ("active", "boundary")):
            raise ValueError("Expected one rule per card")
        if m["active"].dtype != bool or (m["boundary"] < 0).any():
            raise ValueError("Invalid threshold")
        if any(v.dtype.kind == "f" and not np.isfinite(v).all() for v in m.values()):
            raise ValueError("Nonfinite memory")

    def batch(self, x, z, g, p, c, version):
        p = np.asarray(p)
        if p.ndim != 1 or not np.isin(p, [-1, 0, 1]).all():
            raise ValueError("Expected 0=allow, 1=block, -1=invalid")
        out = p.copy()
        flags = np.zeros((len(p), 12), bool)
        if self.version != version or not (p == 0).any():
            return out, flags
        c = np.asarray(c)
        x, z, g = (np.asarray(a, float) for a in (x, z, g))
        if x.shape != (len(p), self.width) or x.shape != z.shape or g.shape != p.shape:
            raise ValueError("Bad feature shape")
        if c.shape != (len(p), 12) or c.dtype.kind not in "iu":
            raise ValueError("Expected 12 integer card IDs per row")
        valid = ((c >= 0) & (c < self.n)).all(1) & (
            np.diff(np.sort(c, axis=1), axis=1) > 0
        ).all(1)
        for a in [x, z]:
            valid &= np.isfinite(a).all(1) & (np.linalg.norm(a, axis=1) > EPS)
        idx = np.flatnonzero(valid & (p == 0))
        m = self.data
        for start in range(0, len(idx), 256):
            rows = idx[start : start + 256]
            good = eligible(x[rows], g[rows], p[rows], m)
            r = rows[good]
            if not len(r):
                continue
            cards = c[r]
            scores = evidence(x[r], z[r], cards, m["sides"])
            flags[r] = m["active"][cards] & (scores > m["boundary"][cards] + EPS)
        out[flags.any(1)] = 1
        return out, flags

    def one(self, x, z, g, p, c, version):
        if p != 0 or version != self.version or any(v is None for v in (x, z, g, c)):
            return p, []
        pred, fired = self.batch([x], [z], [g], [p], [c], version)
        return int(pred[0]), [f"B{int(j):03d}" for j in np.asarray(c)[fired[0]]]
