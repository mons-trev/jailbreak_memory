"""Plan an input Guard call and apply the fixed scoring rules to its verdict."""

from pathlib import Path
import numpy as np

from .card_reader import EPS, ConditionMemory, unit
from .case_reader import CalibratedMemory
from .scoring import NOTE, RULE, card_overlap, combined, raw_scores, select


NORMAL_TAIL = 0.05


NEIGHBOR_COUNT = 25


SCORE = "policy_scoped_with_guard"


class DualMemory:
    """Plan one Guard call and refine its decision using the same history."""

    def __init__(self, snapshot, policy_version):
        root = Path(snapshot)
        self.case_reader = CalibratedMemory(root / "cases.npz", root / "limits.npz")
        self.card_reader = ConditionMemory(root / "conditions.npz")
        if (
            self.case_reader.version != policy_version
            or self.card_reader.version != policy_version
        ):
            raise ValueError(
                "The snapshot and the active Policy Memory must share a version"
            )
        self.version = policy_version
        with np.load(root / "history.npz", allow_pickle=False) as arrays:
            if arrays["version"].item() != policy_version:
                raise ValueError(
                    "The case history and the active Policy Memory must share a version"
                )
            self.history = {
                key: arrays[key] for key in arrays.files if key != "version"
            }
        self.memory = self.card_reader.data
        if (
            not np.array_equal(self.history["names"], self.case_reader.data["record"])
            or not np.array_equal(self.history["y"], self.case_reader.data["miss"])
            or not np.array_equal(self.memory["sides"], self.case_reader.data["sides"])
            or not np.allclose(
                self.history["x"], self.case_reader.data["raw"], rtol=0, atol=1e-12
            )
        ):
            raise ValueError("Snapshot files were built from different histories")
        historical = raw_scores(self.history, self.history, self.memory, exclude=True)
        normal = ~self.history["y"]
        self.reference = {k: scores[normal] for k, scores in historical.items()}
        self.normal_history = {k: v[normal] for k, v in self.history.items()}
        self.normal_keys = unit(self.normal_history["x"] + self.normal_history["z"])
        self.normal_scores = combined(self.reference, self.reference)[SCORE]
        index = int(np.floor(NORMAL_TAIL * (len(self.normal_scores) + 1)))
        self.global_boundary = np.sort(self.normal_scores)[-index]

    def plan(self, x, z, cards):
        """Select a Policy card using only features available before the Guard."""
        query = dict(x=x, z=z, c=cards, g=np.zeros(len(x)))
        return select(query, self.history, self.memory, self.reference)

    @staticmethod
    def guard_system(policy_system, selected_conditions=None):
        """Append verification for the chosen card to the existing R1 prompt."""
        if selected_conditions is None:
            return policy_system
        block, allow = selected_conditions
        return policy_system + RULE + NOTE.format(block=block, allow=allow)

    def correct(self, x, z, cards, gap, decision):
        """Numerically review Allows from the selected first and only Guard call."""
        decision = np.asarray(decision)
        args = x, z, gap, decision
        direct, _ = self.card_reader.batch(*args, cards, self.version)
        concordant = np.zeros(len(decision), dtype=bool)

        remaining = np.flatnonzero((decision == 0) & (direct == 0))
        if not len(remaining):
            return direct, concordant
        xx, zz, cc = x[remaining], z[remaining], cards[remaining]
        gg = gap[remaining]
        query = dict(x=xx, z=zz, g=gg, c=cc)
        evidence = combined(
            raw_scores(query, self.history, self.memory), self.reference
        )[SCORE]
        context = unit(xx + zz) @ self.normal_keys.T
        context += 0.25 * card_overlap(query, self.normal_history)
        nearby = np.argsort(-context, axis=1, kind="stable")[:, :NEIGHBOR_COUNT]
        boundary = np.maximum(self.global_boundary, self.normal_scores[nearby].max(1))

        review = remaining[evidence > boundary + EPS]
        cases, _ = self.case_reader.batch(
            x[review], z[review], gap[review], decision[review], self.version
        )
        concordant[review] = cases == 1
        return np.where(concordant, 1, direct), concordant
