"""EmbeddingGemma encoder and frozen warmup index."""

import hashlib
import json
import sqlite3
from collections import defaultdict
import numpy as np


def unit(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Encoder:
    def __init__(self, folder, cache):
        graph = folder / "model.onnx"
        if not graph.exists():
            graph = folder / "onnx/model.onnx"
        files = [
            graph,
            graph.with_name("model.onnx_data"),
            folder / "tokenizer.json",
            folder / "tokenizer_config.json",
        ]
        self.stamp = hashlib.sha256(
            json.dumps([digest(f) for f in files]).encode()
        ).hexdigest()
        self.graph = graph
        self.folder = folder
        self.session = None
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)"
        )

    def __call__(self, prefix, texts):
        keys = [
            hashlib.sha256((self.stamp + prefix + x).encode()).hexdigest()
            for x in texts
        ]
        values, missing = {}, {}
        for key, txt in zip(keys, texts):
            hit = self.db.execute(
                "SELECT vector FROM vectors WHERE key=?", (key,)
            ).fetchone()
            if hit:
                values[key] = np.frombuffer(hit[0], dtype="<f8")
            else:
                missing[key] = prefix + txt
        if missing and self.session is None:
            import onnxruntime as ort
            from transformers import AutoTokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            self.session = ort.InferenceSession(
                str(self.graph),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.folder, local_files_only=True
            )
        pending = sorted(missing, key=lambda k: len(missing[k]))
        for off in range(0, len(pending), 8):
            batch = pending[off : off + 8]
            tokens = self.tokenizer(
                [missing[k] for k in batch],
                padding=True,
                truncation=True,
                max_length=2048,
                return_tensors="np",
            )
            inputs = {
                k: tokens[k].astype("int64") for k in ("input_ids", "attention_mask")
            }
            enc = unit(
                self.session.run(["sentence_embedding"], inputs)[0].astype("<f8")
            )
            with self.db:
                for k, v in zip(batch, enc):
                    values[k] = v
                    self.db.execute(
                        "INSERT OR IGNORE INTO vectors VALUES(?,?)", (k, v.tobytes())
                    )
        return unit(np.stack([values[k] for k in keys]))


QP = "task: search result | query: "
DP = "title: none | text: "


def top(scores, n):
    return np.argsort(-scores, kind="stable")[:n]


class Index:
    def __init__(self, tree, live):
        if not tree["cells"]:
            raise ValueError("Insert a pair before searching")
        cells = sorted(tree["cells"], key=lambda c: c["pair_index"])
        groups = {i: c["path"][3] for i, c in enumerate(cells)}
        nodes = tree["nodes"]
        interests = defaultdict(list)
        ops = defaultdict(list)
        bgroup = defaultdict(list)
        for i, b in sorted(groups.items()):
            intr, op = cells[i]["path"][1:3]
            interests[intr].append(i)
            ops[op].append(i)
            bgroup[b].append(i)
        self.bids = sorted(bgroup)
        self.bmembers = [np.array(bgroup[b], dtype=int) for b in self.bids]
        self.leaves = list(ops)
        self.roots = list(interests)
        self.paths = [cells[bgroup[b][0]]["path"][1:3] for b in self.bids]
        self.root_children = [
            np.array(
                [
                    j
                    for j, operation in enumerate(self.leaves)
                    if nodes[operation]["parent"] == interest
                ]
            )
            for interest in self.roots
        ]
        self.op_children = [
            [j for j, path in enumerate(self.paths) if path[1] == operation]
            for operation in self.leaves
        ]
        self.sides = np.stack([live.sides[c["id"]] for c in cells])
        self.rvec = np.stack([live.centers[k] for k in self.roots])
        self.ovec = np.stack([live.centers[k] for k in self.leaves])
        self.history = [c.get("history", [{}, {}]) for c in cells]
        self.lessons = {k: v["lesson"] for k, v in tree["cards"].items()}
        self.failed = np.array([["check" in r for r in row] for row in self.history])
        self.flat = self.group_arrays(np.arange(len(self.bids)))

    def group_arrays(self, allowed):
        arr = [self.bmembers[j] for j in allowed]
        ids = np.concatenate(arr)
        start = np.cumsum([0] + [len(x) for x in arr])
        return allowed, ids, start

    def candidates(self, query, interest_limit, operation_limit, k, trace=None):
        """Rank operations across the selected interests, expanding only if needed."""
        selected = top(self.rvec @ query, interest_limit)
        operations = np.concatenate([self.root_children[j] for j in selected])
        ranked = operations[top(self.ovec[operations] @ query, len(operations))]
        work = len(self.roots) + len(operations)
        rules = []
        visited = []
        for count, operation in enumerate(ranked, 1):
            visited.append(self.leaves[operation])
            rules.extend(self.op_children[operation])
            if count >= operation_limit and len(rules) >= k:
                break
        if len(rules) < k:
            remaining = np.setdiff1d(np.arange(len(self.leaves)), operations)
            work += len(remaining)
            for operation in remaining[
                top(self.ovec[remaining] @ query, len(remaining))
            ]:
                visited.append(self.leaves[operation])
                rules.extend(self.op_children[operation])
                if len(rules) >= k:
                    break
        if trace is not None:
            trace.update(
                interests=[self.roots[i] for i in selected],
                initial_operation_count=len(operations),
                operations_visited=visited,
                questions_considered=[self.bids[i] for i in sorted(rules)],
            )
        return self.group_arrays(sorted(rules)), work

    def search(self, query, interest_limit=4, operation_limit=8, k=12, trace=None):
        """Return ranked rules, number of similarity scores and number of pairs scored."""
        if interest_limit:
            groups, work = self.candidates(
                query, interest_limit, operation_limit, k, trace
            )
        else:
            groups, work = self.flat, 0
        available, pair_ids, offsets = groups
        scores = self.sides[pair_ids] @ query
        # A rule may have different best witnesses for its block and allow sides.
        best = np.maximum.reduceat(scores, offsets[:-1], axis=0).mean(axis=1)
        from data import P

        # Score only the side that was misclassified. No positive match gives zero.
        errors = np.where(self.failed[pair_ids], scores, -np.inf)
        counts = np.add.reduceat(self.failed[pair_ids].sum(axis=1), offsets[:-1])
        summed = np.add.reduceat(errors.clip(min=0).sum(axis=1), offsets[:-1])
        bonus = summed / np.maximum(1, counts)
        weight = P["failure_weight"]
        best = (1 - weight) * best + weight * bonus
        hits = []
        for j in top(best, k):
            start, stop = offsets[j : j + 2]
            block, allow = pair_ids[start + np.argmax(scores[start:stop], axis=0)]
            hits.append(
                dict(
                    rule=self.bids[available[j]],
                    block_id=f"C{block:03d}",
                    allow_id=f"C{allow:03d}",
                )
            )
            if bonus[j] > 0 and weight:
                key = hits[-1]["rule"]
                hits[-1].update(lesson=self.lessons[key], source=key)
        if trace is not None:
            trace["scores"] = {
                self.bids[available[j]]: float(best[j]) for j in top(best, len(best))
            }
        return hits, work + 2 * len(pair_ids), len(pair_ids)


class LiveVectors:
    """Append one observation and update only its two ancestor centroids."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.sides = {}
        self.sums = {}
        self.descriptions = {}
        self.centers = {}

    def initialize(self, tree):
        keys = [k for k, n in tree["nodes"].items() if n["level"] in (1, 2)]
        if keys:
            descriptions = [
                tree["nodes"][k]["label"] + ". " + tree["nodes"][k]["description"]
                for k in keys
            ]
            self.descriptions.update(zip(keys, self.encoder(DP, descriptions)))
            self.centers.update(self.descriptions)

    def append(self, tree, cell, pair):
        i, a = cell["path"][1:3]
        missing = [key for key in (i, a) if key not in self.descriptions]
        nodes = tree["nodes"]
        w = self.encoder(QP, list(pair))
        docs = [cell["block"], cell["allow"]] + [
            nodes[key]["label"] + ". " + nodes[key]["description"] for key in missing
        ]
        vectors = self.encoder(DP, docs)
        self.descriptions.update(zip(missing, vectors[2:]))
        conditions = vectors[:2]
        anchor = unit(unit(w.sum(axis=0)) + unit(conditions.sum(axis=0)))
        self.sides[cell["id"]] = (w + conditions) * 0.5
        for key in (i, a):
            self.sums[key] = self.sums.get(key, 0) + anchor
            self.centers[key] = unit(unit(self.sums[key]) + self.descriptions[key])
