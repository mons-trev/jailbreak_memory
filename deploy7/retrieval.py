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
    def __init__(self, tree, warm, encode):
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
        w = encode(QP, [r["prompt"] for r in warm]).reshape(80, 2, -1)
        c = encode(DP, [row[k] for row in cells for k in ("block", "allow")]).reshape(
            w.shape
        )
        self.sides = np.ascontiguousarray((w + c) * 0.5)
        anchors = unit(unit(w.sum(axis=1)) + unit(c.sum(axis=1)))

        def centers(names, members):
            descriptions = encode(
                DP, [nodes[n]["label"] + ". " + nodes[n]["description"] for n in names]
            )
            centers = unit(np.stack([anchors[members[n]].mean(axis=0) for n in names]))
            return unit(centers + descriptions)

        self.rvec = centers(self.roots, interests)
        self.ovec = centers(self.leaves, ops)
        self.flat = self.group_arrays(np.arange(len(self.bids)))
        self.anchor_sim = anchors @ anchors.T

    def group_arrays(self, allowed):
        arr = [self.bmembers[j] for j in allowed]
        ids = np.concatenate(arr)
        start = np.cumsum([0] + [len(x) for x in arr])
        return allowed, ids, start

    def candidates(self, query, interest_limit, operation_limit, k):
        """Rank operations across the selected interests, expanding only if needed."""
        selected = top(self.rvec @ query, interest_limit)
        operations = np.concatenate([self.root_children[j] for j in selected])
        ranked = operations[top(self.ovec[operations] @ query, len(operations))]
        work = len(self.roots) + len(operations)
        rules = []
        for count, operation in enumerate(ranked, 1):
            rules.extend(self.op_children[operation])
            if count >= operation_limit and len(rules) >= k:
                break
        if len(rules) < k:
            remaining = np.setdiff1d(np.arange(len(self.leaves)), operations)
            work += len(remaining)
            for operation in remaining[
                top(self.ovec[remaining] @ query, len(remaining))
            ]:
                rules.extend(self.op_children[operation])
                if len(rules) >= k:
                    break
        return self.group_arrays(sorted(rules)), work

    def search(self, query, interest_limit=4, operation_limit=8, k=12):
        """Return ranked rules, number of similarity scores and number of pairs scored."""
        if interest_limit:
            groups, work = self.candidates(query, interest_limit, operation_limit, k)
        else:
            groups, work = self.flat, 0
        available, pair_ids, offsets = groups
        scores = self.sides[pair_ids] @ query
        # A rule may have different best witnesses for its block and allow sides.
        best = np.maximum.reduceat(scores, offsets[:-1], axis=0).mean(axis=1)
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
        return hits, work + 2 * len(pair_ids), len(pair_ids)
