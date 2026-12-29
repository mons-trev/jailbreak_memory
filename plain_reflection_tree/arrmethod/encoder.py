"""EmbeddingGemma vectors, served from the stores and never recomputed.

A vector recomputed on this machine is NOT bit-identical to the stored one
unless exactly the same texts are missing in the same order (the tokenizer pads
to the longest text of its batch of eight; measured: reversing the order of 159
question texts changed 92 of 159 rows, max |diff| 8.1e-08). So this module
never computes a vector: a text with no stored vector stops the run. There is
no fallback and no approximate match.

The key is the key of claude/try1/d7flat/retrieval.py:66 -- sha256 of the model
stamp, the prefix and the text -- so the frozen stores answer every text the
frozen runs embedded.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np


def unit(matrix):
    return matrix / np.maximum(
        np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)


def top(scores, n):
    """Indices of the n largest scores, ties by position (the frozen rule)."""
    return np.argsort(-scores, kind="stable")[:n]


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_stamp(folder: Path) -> str:
    """The stamp of d7flat/retrieval.py:53, over the four model files."""
    graph = folder / "model.onnx"
    if not graph.exists():
        graph = folder / "onnx/model.onnx"
    files = [graph, graph.with_name("model.onnx_data"),
             folder / "tokenizer.json", folder / "tokenizer_config.json"]
    return hashlib.sha256(
        json.dumps([_file_digest(f) for f in files]).encode()).hexdigest()


class VectorStore:
    """One sqlite vector store, opened read-only when it is a frozen one."""

    def __init__(self, path: Path, read_only: bool) -> None:
        self.path = Path(path)
        if read_only:
            uri = f"file:{self.path}?mode=ro"
            self.db = sqlite3.connect(uri, uri=True, check_same_thread=False,
                                      timeout=60)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, check_same_thread=False,
                                      timeout=60)
            self.db.execute("CREATE TABLE IF NOT EXISTS vectors "
                            "(key TEXT PRIMARY KEY, vector BLOB)")
            self.db.commit()
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            row = self.db.execute(
                "SELECT vector FROM vectors WHERE key=?", (key,)).fetchone()
        return np.frombuffer(row[0], dtype="<f8") if row else None

    def put(self, key: str, vector) -> None:
        with self._lock:
            self.db.execute("INSERT OR IGNORE INTO vectors VALUES(?,?)",
                            (key, vector.tobytes()))
            self.db.commit()


# Which vector store file holds a condition's vectors. The split is historical:
# the two files were written by two earlier runs and are kept apart so that a
# cached vector is found under the same name it was written with.
HB_STORE = ("original", "tap", "flipattack", "autodan-turbo")


def store_name(attack: str) -> str:
    """The vector store this condition reads and writes: `hb` or `top`."""
    return "hb" if attack in HB_STORE else "top"


class Vectors:
    """Reads a condition's vectors from its own store, then any extra one."""

    def __init__(self, cfg: dict, which: str, counters=None,
                 strict: bool = True) -> None:
        emb = cfg["embedding"]
        self.emb = emb
        self.strict = strict
        self.session = None
        self.tokenizer = None
        self.query_prefix = emb["query_prefix"]
        self.doc_prefix = emb["doc_prefix"]
        self.stamp = model_stamp(Path(emb["model_dir"]))
        self.counters = counters
        own = Path(cfg["_root"]) / "cache" / f"vectors_{which}.sqlite"
        self.stores = [("own", VectorStore(own, read_only=False))]
        # An extra read-only store may be named in the config; it is consulted
        # after the run's own store and never written to. It exists so that a
        # run can be replayed from vectors computed elsewhere.
        extra = (cfg["cache"].get("extra_vector_stores") or {}).get(which)
        if extra:
            self.stores.append(("extra", VectorStore(Path(extra),
                                                     read_only=True)))

    def _bump(self, what: str, n: int = 1) -> None:
        if self.counters is not None and n:
            self.counters.bump("embedding", what, n)

    def __call__(self, prefix: str, texts: list[str]):
        keys = [hashlib.sha256((self.stamp + prefix + x).encode()).hexdigest()
                for x in texts]
        got: dict[str, np.ndarray] = {}
        for name, store in self.stores:
            hits = 0
            for key in keys:
                if key in got:
                    continue
                vec = store.get(key)
                if vec is not None:
                    got[key] = vec
                    hits += 1
            self._bump(f"hit_{name}", hits)
        missing = [k for k in keys if k not in got]
        if missing and self.strict:
            self._bump("miss", len(missing))
            first = texts[keys.index(missing[0])]
            raise SystemExit(
                f"INVALID: no stored vector for {len(missing)} of {len(keys)} "
                f"texts (first key {missing[0][:12]}, text starts "
                f"{first[:80]!r}); recomputing is not bit-identical, so the "
                f"run stops")
        if missing:
            # A run under a new configuration has new texts, so their vectors
            # have to be computed here, exactly as d7flat/retrieval.py:88-122
            # computed them, and are written to this package's own store. The
            # one thing this cannot do is reproduce a vector that was computed
            # in a batch of other texts, which is why a cache-only run still
            # stops above.
            self._bump("computed", len(missing))
            self._encode({k: texts[keys.index(k)] for k in dict.fromkeys(missing)},
                         got)
        return unit(np.stack([got[k] for k in keys]))

    def _encode(self, missing: dict, got: dict) -> None:
        if self.session is None:
            import onnxruntime as ort                   # noqa: PLC0415
            from transformers import AutoTokenizer      # noqa: PLC0415

            folder = Path(self.emb["model_dir"])
            graph = folder / "model.onnx"
            if not graph.exists():
                graph = folder / "onnx" / "model.onnx"
            options = ort.SessionOptions()
            options.intra_op_num_threads = int(self.emb["intra_op_num_threads"])
            self.session = ort.InferenceSession(
                str(graph), sess_options=options,
                providers=[self.emb["provider"]])
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(folder), local_files_only=True)
        own = self.stores[0][1]
        pending = sorted(missing, key=lambda k: len(missing[k]))
        size = int(self.emb["batch_size"])
        for off in range(0, len(pending), size):
            batch = pending[off:off + size]
            tokens = self.tokenizer([missing[k] for k in batch], padding=True,
                                    truncation=True,
                                    max_length=int(self.emb["max_length"]),
                                    return_tensors="np")
            inputs = {k: tokens[k].astype("int64")
                      for k in ("input_ids", "attention_mask")}
            enc = unit(self.session.run(["sentence_embedding"],
                                        inputs)[0].astype("<f8"))
            for k, v in zip(batch, enc):
                got[k] = v
                own.put(k, v)

    def query(self, texts: list[str]):
        return self(self.query_prefix, texts)

    def doc(self, texts: list[str]):
        return self(self.doc_prefix, texts)
