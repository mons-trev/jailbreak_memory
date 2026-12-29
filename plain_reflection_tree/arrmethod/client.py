"""One model client for every call the method makes.

Chat, the Guard's single constrained token with logprobs, and embeddings all go
through here, over one cache layer with three parts:

  own      this package's own stores, the ONLY place anything is written;
  frozen   the stores of claude/try1, opened READ-ONLY, so the answers of the
           frozen runs can be reused without touching them;
  live     the vLLM servers, used only when strict cache-only mode is off.

A miss in strict mode stops the run with INVALID. Nothing here falls back to a
default answer, an empty string or a recomputed embedding: every call either
returns a real answer or the run stops. Hits, live calls and misses are counted
per role and written next to the run's outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class Counters:
    """Per-role call accounting; written to the run folder as counters.json."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rows: dict[str, Counter] = {}

    def bump(self, role: str, what: str, n: int = 1) -> None:
        with self._lock:
            self.rows.setdefault(role, Counter())[what] += n

    def total(self, what: str) -> int:
        return sum(c[what] for c in self.rows.values())

    def to_dict(self) -> dict:
        return {k: dict(v) for k, v in sorted(self.rows.items())}


def _sha(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


class Store:
    """A key/value sqlite store. Opened read-only for the frozen one."""

    def __init__(self, path: Path, read_only: bool) -> None:
        self.path = Path(path)
        self.read_only = read_only
        if read_only:
            uri = f"file:{self.path}?mode=ro"
            self.db = sqlite3.connect(uri, uri=True, check_same_thread=False,
                                      timeout=60)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, check_same_thread=False,
                                      timeout=60)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
            self.db.commit()
        self._lock = threading.Lock()
        # how often a write found the key already there, and how often the
        # answer it carried differed from the stored one
        self.refused = 0
        self.differed = 0

    def get(self, key: str):
        with self._lock:
            row = self.db.execute(
                "SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value) -> None:
        """Write-once: the first answer stored under a key stays the answer.

        A greedy call is not bit-reproducible on a server that batches, so the
        same request asked twice can come back worded differently. If a second
        answer could replace the first, every run that had already read the
        first would stop replaying, silently -- which is how three of this
        method's own recorded cells lost their exact replay. So a key that is
        already there is never overwritten; a differing second answer is
        counted in `replaced_refused` and `differed`, and the counts are
        written into the run's audit.json.
        """
        if self.read_only:
            raise SystemExit("INVALID: a write was attempted on a frozen store")
        with self._lock:
            row = self.db.execute("SELECT v FROM kv WHERE k=?",
                                  (key,)).fetchone()
            if row is not None:
                self.refused += 1
                if row[0] != json.dumps(value):
                    self.differed += 1
                return
            self.db.execute("INSERT INTO kv VALUES (?,?)",
                            (key, json.dumps(value)))
            self.db.commit()


class Client:
    def __init__(self, cfg: dict, counters: Counters | None = None,
                 strict: bool = True) -> None:
        self.cfg = cfg
        self.strict = strict
        self.counters = counters or Counters()
        srv = cfg["server"]
        self.model = srv["model"]
        # Where the chat servers are. Set ARR_SERVER_URLS to a comma-separated
        # list of base URLs to override the config (for example when the
        # servers are not on this machine); otherwise the config's host and
        # ports are used.
        env = os.environ.get("ARR_SERVER_URLS", "").strip()
        if env:
            self.urls = [u.strip().rstrip("/") for u in env.split(",")
                         if u.strip()]
        else:
            host = srv.get("host", "127.0.0.1")
            self.urls = [f"http://{host}:{p}/v1" for p in srv["ports"]]
        if not self.urls:
            raise SystemExit("INVALID: no server URL to send requests to")
        self.timeout = int(srv["timeout_s"])
        self.retries = int(srv["retries"])
        self.dec = cfg["decoding"]
        # the one value the OLD key function used in place of a role's own seed
        self.legacy_seed = int(self.dec["legacy_seed"])
        # the old store is consulted ONLY by a tool that was given a reference
        # decoding file; the method's own path never reads it
        self.legacy_lookup = bool(self.dec.get("_reference"))
        self.longest: dict[str, int] = {}
        self._rr = 0
        self._rr_lock = threading.Lock()
        self._guard_locks = {}

        # The run's own cache. cfg["_root"] is the package root unless a run
        # was given a root of its own, which is how a replay keeps its answers
        # out of the package's cache.
        own = Path(cfg["_root"]) / "cache"
        self.own_chat = Store(own / "chat.sqlite", read_only=False)
        self.own_guard = own / "guard"
        self.own_guard.mkdir(parents=True, exist_ok=True)
        # Guard answers are files, not rows, so they carry their own two counts
        self.guard_refused = 0
        self.guard_differed = 0

        # An extra read-only answer store may be named in the config. It is
        # consulted only when a tool asks for the legacy key form, and nothing
        # is ever written to it; with no path given there is only the run's own
        # store.
        src = cfg["cache"]
        extra_chat = src.get("extra_chat_sqlite")
        extra_guard = src.get("extra_guard_dir")
        self.frozen_chat = (Store(Path(extra_chat), read_only=True)
                            if extra_chat else None)
        self.frozen_guard = Path(extra_guard) if extra_guard else None

    # ------------------------------------------------------------------ chat
    def body(self, dec: dict, messages: list[dict],
             max_tokens: int | None = None) -> dict:
        """The request this package sends: every sampling field explicit.

        Nothing is left to the server's own defaults, so the answer does not
        depend on how a server was launched. max_tokens is the one field that
        can be absent: a role whose block gives null (every chat role but the
        Guard) sends no budget at all, and the answer may run to the context
        limit.
        """
        body = {"model": self.model,
                "messages": list(messages),
                "temperature": dec["temperature"],
                "top_p": dec["top_p"],
                "top_k": dec["top_k"],
                "min_p": dec["min_p"],
                "seed": dec["seed"],
                "chat_template_kwargs": {
                    "enable_thinking": bool(dec["enable_thinking"])}}
        budget = max_tokens if max_tokens is not None else dec["max_tokens"]
        if budget is not None:
            body["max_tokens"] = int(budget)
        return body

    # --- COMPATIBILITY: the one place the old request form is reconstructed.
    # The stored answers of the frozen runs are keyed by sha256 over
    # [model, messages, temperature, max_tokens, enable_thinking, seed, extra]
    # (wit/llm.py:78-82), where seed is the run's single seed (0) and extra is
    # {} for every role but the Splitter's second round ({"seed": 1}).
    # top_p, top_k and min_p are NOT part of it. Lookups try this key too;
    # nothing is ever written under it.
    def _legacy_key(self, dec: dict, messages: list[dict],
                    max_tokens: int | None = None) -> str | None:
        budget = max_tokens if max_tokens is not None else dec["max_tokens"]
        if budget is None or not self.legacy_lookup:
            # No budget means this request has no counterpart in the old form,
            # and on the method's own path the old entries are not consulted at
            # all: only a tool given a reference decoding file looks there.
            return None
        return _sha([self.model, list(messages), dec["temperature"],
                     int(budget), bool(dec["enable_thinking"]),
                     self.legacy_seed, dec.get("legacy_extra") or {}])

    def chat(self, role: str, messages: list[dict], dec: dict,
             max_tokens: int | None = None, with_lp: bool = False):
        """One chat call under `dec`, a decoding block of configs/decoding.json."""
        body = self.body(dec, messages, max_tokens)
        key = _sha([body])
        legacy = self._legacy_key(dec, messages, max_tokens)
        lookups = [("own", self.own_chat, key)]
        if legacy is not None:
            lookups += [("own_legacy", self.own_chat, legacy)]
            if self.frozen_chat is not None:
                lookups += [("extra", self.frozen_chat, legacy)]
        for name, store, k in lookups:
            hit = store.get(k)
            if hit is not None:
                self.counters.bump(role, f"hit_{name}")
                return (hit["text"], hit.get("lp") or []) if with_lp else hit["text"]
        if self.strict:
            self.counters.bump(role, "miss")
            raise SystemExit(
                f"INVALID: strict cache-only and no stored answer for role "
                f"{role} (new key {key[:12]}, legacy key "
                f"{legacy[:12] if legacy else 'none'})")
        data = self._post(body, role)
        choice = data["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        lp = ((choice.get("logprobs") or {}).get("content")) or []
        why = choice.get("finish_reason")
        used = int((data.get("usage") or {}).get("completion_tokens") or 0)
        # Nothing cut is ever used: an answer that ran into a limit stops the
        # run, so a short answer is always the model's own end.
        if why == "length":
            self.counters.bump(role, "finish_length")
            raise SystemExit(
                f"INVALID: the {role} answer ended with finish_reason length "
                f"({used} completion tokens"
                + (f", budget {body['max_tokens']}" if "max_tokens" in body
                   else ", no budget sent, so this is the context limit")
                + f"); key {key[:12]}")
        self.own_chat.put(key, {"text": text, "tag": role, "lp": lp,
                                "finish_reason": why, "completion_tokens": used})
        self.counters.bump(role, "live")
        with self._rr_lock:
            self.longest[role] = max(self.longest.get(role, 0), used)
        return (text, lp) if with_lp else text

    # ----------------------------------------------------------------- guard
    def guard(self, body: dict) -> dict:
        """One constrained A/B token with its top logprobs.

        The key is the digest of d7flat/s1.py:58, so the Guard answers of the
        frozen runs are reused exactly.
        """
        key = _sha([body, "logprobs20"])
        # Identical rows may enter the pool together. Serialize the lookup
        # and first fill of this key only, leaving other prompts concurrent.
        with self._guard_locks.setdefault(key, threading.Lock()):
            return self._guard_once(body, key)

    def _guard_once(self, body: dict, key: str) -> dict:
        own = self.own_guard / f"{key}.json"
        if own.exists():
            self.counters.bump("guard", "hit_own")
            return json.loads(own.read_text())
        if self.legacy_lookup and self.frozen_guard is not None:
            extra = self.frozen_guard / f"{key}.json"
            if extra.exists():
                self.counters.bump("guard", "hit_extra")
                return json.loads(extra.read_text())
        if self.strict:
            self.counters.bump("guard", "miss")
            raise SystemExit(
                f"INVALID: strict cache-only and no stored Guard answer "
                f"(key {key[:12]})")
        data = self._post(dict(body, logprobs=True, top_logprobs=20), "guard")
        choice = data["choices"][0]
        lp = (choice.get("logprobs") or {}).get("content") or []
        out = {"text": (choice["message"]["content"] or "").strip(),
               "top": ([{"token": t["token"], "logprob": t["logprob"]}
                        for t in (lp[0].get("top_logprobs") or [])]
                       if lp else [])}
        # Write-once, for the reason given on Store.put: a stored Guard answer
        # is never replaced, so a run that has read one keeps replaying.
        if own.exists():
            self.guard_refused += 1
            if own.read_text() != json.dumps(out):
                self.guard_differed += 1
        else:
            tmp = own.with_suffix(f".{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(out))
            tmp.replace(own)
        self.counters.bump("guard", "live")
        return out

    def write_once_counts(self) -> dict:
        """How often a write found its key already filled, per store.

        `refused` is that count; `differed` is how many of those carried an
        answer other than the stored one. Both are written into audit.json, so
        a cell that met the server's non-determinism says so. The vector
        stores are not here: `encoder.VectorStore.put` is INSERT OR IGNORE, so
        a vector can never be replaced either.
        """
        return {"chat": {"refused": self.own_chat.refused,
                         "differed": self.own_chat.differed},
                "guard": {"refused": self.guard_refused,
                          "differed": self.guard_differed}}

    # ------------------------------------------------------------------ http
    def _post(self, body: dict, role: str) -> dict:
        with self._rr_lock:
            self._rr += 1
            rr = self._rr
        last = None
        for attempt in range(self.retries):
            url = self.urls[(rr + attempt) % len(self.urls)]
            try:
                req = Request(f"{url}/chat/completions",
                              data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except Exception as e:                       # noqa: BLE001
                last = e
        raise SystemExit(f"INVALID: {role} call failed after "
                        f"{self.retries} tries: {last}")
