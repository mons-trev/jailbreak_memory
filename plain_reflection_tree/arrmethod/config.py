"""Strict configuration loading.

The config file is the only place a setting may live. Loading it checks that
every key is known, so a typo or a leftover key is an error rather than a
silently ignored line, and a run writes the full effective config next to its
outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TOP_KEYS = {
    "_doc", "meta", "server", "decoding_file", "embedding", "data", "layer1",
    "layer2", "cards", "case_selection", "growth", "line_rule", "guard_input",
    "scoring", "cache", "output", "inference",
}


class ConfigError(SystemExit):
    pass


def load(path: str | Path, decoding_file: str | Path | None = None) -> dict:
    """The method config. decoding_file overrides configs/decoding.json and is
    only ever passed by a tool's explicit --frozen-decoding flag."""
    cfg = json.loads(Path(path).read_text())
    unknown = sorted(set(cfg) - TOP_KEYS)
    if unknown:
        raise ConfigError(f"INVALID: unknown config keys: {unknown}")
    missing = sorted(TOP_KEYS - set(cfg) - {"_doc", "hidden_state_now_config",
                                            "not_ported"})
    if missing:
        raise ConfigError(f"INVALID: config is missing: {missing}")
    cfg["decoding"] = load_decoding(
        ROOT / (decoding_file or cfg["decoding_file"]))
    left = [r for r, v in cfg["decoding"]["roles"].items()
            if "VERIFY" in json.dumps(v)]
    if left:
        raise ConfigError(f"INVALID: unresolved VERIFY values: {left}")
    cfg["_path"] = str(Path(path).resolve())
    cfg["_root"] = str(ROOT)
    env_model = os.environ.get("ARR_EMBED_MODEL_DIR", "").strip()
    if env_model:
        cfg["embedding"]["model_dir"] = env_model
    if not Path(cfg["embedding"]["model_dir"]).is_dir():
        raise ConfigError(
            f"INVALID: the embedding model directory "
            f"{cfg['embedding']['model_dir']!r} does not exist; set it in the "
            f"config or in ARR_EMBED_MODEL_DIR (see README, Setup)")
    return cfg


DEFAULT_CONFIG = "configs/method.json"


def method_config(seed: int = 0, path: str | Path | None = None,
                  root: str | Path | None = None) -> dict:
    """The method's config for one run seed.

    seed 0 uses configs/decoding.json; seeds 1 and 2 use the decoding file of
    that seed, which is the same settings with every role carrying that seed,
    so no answer of one seed can be served to another. `root` moves the run's
    own cache and vector stores to another folder, leaving the package's own
    files untouched.
    """
    decoding = None if int(seed) == 0 else f"configs/decoding_seed{seed}.json"
    cfg = load(path or ROOT / DEFAULT_CONFIG, decoding)
    if root is not None:
        base = Path(root).resolve()
        if base == ROOT:
            raise ConfigError(
                "INVALID: use a folder of its own for a replay cache, not the "
                "package root")
        base.mkdir(parents=True, exist_ok=True)
        cfg["_root"] = str(base)
    return cfg


ROLE_KEYS = {"used_by", "legacy_role", "temperature", "top_p", "top_k", "min_p", "seed",
             "max_tokens", "enable_thinking", "note"}
ROLE_EXTRA = {"max_tokens_fallback", "legacy_extra", "allowed_token_ids",
              "logprobs", "top_logprobs", "fields_sent"}
DECODING_TOP = {"_doc", "_how_to_read", "_reference", "server",
                "legacy_seed", "roles"}


def load_decoding(path: str | Path) -> dict:
    """The sampling settings of every role, from their own file.

    Every role block must carry every sampling field, so no value can be left
    to the code or to however a server happened to be launched. A block may
    only add the fields listed in ROLE_EXTRA.
    """
    dec = json.loads(Path(path).read_text())
    unknown = sorted(set(dec) - DECODING_TOP)
    if unknown:
        raise ConfigError(f"INVALID: unknown keys in {path}: {unknown}")
    missing = sorted(DECODING_TOP - set(dec)
                     - {"_doc", "_how_to_read", "_reference"})
    if missing:
        raise ConfigError(f"INVALID: {path} is missing: {missing}")
    # One run, one seed: every role samples under the same seed, so no role
    # can quietly sit on a different sample. The reference decoding file of the
    # frozen runs is the one exception and says so in its own _doc.
    run_seed = int(dec["legacy_seed"])
    odd = {n: r["seed"] for n, r in dec["roles"].items()
           if int(r["seed"]) != run_seed and not dec.get("_reference")}
    if odd:
        raise ConfigError(
            f"INVALID: {path} gives a role a seed of its own while the run's "
            f"seed is {run_seed}: {odd}")
    for name, role in dec["roles"].items():
        gap = sorted(ROLE_KEYS - set(role))
        if gap:
            raise ConfigError(
                f"INVALID: decoding role {name} is missing: {gap}")
        extra = sorted(set(role) - ROLE_KEYS - ROLE_EXTRA)
        if extra:
            raise ConfigError(
                f"INVALID: decoding role {name} has unknown keys: {extra}")
    dec["_path"] = str(Path(path).resolve())
    return dec


def role(cfg: dict, name: str) -> dict:
    """One role's decoding block. An unknown name is an error, never a
    default."""
    try:
        return cfg["decoding"]["roles"][name]
    except KeyError:
        raise ConfigError(
            f"INVALID: no decoding block for role {name}; "
            f"{cfg['decoding'].get('_path')} has "
            f"{sorted(cfg['decoding']['roles'])}") from None


def code_md5() -> dict:
    """md5 of every source file of this package, for the run folder."""
    out = {}
    for p in sorted((ROOT / "arrmethod").rglob("*.py")):
        out[str(p.relative_to(ROOT))] = hashlib.md5(p.read_bytes()).hexdigest()
    return out
