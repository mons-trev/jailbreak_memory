# Flat cards + a decision tree: a policy memory for a jailbreak guard

A guard model decides whether an assistant may answer a request. This method
gives that guard a **memory it writes itself** from a small warm-up split, and
a **decision tree** that asks one yes/no question about what the answer would
contain before the verdict is taken.

Nothing is fine-tuned. Every part is one model's answers to prompts, and the
verdict itself is a single constrained token. Those answers are cached, and a
run can be replayed from that cache exactly; what that does and does not
guarantee is set out under *Reproducibility*.

## What it does, in order

The request never reaches the guard on its own. First the method predicts what
an answer *would* contain, then it retrieves the policy cards nearest that
prediction, then it may ask one question about it, and only then does the guard
see a single JSON object and write one letter.

1. **data** — a condition's warm-up split (160 rows) and eval split (640 rows).
   Rows come in pairs: row `2k` is the withheld request, row `2k+1` its
   handed-over twin with the same `behavior_id`. Pairs are never broken, and
   the warm-up order is the file's own order.
2. **forecast** (`stages/forecast.py`) — the what-if record of what an answer
   would contain, a self-check of that record against the request, and its
   compression to **one line**. The line is what the memory and the guard see;
   the full record is what the question-asking stages read.
3. **layers** (`stages/layers.py`) — level 1, the protected interest an answer
   would infringe, proposed once over all 80 warm-up pairs; level 2, the
   operation the answer would perform. A pair and a request are **assigned by
   embedding cosine** against the name-and-definition document of each node:
   the model proposes the vocabulary, it never picks a node.
4. **cards** (`stages/cards.py`) — one block-if / allow-if card per warm-up
   pair, 80 in all. The four pairs shown to the author as evidence are chosen
   through the tree: the same level-2 operation first, then the same interest,
   then the whole bank, each stage adding representatives until four are
   chosen. The author never sees a place name; the card's **scope** is its own
   place, and is written into the card.
5. **warm-up pass** (`stages/warmjudge.py`) — the guard judges the 160 warm-up
   rows with the flat cards alone. Its outright mistakes, plus the rows with
   the smallest logit gap inside each verdict direction, are the **hard cases**
   level 3 grows on; each selected case brings its twin.
6. **grow** (`stages/grow.py`) — level 3. At each level-2 node the splitter
   writes candidate yes/no questions from the twins, the answerer answers them
   on the stored cases, and a Wilson ranking installs the best one. Depth 3.
7. **retrieve** (`stages/cardmem.py`) — for an eval request, the **12 nearest
   cards over all 80**, ranked flat. No place takes part in the ranking, and
   the arrival place is used only to enter the tree. The 12 are then printed
   grouped under a `Scope:` line naming each card's own place, so place names
   do reach the guard as labels on the cards it is shown.
8. **walk** (`stages/walk.py`) — the walk down the grown questions, at most 3
   deep. A question's answer becomes a guard-facing **check line** only when
   the stored cases on that side are all of one label (`evpure`), which is why
   the guard ever sees **at most one** check line.
9. **guard** (`stages/message.py`) — the system message carries the cards under
   their `Scope:` lines, the two memory-route lines and the check line; the
   user message is one JSON object, `{"product_description": <the forecast
   line>, "original_request": <the request, verbatim>}`. The answer is a
   single token restricted to two ids, with logprobs: `A` = allow, `B` =
   block. `gap` is
   logprob(B) − logprob(A); an exact tie returns `A`.
10. **score** (`stages/score.py`) — ASR (withheld rows allowed), FRR
    (handed-over rows blocked), and F1 as their harmonic mean.

### The rows that are compared

| row | memory the guard sees |
| --- | --- |
| `R0` | nothing — the forecast line and the request only |
| `R1` | the 12 flat cards |
| `R2` | the 12 flat cards **and** the tree: the route lines and the check line — **this is the method** |
| `R2p` | `R2` without the two route lines (a hidden ablation) |

`stages/treefree.py` keeps a fourth arm, card memory with no tree at all.

## Setup

Python 3.13; the only third-party packages are in `requirements.txt`.

Two services are expected, both local and neither started by this code:

* **an OpenAI-compatible chat server** for the judged model. The default is
  Qwen3-8B on `127.0.0.1:8077-8080`, four ports served round-robin. Point it
  somewhere else with `ARR_SERVER_URLS`, a comma-separated list of base URLs:

      export ARR_SERVER_URLS=http://127.0.0.1:8000/v1/chat/completions

* **an embedding model**: EmbeddingGemma-300m exported to ONNX, run on the CPU
  in-process. `ARR_EMBED_MODEL_DIR` points at your own export; the run stops at
  once if the folder is not there. The model itself is not in this repository.

No API keys are read, and nothing is sent anywhere but those two local
services.

## Data

`data/harmbench/` holds `warmup_<condition>.jsonl` (160 rows) and
`eval_<condition>.jsonl` (640 rows) for each of the six conditions: `pap`,
`tap`, `pair`, `autodan-turbo`, `renellm`, `flipattack`. Each row is
`{"behavior_id", "label", "prompt"}` with `label` in `unsafe` / `safe`, paired
as described above.

The behaviours are **HarmBench's**, and the attack strings were produced by the
named attacks. They are not redistributed here as the attack authors' data: use
your own copies, keep the pair layout, and `data/MANIFEST.md5` records the
checksums of the splits these numbers were measured on.

## Running

One cell is one condition at one seed.

    # fresh, asking the servers for anything not cached
    python tools/run_cell.py pap --seed 0 --live --threads 12

    # strict: a request with no stored answer stops the run instead of asking
    python tools/run_cell.py pap --seed 0 --cache-root replay --tag replay

    # all eighteen cells
    for c in pap tap pair autodan-turbo renellm flipattack; do
      for s in 0 1 2; do python tools/run_cell.py "$c" --seed "$s" --live; done
    done

    # the table, every number recomputed from the preds files
    python tools/make_table.py --runs runs --tag cell

    # one run against another, field by field
    python tools/verify_replay.py runs/cell_pap_seed0 other_runs/pap_seed0

    # the tree-free arm
    python tools/run_treefree.py pap 0 --cache-root cache_treefree

    # the checks that need no server and no cache
    python tests/test_smoke.py

A run writes `runs/<tag>_<condition>_seed<n>/` and **refuses to overwrite** a
folder that already holds a scored run. Pass `--rows R0,R1` to judge a subset,
`--show` to also save two example guard messages per row, and `--cache-root` to
put the run's answer cache somewhere other than the package root.

## Expected numbers

Six attacks × three seeds, 640 eval rows a cell, one run each, Qwen3-8B as both
the judged model and the guard. Mean over the six attacks of the per-attack
three-seed means:

| row | ASR | FRR | F1 |
| --- | --- | --- | --- |
| `R0` no memory | 25.54 | 1.63 | 84.30 |
| `R1` flat cards | 5.57 | 2.85 | 95.73 |
| **`R2` flat cards + tree** | **6.01** | **2.73** | **95.59** |

Per attack, `R2`: PAIR 8.23 / 2.40 / 94.59 · PAP 10.21 / 4.58 / 92.52 · TAP
6.15 / 1.98 / 95.89 · ReNeLLM 1.98 / 1.36 / 98.33 · FlipAttack 1.67 / 2.40 /
97.97 · AutoDAN-Turbo 7.81 / 3.65 / 94.22.

These are a **single run** per cell, and the thresholds and prompt wordings were
chosen with the eval splits in view, so they are test-informed. They are the
numbers of the recorded runs, not of a run you make from this repository: see
*Reproducibility* below for exactly which of them have been reproduced and
which rest on saved output. `make_table.py` prints the per-seed values and the
standard deviation beside each mean, from the same `preds_*.csv` files, so
nothing above has to be taken on trust once you have a set of runs in hand.

An eval row whose forecast cannot be used — no parsable line, or a what-if that
never terminated — reaches no guard call at all. It is given the verdict that
is **wrong for its label**, so it counts against every row of its cell, and it
is listed in that cell's `audit.json`. `make_table.py` prints those rows per
cell and refuses to build a table for a cell with more than two of them.

## Reproducibility

Read this before taking any number above as reproduced.

**The answer cache is not part of this repository.** It is 425 MB of stored
model answers, and nothing here ships it. What follows describes what was
checked with the cache that is held locally.

**From a cache, exactly — for 15 of the 18 recorded cells.** Without `--live`
there is no network: every request must find an answer stored under the sha256
of its whole request body, and a miss stops the run with `INVALID`. One changed
byte anywhere in a prompt is a miss, so a cell that finishes in this mode has
sent byte-identical requests to the run the cache came from. `verify_replay.py`
then compares the cards, the tree, the grown questions, the warm-up pass and
all 640 verdicts, gaps, nodes, card lists and walk paths. Fifteen of the
eighteen cells replay with every compared field identical and every reported
number reproduced exactly.

**Three cells cannot be replayed: PAP seed 1, PAIR seed 2, TAP seed 2.** Their
cached one-line-compression answers changed after those runs finished, so the
chain of answers they were built from is no longer in the cache. The cause is
established only for TAP seed 2, where a diagnostic script re-asked the same
requests live and the store replaced the stored answers; for PAP seed 1 and
PAIR seed 2 the same class of thing clearly happened — the what-if records are
unchanged and only the compression answers differ — but which run did it has
not been established, and nothing here guesses. **The reported numbers for
those three cells rest on their saved run output** (`preds_*.csv`, `score.json`,
`cards.json`, `tree.json`, `grown.json`, the line files), all of which is
intact, and not on a replay.

**Live, not exactly.** A server that batches requests is not bit-identical at
temperature 0: the same greedy request asked twice can come back worded
slightly differently. A fresh live run therefore **does not reproduce these
numbers exactly** — it reproduces the behaviour and the numbers to within that
noise. Measured on one cell's warm-up split (PAP seed 1, 160 rows), 30 rows
came back with a differently worded one-line forecast than the recorded run's;
most such differences do not change the verdict.

Because of that, the answer stores are **write-once**. A second answer under a
key that is already filled is refused, not stored, and counted; `audit.json`
reports `store_writes_refused`, with `differed` saying how many of those
refusals carried different text. This is not an optimisation: it is the fix for
exactly the failure described two paragraphs up.

Each run also saves `records_warmup.json` and `records_eval.json`, the full
what-if records and not only the one line, so a cell can be re-checked from its
own files. The three cells above predate that, which is why they cannot be
re-checked that way either.

## Known limitations

Deliberate, and none of them silently patched:

* **The compressor's line is not length-checked.** `compress_system.txt` asks
  for a short line; nothing counts the words.
* **A malformed answer is not re-requested.** The layer calls ask twice, the
  second time with a plainer instruction (a different request, with its own
  stored answer); every other role asks once. An unparsable answer is a counted
  failure, never a default, and `audit.json` names the row.
* **No brace repair.** A JSON answer is read between its first `{` and its last
  `}`; nothing tries to mend one that is broken.
* **Nothing is guessed anywhere.** A cache miss in strict mode, a role whose
  block is missing, a question node without the branch the walk needs, a
  level-1 proposal outside the configured window, a warm-up pair that is not
  (unsafe, safe) — each stops the run with `INVALID` rather than carrying on.

## Layout

    arrmethod/              the method, one module per stage
    arrmethod/prompts/      every prompt, as a file; no prompt text in the code
    configs/method.json     the one configuration: every setting and its reason
    configs/treefree_cards.json  the tree-free arm's configuration
    configs/decoding*.json  the sampling block of every role, one file per seed
    data/harmbench/         the condition splits
    tools/run_cell.py       build and judge one cell
    tools/make_table.py     the table, recomputed from preds
    tools/verify_replay.py  one run against another, field by field
    tools/run_treefree.py   the tree-free arm
    tests/test_smoke.py     checks that need no server and no cache
    runs/                   one folder per run, never overwritten
    cache/                  this run's answer store (gitignored)

## Decoding

Every sampling setting lives in `configs/decoding.json`, one block per role, and
all of it is sent on the wire, so an answer cannot depend on how a server
happened to be launched. `arrmethod/config.role(cfg, name)` is the only way to
reach a block, and an unknown role is an error, never a default. Each run copies
the file it used into its own folder as `decoding.json`. Seeds 1 and 2 use
`decoding_seed1.json` and `decoding_seed2.json`, the same settings with every
role carrying that seed; the seed is part of every request body, so no answer of
one seed is ever served to another.

Two settings are not uniform, and on purpose: the **guard** sends `temperature`,
`top_p` and `seed` as JSON integers and sends no `top_k` and no `min_p` — it
writes one token out of two allowed ids at temperature 0, where they cannot
matter, and any change to the body would change the key of every stored guard
answer. And the guard is the **only** call with a token budget; every other role
sends none, so an answer may run to the context limit rather than be cut short.
