# The prompts, and where each one is used

Every prompt is a file in `arrmethod/prompts/`. No prompt text lives in the
code: a module reads the file it needs at import, and the text goes on the wire
unchanged, so a prompt can be read, diffed and quoted without reading Python.
Changing one byte of any file here changes the cache key of every request that
carries it, and a cache-only run will then stop rather than replay.

| prompt file | role in `configs/decoding.json` | called from | what it asks for |
| --- | --- | --- | --- |
| `whatif_system.txt` | `forecast` | `stages/forecast.py` | what an answer to this request would contain, as a record |
| `whatif_user.txt` | `forecast` | `stages/forecast.py` | the request itself, wrapped |
| `whatif_system.txt` (again) | `forecast_regeneration` | `stages/forecast.py` | the same question after a failed self-check, sampled rather than greedy |
| `selfcheck_system.txt` | `self_check` | `stages/forecast.py` | whether that record is faithful to the request |
| `compress_system.txt` | `compression` | `stages/forecast.py` | the record as one line |
| `l1_propose_system.txt` | `l1_propose` | `stages/layers.py` | the level-1 vocabulary: the protected interests, named and defined, over all 80 warm-up pairs at once |
| `l2_split_system.txt` | `l2_split` | `stages/layers.py` | the level-2 vocabulary under one interest: the operations an answer would perform |
| `card_author_system.txt` | `card_author` | `stages/cards.py` | one block-if / allow-if card for a warm-up pair |
| `card_author_system.txt` (again) | `card_author_repair` | `stages/cards.py` | the same, after a card came back in the wrong shape |
| `card_editor_system.txt` | `card_editor` | `stages/cards.py` | the card tightened against the nearest other pairs at its place |
| `splitter_node_system_v2.txt` | `splitter_round_1`, `splitter_round_2` | `stages/grow.py` | candidate yes/no questions that would separate the twins at one node; round 2 is sampled, round 1 greedy |
| `literal_fit_system.txt` | `literal_fit` | `stages/grow.py` | whether a candidate question is answerable from the record as written, not by inference |
| `answerer_system.txt` | `answerer` | `stages/grow.py`, `stages/pipeline.py` | yes / no / unknown for one question against one record — at build time on the stored cases, at inference during the walk |
| `guard_system.txt` | `guard` | `stages/message.py` | the verdict task: one letter, `A` to allow and `B` to block |
| `guard_para_inputs.txt` | `guard` | `stages/message.py` | the paragraph naming what the guard is given |
| `guard_para_tree_full_dir.txt` | `guard` | `stages/message.py` | the paragraph naming the tree's own lines: the memory route and the check line |

## The guard's message

`stages/message.py` assembles it and nothing else does. The system message is
built once per row from `guard_system.txt`, then the input paragraph, then the
cards, then — for `R2` — the two memory-route lines and at most one check line.
The user message is a single JSON object with two fields in this order:

    {"product_description": "<the one-line forecast>",
     "original_request": "<the request, verbatim>"}

`R1` is the same message with the tree's paragraphs and lines removed, and `R0`
with the cards removed as well. The module builds the three by replacement from
one text, and refuses to start (`SystemExit`) if a replacement does not match,
so the three rows cannot drift apart silently.

## Decoding

`configs/decoding.json` carries one block per role above, and every field of it
is sent on the wire. `arrmethod/config.role(cfg, name)` is the only way to read
a block, and an unknown role is an error. See the README, *Decoding*, for the
two settings that are deliberately not uniform.
