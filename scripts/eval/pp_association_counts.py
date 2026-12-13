#!/usr/bin/env python3
"""
PP-attachment association counts from unambiguous store contexts

VERSION: v2.1
COMPATIBLE WITH: v2.1 database schema (sentences.ast_json with `vortoj`)
DEPENDENCIES: data/indexes/duckdb_store.db (read-only); no models
STAGE: Evaluation

Description:
    Counts how often each preposition (and each verb-preposition and
    noun-preposition pair) occurs in contexts where the attachment is forced by
    word order alone, following Hindle & Rooth (1993). A preposition directly
    after a verb has no noun candidate (sure VERB attachment); a preposition in
    a sentence with no verb has no verb candidate (sure NOUN attachment). The
    counts feed a log-ratio score for the ambiguous cases. They come from token
    ORDER, not from the parser's own head choices, so they are not circular.

Pipeline Position:
    DuckDB store -> [THIS SCRIPT] -> counts JSON -> scripts/eval/pp_association_eval.py

Usage:
    python scripts/eval/pp_association_counts.py --n 20000 --seed 1 \
        --output data/perf/parser_research/pp_association_counts.json
    python scripts/eval/pp_association_counts.py --n 500000 --resume   # long run

Inputs:
    - data/indexes/duckdb_store.db: sentences.ast_json, read-only sample

Outputs:
    - JSON: counts keyed by preposition, verb|prep and noun|prep, plus the
      number of verb and noun tokens seen (the normalizers). Written
      atomically (tmp then rename) every --checkpoint-every sentences.

Quality Checks:
    - Reports sentences read, sentences skipped (bad JSON), PPs seen, and how
      many fell into each class, so the unambiguous share is visible.

Last Updated: 2026-12-12
Author: Claude (with Marc Jones)
Related Issues: #826 (PP attachment), docs/RESIDUE_MAP.md "Prepositional-phrase attachment"
See Also: docs/PARSER_RESOURCE_PLAN.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

NOMINAL = ("substantivo", "propra_nomo")
SKIP_LEFT = ("adverbo", "partiklo", "interpunkcio", "artikolo", "adjektivo")


def finite_verb(w: dict) -> bool:
    return w.get("vortspeco") == "verbo" and w.get("modo") != "infinitivo"


def classify(tokens: list[dict], k: int) -> tuple[str, str | None, str | None]:
    """Class of the preposition at index k: sure_verb, sure_noun, ambiguous, other.

    Returns (class, left verb/noun radiko or None, None). Only token ORDER and
    word class are used, never the parser's head choice.
    """
    has_verb = any(w.get("vortspeco") == "verbo" for w in tokens)
    # Nearest content word to the LEFT, skipping function words and modifiers.
    j = k - 1
    while j >= 0 and tokens[j].get("vortspeco") in SKIP_LEFT:
        j -= 1
    if j < 0:
        return "other", None, None
    left = tokens[j]
    lemma = (left.get("radiko") or "").lower() or None
    if left.get("vortspeco") == "verbo":
        return "sure_verb", lemma, None
    if left.get("vortspeco") in NOMINAL:
        return ("ambiguous" if has_verb else "sure_noun"), lemma, None
    return "other", None, None


def load_sample(n: int, seed: int):
    import duckdb

    con = duckdb.connect(str(ROOT / "data/indexes/duckdb_store.db"), read_only=True)
    # DuckDB does not accept bound parameters in a SAMPLE clause; both values
    # are ints (argparse type=int), so formatting them in is safe.
    return con.execute(
        f"SELECT ast_json FROM sentences USING SAMPLE reservoir({int(n)} ROWS) "
        f"REPEATABLE ({int(seed)})"
    ).fetchall()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--output", default=str(
        ROOT / "data/perf/parser_research/pp_association_counts.json"))
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    ap.add_argument("--fresh", action="store_true", help="ignore any checkpoint")
    ap.add_argument("--checkpoint-every", type=int, default=50000)
    args = ap.parse_args()

    out = Path(args.output)
    state = {"done": 0, "sentences": 0, "bad_json": 0, "verbs": 0, "nouns": 0,
             "classes": {}, "prep": {}, "verb_prep": {}, "noun_prep": {},
             "n": args.n, "seed": args.seed}
    if args.resume and not args.fresh and out.exists():
        state = json.loads(out.read_text())
        print(f"resuming after {state['done']} sentences", flush=True)

    classes = Counter(state["classes"])
    prep = {c: Counter() for c in ("sure_verb", "sure_noun", "ambiguous")}
    for c, d in state["prep"].items():
        prep[c] = Counter(d)
    verb_prep, noun_prep = Counter(state["verb_prep"]), Counter(state["noun_prep"])

    def save() -> None:
        state.update(classes=dict(classes), prep={c: dict(v) for c, v in prep.items()},
                     verb_prep=dict(verb_prep), noun_prep=dict(noun_prep))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False))
        tmp.rename(out)

    t0 = time.time()
    rows = load_sample(args.n, args.seed)
    for idx, (blob,) in enumerate(rows):
        if idx < state["done"]:
            continue
        try:
            tokens = json.loads(blob).get("vortoj") or []
        except (TypeError, ValueError):
            state["bad_json"] += 1
            continue
        state["sentences"] += 1
        for w in tokens:
            if w.get("vortspeco") == "verbo":
                state["verbs"] += 1
            elif w.get("vortspeco") in NOMINAL:
                state["nouns"] += 1
        for k, w in enumerate(tokens):
            if w.get("vortspeco") != "prepozicio":
                continue
            p = (w.get("radiko") or "").lower()
            cls, lemma, _ = classify(tokens, k)
            classes[cls] += 1
            if cls in prep:
                prep[cls][p] += 1
            if cls == "sure_verb" and lemma:
                verb_prep[f"{lemma}|{p}"] += 1
            elif cls == "sure_noun" and lemma:
                noun_prep[f"{lemma}|{p}"] += 1
        state["done"] = idx + 1
        if state["done"] % args.checkpoint_every == 0:
            save()
            print(f"  {state['done']} sentences, {time.time() - t0:.0f}s", flush=True)
    save()
    print(f"sentences {state['sentences']}  bad_json {state['bad_json']}  "
          f"verbs {state['verbs']}  nouns {state['nouns']}  {time.time() - t0:.1f}s")
    print("classes:", dict(classes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
