#!/usr/bin/env python3
"""
Parser Error Families - classify UD LAS errors by structural cause

VERSION: v2.1
COMPATIBLE WITH: current klareco.parser AST (vortoj[].kapo / rolo), UD CoNLL-U fixtures
DEPENDENCIES: none (no models, no store)
STAGE: Evaluation

Description:
    Classifies every LAS error on the UD Esperanto fixtures into a structural
    family (label only, attached one level too high or too low, attached to the
    wrong verb, attached to a gold auxiliary instead of its head, ...) and says
    whether the gold edge was among the parser's enumerated candidates. The
    per-relation totals in parser_oracle_decomposition.py say HOW MANY errors
    there are; this says WHY, which decides whether a rule, a convention
    decision, or a learned selector is the right tool.

Pipeline Position:
    tests/fixtures/ud/*.conllu → klareco.parser.parse → [THIS SCRIPT] → JSON report
    → docs/PARSER_RESOURCE_PLAN.md ("Error families")

Usage:
    python scripts/eval/parser_error_families.py
    python scripts/eval/parser_error_families.py --relations nsubj,obj,aux \
        --output data/perf/parser_research/error_families.json

Inputs:
    - UD CoNLL-U gold files (default: Prago + Cairo test fixtures)

Outputs:
    - JSON on stdout or --output: per treebank, per gold relation, counts of
      (family, gold-edge-in-candidates) and a few examples; plus the
      auxiliary-chain breakdown by auxiliary lemma.

Quality Checks:
    - Uses the same SequenceMatcher token alignment as
      parser_oracle_decomposition.py, so totals agree with its las_errors.
    - Turns the structural candidate generator ON (runtime default is OFF, #933)
      only to report candidate coverage; the selected tree is unchanged by it.

Last Updated: 2026-12-13
Author: Claude Code (with Marc Jones)
Related Issues: #914, #918, #922, #920
See Also: scripts/eval/parser_oracle_decomposition.py, docs/PARSER_RESOURCE_PLAN.md
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from klareco import syntax_graph  # noqa: E402
from klareco.parser import parse  # noqa: E402
from eval_conllu import read_gold  # noqa: E402
from parser_oracle_decomposition import _candidate_edges, _surface  # noqa: E402

syntax_graph.STRUCTURAL_CANDIDATES = True

DEFAULT_PATHS = [
    ROOT / "tests/fixtures/ud/eo_prago-ud-test.conllu",
    ROOT / "tests/fixtures/ud/eo_cairo-ud-test.conllu",
]


def _family(t: dict, ph: int, ours_rel: str, g: dict) -> str:
    gh = t["head"]
    if ph == gh:
        return f"label_only(ours={ours_rel})"
    if ph in g and g[ph]["dep"] == "aux" and g[ph]["head"] == gh:
        return "attached_to_gold_aux"
    if gh in g and ph == g[gh]["head"] and ph != 0:
        return f"too_high(gold head is {g[gh]['dep']})"
    if ph in g and g[ph]["head"] == gh:
        return f"too_low(ours head is {g[ph]['dep']})"
    if ph == 0:
        return "ours_root"
    if (ph in g and gh in g and g[ph]["upos"] in ("VERB", "AUX")
            and g[gh]["upos"] in ("VERB", "AUX")):
        return "wrong_verb"
    return f"other(ours head {g[ph]['upos'] if ph in g else 'unaligned'})"


def measure(path: Path, relations: set[str] | None) -> dict:
    fams: dict = collections.defaultdict(collections.Counter)
    examples: dict = collections.defaultdict(list)
    aux_chain = collections.Counter()
    crashed = 0
    for s in read_gold(str(path)):
        text = s["text"] or " ".join(t["form"] for t in s["tokens"])
        try:
            ast = parse(text)
        except Exception:
            crashed += 1
            continue
        ours = [w for w in ast.get("vortoj", []) if isinstance(w, dict)]
        gold = s["tokens"]
        g = {t["id"]: t for t in gold}
        o2g: dict[int, int] = {}
        for oi, gi, n in SequenceMatcher(
                a=[_surface(w).lower() for w in ours],
                b=[t["form"].lower() for t in gold], autojunk=False).get_matching_blocks():
            for k in range(n):
                o2g[ours[oi + k]["id"]] = gold[gi + k]["id"]
        byg = {o2g[w["id"]]: w for w in ours if w["id"] in o2g}
        for t in gold:
            if t["upos"] == "PUNCT" or t["id"] not in byg:
                continue
            if relations and t["dep"] not in relations:
                continue
            w = byg[t["id"]]
            ph = 0 if w.get("kapo") in (None, 0) else o2g.get(w.get("kapo"), -1)
            if ph == t["head"] and w.get("rolo") == t["dep"]:
                continue
            fam = _family(t, ph, w.get("rolo"), g)
            cands = {(0 if h == 0 else o2g.get(h, -1), r)
                     for h, r in _candidate_edges(ast, w["id"])}
            in_cands = (t["head"], t["dep"]) in cands
            fams[t["dep"]][f"{fam} | {'gold_edge_in_candidates' if in_cands else 'no_candidate'}"] += 1
            if fam == "attached_to_gold_aux":
                aux_chain[g[ph]["lemma"]] += 1
            key = f"{t['dep']}:{fam}"
            if len(examples[key]) < 2:
                gh = t["head"]
                examples[key].append({
                    "token": t["form"],
                    "gold_head": g[gh]["form"] if gh in g else "ROOT",
                    "our_head": g[ph]["form"] if ph in g else str(ph),
                    "sentence": text[:120],
                })
    return {
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "crashed_sentences": crashed,
        "las_errors_by_relation": {
            rel: {"total": sum(c.values()), "families": dict(c.most_common())}
            for rel, c in sorted(fams.items(), key=lambda kv: -sum(kv[1].values()))
        },
        "attached_to_gold_aux_by_aux_lemma": dict(aux_chain.most_common()),
        "examples": dict(examples),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, default=DEFAULT_PATHS)
    ap.add_argument("--relations", help="comma-separated gold relations (default: all)")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rels = set(args.relations.split(",")) if args.relations else None
    report = {p.stem: measure(p, rels) for p in args.paths}
    out = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(out)


if __name__ == "__main__":
    main()
