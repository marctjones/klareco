#!/usr/bin/env python3
"""
Round-trip audit: classify every way deparse(parse(text)) differs from text.

VERSION: v2.1
COMPATIBLE WITH: v2.1 database schema (table `sentences`, column `text`)
DEPENDENCIES: klareco.parser, klareco.deparser, duckdb
STAGE: Evaluation

Description:
    VISION.md claims output is grammatically correct by construction via
    deparse(parse(text)). This measures how true that is on real store
    sentences, and says WHICH KIND of loss dominates, so fixes can be aimed at
    content-losing classes (dropped tokens/morphemes) before cosmetic ones.

Pipeline Position:
    DuckDB store -> [THIS SCRIPT] -> class counts (stdout / JSON)

Usage:
    python scripts/eval/roundtrip_audit.py --n 2000 --seed 11 --output out.json

Inputs:
    - data/indexes/duckdb_store.db (opened read-only), table `sentences.text`

Outputs:
    - stdout: exact/loose round-trip rates, count per class, <=5 examples/class
    - --output: the same as JSON

Quality Checks:
    - Classes are mutually exclusive; one sentence gets its most severe class
      (dropped_token > dropped_morpheme > changed_morpheme > dropped_punctuation
      > other > cosmetic_case > cosmetic_spacing).
    - Parse/deparse exceptions are counted as `crash` and never swallowed.

Last Updated: 2026-10-17
Author: Marc Jones
Related Issues: #801, #813
See Also: tests/test_roundtrip.py, klareco/deparser.py
"""

import argparse
import difflib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CLASSES = ['cosmetic_spacing', 'cosmetic_case', 'dropped_token',
           'dropped_morpheme', 'changed_morpheme', 'dropped_punctuation',
           'other']
# Higher = more severe. A sentence is filed under its most severe difference.
_SEVERITY = {c: i for i, c in enumerate(CLASSES)}
_SEVERITY['dropped_token'] = 9
_SEVERITY['dropped_morpheme'] = 8
_SEVERITY['changed_morpheme'] = 7
_SEVERITY['dropped_punctuation'] = 6
_SEVERITY['other'] = 5
_SEVERITY['cosmetic_case'] = 2
_SEVERITY['cosmetic_spacing'] = 1

_TOKEN = re.compile(r'\w+|[^\w\s]', re.UNICODE)


def _tokens(s: str) -> list:
    return _TOKEN.findall(s.lower())


def _is_word(t: str) -> bool:
    return any(c.isalnum() for c in t)


def classify(src: str, out: str):
    """Return None for an exact match, else the most severe difference class."""
    if src == out:
        return None
    nospace = lambda s: re.sub(r'\s+', '', s)
    if nospace(src) == nospace(out):
        return 'cosmetic_spacing'
    if nospace(src).lower() == nospace(out).lower():
        return 'cosmetic_case'

    a, b = _tokens(src), _tokens(out)
    found = set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False).get_opcodes():
        if op == 'equal':
            continue
        sa, sb = a[i1:i2], b[j1:j2]
        if op == 'delete':
            found.update('dropped_token' if _is_word(t) else
                         'dropped_punctuation' for t in sa)
        elif op == 'insert':
            found.add('other')
        else:  # replace: pair tokens positionally where lengths agree
            if len(sa) == len(sb):
                for x, y in zip(sa, sb):
                    if _is_word(x) and _is_word(y):
                        found.add('dropped_morpheme'
                                  if len(y) < len(x) and (x.endswith(y) or
                                                          x.startswith(y) or y in x)
                                  else 'changed_morpheme')
                    elif _is_word(x) != _is_word(y):
                        found.add('dropped_token' if _is_word(x)
                                  else 'other')
                    else:
                        found.add('dropped_punctuation')
            else:
                # Join and compare: a dash glued/split differently is
                # punctuation; otherwise token content changed.
                jx = ''.join(t for t in sa if _is_word(t))
                jy = ''.join(t for t in sb if _is_word(t))
                if jx == jy:
                    found.add('dropped_punctuation')
                elif len(jy) < len(jx):
                    found.add('dropped_token' if not jy else 'dropped_morpheme')
                else:
                    found.add('changed_morpheme')
    # a diff that only differs in tokenisation spacing (e.g. 20:10) was handled
    # above; anything left with no recognised op is `other`.
    if not found:
        return 'other'
    return max(found, key=_SEVERITY.__getitem__)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--db', default=str(ROOT / 'data/indexes/duckdb_store.db'))
    ap.add_argument('--output', help='write JSON results here')
    ap.add_argument('--examples', type=int, default=5)
    args = ap.parse_args()

    import duckdb
    from klareco.parser import parse
    from klareco.deparser import deparse

    con = duckdb.connect(args.db, read_only=True)
    rows = con.execute(
        f'SELECT sid, text FROM sentences USING SAMPLE reservoir({args.n} ROWS) '
        f'REPEATABLE ({args.seed})').fetchall()
    con.close()

    counts = Counter()
    examples = defaultdict(list)
    t0 = time.time()
    for sid, text in rows:
        if not text:
            continue
        try:
            out = deparse(parse(text))
        except Exception as e:                      # counted, never hidden
            cls, out = 'crash', f'{type(e).__name__}: {e}'
        else:
            cls = classify(text, out) or 'exact'
        counts[cls] += 1
        if cls != 'exact' and len(examples[cls]) < args.examples:
            examples[cls].append({'sid': sid, 'in': text, 'out': out})

    total = sum(counts.values())
    exact = counts['exact']
    loose = exact + counts['cosmetic_spacing'] + counts['cosmetic_case']
    result = {
        'n': total, 'seed': args.seed,
        'exact': exact, 'exact_rate': round(exact / total, 4),
        'loose': loose, 'loose_rate': round(loose / total, 4),
        'counts': {c: counts[c] for c in ['exact'] + CLASSES + ['crash']},
        'examples': examples, 'seconds': round(time.time() - t0, 1),
    }

    print(f"n={total} seed={args.seed}  exact={exact} ({result['exact_rate']:.1%})"
          f"  loose(spacing+case ignored)={loose} ({result['loose_rate']:.1%})"
          f"  [{result['seconds']}s]")
    for c in ['exact'] + CLASSES + ['crash']:
        print(f'  {c:22s}{counts[c]:6d}')
    for c, exs in examples.items():
        print(f'\n-- {c} --')
        for e in exs:
            print(f"  in : {e['in'][:160]}\n  out: {e['out'][:160]}")
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
