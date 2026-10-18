#!/usr/bin/env python3
"""
Parser uncertainty-flag calibration against the UD gold fixtures.

VERSION: v1.0
COMPATIBLE WITH: klareco.parser AST (vortoj tokens), scripts/eval/eval_conllu.py diagnostics
DEPENDENCIES: tests/fixtures/ud/*.conllu, klareco.parser (no store, no network)
STAGE: Evaluation

Description:
    Joins eval_conllu's per-token gold-vs-parser diagnostics with the parser's
    CURRENT uncertainty signals (alternativoj, sencoj, alligo_opcioj,
    analizstato) and reports how well each signal predicts LAS errors. This is
    the measuring instrument for any future "parser knows it is unsure" flag.

    Both fixtures informed parser development: these are BASELINE numbers, not
    generalization evidence.

Pipeline Position:
    UD fixtures -> eval_conllu.evaluate(diagnostics) -> [THIS SCRIPT] -> tables + JSON

Usage:
    python scripts/eval/parser_flag_calibration.py [--output PATH]

Inputs:
    - tests/fixtures/ud/eo_{prago,cairo}-ud-test.conllu (CoNLL-U gold)

Outputs:
    - data/perf/parser_research/flag_calibration_baseline.json (default)

Quality Checks:
    - Unaligned/crashed tokens count as errors (denominator = all non-punct gold)

Last Updated: 2026-10-17
Author: Claude (with Marc Jones)
Related Issues: 2026-10-17 project review (parser self-uncertainty plan)
See Also: scripts/eval/eval_conllu.py, klareco/syntax_graph.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts' / 'eval'))

FIXTURES = {
    'prago': 'tests/fixtures/ud/eo_prago-ud-test.conllu',
    'cairo': 'tests/fixtures/ud/eo_cairo-ud-test.conllu',
}
DEFAULT_OUTPUT = 'data/perf/parser_research/flag_calibration_baseline.json'
RETAIN_FRACTIONS = (1.0, 0.9, 0.8, 0.7, 0.5)
BOOLEAN_SIGNALS = ('has_morph_alternatives', 'has_open_sense',
                   'has_attachment_options', 'analysis_not_success')


def is_las_error(diag: dict) -> bool:
    """LAS error: wrong head OR wrong relation. Unaligned/crashed tokens count."""
    return bool({'head', 'relation', 'unaligned', 'crash'} & set(diag['errors']))


def token_signals(word: dict | None) -> dict:
    """Existing uncertainty signals from one AST token (None = no token)."""
    if word is None:
        return {'has_morph_alternatives': False, 'has_open_sense': False,
                'has_attachment_options': False, 'n_attachment_options': 0,
                'analysis_not_success': True}
    alt = word.get('alternativoj') or {}
    sencoj = word.get('sencoj')
    options = word.get('alligo_opcioj') or []
    return {
        'has_morph_alternatives': len(alt.get('opcioj') or []) > 1,
        'has_open_sense': bool(sencoj) and sencoj.get('elektita') is None,
        'has_attachment_options': len(options) > 0,
        'n_attachment_options': len(options),
        'analysis_not_success': word.get('analizstato') != 'sukceso',
    }


def build_rows(diagnostics: list[dict], parse_fn) -> list[dict]:
    """One row per scored gold token: {'error': bool, <signals>}.

    `parse_fn(text)` returns an AST; parses are cached per sentence. The parser
    is deterministic, so re-parsing the sentence eval_conllu scored yields the
    same tokens; predicted['id'] indexes `vortoj` (1-based).
    """
    cache: dict[int, dict] = {}
    rows = []
    for d in diagnostics:
        word = None
        predicted = d.get('predicted')
        if predicted is not None:
            s = d['sentence']
            if s not in cache:
                cache[s] = {w['id']: w for w in parse_fn(d['text'])['vortoj']}
            word = cache[s].get(predicted['id'])
        row = token_signals(word)
        row['error'] = is_las_error(d)
        rows.append(row)
    return rows


def flag_stats(rows: list[dict], signal: str) -> dict:
    """Flag rate, precision P(err|flag), recall P(flag|err)."""
    n = len(rows)
    flagged = [r for r in rows if r[signal]]
    errors = [r for r in rows if r['error']]
    both = sum(1 for r in flagged if r['error'])
    return {
        'n': n, 'n_flagged': len(flagged), 'n_errors': len(errors),
        'flag_rate': len(flagged) / n if n else 0.0,
        'precision': both / len(flagged) if flagged else None,
        'recall': both / len(errors) if errors else None,
        'base_error_rate': len(errors) / n if n else 0.0,
    }


def risk_coverage(rows: list[dict], key: str = 'n_attachment_options',
                  fractions=RETAIN_FRACTIONS) -> list[dict]:
    """Keep the least-uncertain fraction (ascending `key`); report LAS on kept.

    Ties are broken at the cut by input order (stable sort), so the table is
    deterministic; tied-block size is why coarse signals plateau.
    """
    ordered = sorted(rows, key=lambda r: r[key])
    out = []
    for f in fractions:
        k = round(len(ordered) * f)
        kept = ordered[:k]
        las = sum(1 for r in kept if not r['error']) / k if k else None
        out.append({'retain': f, 'n_kept': k, 'las': las})
    return out


def calibrate(rows: list[dict]) -> dict:
    return {
        'signals': {s: flag_stats(rows, s) for s in BOOLEAN_SIGNALS},
        'risk_coverage_n_attachment_options': risk_coverage(rows),
        'las': (sum(1 for r in rows if not r['error']) / len(rows)) if rows else 0.0,
        'n_tokens': len(rows),
    }


def _pct(x):
    return '   n/a' if x is None else f'{x:6.1%}'


def print_report(name: str, result: dict) -> None:
    print(f'\n  {name.upper()}  ({result["n_tokens"]} scored tokens, '
          f'LAS_all {result["las"]:.1%})')
    print(f'    {"signal":<26}{"flag%":>8}{"prec":>8}{"recall":>8}{"base err":>10}')
    for s, st in result['signals'].items():
        print(f'    {s:<26}{_pct(st["flag_rate"])}{_pct(st["precision"])}'
              f'{_pct(st["recall"])}{_pct(st["base_error_rate"])}')
    print('    risk-coverage (order by n_attachment_options, ascending):')
    print(f'    {"retained":>10}{"n":>7}{"LAS":>8}')
    for r in result['risk_coverage_n_attachment_options']:
        print(f'    {r["retain"]:>10.0%}{r["n_kept"]:>7}{_pct(r["las"])}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--output', default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    from eval_conllu import evaluate
    from klareco.parser import parse

    from klareco import syntax_graph

    # The bounded-local candidate generator (the noisy 4-12 options/token source)
    # is opt-in (#933). Report the shipped default AND the generator switched on.
    default_mode = bool(getattr(syntax_graph, 'STRUCTURAL_CANDIDATES', True))
    modes = {'shipped_default': default_mode}
    if not default_mode:
        modes['structural_candidates_on'] = True

    print('  Parser flag calibration (BASELINE: both fixtures informed '
          'development, not generalization evidence)')
    report = {'note': 'baseline; development-informed fixtures',
              'structural_candidates_default': default_mode, 'modes': {}}
    try:
        for mode, structural in modes.items():
            syntax_graph.STRUCTURAL_CANDIDATES = structural
            # parse() is lru_cached: a stale entry would hide the mode switch.
            parse_cache_clear = getattr(parse, 'cache_clear', None)
            if parse_cache_clear:
                parse_cache_clear()
            report['modes'][mode] = {'structural_candidates': structural,
                                     'fixtures': {}}
            for name, rel in FIXTURES.items():
                path = ROOT / rel
                if not path.exists():
                    print(f'  MISSING fixture: {path}', file=sys.stderr)
                    return 1
                diagnostics: list = []
                evaluate(str(path), diagnostics=diagnostics)
                result = calibrate(build_rows(diagnostics, parse))
                report['modes'][mode]['fixtures'][name] = result
                print_report(f'{name} [{mode}]', result)
    finally:
        syntax_graph.STRUCTURAL_CANDIDATES = default_mode
        if getattr(parse, 'cache_clear', None):
            parse.cache_clear()

    out = Path(args.output)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\n  wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
