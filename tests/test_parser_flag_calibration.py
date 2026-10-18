"""Arithmetic checks for scripts/eval/parser_flag_calibration.py (synthetic data)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts' / 'eval'))

import parser_flag_calibration as pfc  # noqa: E402

pytestmark = pytest.mark.unit


def _word(alts=0, open_sense=False, options=0, status='sukceso'):
    return {
        'alternativoj': {'opcioj': [{}] * alts} if alts else None,
        'sencoj': {'elektita': None} if open_sense else None,
        'alligo_opcioj': [{}] * options or None,
        'analizstato': status,
    }


def test_flag_stats_precision_recall():
    # 10 tokens, 4 errors, 5 flagged, 3 flagged tokens are errors.
    rows = ([{'f': True, 'error': True}] * 3 + [{'f': True, 'error': False}] * 2 +
            [{'f': False, 'error': True}] + [{'f': False, 'error': False}] * 4)
    st = pfc.flag_stats(rows, 'f')
    assert st['flag_rate'] == 0.5
    assert st['precision'] == pytest.approx(3 / 5)
    assert st['recall'] == pytest.approx(3 / 4)
    assert st['base_error_rate'] == pytest.approx(0.4)


def test_flag_stats_empty_flags_gives_none():
    st = pfc.flag_stats([{'f': False, 'error': True}], 'f')
    assert st['precision'] is None and st['recall'] == 0.0


def test_risk_coverage_orders_by_signal():
    # Errors sit on the high-count tokens, so LAS rises as we retain less.
    rows = [{'k': i, 'error': i >= 5} for i in range(10)]
    table = pfc.risk_coverage(rows, key='k')
    by = {r['retain']: r for r in table}
    assert by[1.0]['las'] == pytest.approx(0.5)
    assert by[0.5]['las'] == 1.0 and by[0.5]['n_kept'] == 5
    assert by[0.9]['las'] == pytest.approx(5 / 9)


def test_token_signals_and_error_rule():
    s = pfc.token_signals(_word(alts=2, open_sense=True, options=4))
    assert s['has_morph_alternatives'] and s['has_open_sense']
    assert s['n_attachment_options'] == 4 and not s['analysis_not_success']
    assert not pfc.token_signals(_word(alts=1))['has_morph_alternatives']
    assert pfc.token_signals(_word(status='malsukceso'))['analysis_not_success']
    assert pfc.token_signals(None)['analysis_not_success']
    assert pfc.is_las_error({'errors': ['relation']})
    assert pfc.is_las_error({'errors': ['unaligned']})
    assert not pfc.is_las_error({'errors': ['pos']})


def test_build_rows_joins_by_predicted_id():
    ast = {'vortoj': [{'id': 1, **_word(options=3)}, {'id': 2, **_word()}]}
    diags = [
        {'sentence': 1, 'text': 'x', 'errors': ['head'], 'predicted': {'id': 1}},
        {'sentence': 1, 'text': 'x', 'errors': [], 'predicted': {'id': 2}},
        {'sentence': 2, 'text': 'y', 'errors': ['crash'], 'predicted': None},
    ]
    rows = pfc.build_rows(diags, lambda t: ast)
    assert [r['error'] for r in rows] == [True, False, True]
    assert rows[0]['n_attachment_options'] == 3 and rows[2]['analysis_not_success']
