"""
Tests for scripts/qa/backfill_gold_answer_span.py (#934).

Covers: a match that differs only in casing keeps the source's casing, a
non-match gets no key, a second run is a no-op, and the committed benchmark
satisfies the R9 span invariant.
"""

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "qa" / "backfill_gold_answer_span.py"
BENCH = ROOT / "data" / "test_sets" / "rebaseline_500.jsonl"


@pytest.fixture(scope="module")
def backfill():
    spec = importlib.util.spec_from_file_location("backfill_gold_answer_span", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _line(row):
    return json.dumps(row, ensure_ascii=False) + "\n"


def _text(*rows):
    return "".join(_line(r) for r in rows)


CASE_ROW = {
    "id": "t-case",
    "question": "Kiu estis Zamenhof?",
    "expected_answer": "zamenhof",
    "source_sentence_text": "Ludoviko Zamenhof kreis Esperanton.",
    "source": "test",
}
NONMATCH_ROW = {
    "id": "t-miss",
    "question": "Kio estas hundo?",
    "expected_answer": "katidoj",
    "source_sentence_text": "Ludoviko Zamenhof kreis Esperanton.",
    "source": "test",
}


def test_casing_only_match_keeps_source_casing(backfill):
    result = backfill.backfill_text(_text(CASE_ROW))
    row = json.loads(result.text)
    assert row["gold_answer_span"] == "Zamenhof"
    assert row["gold_answer_span"] in row["source_sentence_text"]
    assert result.added == 1
    assert result.unmatched == []


def test_nonmatch_gets_no_key_and_is_reported(backfill):
    result = backfill.backfill_text(_text(NONMATCH_ROW))
    assert result.text == _text(NONMATCH_ROW)
    assert "gold_answer_span" not in json.loads(result.text)
    assert result.added == 0
    assert [u["id"] for u in result.unmatched] == ["t-miss"]


def test_only_the_fragment_is_inserted(backfill):
    original = _text(CASE_ROW)
    result = backfill.backfill_text(original)
    old, new = original.rstrip("\n"), result.text.rstrip("\n")
    fragment = ', "gold_answer_span": "Zamenhof"'
    assert new.replace(fragment, "", 1) == old


def test_second_run_is_a_noop(backfill):
    once = backfill.backfill_text(_text(CASE_ROW, NONMATCH_ROW))
    twice = backfill.backfill_text(once.text)
    assert twice.text == once.text
    assert twice.added == 0
    assert twice.already_present == 1


def test_non_ascii_serialization_preserved(backfill):
    row = {
        "id": "t-diacritics",
        "expected_answer": "Ĉu",
        "source_sentence_text": "Ĉu vi parolas Esperanton?",
    }
    result = backfill.backfill_text(_text(row))
    assert result.ensure_ascii is False
    assert "Ĉu" in result.text
    assert json.loads(result.text)["gold_answer_span"] == "Ĉu"


def test_committed_benchmark_spans_are_substrings_of_their_source():
    rows = [json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 500
    spanned = [r for r in rows if "gold_answer_span" in r]
    assert len(spanned) == 355
    for r in spanned:
        assert r["gold_answer_span"] in r["source_sentence_text"], r["id"]
