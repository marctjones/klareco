#!/usr/bin/env python3
"""
Backfill gold_answer_span on the frozen benchmark rebaseline_500 (#934).

VERSION: v1.0
COMPATIBLE WITH: data/test_sets/rebaseline_500.jsonl (500 rows, ensure_ascii=False serialization)
DEPENDENCIES: none (stdlib)
STAGE: Evaluation / test-set construction

Description:
    Extraction is unscorable on rebaseline_500 because no row carries
    gold_answer_span (0/500), so klareco/eval/answer_scoring.py falls back to
    scoring against whole passages. For every row whose expected_answer is a
    case-insensitive verbatim substring of source_sentence_text (R9 / R17), this
    script adds gold_answer_span set to the exact substring as it appears in the
    source (keeping the source's casing and diacritics). Rows that do not qualify
    get no key and are written to a report as R9 candidates for human review.

    Edits are byte-level: each line is parsed only to read its fields, and the new
    line is built by inserting the fragment before the closing brace. This keeps
    every other byte of the file unchanged. Each line must round-trip under the
    detected serialization or the script aborts rather than guess.

    No hand annotation, no LLM calls. A second run is a no-op.

Pipeline Position:
    qa_gold_v2 -> build_rebaseline_500.py -> rebaseline_500.jsonl -> [THIS SCRIPT] -> evaluate_extractive_qa.py

Usage:
    python scripts/qa/backfill_gold_answer_span.py            # dry run, prints counts
    python scripts/qa/backfill_gold_answer_span.py --apply    # rewrites the benchmark + report

Inputs:
    - data/test_sets/rebaseline_500.jsonl (JSONL, one row per line)

Outputs:
    - data/test_sets/rebaseline_500.jsonl (with --apply; only qualifying lines change)
    - data/staging/rebaseline_500_r9_candidates.jsonl (with --apply; gitignored report
      of rows without a span: id, expected_answer, source_sentence_text)

Quality Checks:
    - Every written span is asserted to be a substring of its source_sentence_text.
    - Every rewritten line is asserted to equal the original with only the fragment inserted.
    - Aborts if any line does not round-trip under the detected serialization.

Last Updated: 2026-10-17
Author: Claude (Haiku 5.5) for Marc Jones
Related Issues: #934, #869, #783
See Also: docs/QA_TEST_SET_QUALITY_STANDARD.md (R9, R17), klareco/eval/answer_scoring.py
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_SET = ROOT / "data" / "test_sets" / "rebaseline_500.jsonl"
REPORT = ROOT / "data" / "staging" / "rebaseline_500_r9_candidates.jsonl"
FIELD = "gold_answer_span"


@dataclass
class BackfillResult:
    text: str
    added: int = 0
    already_present: int = 0
    unmatched: list = field(default_factory=list)
    ensure_ascii: bool = False


def find_span(answer, source):
    """Return the substring of `source` that matches `answer` case-insensitively, or None."""
    if not answer or not source:
        return None
    m = re.search(re.escape(answer), source, flags=re.IGNORECASE)
    return m.group(0) if m else None


def detect_serialization(lines):
    """Pick the json.dumps ensure_ascii flag under which every line round-trips exactly."""
    for ensure_ascii in (False, True):
        if all(
            json.dumps(json.loads(body), ensure_ascii=ensure_ascii) == body
            for body in (line.rstrip("\n") for line in lines)
        ):
            return ensure_ascii
    raise SystemExit("ABORT: no json.dumps serialization round-trips every line; refusing to edit.")


def backfill_text(text):
    lines = text.splitlines(keepends=True)
    ensure_ascii = detect_serialization(lines)
    result = BackfillResult(text="", ensure_ascii=ensure_ascii)
    out = []
    for raw in lines:
        nl = "\n" if raw.endswith("\n") else ""
        body = raw[: len(raw) - len(nl)]
        row = json.loads(body)

        if FIELD in row:
            result.already_present += 1
            out.append(raw)
            continue

        span = find_span(row.get("expected_answer"), row.get("source_sentence_text"))
        if span is None:
            result.unmatched.append({
                "id": row.get("id"),
                "expected_answer": row.get("expected_answer"),
                "source_sentence_text": row.get("source_sentence_text"),
            })
            out.append(raw)
            continue

        assert span in row["source_sentence_text"], "span must be a substring of its source"
        if not body.endswith("}"):
            raise SystemExit(f"ABORT: row {row.get('id')} does not end with '}}'.")
        fragment = ', "' + FIELD + '": ' + json.dumps(span, ensure_ascii=ensure_ascii)
        new_body = body[:-1] + fragment + "}"
        # Guard: the new line must parse to the old row plus exactly the new key.
        assert json.loads(new_body) == {**row, FIELD: span}
        out.append(new_body + nl)
        result.added += 1

    result.text = "".join(out)
    return result


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--apply", action="store_true", help="write the benchmark and the report (default: dry run)")
    ap.add_argument("--test-set", type=Path, default=TEST_SET)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args(argv)

    original = args.test_set.read_text(encoding="utf-8")
    result = backfill_text(original)
    total = len(original.splitlines())
    with_span = result.already_present + result.added
    print(f"rows: {total}")
    print(f"already had gold_answer_span: {result.already_present}")
    print(f"newly qualifying (span added): {result.added}")
    print(f"without span (R9 candidates): {len(result.unmatched)}")
    print(f"rows with span after run: {with_span} / {total}")

    if not args.apply:
        print("dry run: no files written (pass --apply to write)")
        return 0

    if result.text != original:
        write_atomic(args.test_set, result.text)
        print(f"wrote {args.test_set}")
    else:
        print(f"no change to {args.test_set} (already backfilled)")

    with open(args.report, "w", encoding="utf-8") as fh:
        for entry in result.unmatched:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"wrote report {args.report} ({len(result.unmatched)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
