#!/usr/bin/env python3
"""
Measure what the rebuilt store would cost: on-disk size with and without ast_json

VERSION: v2.2
COMPATIBLE WITH: v2.2 store schema (build_duckdb_store.py), compact AST v2 blobs
DEPENDENCIES: duckdb, a probe store built by scripts/pipeline/probe_store_943.sh
STAGE: Evaluation

Description:
    Issue #943 asks whether the store should keep `ast_json` at all. The two
    numbers that decide it are not known: the REAL compressed size of the new
    lossless v2 blobs, and what the store weighs without them. This script
    measures both on a probe store and projects to the full corpus.

    It does NOT trust a text-length-blind extrapolation: the probe is the first
    N corpus rows, which are longer than average, so every projection is made
    per text CHARACTER and scaled by the live store's corpus-wide mean sentence
    length.

Pipeline Position:
    corpus (first N rows) -> probe_store_943.sh -> probe.db -> [THIS SCRIPT]
                                                            -> report.json

Usage:
    python scripts/eval/probe_store_size.py \
        --probe data/staging/probe_943/probe.db \
        --live data/indexes/duckdb_store.db \
        --output data/staging/probe_943/report.json

Inputs:
    --probe   probe store (sentences, optionally clauses/dependency_arcs)
    --live    the live store (read-only; for corpus-wide mean text length and
              the old-format blob size on the same sids)

Outputs:
    - JSON report (path given by --output) and a printed summary.
    - Two temporary `sentences`-only copies next to the probe (with and without
      ast_json), deleted afterwards.

Quality Checks:
    - Refuses to project from a probe smaller than --min-rows.
    - Reports the old-vs-new blob ratio on IDENTICAL sids, not on different
      samples.

Last Updated: 2026-12-12
Author: Claude (for Marc Jones)
Related Issues: #943, #807, #901
See Also: scripts/pipeline/probe_store_943.sh, scripts/pipeline/reparse_store_807.sh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import duckdb

LIVE_ROWS = 4_624_110  # DESIGN.md "Current state", verified 2026-12-11


def gb(n: float) -> float:
    return n / 1e9


def file_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', required=True)
    ap.add_argument('--live', default='data/indexes/duckdb_store.db')
    ap.add_argument('--output', default=None)
    ap.add_argument('--min-rows', type=int, default=50_000)
    ap.add_argument('--target-rows', type=int, default=LIVE_ROWS)
    args = ap.parse_args()

    probe_path = Path(args.probe)
    if not probe_path.exists():
        print(f'FATAL: probe store missing: {probe_path}')
        return 2
    con = duckdb.connect(str(probe_path))
    con.execute("PRAGMA memory_limit='4GB'")
    tables = {r[0] for r in con.execute('SHOW TABLES').fetchall()}
    if 'sentences' not in tables:
        print('FATAL: probe has no sentences table')
        return 2

    n, text_chars, blob_bytes = con.execute(
        'SELECT count(*), sum(strlen(text)), sum(strlen(ast_json)) FROM sentences'
    ).fetchone()
    if n < args.min_rows:
        print(f'FATAL: probe has {n:,} rows; need >= {args.min_rows:,} to project')
        return 2
    con.execute('CHECKPOINT')
    full_size = file_size(probe_path)
    con.execute('CHECKPOINT')

    # --- `sentences` alone, WITH and WITHOUT ast_json, each in its own fresh
    # file: real compression, and an apples-to-apples comparison (the probe
    # file also holds clauses/dependency_arcs, which must not be counted as blob).
    all_cols = [r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name='sentences' ORDER BY ordinal_position").fetchall()]
    variants = {
        'with_blob': probe_path.with_name(probe_path.stem + '_withblob.db'),
        'without_blob': probe_path.with_name(probe_path.stem + '_noblob.db'),
    }
    sizes = {}
    for name, path in variants.items():
        for p in (path, Path(str(path) + '.wal')):
            if p.exists():
                p.unlink()
        cols = all_cols if name == 'with_blob' else [c for c in all_cols if c != 'ast_json']
        con.execute(f"ATTACH '{path}' AS v")
        con.execute(f"CREATE TABLE v.sentences AS SELECT {', '.join(cols)} FROM sentences")
        con.execute('DETACH v')
        tmp = duckdb.connect(str(path))
        tmp.execute('CHECKPOINT')
        tmp.close()
        sizes[name] = file_size(path)
    con.close()
    sent_with, sent_without = sizes['with_blob'], sizes['without_blob']
    noblob = variants['without_blob']
    withblob = variants['with_blob']
    derived_bytes = max(full_size - sent_with, 0)  # clauses, arcs, indexes in the probe

    # --- derived tables, if the wrapper built them -------------------------
    extra = {}
    con = duckdb.connect(str(probe_path), read_only=True)
    for t in ('clauses', 'dependency_arcs'):
        if t in tables:
            extra[t] = con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]

    # --- live store: corpus-wide mean length + old-format blob, same sids ---
    live = duckdb.connect(args.live, read_only=True)
    live.execute("PRAGMA memory_limit='4GB'")
    live_mean_chars = live.execute(
        'SELECT avg(strlen(text)) FROM (SELECT * FROM sentences '
        'USING SAMPLE 200000 ROWS (reservoir, 5))').fetchone()[0]
    max_sid = con.execute('SELECT max(sid) FROM sentences').fetchone()[0]
    old = dict(live.execute(
        'SELECT sid, strlen(ast_json) FROM sentences WHERE sid <= ?',
        [max_sid]).fetchall())
    new = dict(con.execute('SELECT sid, strlen(ast_json) FROM sentences').fetchall())
    common = [s for s in new if s in old]
    old_b = sum(old[s] for s in common)
    new_b = sum(new[s] for s in common)
    con.close()
    live.close()

    # --- projection, per text character ------------------------------------
    probe_mean_chars = text_chars / n
    scale_rows = args.target_rows / n
    scale_len = live_mean_chars / probe_mean_chars  # probe sentences run long
    s = scale_rows * scale_len
    blob_share = (sent_with - sent_without) / sent_with
    report = {
        'probe_rows': n,
        'probe_mean_text_chars': round(probe_mean_chars, 1),
        'live_mean_text_chars': round(live_mean_chars, 1),
        'probe_is_longer_by': round(probe_mean_chars / live_mean_chars, 2),
        'blob_bytes_avg_new_v2': round(blob_bytes / n),
        'blob_bytes_avg_old_same_sids': round(old_b / len(common)),
        'new_over_old_blob_ratio_same_sids': round(new_b / old_b, 2),
        'sentences_only_bytes_with_blob': sent_with,
        'sentences_only_bytes_without_blob': sent_without,
        'blob_share_of_sentences_table_on_disk': round(blob_share, 3),
        'probe_file_bytes_total_incl_derived_tables_and_indexes': full_size,
        'derived_tables_and_indexes_bytes_in_probe': derived_bytes,
        'projection_target_rows': args.target_rows,
        'projected_sentences_GB_with_blob': round(gb(sent_with * s), 1),
        'projected_sentences_GB_without_blob': round(gb(sent_without * s), 1),
        'projected_derived_tables_GB': round(gb(derived_bytes * scale_rows * scale_len), 1),
        'derived_tables_in_probe': extra,
        'note': 'projection scales rows and corrects for the probe having longer '
                'sentences than the corpus mean; first-N rows are not a random sample',
    }
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(args.output).with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2))
        os.replace(tmp, args.output)
        print(f'\nwrote {args.output}')
    for path in (noblob, withblob):
        for p in (path, Path(str(path) + '.wal')):
            if p.exists():
                p.unlink()
    return 0


if __name__ == '__main__':
    sys.exit(main())
