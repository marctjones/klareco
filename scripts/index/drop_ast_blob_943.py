#!/usr/bin/env python3
"""
Build a copy of the store WITHOUT the ast_json column (new-table-swap, aside)

VERSION: v2.2
COMPATIBLE WITH: v2.2 store schema; readers that parse trees from `text` (#943)
DEPENDENCIES: duckdb
STAGE: Index

Description:
    #943: the retriever now parses each top-k candidate's tree from `text` on
    demand, so the stored `ast_json` blob (~97% of the `sentences` table on
    disk) is dead weight. This script writes a NEW store file with every table
    carried across and `sentences` rewritten without `ast_json`. It never
    modifies the live store: the caller swaps the files (see
    scripts/pipeline/drop_ast_blob_943.sh, which keeps the old store as a
    backup until you delete it).

    New-table-swap (CTAS into a fresh file) is used instead of
    `ALTER TABLE DROP COLUMN` because DuckDB does not auto-vacuum: an in-place
    drop on a 4.6M-row table would leave the blob's pages allocated (the
    Stage-2 lesson in CLAUDE.md).

Pipeline Position:
    duckdb_store.db --[THIS]--> duckdb_store_noblob.db --(swap)--> duckdb_store.db

Usage:
    python scripts/index/drop_ast_blob_943.py \
        --live data/indexes/duckdb_store.db \
        --out data/indexes/duckdb_store_noblob.db [--fresh]

Inputs:
    --live   the current store (attached READ-ONLY)

Outputs:
    --out    the new store, plus <out>.manifest.json with the verification

Quality Checks (any failure exits 2 and leaves --out for inspection):
    - every table's row count equals the live store's
    - `sentences` has no ast_json column
    - sum(hash(text)) over `sentences` equals the live store's (no row altered)
    - non-null counts of the shredded filter columns equal the live store's
    - every live index is recreated, and sid is unique

Last Updated: 2026-12-13
Author: Claude (for Marc Jones)
Related Issues: #943, #807
See Also: scripts/pipeline/drop_ast_blob_943.sh, klareco/rag/duckdb_retriever.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import duckdb

SHREDDED = ('subj_radiko', 'subj_vortspeco', 'subj_kazo', 'verb_radiko',
            'verb_tempo', 'obj_radiko', 'obj_kazo', 'aliaj_json')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', default='data/indexes/duckdb_store.db')
    ap.add_argument('--out', default='data/indexes/duckdb_store_noblob.db')
    ap.add_argument('--fresh', action='store_true',
                    help='delete an existing --out first')
    args = ap.parse_args()

    live_path, out = Path(args.live), Path(args.out)
    if not live_path.exists():
        print(f'FATAL: live store missing: {live_path}')
        return 2
    if out.resolve() == live_path.resolve():
        print('FATAL: --out must not be the live store')
        return 2
    for p in (out, Path(str(out) + '.wal')):
        if p.exists():
            if not args.fresh:
                print(f'FATAL: {p} exists; use --fresh to rebuild it')
                return 2
            p.unlink()

    t0 = time.time()
    con = duckdb.connect(str(out))
    con.execute("PRAGMA memory_limit='8GB'")
    con.execute("PRAGMA threads=4")
    con.execute(f"ATTACH '{live_path}' AS live (READ_ONLY)")

    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name='live' "
        "ORDER BY table_name").fetchall()]
    print(f'tables in live store: {tables}')

    for t in tables:
        if t == 'sentences':
            cols = [r[0] for r in con.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_catalog='live' AND table_name='sentences' "
                "ORDER BY ordinal_position").fetchall()]
            keep = [c for c in cols if c != 'ast_json']
            print(f'sentences: dropping ast_json, keeping {len(keep)} columns')
            con.execute(f"CREATE TABLE sentences AS SELECT {', '.join(keep)} "
                        f"FROM live.sentences ORDER BY sid")
        else:
            con.execute(f'CREATE TABLE {t} AS SELECT * FROM live.{t}')
        print(f'  copied {t}  ({time.time() - t0:.0f}s)')

    # CTAS drops constraints: restore the sid primary-key lookup the retriever
    # relies on, then every secondary index the live store had.
    con.execute('CREATE UNIQUE INDEX pk_sentences_sid ON sentences(sid)')
    n_idx = 0
    for (sql,) in con.execute(
            "SELECT sql FROM duckdb_indexes() WHERE database_name='live' "
            "AND sql IS NOT NULL").fetchall():
        con.execute(sql)
        n_idx += 1
    print(f'recreated {n_idx} secondary indexes + unique sid  ({time.time() - t0:.0f}s)')

    # ---- verification ----------------------------------------------------
    problems: list[str] = []
    counts = {}
    for t in tables:
        a = con.execute(f'SELECT count(*) FROM live.{t}').fetchone()[0]
        b = con.execute(f'SELECT count(*) FROM main.{t}').fetchone()[0]
        counts[t] = (a, b)
        if a != b:
            problems.append(f'row count {t}: live={a:,} new={b:,}')
    if 'ast_json' in {r[0] for r in con.execute('DESCRIBE main.sentences').fetchall()}:
        problems.append('ast_json is still present')
    ha = con.execute('SELECT sum(hash(text)::HUGEINT) FROM live.sentences').fetchone()[0]
    hb = con.execute('SELECT sum(hash(text)::HUGEINT) FROM main.sentences').fetchone()[0]
    if ha != hb:
        problems.append('sum(hash(text)) differs: a row was altered')
    for c in SHREDDED:
        a = con.execute(f'SELECT count({c}) FROM live.sentences').fetchone()[0]
        b = con.execute(f'SELECT count({c}) FROM main.sentences').fetchone()[0]
        if a != b:
            problems.append(f'non-null {c}: live={a:,} new={b:,}')
    dup = con.execute('SELECT count(*) - count(DISTINCT sid) FROM sentences').fetchone()[0]
    if dup:
        problems.append(f'{dup:,} duplicate sids')

    con.execute('DETACH live')
    con.execute('CHECKPOINT')
    con.close()

    live_gb = os.path.getsize(live_path) / 1e9
    out_gb = os.path.getsize(out) / 1e9
    manifest = {
        'row_counts_live_new': counts,
        'live_file_GB': round(live_gb, 2),
        'new_file_GB': round(out_gb, 2),
        'saved_GB': round(live_gb - out_gb, 2),
        'secondary_indexes': n_idx,
        'problems': problems,
        'seconds': round(time.time() - t0),
    }
    Path(str(out) + '.manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    if problems:
        print('\nFAILED verification:\n  ' + '\n  '.join(problems))
        return 2
    print(f'\nOK: {out} is {out_gb:.1f} GB (live {live_gb:.1f} GB, saves {live_gb - out_gb:.1f} GB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
