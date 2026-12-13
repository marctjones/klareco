"""Exercise decoding at the real retrieval boundary, including corrupt blobs."""
import json
import shutil

import duckdb
import pytest

from klareco.parser import parse
from klareco.rag.duckdb_retriever import DuckDBRetriever


@pytest.mark.parametrize('blob', [
    None,
    '{broken json',
    json.dumps({'_ast_format': 999, 'vortoj': [], 'structure': {}}),
    json.dumps({'_ast_format': 2, 'vortoj': [],
                'structure': {'subjekto': {'$token': 123}}}),
])
def test_corrupt_stored_ast_does_not_become_empty_evidence(mini_store, tmp_path, blob):
    original, whoosh = mini_store
    target = tmp_path / 'corrupt.db'
    shutil.copy2(original, target)
    with duckdb.connect(str(target)) as con:
        con.execute('UPDATE sentences SET ast_json = ?', [blob])
    # Stored-blob mode is what reads (and must reject) a corrupt blob; the
    # default mode (#943) never reads it.
    retriever = DuckDBRetriever(whoosh, target, parse_on_demand=False)
    try:
        with pytest.raises(ValueError):
            retriever.retrieve_with_ast_roles(parse('Kiu kreis Esperanton?'), top_k=3)
    finally:
        retriever.con.close()
        if retriever._cached_searcher is not None:
            retriever._cached_searcher.close()


# --- #943: parse-on-demand mode -------------------------------------------

def _close(retriever):
    retriever.con.close()
    if retriever._cached_searcher is not None:
        retriever._cached_searcher.close()


def test_parse_on_demand_is_the_default(mini_store, monkeypatch):
    monkeypatch.delenv('KLARECO_PARSE_ON_DEMAND', raising=False)
    original, whoosh = mini_store
    retriever = DuckDBRetriever(whoosh, original)
    try:
        assert retriever.parse_on_demand is True
    finally:
        _close(retriever)


def test_env_switch_restores_stored_blob_mode(mini_store, monkeypatch):
    monkeypatch.setenv('KLARECO_PARSE_ON_DEMAND', '0')
    original, whoosh = mini_store
    retriever = DuckDBRetriever(whoosh, original)
    try:
        assert retriever.parse_on_demand is False
    finally:
        _close(retriever)


def test_stored_mode_on_a_blobless_store_fails_loudly(mini_store, tmp_path):
    """Asking for stored trees from a store that has none must raise, not
    return empty evidence."""
    original, whoosh = mini_store
    target = tmp_path / 'blobless.db'
    shutil.copy2(original, target)
    with duckdb.connect(str(target)) as con:
        con.execute('ALTER TABLE sentences DROP COLUMN ast_json')
    retriever = DuckDBRetriever(whoosh, target, parse_on_demand=False)
    try:
        with pytest.raises(Exception):
            retriever.retrieve_with_ast_roles(parse('Kiu kreis Esperanton?'), top_k=3)
    finally:
        _close(retriever)


def test_parse_on_demand_ignores_corrupt_blobs_and_parses_the_text(mini_store, tmp_path):
    """The stored tree is never read, so a corrupt blob cannot affect the result;
    the AST is exactly what the current parser makes of the stored text."""
    original, whoosh = mini_store
    target = tmp_path / 'corrupt_blobs.db'
    shutil.copy2(original, target)
    with duckdb.connect(str(target)) as con:
        con.execute("UPDATE sentences SET ast_json = '{broken json'")
    retriever = DuckDBRetriever(whoosh, target, parse_on_demand=True)
    try:
        rows = retriever.retrieve_with_ast_roles(parse('Kiu kreis Esperanton?'), top_k=3)
        assert rows
        assert all(r['ast'] == parse(r['text']) for r in rows)
    finally:
        _close(retriever)


def test_parse_on_demand_works_without_the_blob_column(mini_store, tmp_path):
    """A store built without ast_json can still be served in this mode."""
    original, whoosh = mini_store
    target = tmp_path / 'no_blob_column.db'
    shutil.copy2(original, target)
    with duckdb.connect(str(target)) as con:
        con.execute('ALTER TABLE sentences DROP COLUMN ast_json')
    retriever = DuckDBRetriever(whoosh, target, parse_on_demand=True)
    try:
        rows = retriever.retrieve_with_ast_roles(parse('Kiu kreis Esperanton?'), top_k=3)
        assert rows and all(r['ast'] == parse(r['text']) for r in rows)
    finally:
        _close(retriever)


def test_parse_on_demand_matches_stored_trees_on_a_fresh_store(mini_store):
    """On a store built by the current parser the two modes agree exactly."""
    original, whoosh = mini_store
    q = parse('Kiu kreis Esperanton?')
    stored = DuckDBRetriever(whoosh, original, parse_on_demand=False)
    live = DuckDBRetriever(whoosh, original, parse_on_demand=True)
    try:
        a = stored.retrieve_with_ast_roles(q, top_k=3)
        b = live.retrieve_with_ast_roles(q, top_k=3)
        assert [r['id'] for r in a] == [r['id'] for r in b]
        assert [r['ast'] for r in a] == [r['ast'] for r in b]
    finally:
        _close(stored)
        _close(live)
