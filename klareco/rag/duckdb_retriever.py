"""DuckDB-backed retriever — the Kuzu replacement.

Pipeline per query (drop-in for RetrieveStage; same contract as the
retired WhooshRetriever.retrieve_with_ast_roles):

  1. Whoosh BM25 over the question's content terms  -> candidate sids
  2. ONE indexed DuckDB fetch for those sids         -> shredded cols
                                                        + ast_json blob
  3. light question-type bias using the shredded columns
     (deep AST-role boosting stays in DeterministicRerankStage, which
      now gets a real AST for free via json.loads(ast_json))
  4. return [{id, text, ast, score}], ast = json.loads(ast_json)

Measured rationale (2026-05): replaces a 7-query unindexed graph
traversal (~2.6 s warm) + ~17 s/AST KuzuASTReconstructor with one
indexed filter (~8 ms) + ~0.9 ms/AST blob deserialize.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
from whoosh import scoring
from whoosh.index import open_dir
from whoosh.qparser import OrGroup, QueryParser

from klareco.ast_storage import expand_ast, is_compact_ast
from klareco.frame_verb import infinitive_complement
from klareco.parser import parse
from klareco.rag.query_expansion import build_expanded_query, question_anchors

logger = logging.getLogger(__name__)

# Esperanto question/function words dropped from the BM25 query.
_STOP = set('kiu kio kie kiam kiom kial kiel kiuj kion estas estis estos '
            'la de en al el ĉu por kaj aŭ ke ne je da'.split())


class _PhaseTimer:
    """Minimal stand-in for orchestrator.phase_timer.PhaseTimer so
    RetrieveStage's getattr(retriever,'_phase_timer').snapshot() works."""
    def __init__(self):
        self._t: Dict[str, float] = {}

    def reset(self):
        self._t = {}

    def add(self, name: str, ms: float):
        self._t[name] = self._t.get(name, 0.0) + ms

    def snapshot(self) -> Dict[str, float]:
        return dict(self._t)


def _content_terms(q: str) -> List[str]:
    toks = re.findall(r"[\wĉĝĥĵŝŭĈĜĤĴŜŬ-]+", q.lower())
    return [t for t in toks if t not in _STOP and len(t) > 2]


def _kerno(node) -> dict:
    if not isinstance(node, dict):
        return {}
    if node.get('tipo') == 'vortgrupo':
        return node.get('kerno') or {}
    return node


class DuckDBRetriever:
    def __init__(self, whoosh_index_dir: Path, duckdb_path: Path,
                 parse_on_demand: Optional[bool] = None):
        """
        parse_on_demand (#943): build each top-k candidate's AST by parsing its
        `text` with the CURRENT parser. This is the DEFAULT (None -> env
        KLARECO_PARSE_ON_DEMAND, which defaults to '1'); the store no longer
        keeps parse trees. Set KLARECO_PARSE_ON_DEMAND=0 (or pass False) to read
        a stored `ast_json` instead; that needs a store that still has the
        column and raises loudly if it is absent or NULL. Measured 2026-12-12:
        ~0.8-1.1 ms/sentence, and end-to-end latency within noise of the blob
        read (p50 295 vs 290 ms at top_k=20).
        """
        if parse_on_demand is None:
            parse_on_demand = os.environ.get('KLARECO_PARSE_ON_DEMAND', '1') != '0'
        self.parse_on_demand = bool(parse_on_demand)
        self.whoosh_index_dir = Path(whoosh_index_dir)
        self.duckdb_path = Path(duckdb_path)
        logger.info("Loading Whoosh index from %s", whoosh_index_dir)
        self.ix = open_dir(str(whoosh_index_dir))
        logger.info("Connecting to DuckDB store at %s", duckdb_path)
        # read_only so many eval workers can share the file.
        self.con = duckdb.connect(str(duckdb_path), read_only=True)
        self._phase_timer = _PhaseTimer()
        # Cached searcher + parser. Opening a Whoosh searcher re-opens the segment
        # files (~220 ms measured 2026-07-17 — 15% of retrieval wall clock); the
        # index is read-only in this process, so one long-lived searcher is safe.
        self._cached_searcher = None
        self._qp = QueryParser('text', self.ix.schema, group=OrGroup)
        # #865/#872 alias bridge (env-gated). alias_variant questions name an
        # entity under one surface form ('Spirited Away') while the gold uses
        # another ('La vojaĝo de Ĉihiro'); ALIASO maps alias -> canonical so the
        # BM25 query can reach the gold. Proven gate-passing (+0.0226 MRR on the
        # alias_variant band, p=0.0014, zero control regression). Now read from
        # ontology_edges (rel='ALIASO') — the store is the ONE home (#872), not a
        # standalone JSON. Fail-loud if requested but absent.
        # Default ON (#872): gate-passing (+0.0228 MRR on alias_variant, zero
        # control regression on rebaseline_210 — bench_history 2026-07-19), and
        # now schema-first (reads ontology_edges, the home the parked decision
        # asked for). Set KLARECO_ALIAS_BRIDGE=0 to disable. A store without
        # ALIASO rows (e.g. the tiny contract-suite store) is a graceful no-op —
        # the bridge is an optional enhancement, not a required dependency.
        self._alias: Dict[str, str] = {}
        if os.environ.get('KLARECO_ALIAS_BRIDGE', '1') == '1':
            self._alias = {
                r[0]: r[1] for r in self.con.execute(
                    "SELECT radiko, class_id FROM ontology_edges "
                    "WHERE rel='ALIASO'").fetchall()}
            logger.info("Alias bridge: %d ALIASO aliases from ontology_edges",
                        len(self._alias))

    def _searcher(self):
        if self._cached_searcher is None:
            self._cached_searcher = self.ix.searcher(weighting=scoring.BM25F())
        return self._cached_searcher

    # --- question analysis -------------------------------------------------
    @staticmethod
    def _question_type(question_ast: Dict) -> str:
        if question_ast.get('syntax', {}).get('version') in (1, 2):
            from klareco.syntax_graph import main_clause_tokens
            for word in main_clause_tokens(question_ast):
                root = word.get('radiko', '')
                if root.startswith('ki') and word.get('vortspeco') == 'korelativo':
                    return root.upper()
            return 'UNKNOWN'
        subj = question_ast.get('subjekto') or {}
        k = _kerno(subj)
        if k.get('vortspeco') == 'korelativo':
            return (k.get('radiko') or '').upper()
        # fall back to scanning aliaj for a ki- correlative
        for a in question_ast.get('aliaj') or []:
            w = _kerno(a)
            if w.get('vortspeco') == 'korelativo':
                return (w.get('radiko') or '').upper()
        return 'UNKNOWN'

    @staticmethod
    def _question_text(question_ast: Dict) -> str:
        if question_ast.get('syntax', {}).get('version') in (1, 2):
            return question_ast['source']['normalized']
        words = []

        def walk(n):
            if not isinstance(n, dict):
                return
            if n.get('tipo') == 'vorto':
                pv = n.get('plena_vorto')
                if pv:
                    words.append(pv)
                return
            if n.get('kerno'):
                walk(n['kerno'])
            for c in n.get('priskriboj', []) or []:
                walk(c)
        for key in ('subjekto', 'verbo', 'objekto'):
            if question_ast.get(key):
                walk(question_ast[key])
        # R1: `Kiu povas SOLVI ...?` -- the infinitive is in no frame slot, so its
        # content term never reached the query. Opt-in (KLARECO_LEXICAL_VERB=1).
        inf = infinitive_complement(question_ast)
        if inf is not None:
            walk(inf)
        for a in question_ast.get('aliaj') or []:
            walk(a)
        return ' '.join(words)

    # --- retrieval ---------------------------------------------------------
    def retrieve_with_ast_roles(self, question_ast: Dict,
                                top_k: int = 20) -> List[Dict]:
        self._phase_timer.reset()
        qtext = self._question_text(question_ast)
        qtype = self._question_type(question_ast)
        terms = _content_terms(qtext)
        if not terms:
            return []

        # Faithful surface string for anchor extraction: every token in order,
        # original casing (proper nouns are found by capitalization). `qtext`
        # from _question_text() walks only the top clause and drops subordinate
        # clauses + quotes, so anchors like 'Orienton'/«Californication» vanish.
        atext = ' '.join(
            w.get('plena_vorto', '') for w in (question_ast.get('vortoj') or [])
        ).strip() or qtext

        # 1. Whoosh BM25 -> candidate sids (wide net; DuckDB refines).
        #    The searcher and parser are CACHED (see _searcher()): opening a
        #    searcher re-opens the segment files (~220 ms measured) and the index
        #    is read-only here, so paying that per query was pure waste.
        t0 = time.time()
        cand_ids: List[int] = []
        s = self._searcher()
        # #855: selective, DOWN-WEIGHTED variant expansion (compound-split,
        # acronym, ordinal, de-inflected proper terms). Weight chosen END-TO-END
        # on rebaseline_210: w=0.3 raises answer_accuracy for EVERY reranker
        # (baseline 27.6->28.6, B_phrase 28.1->30.0; deep band 5.7->7.1) with the
        # trivial band fully recovered downstream (44.3->44.3) — the small
        # retrieval-rank slips never reach the answer. KLARECO_QE_WEIGHT
        # overrides (0 disables).
        _w = float(os.environ.get('KLARECO_QE_WEIGHT', '0.3'))
        if _w > 0:
            qstr = build_expanded_query(terms, raw_question=qtext, weight=_w)
        else:
            qstr = ' OR '.join(terms)
        # #865/#872 alias bridge: if a question anchor is a known ALIASO alias,
        # OR-in its canonical title as a full-weight phrase — a real content term
        # the gold sentence uses (bridged golds reach top-5), NOT a synthetic
        # rank injection (#870). Gated OFF by default; reads from ontology_edges.
        if self._alias:
            seen = {t.lower() for t in terms}
            for a in question_anchors(atext)[:4]:
                canon = self._alias.get(a.lower())
                if canon and canon.lower() not in seen:
                    seen.add(canon.lower())
                    qstr += f' OR "{canon}"'
        q = self._qp.parse(qstr)
        for hit in s.search(q, limit=max(top_k * 15, 300)):
            try:
                cand_ids.append(int(hit['id']))
            except (KeyError, ValueError):
                continue
        self._phase_timer.add('whoosh_query', (time.time() - t0) * 1000)

        # Synthetic-rank union candidates (#870 title-union, #856 definitional).
        # Both add sids the OR-query misses; they enter scoring at a flat
        # synthetic rank (30) — present and competitive, but not auto-top.
        extra_rank: Dict[int, int] = {}
        _ur = int(os.environ.get('KLARECO_UNION_RANK', '30'))
        if os.environ.get('KLARECO_TITLE_UNION', '0') == '1':
            # #870: sentences from the article NAMED by a question anchor
            # ("...ĉefkantisto de Coldplay?" -> article 'Coldplay').
            for a in question_anchors(atext)[:3]:
                try:
                    for (sid_,) in self.con.execute(
                            "SELECT sid FROM sentences WHERE lower(article_title)"
                            "=lower(?) LIMIT 30", [a]).fetchall():
                        extra_rank.setdefault(int(sid_), _ur)
                except Exception:
                    pass
        if os.environ.get('KLARECO_DEF_ANCHOR', '0') == '1':
            # #856: definitional questions -> phrase-anchor '"X estas"'.
            ql = qtext.lower()
            if ql.startswith(('kio ', 'kion ')) or 'signifas' in ql:
                for a in question_anchors(atext)[:2]:
                    try:
                        pq = self._qp.parse(f'"{a} estas"')
                        for hit in s.search(pq, limit=30):
                            extra_rank.setdefault(int(hit['id']), _ur)
                    except Exception:
                        pass
        for sid_ in extra_rank:
            if sid_ not in cand_ids:
                cand_ids.append(sid_)

        if not cand_ids:
            return []

        # 2. ONE indexed DuckDB fetch for the candidates. Wrapped in a
        # try/except + chunked fallback to survive a corrupt block: if a
        # single batch SELECT hits the bad block we fall back to per-sid
        # fetches and skip the ones that throw. The DB has a known-bad
        # block at file offset ~30GB (2026-05-21 incident); rebuild is
        # pending. This wrap prevents one bad block from blocking ALL
        # retrieval.
        # ⚠️ #864: the candidate fetch reads ONLY the light shredded columns the
        # boost needs. text + ast_json are hauled in a SECOND query for the final
        # top_k only — fetching ast_json for all top_k*15 (=1,500) candidates
        # moved ~3 MB of compact blobs per query to score rows we discard
        # (measured: DuckDB dominated 82.6% of retrieval wall clock).
        t0 = time.time()
        placeholders = ','.join('?' * len(cand_ids))
        # klareco#905: only IO/corruption-class errors are recoverable here —
        # they're the known-bad-block scenario the fallback below exists for.
        # A schema error (BinderException/CatalogException: a column or table
        # this query names doesn't exist) is a bug, not a corrupt block, and
        # must propagate so RetrieveStage.on_failure stamps stage_failed
        # instead of silently degrading to an empty result (#881's failure
        # mode, on the one path that always runs).
        _RECOVERABLE_DB_ERRORS = (
            duckdb.IOException, duckdb.InternalException, duckdb.FatalException,
        )
        try:
            rows = self.con.execute(
                f"SELECT sid, subj_vortspeco, obj_radiko "
                f"FROM sentences WHERE sid IN ({placeholders})",
                cand_ids,
            ).fetchall()
        except _RECOVERABLE_DB_ERRORS as e:
            # Likely corrupt-block IO. Fall back to per-sid fetch, dropping
            # the ones that throw.
            logger.warning(f"Bulk fetch failed ({e}); falling back to per-sid")
            rows = []
            for sid in cand_ids:
                try:
                    r = self.con.execute(
                        "SELECT sid, subj_vortspeco, obj_radiko "
                        "FROM sentences WHERE sid = ?", [sid]).fetchone()
                    if r:
                        rows.append(r)
                except _RECOVERABLE_DB_ERRORS:
                    continue
        self._phase_timer.add('duckdb_fetch', (time.time() - t0) * 1000)

        # rank-position from Whoosh = base relevance signal
        rank_of = {sid: i for i, sid in enumerate(cand_ids)}
        # union candidates score at their synthetic rank, not their append position
        for sid_, r_ in extra_rank.items():
            rank_of[sid_] = min(rank_of.get(sid_, r_), r_)

        # 3. Light question-type bias on shredded columns. Deep AST-role
        #    boosting is left to DeterministicRerankStage (it now gets a
        #    real AST for free from ast_json).
        t0 = time.time()
        q_obj = _kerno((question_ast.get('objekto') or {})).get('radiko')
        scored = []
        for sid, subj_vs, obj_r in rows:
            base = 1.0 / (1 + rank_of.get(sid, len(cand_ids)))
            boost = 1.0
            if qtype in ('KIU', 'KIE') and subj_vs == 'propra_nomo':
                boost += 0.5
            if q_obj and obj_r == q_obj:
                boost += 0.5
            scored.append({
                'id': str(sid),
                'text': None,             # filled for the top_k below
                'ast': None,
                'score': base * boost * 10.0,
                'source': 'duckdb',
            })
        scored.sort(key=lambda r: r['score'], reverse=True)
        top = scored[:top_k]

        # Second fetch: text + ast_json for the WINNERS only (~top_k rows, not 15x).
        top_ids = [int(r['id']) for r in top]
        heavy: dict = {}
        if top_ids:
            ph = ','.join('?' * len(top_ids))
            try:
                # On-demand mode never touches the blob column (#943).
                cols = 'sid, text' if self.parse_on_demand else 'sid, text, ast_json'
                for row in self.con.execute(
                        f"SELECT {cols} FROM sentences "
                        f"WHERE sid IN ({ph})", top_ids).fetchall():
                    heavy[row[0]] = (row[1], None if self.parse_on_demand else row[2])
            except _RECOVERABLE_DB_ERRORS as e:
                logger.warning(f"Top-k heavy fetch failed ({e}); per-sid fallback")
                for sid in top_ids:
                    try:
                        cols = 'sid, text' if self.parse_on_demand else 'sid, text, ast_json'
                        r = self.con.execute(
                            f"SELECT {cols} FROM sentences "
                            "WHERE sid = ?", [sid]).fetchone()
                        if r:
                            heavy[r[0]] = (r[1], None if self.parse_on_demand else r[2])
                    except _RECOVERABLE_DB_ERRORS:
                        continue
        for r in top:
            text, aj = heavy.get(int(r['id']), (None, None))
            r['text'] = text
            if self.parse_on_demand:
                if not text:
                    raise ValueError(f"Sentence {r['id']} has no stored text to parse")
                # Fail loudly: a sentence the parser refuses is a stage failure,
                # not an unanswerable question (same rule as a corrupt stored AST).
                r['ast'] = parse(text)
                continue
            if aj is None:
                raise ValueError(f"Sentence {r['id']} has no stored AST")
            ast = json.loads(aj)
            if not isinstance(ast, dict):
                raise ValueError(f"Sentence {r['id']} has an invalid stored AST")
            # Decode both supported formats; corruption must reach stage failure
            # reporting rather than masquerading as an unanswerable question.
            r['ast'] = expand_ast(ast) if is_compact_ast(ast) else ast
        self._phase_timer.add('score', (time.time() - t0) * 1000)
        return top
