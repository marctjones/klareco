"""
RetrieveStage: question AST → ranked passages with pre-built ASTs.

Wraps DuckDBRetriever.retrieve_with_ast_roles(), which already handles
question-type routing internally.  The stage converts raw dicts from the
retriever into immutable ParsedPassage objects and populates both the
symbolic layer (passage_asts) and latent layer (passage_embeddings,
if an embedder is available in the ModelRegistry).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from klareco.orchestrator.context import (
    QueryContext, ContextDelta, StageMetrics, ParsedPassage
)
from klareco.orchestrator.dependencies import TableDependency
from klareco.orchestrator.stage import PipelineStage, ModelRegistry

if TYPE_CHECKING:
    from klareco.rag.duckdb_retriever import DuckDBRetriever

logger = logging.getLogger(__name__)


class RetrieveStage(PipelineStage):
    name = 'retrieve'

    # Loud-failure contract (#884, #905): the columns DuckDBRetriever
    # actually queries on the hot path (light candidate fetch + heavy top-k
    # fetch). A schema drift here used to be swallowed into an empty result
    # (#881's failure mode); it's now a construction-time preflight failure
    # instead, and duckdb_retriever.py's own except blocks were narrowed to
    # let schema errors (BinderException/CatalogException) raise rather than
    # degrade like a corrupt block.
    REQUIRES = (
        TableDependency(
            'sentences',
            # `ast_json` is deliberately absent (#943): trees are parsed from
            # `text` on demand. Stored-blob mode (KLARECO_PARSE_ON_DEMAND=0) fails
            # loudly in the retriever itself if the column is missing.
            columns=('sid', 'text', 'subj_vortspeco', 'obj_radiko'),
            issue='#905',
        ),
    )

    def __init__(
        self,
        retriever: DuckDBRetriever,
        models: ModelRegistry,
        top_k: int = 20,
    ):
        self.retriever = retriever
        self.models = models
        self.top_k = top_k

    def should_skip(self, ctx: QueryContext) -> bool:
        return (ctx.symbolic.question_ast is None
                or bool(ctx.flag('tool_short_circuit')))

    def run(self, ctx: QueryContext) -> ContextDelta:
        raw = self.retriever.retrieve_with_ast_roles(
            ctx.symbolic.question_ast, self.top_k
        )
        # Pull per-call sub-phase timings the retriever accumulated
        # (kuzu_query, ast_parse_candidates, semantic_rank, ...).
        phase_timings_ms: dict = {}
        timer = getattr(self.retriever, '_phase_timer', None)
        if timer is not None:
            phase_timings_ms = timer.snapshot()

        passages = tuple(
            ParsedPassage(
                sentence_id=r.get('id', ''),
                text=r.get('text', ''),
                ast=r.get('ast'),
                score=float(r.get('score', 0.0)),
                source_doc=r.get('doc_title', ''),
                source_type=r.get('source', 'unknown'),
            )
            for r in raw
        )

        ast_count = sum(1 for p in passages if p.ast is not None)
        symbolic_coverage = ast_count / len(passages) if passages else 0.0
        top_score = passages[0].score if passages else 0.0

        # Rough confidence contribution: capped at +0.4 even for perfect retrieval.
        confidence_gain = min(0.4, top_score / 15.0)
        confidence_after = ctx.confidence + confidence_gain

        symbolic_updates = {'passage_asts': passages}
        latent_updates: dict = {}

        if self.models.has('embedder') and passages:
            embeddings = _embed_passages(self.models.embedder, passages)
            if embeddings is not None:
                latent_updates['passage_embeddings'] = embeddings

        flags: dict = {}
        if not passages:
            flags['retrieval_empty'] = True
            logger.warning("Retrieval returned no passages")

        return ContextDelta(
            symbolic=symbolic_updates,
            latent=latent_updates,
            flags=flags,
            metrics=StageMetrics(
                stage_name=self.name,
                timing_ms=0.0,
                confidence_before=ctx.confidence,
                confidence_after=confidence_after,
                symbolic_coverage=symbolic_coverage,
                stage_specific={
                    'passages_retrieved': len(passages),
                    'ast_hit_rate': round(symbolic_coverage, 3),
                    'top_score': round(top_score, 4),
                    'phase_timings_ms': phase_timings_ms,
                },
            ),
        )

    def on_failure(self, ctx: QueryContext, exc: Exception) -> ContextDelta:
        logger.error(f"[retrieve] failed: {exc}")
        return ContextDelta(flags={'retrieval_empty': True})


def _embed_passages(embedder, passages: tuple) -> tuple | None:
    try:
        import numpy as np
        vecs = tuple(
            embedder.embed_text(p.text) for p in passages
        )
        return vecs
    except Exception as e:
        logger.warning(f"Passage embedding failed: {e}")
        return None
