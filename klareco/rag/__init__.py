"""
Klareco RAG (Retrieval-Augmented Generation) module.

Active components
-----------------
ExtractiveAnswerGenerator — Fact extraction → discourse planning → answer text.
UnifiedASTExtractor  — Single entry point for all AST-native fact extraction.

Retrieval is `klareco.rag.duckdb_retriever.DuckDBRetriever` (BM25 over Whoosh,
rows from DuckDB, candidates parsed on demand). The Kuzu-era WhooshRetriever
was deleted 2026-12-13; see docs/DELETIONS.md.
"""
from klareco.rag.extractive_answering import ExtractiveAnswerGenerator
from klareco.rag.unified_extractor import UnifiedASTExtractor
from klareco.rag.importance_scorer import ImportanceScorer, QuestionType
from klareco.rag.question_classifier import QuestionClassifier
from klareco.rag.entity_recognizer import EntityRecognizer

__all__ = [
    'ExtractiveAnswerGenerator',
    'UnifiedASTExtractor',
    'ImportanceScorer',
    'QuestionType',
    'QuestionClassifier',
    'EntityRecognizer',
]
