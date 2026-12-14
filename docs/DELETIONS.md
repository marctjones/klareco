# Deletions log

Everything removed from the tree, with the commit that still has it, why it
went, and the evidence. Code is never lost: restore a file with

```bash
git show <last-commit>:<path> > <path>
```

or a whole directory with `git checkout <last-commit> -- <path>`.

**Before rebuilding something that sounds familiar, search this file.** It
doubles as the record of what was already tried. Earlier removals (the
learned stack, Kuzu) predate this log; see "Before this log" at the bottom.

Add a row for every deletion, in the same commit as the deletion or the one
right after it. "Evidence" must be something checked, not an impression.

---

## 2026-12-13 — Tier 2: default-off symbolic stack, rerank stub, entity_facts builder, gazetteer

Last commit containing every path below: **`1be11a1`**. Decided by the owner.
Checks after deletion: `pytest -m "unit or contract or accuracy"` 931 passed
(the planner/biography schema test and two stale lint waivers went with the
code); every `from klareco.X import Y` resolves; production pipeline answers
identical before/after on 20/20 questions; extractor path identical to the R3
probe on 200/200 question-pool pairs.

| Path | Lines | Why | Evidence |
|---|---:|---|---|
| `klareco/reasoning/` | 424 | Forward-chaining inference, path finding (#749, #761). | No stage or script imported it. Read `entity_facts` through a schema that had drifted (#881). Never benchmarked. |
| `klareco/planning/` + `orchestrator/stages/planner.py` | 293 + 75 | STRIPS-style decomposition of nested questions (#771). | Default-off (`enable_planner=False`, #888) because it was silently dead against the live `entity_facts` schema (#881). Never measured. |
| `klareco/generation/` + `orchestrator/stages/biography_format.py` | 352 + 122 | Biography / definition / comparison paragraphs (#766, #775). | Default-off for the same reason (#881). Never measured. |
| `klareco/dialog/` + `orchestrator/stages/dialog.py` | 261 + 49 | Multi-turn pronoun state (#767). | Default-off (`enable_dialog=False`); known defects #890/#891; never measured. Cross-sentence coreference lives on in `klareco/discourse/coreference.py` (#938). |
| `klareco/orchestrator/stages/rerank.py` (`RerankStage`) | 59 | Neural reranker slot. | Always skipped: no model was ever registered. Production answers identical with it removed. |
| `klareco/knowledge/entity_facts.py` | 43 | `SLOTS` adapter over `entity_facts`. | Only the four deleted packages imported it. |
| `klareco/rag/entity_fact_patterns.py`, `scripts/index/extract_entity_facts.py` | 520 + 291 | Builder of the `entity_facts` table. | Nothing left reads the table; the #807 wrapper had already stopped rebuilding it. The table's data stays in the store. |
| `klareco/knowledge/gazetteers.py` | 186 | Hand list of 73 place roots + person indicators. | Never matched: the extractor tested `plena_vorto` ("Parizo") against lowercase roots ("pariz"); the ontology path in `semantic_bridge` returns None. `person_indicators` was imported and unused. |
| `factory.py` flags `enable_dialog`, `enable_planner`, `enable_biography`; preflight `entity_facts` check | — | Wiring for the above. | No caller passed the flags. |

Data deleted the same day (owner's instruction): `data/indexes/duckdb_store_pre943.db`
(47.3 GB), the pre-#943 store with `ast_json` blobs, kept as rollback after the
blob drop. Not recoverable from git; the live store's `text` column plus the
current parser regenerate every tree (#943).

## 2026-12-13 — Tier 1 dead-code cleanup (`780c03c`)

Last commit containing every path below: **`1d050b5`**.
Checks after deletion: `pytest -m "unit or contract or accuracy"` 940 passed
(unchanged); live pipeline answers identical before/after on three questions.

| Path | Lines | Why | Evidence |
|---|---:|---|---|
| `benchmarks/local_models/` | 150 files, 98 MB | Unrelated project: a local-LLM benchmark harness (.NET, Rust, Python) with compiled `libllama` binaries, committed by accident with the round-trip test in `b7d8162` (2026-07-13). | Nothing in klareco references it. Still in pushed history (`.git` is 47 MB); no history rewrite was done. |
| `klareco/rag/whoosh_retriever.py` | 1,901 | Kuzu-era retriever. | Its constructor raised `NotImplementedError`. Retrieval is `DuckDBRetriever`. The 2026-10-17 review also listed it for deletion. |
| `klareco/rag/grammatical_variants.py` | 401 | Active/passive query variants. | Imported only by `whoosh_retriever.py`. |
| `klareco/orchestrator/phase_timer.py` | 50 | Sub-stage timer. | Imported only by `whoosh_retriever.py`; `DuckDBRetriever` has its own. |
| `scripts/eval/debug_retrieval.py` | 190 | Interactive retrieval debugger. | Constructed `WhooshRetriever`, so it crashed on start. |
| `klareco/rag/ast_semantic_ranker.py` | 569 | Kuzu-era AST match ranker with optional root embeddings. | Top-level `import torch` on the live path; only `get_ast_object_root` was used, now in `klareco/rag/ast_slots.py`. |
| `ImportanceScorer` embedding branch (in `klareco/rag/importance_scorer.py`) | ~70 | "Phase 2" embedding similarity. | Both callers passed `use_embeddings=False` and no `models/` checkpoint exists, so it always returned 0.5. The constant is kept; scores unchanged. |
| `klareco/proper_nouns.py` | 205 | Proper-noun dictionary loader (v3→v2→legacy fallback chain). | Zero importers in `klareco/`, `scripts/`, `tests/`. Preflight already retired the list check. The data files are left in place. |
| `klareco/forest.py` | 132 | Standalone morphological candidate grouping. | Zero importers; the parser builds its own OR-nodes. |
| `klareco/rag/span_extractor.py` | 134 | Answer span extraction. | Zero importers. |
| `klareco/rag/entity_fact_retriever.py` | 241 | Retrieval over `entity_facts`. | Zero importers. Had been wired to R1b's flag, which is why that flag could not move it. |
| `klareco/cli/commands/corpus.py` | 52 | `klareco corpus validate/add/list`. | Imported `klareco.corpus_manager`, which no longer exists: crashed. |
| `translate` command (in `klareco/cli/commands/lang.py`) | ~15 | `klareco translate`. | Imported `klareco.translator` and `klareco.lang_id`, which no longer exist: crashed. `parse` is kept. |
| `scripts/index/corpus_to_csv_v2.1.py`, `.sh` | 864 + 66 | Corpus → CSV for Kuzu `COPY FROM`. | Kuzu was removed in May–June 2026. |
| `scripts/index/load_revo_v2.1.sh` | 85 | ReVo → Kuzu loader wrapper. | Called `load_revo_to_kuzu.py` and `load_csv_to_kuzu_v2.1.sh`, neither of which exists. |
| `scripts/pipeline/tree_reranker_ab.sh` | 52 | One-off chain for the July "both trees" reranker A/B (#713/#836). | Task completed; the results are in `data/perf/bench_history.jsonl`. |
| `scripts/eval/parser_candidate_selector_spike.py` | 127 | Offline local-proximity attachment selector. | Rejected: regressed LAS (CHANGELOG 2026-09-07, `docs/PARSER_RESOURCE_PLAN.md`). |

Deliberately **kept** although the pipeline does not call them: `conllu.py`,
`eval/` scoring and bootstrap, `corpus_quality.py` (build scripts),
`orchestrator/mini.py` (contract suite), `stages/ast_aware_rerank.py` and
`rag/ast_aware_reranker.py` (the bench imports them; H_hybrid's measured win
depends on the scorer), `scripts/index/extend_kuzu_schema_semantic_ontology.py`
(source of truth for ontology classes, per CLAUDE.md),
`scripts/eval/parser_global_decoder_spike.py` (parked, not rejected).

The items then left for the owner were deleted later the same day (Tier 2, above).

Not verified: bench rerankers `D_negation_aware` and `E_verb_class` return
BM25's ranking on 500/500 questions — the symptom `G_ast_aware` had while it
was silently broken. They may never have run validly.

---

## Before this log

Reconstructed from git history and DESIGN.md; restore points are approximate.

| What | When | Where to look |
|---|---|---|
| Agentic-sprint components (gating network, Tree-LSTM RAG, memory, goals) | purged 2025-11-25 | `d59b3dc` ("Purge obsolete components for rewrite"); restore from its parent |
| Learned stack: `klareco/embeddings/`, `klareco/models/`, `klareco/summarization/` | 2026 | commits `b68320e`, `822a3eb`, `313ec3e` |
| Kuzu graph store, `KuzuASTReconstructor`, `klareco/utils/` | May–June 2026 | DESIGN.md "Current state"; `git log -S kuzu` |
| `scripts/index/build_whoosh_index.py` (Kuzu-era) | 2026-07-18 | deleted in `0f77e09`; restore from `0f77e09^` |
| Stored `ast_json` blobs in the live store (#943) | 2026-12-13 | backup deleted the same day; regenerate trees with `parse(text)` |
