# Changelog

## Unreleased — parser plan, honest rerankers, cleanup (2026-12-13)

- **Parse on demand (#943):** retrieval parses top-k candidate text with the
  current parser; the live store dropped its `ast_json` blobs (47.3 → 12.4 GB).
  Paired n=500: no regression.
- **Parser plan:** two-track plan (rule work vs a learned attachment selector)
  in `docs/PARSER_RESOURCE_PLAN.md`, from a measured error-family breakdown
  (`scripts/eval/parser_error_families.py`).
- **R1a:** CoNLL-U export can project to a treebank's convention; Prago
  convention-adjusted LAS 1951/2712 (native headline unchanged at 1917).
- **R1b:** content-verb frame fields behind `KLARECO_LEXICAL_VERB` (default
  off). Paired run moved nothing: every consumer was dead, demoted or
  unreached. Recorded as a research finding.
- **Bench fix:** `G_ast_aware` had silently returned BM25 order since #836
  (schema error swallowed) and `H_hybrid`'s AST bonus was BM25 again. Fixed
  and made loud. First real numbers: G is churn; H ties B on answers and beats
  it on MRR (+0.0049) and recall@10 (+2.0 pts), CIs excluding 0.
- **R3:** the WHO fact filter no longer drops generic action facts (their doer
  is `entity`, not `aganto`); pronoun/correlative objects are not query
  objects. In-process on 100 questions: 52% → 61%. Full paired run pending.
- **Question typing:** *kiu* + noun (`En kiu jaro…?`, "In which year…?";
  `Kiu lando…?`, "Which country…?") is now typed "which N" (OTHER) for the
  extractor instead of WHO. 279 of 336 WHO-typed questions have this shape.
  In-process, two disjoint 100-question samples: +5 net answers per 200 on
  both pools. Full paired run pending.
- **Cleanup:** about 5,000 lines of dead code, two crashing CLI commands and an
  accidentally committed 98 MB benchmark directory deleted; CLAUDE.md cut from
  1,198 to 876 lines. Every deletion, with its restore commit and evidence, is
  in `docs/DELETIONS.md`.

## Unreleased — parser stabilization (2026-09-07)

- Consolidated parser planning under GitHub milestone #35, with separate issues
  for candidate coverage (#914), clause ownership (#922), lexical and morphology
  resources (#919, #923–#925), and global constrained decoding (#926).
- Added bounded structural candidate generation and relation alternatives while
  preserving the selected runtime dependency tree.
- Added oracle decomposition reports that separate candidate-generation gaps
  from selection errors and record theoretical candidate ceilings.
- Added nominative `nsubj` candidates; Prago exact candidate-edge recall rose to
  76.45% and its measured candidate ceiling to 81.21% LAS.
- Added offline selector and decoder research spikes. Local proximity selectors
  were rejected after LAS regressions. The Apertium-backed global decoder is the
  first positive spike: +2 Prago LAS edges with no Cairo regression. It remains
  offline until broader clause and coordination constraints are validated.
- Updated parser handoff documentation in `README.md`, `AGENTS.md`, `CLAUDE.md`,
  `DESIGN.md`, and `docs/PARSER_RESOURCE_PLAN.md`.

Research spikes are recorded in `data/perf/parser_research/` and
`data/perf/bench_history.jsonl`. They do not imply a runtime parser change unless
the frozen LAS merge gate is satisfied.
