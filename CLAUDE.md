# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Core Concept

Klareco is an experiment to **find where deterministic computation stops.** Given
a language with a genuinely regular grammar, how much of "understanding" can be
done with ordinary classical programming — rules, tables, queries, unification,
constraint solving, search — and what is the *irreducible residue* that resists
it? The residue, once characterized, is where machine learning belongs. Nowhere
else.

**This is a boundary-discovery project, not a small-model project.** Do not
pre-assign work to "rules" or "neural" by category. In particular, do **not**
assume reasoning requires learning: transitive inference, type hierarchies,
constraint propagation, quantifiers, arithmetic, and planning are classical CS and
must be attempted deterministically first. Equally, do not assume all of grammar
is deterministic — proper-noun disambiguation in Esperanto provably is not.

**The method** (see `VISION.md` for the full argument):
1. Attempt it deterministically. Implement. Measure.
2. Find where it breaks — and *why*, stated as a property of the problem, not of
   the implementation.
3. Characterize the residue: what information does the deterministic method
   provably lack?
4. Only then introduce a learned component, targeted at that specific residue.
5. Keep it decomposable — the deterministic version still runs, so we can always
   say how much the model added.

**⚠️ Before trusting any number in this repo, read the "Current state" section of
`DESIGN.md`.** Several data artifacts were lost in a June 2026 laptop migration
and the pipeline degrades *silently* without them.

## Key Architecture Principles

**AST-First Pipeline**: Everything operates on structured Abstract Syntax Trees,
not raw text. The AST is the universal contract between stages, and it is what
makes the deterministic/learned boundary *visible*.

```
Text → Parser (16 rules) → AST → Retrieval / Symbolic reasoning → AST → Deparser → Text
       └─ deterministic          └─ deterministic today             └─ deterministic
                                    (learned components: see DESIGN.md "deferred")
```

**Attribution is built in.** Each AST node tracks whether it came from a rule or a
model. Explainability does not require zero learned parameters — it requires
decomposable contributions.

**Function Word Exclusion Principle**:
- **Function words** (kaj, de, en, la, mi, etc.) are grammatical, not semantic
- They are handled by the **deterministic AST layer**, not learned embeddings
- Including them in embedding training causes **embedding collapse** (all words become similar)
- Only **content words** (hundo, tablo, legi, bela) get learned embeddings
- This is a core architectural decision, not a workaround

**A silently-degrading dependency is a bug.** Every artifact the pipeline loads
must fail loudly if absent. The June migration cost weeks of invisible quality
loss because missing files logged a warning and carried on.

## THE MERGE GATE (non-negotiable)

**No capability merges without a number that moved.**

A change that adds or alters a capability must state (a) which metric from the
frozen benchmark it moves, and (b) the before/after, appended to
`data/perf/bench_history.jsonl`. **If the number did not move, it does not
merge** — it becomes a research-track finding instead, which under
boundary-discovery is a real result, not a failure.

Elegance, linguistic correctness, and "it obviously should help" are **not
admissible evidence.** An unmeasured capability contributes nothing to the
thesis even when it works, because the deliverable is a *map* of where
deterministic methods stop, and maps are made of measurements.

This rule exists because the project spent months failing at it: ~25 capability
issues were filed on a single day (2026-05-26), eight were implemented within
the week, **none was ever benchmarked** — while #726 ("the test set is too small
to measure anything") sat open from 2026-05-04. Every bug in `DESIGN.md` →
"Current state" traces back to that.

Exempt, narrowly: infrastructure with no runtime surface, docs, test-set
construction, and research spikes (which produce a decision, not a capability).

**Before opening a capability issue**, it must name (a) the number it would move
and (b) the test that would show it. If you cannot answer both, it is a
**research spike** or it is **deferred** — not a build task. Filing an open
research question as an implementation task is exactly how this happened.

Benchmark construction rules are binding and live in
`docs/QA_TEST_SET_QUALITY_STANDARD.md`. Active milestone:
[#28 — Core: Orchestration contract](https://github.com/marctjones/klareco/milestone/28)
(umbrella: [#14 — Stable Base](https://github.com/marctjones/klareco/milestone/14)).

## THE ORCHESTRATION CONTRACT (non-negotiable)

The orchestrator is the core of the project; capabilities are **optional modules
that plug into it**. **A new capability is a stage that passes the contract test
suite — capability code exists nowhere else.** The normative rules (enrichments
land in the `SymbolicLayer`/`LatentLayer` thought; resources are injected, never
privately connected; failure is loud; every enrichment is decodable and
attributed; capabilities are dual-track deterministic+learned slots) live in
`DESIGN.md` → "The orchestration contract".

**Optional modules run default-OFF until they pass the contract suite and carry
a number.** Measured rationale (2026-07-18): five symbolic subsystems were built
around the pipeline instead of into it — four were dead or silent in production
and none had a test (#881, `bench_history.jsonl`).

Sequencing: **Core (ms 28) → MVP-1 single-turn QA (29) → MVP-2 dialog (30) →
Dual-track slots (31)** — stable environment first, optional modules admitted
one at a time.

### Parser stabilization handoff

**Restructured 2026-09-08** after a read-only audit found the September
parser cycle (Prago LAS 62.3%→70.0%, Cairo 66.4%→81.9% — both real, but
neither reaches a live answer yet, see DESIGN.md "Current state") had also
shipped an unguarded crash regression, and that milestone #35 was P0-labeled
work gated on a reviewed gold stratum (#920) that has zero reviewed
sentences. Milestone #35 is closed; its issues are redistributed:

- **Fixed and closed**: the crash bug (#927 — an apposition rule could
  attach a cycle; guarded 2026-09-08, LAS unaffected) and the merge gate
  itself (#928 — `pytest -m contract`/`-m accuracy` could not collect at
  all; a lazy pandas import and a `_TIERS` fix restored it). Both landed
  alongside #905 (retriever swallowing schema errors on the hot path).
- **[Parser: structured extensible AST output](https://github.com/marctjones/klareco/milestone/37)** —
  the current focus. #935 asks whether the annotation-layer contract
  (`klareco/ast_annotations.py`) generalizes to a rule-based parser
  producer, not just human/gold ingestion; #801/#813/#814 cover deparser
  correctness and 16-rule conformance — the same output-contract question.
- **[Parser accuracy — active](https://github.com/marctjones/klareco/milestone/38)** —
  #918 (PP/argument candidates with valency) and #922 (clause spine):
  real grammar work that doesn't depend on a reviewed gold set to be worth
  doing.
- **[Parser accuracy research — deferred](https://github.com/marctjones/klareco/milestone/39)** —
  #914 (candidate coverage), #919/#923–#925 (morphology/lexical resources),
  #926 (the global decoder). Demoted from P0: #914's own edge-recall gate
  (≥80%/85%) is unmet at 76.45%/75.84%, and #926's headlined "+2 Prago
  edges" changed 5 of 2,709 tokens in 2 sentences — not distinguishable
  from noise on this ruler. Resume once #920 has a reviewed stratum.

Research decoder results live under `data/perf/parser_research/`; do not
promote an offline spike to runtime without a frozen LAS movement recorded in
`data/perf/bench_history.jsonl`. Current selected baseline: Prago LAS_all
70.0% / UAS_all 76.5% / UPOS 89.5%; Cairo LAS_all 81.9% / UAS_all 85.9% /
UPOS 91.3% — both are **development-informed regression fixtures**, neither
is a held-out generalization test (see "Working", below).

## Schema-First Development

**The store is DuckDB, not Kuzu.** Kuzu was removed in the May–June 2026
migration; there are no `kuzu` imports left in `klareco/`, and no Kuzu database on
disk. Everything lives in `data/indexes/duckdb_store.db` (table `sentences`, one
row per sentence, AST carried as an `ast_json` blob) plus a Whoosh BM25 index at
`data/indexes/whoosh_v2`. Any doc, script, or code comment that tells you to write
Cypher is stale — fix it when you find it.

**Ontology status (verified 2026-07-20): LOADED and CONSUMED — but thin.** In
the DuckDB store, `ontology_nodes` has 12,798 rows and `ontology_edges`
**237,739** (`ALIASO` 224,527, `HAVAS_SUPERKLASON` 7,883, `SINONIMO` 2,864,
`HAVAS_ENTECAN_TIPON` 2,337, `APARTENAS_AL_VERBA_KLASO` 128). `DuckDBRetriever`
loads the `ALIASO` bridge at construction (default-on, #872) and
`ast_aware_reranker` / `ast_retriever` query the rest. So:

- The "always query the ontology" rule below is **followable — do it.**
- ⚠️ Do **NOT** re-run `scripts/index/load_ontology.py` — but **not for the
  reason previously given here.** The old note claimed it writes a `(de, al,
  rel)` schema no consumer reads; that is obsolete (it now creates the correct
  `(rel, radiko, class_id)`, fixed at the source). The real reason is that it
  `DROP TABLE`s and rebuilds from `onto.roots` only, which would **destroy all
  224,527 `ALIASO` edges** — those are written by a *separate* loader,
  `scripts/index/load_aliaso_edges.py`. The class definitions' source of truth
  remains `scripts/index/extend_kuzu_schema_semantic_ontology.py`. See #910.
- ⚠️ `build_duckdb_store.py` declares `ontology_nodes(label, node_json)` — 2
  columns — against a live 4-column `(radiko, klaso, fako, n_sencoj)` table.
  Because it uses `CREATE TABLE IF NOT EXISTS`, running it against an existing
  store fails on insert. Build aside and copy the ontology across (#910).
- **Honest caveat:** the ontology is hand-seeded and thin — 82% of nodes have
  `klaso=NULL`, the verb layer is 8 classes / 128 roots, and the 2,864 curated
  ReVo `SINONIMO` edges are **not yet wired into first-stage query expansion**
  (#873). Querying it beats hardcoding a list — one source of truth — but it is
  the *same kind* of knowledge, just relocated. Whether lexical synonymy is a
  genuine learned residue is **unproven until #873 runs**. Don't oversell it
  either way.

### What's in the Ontology

**Layer 1: Lexical Semantics**
- Verb classes (50+): kreado, movo, pensado, perceptado, emocio, komunikado, vivo, profesio
- Aspectual classes: stato, aktiveco, plenumigo, atingaĵo
- Noun entity types: persono, loko, tempo, organizaĵo, evento, profesio
- Thematic roles: aganto, paciento, temo, spertanto, instrumento, fonto, celo, loko, tempo

**Layer 2: Frame Semantics**
- Semantic frames (FrameNet-style)
- Event participants and roles

**Layer 3: Discourse Semantics**
- RST relations (detalaĵo, fono, rezulto, kaŭzo, celo, kontrasto)
- Information structure

**Layer 4: Schema Semantics**
- Biographical schema: identigo (1.0), ĉefa_realigo (0.95), naskiĝo_morto (0.85), profesio (0.80), loko (0.70)
- Definitional schema: kategorio (1.0), esenca_eco (0.90), funkcio (0.75)
- Event schema: ĉefa_okazaĵo (1.0), partoprenantoj (0.90), tempo (0.85), loko (0.80)

### Mandatory Rules

**1. AST access — parse the stored `text` on demand (#943); never reconstruct a graph**
```python
# ✅ DO THIS — the store keeps `text` plus the shredded filter columns, NOT
#    parse trees (they were ~97% of the sentences table and went stale every
#    time the parser improved). Parse the candidates you actually need:
import duckdb
from klareco.parser import parse
con = duckdb.connect('data/indexes/duckdb_store.db', read_only=True)
text = con.execute("SELECT text FROM sentences WHERE sid = ?", [sid]).fetchone()[0]
ast = parse(text)              # ~1 ms, always the CURRENT parser

# The retriever does this for its top-k (DuckDBRetriever, default
# parse_on_demand=True). KLARECO_PARSE_ON_DEMAND=0 reads a stored `ast_json`
# instead, but only a store that still has the column can serve it.
# Never parse the WHOLE corpus per query: first-stage filtering runs on the
# shredded columns and the Whoosh index, which are built once.

# ❌ NEVER: KuzuASTReconstructor — the Kuzu DB no longer exists, and the
#    reconstructor was measured at ~17,000 ms per AST before removal.
```

**2. Query the ontology instead of hardcoding lists**
```python
# ❌ NEVER DO THIS:
PERSON_WORDS = ['homo', 'vir', 'kuracist']  # Hardcoded gazetteer!

# ✅ DO THIS — ontology_edges maps radiko → class_id:
con.execute("""
    SELECT radiko FROM ontology_edges
    WHERE rel = 'HAVAS_ENTECAN_TIPON' AND class_id = 'persono'
""").fetchall()
# Populated (2,337 HAVAS_ENTECAN_TIPON edges, verified 2026-07-18). If a class
#    you need is missing, EXTEND the ontology — don't add another list.
```

**3. Use verb classes for synonyms, not manual lists**
```python
# ❌ NEVER DO THIS:
CREATION_VERBS = ['fond', 'kre', 'produk']  # Manual list!

# ✅ DO THIS:
con.execute("""
    SELECT radiko FROM ontology_edges
    WHERE rel = 'APARTENAS_AL_VERBA_KLASO' AND class_id = 'kreado-26'
""").fetchall()
# NOTE: there is NO verb_klaso column on `sentences` (verified 2026-07-18);
# class membership lives in ontology_edges. A denormalized column is #875.
```

**4. Use schema slots for importance ranking, not hardcoded weights**
```python
# ❌ NEVER DO THIS:
if question_type == 'WHO':
    importance = 0.95  # Hardcoded!

# ✅ DO THIS — SkemaSloto nodes carry graveco_pezo:
rows = con.execute(
    "SELECT node_json FROM ontology_nodes WHERE label = 'SkemaSloto'").fetchall()
```

**5. Use grammatical role + thematic role for answer extraction, not string matching**
```python
# ❌ NEVER DO THIS:
if question.startswith('Kiu'):
    return ast['subjekto']  # String matching on the surface form!

# ✅ DO THIS — the interrogative's CASE tells you which slot the answer fills.
#    Esperanto marks this explicitly: "Kiu" (nominative) → the gap is the
#    SUBJECT; "Kiun" (accusative) → the gap is the OBJECT. This is free,
#    deterministic, and English cannot do it. Read `kazo` off the korelativo
#    kerno rather than pattern-matching the question string.
```

### Decision Checklist

Before implementing ANY feature, ask:

- [ ] Does this need entity classification? → Query `ontology_edges` (`persono`, `loko`, …)
- [ ] Does this need verb synonyms? → Query the verb class, don't list roots
- [ ] Does this need importance ranking? → Query `SkemaSloto.graveco_pezo`
- [ ] Am I creating a hardcoded list? → STOP. Restore/extend the ontology instead.
- [ ] Am I parsing MANY sentences per query? → STOP, filter on the shredded columns first, parse only the top-k
- [ ] Am I pattern matching on word forms or question strings? → STOP, use the AST's
      grammatical features (`kazo`, `vortspeco`, `sufiksoj`) — they are already there

### What to Do Instead of Piecemeal Solutions

| Piecemeal Approach | Schema-First Approach |
|--------------------|----------------------|
| Gazetteer of place names | Query `ontology_edges` for `class_id = 'loko'` |
| List of person words | Query `ontology_edges` for `class_id = 'persono'` |
| Verb synonym lists | Query the `VerbaKlaso` members |
| Hardcoded importance weights | Query `SkemaSloto.graveco_pezo` |
| `if question.startswith('Kiu')` | Read `kazo` / `vortspeco` off the interrogative AST node |
| Scanning trees for every row | Filter on shredded columns + Whoosh, `parse(text)` the top-k only |
| `KuzuASTReconstructor` | **Removed.** Kuzu no longer exists. |

### Files That Should NOT Exist

These indicate piecemeal solutions that should use the schema instead:

- ❌ `*_gazetteer.py` (entity lists)
- ❌ `*_patterns.py` (regex/pattern matching)
- ❌ `place_names.json` (hardcoded entities)
- ❌ `person_indicators.py` (hardcoded indicators)
- ❌ Any file re-parsing ASTs that exist in graph

### How to Extend the Schema

If you need a new semantic class:

1. Add it to the appropriate layer in the database
2. Update the taxonomy hierarchically
3. Link roots to the new class
4. Document in `docs/SEMANTIC_ONTOLOGY_REFERENCE.md`

**DO NOT** create standalone files or hardcoded lists.

## Development Commands

### Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

### Testing
```bash
# Run all tests
python -m pytest

# Fast checks (no external dependencies)
python -m pytest tests/test_parser.py -k basic
python -m pytest tests/test_gating_network.py -k classify

# Specific test file
python -m pytest tests/test_parser.py -v

# With coverage
python -m pytest --cov=klareco --cov-report=html
```

### Parser & Core Operations
```bash
# Parse Esperanto sentence
python -m klareco parse "Mi amas la hundon."

```

### Build the corpus + indexes
```bash
# Parse cleaned texts into a unified corpus with ASTs
# MEASURED 2026-07-14: the parser does 7,384 sentences/sec on one core with zero
# crashes, so PARSING 4,624,110 sentences is ~10 MINUTES, not hours. The wall-clock
# cost of a rebuild is I/O and INDEXING — writing a 20 GB JSONL and building the
# Whoosh index over 5.4M documents — NOT the parse.
./scripts/parse/parse_corpus.sh

# Build the DuckDB store (sentences + shredded AST columns + ast_json blob)
python scripts/index/build_duckdb_store.py

# Build Whoosh BM25 index FROM the DuckDB store
python scripts/index/rebuild_whoosh_from_duckdb.py
#    (the dead Kuzu-era build_whoosh_index.py was removed 2026-07-18)
```

### End-to-end question answering
```python
# There is NO `python -m klareco run`. The CLI exposes: query, explain,
# parse, data, doctor, info, inspect, eval. To run the full orchestrator, use the factory:
from klareco.orchestrator.factory import build_default_pipeline
pipeline = build_default_pipeline(whoosh_index_dir='data/indexes/whoosh_v2')
result = pipeline.answer("Kiu fondis Esperanton?")
print(result.text)
```

```bash
# Evaluate against a test set (local, single-process)
python scripts/eval/evaluate_extractive_qa.py \
    --test-set data/test_sets/qa_test_diverse_30.jsonl

# A/B the rerankers against each other
python scripts/eval/multi_reranker_bench.py \
    --test-set data/test_sets/synthetic_who_rebuild_17_cleanish.jsonl

# Same evaluator on Modal (parallel workers)
# Push index volume first, then run
./scripts/eval/modal_upload_indexes.sh
modal run scripts/eval/modal_eval.py --test-set data/test_sets/qa_test_diverse_30.jsonl

# Diff two eval result files (regression check)
python scripts/eval/compare_eval_results.py before.json after.json

```

## Critical Implementation Details

### Parser (klareco/parser.py)
- 16 hand-coded Esperanto grammar rules
- Parses to AST with explicit roles: `subjekto`, `verbo`, `objekto`, `aliaj`
- Each word decomposed: `radiko` (root), `prefikso`, `sufiksoj`, `vortspeco`, `kazo`, `nombro`, `tempo`
- Parse status tracked per word: `success`, `unknown_root`, `proper_name_unknown`

## Script Versioning Policy (MANDATORY)

**CRITICAL: Every Python script in `scripts/` MUST include version information.**

### When Creating ANY Script

Before creating a script, you MUST:

1. **Determine version compatibility**: What database version? What models does it depend on?
2. **Add complete docstring** with VERSION, COMPATIBLE WITH, DEPENDENCIES, STAGE
3. **Update `docs/VERSION_COMPATIBILITY.md`** if adding new script type
4. **Validate format** before committing

### Required Docstring Template

```python
"""
<Script Name - Descriptive Title>

VERSION: v2.1 | v3.0
COMPATIBLE WITH: v2.1 database schema, v3.0 AST-annotator protocol
DEPENDENCIES: Root Embeddings v3, M1 v2 (list all model dependencies)
STAGE: Data | Training | Evaluation | Inspection | Utility

Description:
    Brief description of what this script does (1-3 sentences).
    Focus on the "why" not just the "what".

Pipeline Position:
    v2.1 DB → [THIS SCRIPT] → Next Component → ...
    (Show where this fits in the data/training pipeline)

Usage:
    python scripts/path/to/script.py --arg1 value1 --arg2 value2

Inputs:
    - Input 1: Description (format: JSON/JSONL/CSV, location: data/...)
    - Input 2: Description

Outputs:
    - Output 1: Description (format, location)
    - Output 2: Description

Quality Checks:
    - Check 1: What validation is performed
    - Check 2: What quality metrics are computed

Last Updated: YYYY-MM-DD
Author: <name>
Related Issues: #123, #456
See Also: docs/RELATED_DOC.md, other_script.py
"""
```

### When Modifying Existing Scripts

When modifying a script, you MUST:

1. **Update VERSION** if:
   - Architecture changed (e.g., now uses v3.0 AST-annotator)
   - Dependencies changed (e.g., now requires M1 v3)
   - Database schema changed

2. **Update COMPATIBLE WITH** if dependencies changed

3. **Update Last Updated** date (always)

4. **Add comment** at top explaining what changed:
   ```python
   # CHANGELOG:
   # 2025-01-15: Migrated to v3.0 AST-annotator protocol
   # 2024-12-01: Added tier filtering support
   ```

### Script Naming Convention

All scripts follow: `<stage>_<target>_<version>.py`

Examples:
- `data/export_roots_v2.1.py` - Data export for v2.1 database
- `train/roots_v3.py` - Training for v3.0 architecture
- `evaluate/embedding_quality_v2.py` - Evaluation script

### Validation Checklist

Before creating/modifying a script, ASK YOURSELF:

- [ ] What version is this compatible with? (v2.1 database? v3.0 models?)
- [ ] What are ALL dependencies? (models, data, other scripts)
- [ ] What stage is this? (data/train/evaluate/inspect/util)
- [ ] Where does it fit in the pipeline? (input → THIS → output)
- [ ] What quality checks does it perform?
- [ ] What happens if it fails partway? (checkpoint support?)

If you can't answer these, **DON'T create the script** - ask for clarification first.

### Enforcement

This is **NON-NEGOTIABLE**. Scripts without proper version info will be rejected.

See:
- `docs/CLI_ARCHITECTURE.md` - Complete versioning strategy
- `docs/VERSION_COMPATIBILITY.md` - Version compatibility matrix
- `scripts/util/validate_script_versions.py` - Validation tool (to be created)

## Long-Running Scripts Policy

**IMPORTANT: Claude should NEVER run long-running scripts directly.**

Long-running scripts include:
- Training scripts (any model training)
- Corpus building/parsing scripts
- Dataset cleaning/processing scripts
- Index building scripts
- Any script that takes more than ~30 seconds

### What Claude Should Do Instead

1. **Create/update shell wrapper scripts** in `scripts/` that:
   - Activate the Python venv automatically
   - Have checkpoint support for restartability
   - Log output to `logs/` directory
   - Support `--fresh` flag to start over and `--resume` to continue

2. **Tell the user to run it** in a separate terminal:
   ```bash
   ./scripts/parse/parse_corpus.sh --fresh   # Example
   ```

3. **Monitor progress** only if asked, by reading log files

### Script Requirements for Restartability

All long-running Python scripts must have:
```python
# Checkpoint support
parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
parser.add_argument('--fresh', action='store_true', help='Start fresh, ignore checkpoint')

# Atomic checkpoint saves
def save_checkpoint(path, state):
    temp_path = path.with_suffix('.tmp')
    with open(temp_path, 'w') as f:
        json.dump(state, f)
    temp_path.rename(path)  # Atomic rename
```

### Shell Wrapper Template

```bash
#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Activate venv
if [ -d ".venv" ]; then
    source .venv/bin/activate
elif [ -d "venv" ]; then
    source venv/bin/activate
else
    echo "No venv found"; exit 1
fi

# Parse --fresh flag
FRESH_FLAG=""
[[ "$1" == "--fresh" ]] && FRESH_FLAG="--fresh"

# Run with logging
LOG_FILE="logs/script_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
python scripts/my_script.py $FRESH_FLAG 2>&1 | tee "$LOG_FILE"
```

### Available Long-Running Scripts

| Task | Shell Script | Description |
|------|--------------|-------------|
| Acquire tier-0 sources | `./scripts/acquire/acquire_all_tier0.sh` | Download authoritative Esperanto sources |
| Clean all texts | `./scripts/clean/clean_all.sh` | Clean Gutenberg + ReVo |
| Extract all | `./scripts/extract/extract_all.sh` | Extract Wikipedia + Books |
| Parse corpus | `./scripts/parse/parse_corpus.sh` | Build unified corpus with ASTs (parse ~15 min; the wall clock is writing the 20 GB JSONL) |
| Build DuckDB store | `python scripts/index/build_duckdb_store.py` | Corpus → `sentences` table (AST blob + shredded columns) |
| Build Whoosh index | `python scripts/index/rebuild_whoosh_from_duckdb.py` | Build BM25 index FROM the DuckDB store |
| Post-reparse pipeline | `./scripts/pipeline/post_reparse_pipeline.sh` | Schema + Whoosh + eval (after a reparse) |
| Validate store | `python scripts/index/validate_duckdb_store.py` | DuckDB integrity checks |
| Validate all | `./scripts/validate/validate_all.sh` | Run corpus integrity checks |

⚠️ The `*_kuzu_*` scripts under `scripts/index/` are **dead** — Kuzu is gone. The
one exception is `extend_kuzu_schema_semantic_ontology.py`, which is still the
source of truth for the ontology's class definitions (see Schema-First above).

### Pipeline Stages

```
ACQUIRE  → Download raw data           (scripts/acquire/)
CLEAN    → Normalize text              (scripts/clean/)
EXTRACT  → Extract sentence JSONL      (scripts/extract/)
OCR      → PDF → text (PAG only)       (scripts/ocr/)
PARSE    → Parse to ASTs                (scripts/parse/)
INDEX    → DuckDB store + Whoosh       (scripts/index/)
EVAL     → Run evaluators               (scripts/eval/)
VALIDATE → Data-integrity checks       (scripts/validate/)
PIPELINE → Post-parse orchestrator     (scripts/pipeline/)
```

Scripts follow naming convention: `<stage>_<target>.py` and `<stage>_<target>.sh`,
where `<stage>` matches the subdirectory.

## Code Organization

```
klareco/
├── parser.py, syntax_graph.py, syntax_rules.py, morphology.py   # the parser
├── deparser.py             # AST → text
├── conllu.py               # UD CoNLL-U export (+ treebank convention projection)
├── frame_verb.py           # R1b content-verb fields (flag, default off)
├── ontology.py, preflight.py, ast_annotations.py
├── cli/                    # `python -m klareco <command>`
├── orchestrator/           # Immutable QueryContext pipeline (the spine)
│   ├── factory.py          #   build_default_pipeline(...)
│   └── stages/             #   Parse → [Dialog, Math, Planner] → Retrieve
│                           #   → DetRerank → ProperNounRerank → Rerank(stub)
│                           #   → ExtractGenerate → [BiographyFormat] → Format
│                           #   (ast_aware_rerank: demoted, bench-only; #895)
├── rag/                    # Retrieval + extraction
│   ├── duckdb_retriever.py #   THE retriever (BM25 + parse-on-demand)
│   ├── unified_extractor.py, extractive_answering.py, importance_scorer.py
│   ├── ast_aware_reranker.py, ast_slots.py, question_classifier.py, ...
├── reasoning/, planning/, generation/, dialog/   # default-off symbolic stack
│                           #   (mostly dead in production, #881 — owner decision)
├── tools/                  # SymPy math evaluator (#772), default ON
├── knowledge/              # ⚠️ hand lists still live via the extractor (debt)
└── eval/                   # answer scoring, paired bootstrap, QA schema

scripts/  acquire/ clean/ extract/ ocr/ parse/ index/ eval/ qa/ validate/ pipeline/ util/
```

Deleted code is listed, with the commit to restore it from, in
`docs/DELETIONS.md`. Check it before rebuilding something that sounds familiar.

## Data Files (Not in Git)

`data/raw/`, `data/cleaned/`, `data/extracted/` (sources → sentences),
`data/corpus/` (parsed JSONL), `data/indexes/` (`duckdb_store.db` + `whoosh_v2`),
`data/vocabularies/` (root lexicon — the parser refuses to run without it).
Tracked under `data/`: `test_sets/`, `perf/bench_history.jsonl`. There is no
`models/` directory: the learned stack was pruned (see DESIGN.md "deferred").

## Disk-space conventions

The project's data + indexes are large (typical working state ~50-90 GB)
and DuckDB doesn't auto-vacuum. Three hard rules and a maintenance toolkit.

### Never delete (source-of-truth or hard-to-rebuild)

- `data/raw/` — Wikipedia dump, Gutenberg texts, ReVo. Hard to re-acquire.
- `data/dictionaries/` — ReVo, Esperanto dictionaries.
- `data/cleaned/` — Cleaned text feeding extraction.
- `data/extracted/` — Extracted sentence JSONL feeding parsing.
- `data/corpus/` and `data/enhanced_corpus/` — Parsed AST corpus. Re-parse
  is ~15 minutes of CPU (7,384 sentences/sec, measured 2026-07-14) plus the I/O
  to write a 20 GB JSONL. The old "5-6 hours" figure predates the Kuzu removal —
  `KuzuASTReconstructor` took ~17,000 ms PER AST. Do not use it to justify
  deferring a reparse; that reasoning is stale, and it cost us once.
- `data/indexes/` — Live DuckDB store + Whoosh index.
- `data/vocabularies/` — Root/affix vocabularies.
- `data/proper_nouns_dynamic*.json` — no code reads them any more
  (`klareco/proper_nouns.py` was deleted 2026-12-13, docs/DELETIONS.md), but
  removing source data is the owner's call, not an agent's.

### Always-regenerable (safe to delete to recover space)

- `data/staging/*.jsonl` — staging outputs from `build_*` scripts. Once the
  `--apply` step has run, the staging file is no longer needed.
- `logs/**/*.log` — per-run logs older than ~30 days.
- `results/bench_*.json{,l}` and `results/eval_*.json` — per-run bench
  outputs. Keep what's referenced from issues; rest auto-prune.
- `data/staging/duckdb_parquet_export/` — temporary EXPORT staging from
  the corruption-recovery or compaction tools.
- Any `*.tmp` file older than an hour — orphaned atomic-write scratch.

### In-place schema changes leave dead pages (the Stage-2 lesson)

DuckDB does **not** auto-vacuum. The pattern `ALTER TABLE ADD COLUMN` →
`UPDATE` → `CREATE INDEX` on a 5M-row table leaves ~30 GB of dead pages
that never get reclaimed. Two rules:

1. **Prefer new-table-swap over in-place ALTER for bulk schema changes:**
   ```sql
   CREATE TABLE sentences_new AS
     SELECT *, <computed_columns> FROM sentences;
   DROP TABLE sentences;
   ALTER TABLE sentences_new RENAME TO sentences;
   CREATE INDEX ... ON sentences(...);
   ```
   This is atomic, leaves no dead pages, and is easy to verify by row count
   before the `DROP TABLE`.

2. **After any unavoidable in-place bulk change, run compaction:**
   `python scripts/util/compact_duckdb.py --apply` does an EXPORT/IMPORT
   round-trip that reclaims the dead pages.

### The maintenance toolkit

- `scripts/util/preflight_disk.sh <min_gb> [reason]` — guard at top of
  long-running scripts. Refuses to start without enough headroom.
- `scripts/util/cleanup_stale.sh` — single entry point for safe deletions.
  Dry-run default; `--apply` to commit. Documents the never-delete list.
- `scripts/util/compact_duckdb.py --dry-run | --apply` — EXPORT/IMPORT
  round-trip to reclaim DuckDB dead pages.

See `docs/MAINTENANCE.md` for the recommended schedule.

## Important Patterns

### AST Structure
All ASTs follow this pattern:
```python
{
    'tipo': 'frazo',
    'subjekto': {'tipo': 'vortgrupo', 'kerno': {...}, 'priskriboj': [...]},
    'verbo': {'tipo': 'vorto', 'radiko': '...', 'vortspeco': 'verbo', ...},
    'objekto': {...},
    'aliaj': [...],  # Modifiers, adverbs, etc.
    'parse_statistics': {'total_words': N, 'success_rate': 0.XX}
}
```

### Running Long Processes
For corpus building or large evaluations, run shell scripts in a
separate terminal to keep Claude's context clear:
```bash
./scripts/parse/parse_corpus.sh  # logs under logs/
```

Monitor with: `tail -f logs/<script-name>_*.log`

## Current Development Status

**Active spine**: AST-native orchestrator pipeline (`klareco/orchestrator/`)
with deterministic-first evaluation. See `DESIGN.md` — especially its
**"Current state"** section — for the full picture.

**Working**:
- 16-rule parser + deparser. Current numbers live in `DESIGN.md` → "Current
  state" (single-owned, not duplicated here — this bullet went stale twice
  by doing that). Regression-guarded in `pytest -m accuracy`
  (`tests/test_parser_ud_accuracy.py`, no store needed — fixtures under
  `tests/fixtures/ud/`). **Both Prago and Cairo are development-informed
  regression fixtures, not held-out generalization tests** — corrected
  2026-09-08; Cairo had been mislabeled "held-out" since its errors have in
  fact informed development. 131+20 gold sentences are a good ceiling +
  regression ruler but too small to detect targeted incremental wins (#726);
  an independently reviewed stratum is #920, currently 0/200 reviewed.
- DuckDB store: 4,624,110 sentences (not 5.39M — the #16 corpus-cleanup pass
  removed 767,332 redirect-stub/markup/English rows on 2026-07-19; this is a
  documented cleanup, not data loss), `ast_json` blob + shredded AST columns
- Whoosh BM25 index with AST-role matching
- Extractive QA end-to-end: retrieves and answers with citations
- `klareco.eval` shared by local + Modal evaluators

**Status lives in ONE place: `DESIGN.md` → "Current state".** This section went
stale twice by duplicating it (the ontology-empty / entity_facts-missing /
rerankers-tied claims formerly here were all falsified by a live-store audit on
2026-07-18). Headline as of 2026-07-18 — verify in DESIGN.md before trusting:

- Parser data restored (`Esperanton`→`esperant` ✓); `proper_nouns_dynamic_v*`
  still missing (capitalization fallback).
- Ontology LOADED + CONSUMED but thin; `SINONIMO` unwired (#873).
- `entity_facts` PRESENT (1,006,992 rows) but its schema DRIFTED from its
  consumers — reasoning/planner/generation are **silently dead in production**
  (**#881, P0**). Math (#772) is the only live symbolic module (5/5 smoke).
- Rerankers DIFFERENTIATED on honest sets (`qa_gold_v2`, n=1345): B/H/J beat
  BM25 (CI excludes 0); I_clause_aware is significantly worse (#860, #861).
  ⚠️ **Corrected 2026-12-13:** until `d8d9be2` the bench's `G_ast_aware` never
  ran (swallowed schema error → BM25 order) and `H_hybrid` was B with a BM25
  "bonus", so H's #860 win credits the phrase boost, not the tree. Fixed, on
  `rebaseline_500`: G ≈ BM25 (churn), H ties B on accuracy but beats it on
  MRR/recall@10 (CIs exclude 0). See `bench_history.jsonl`.

**Active priority** (decided 2026-07-18): **the orchestration core FIRST** —
enforce the thought contract, then admit optional modules to a stable
environment one at a time. Milestones: Core (28) → MVP-1 (29) → MVP-2 (30) →
Dual-track slots (31). See "THE ORCHESTRATION CONTRACT" above and DESIGN.md.

**Deferred**: the learned stack was **pruned from the repo** (commits `b68320e`,
`822a3eb`, `313ec3e`) — `klareco/embeddings/`, `klareco/models/`, and
`klareco/summarization/` no longer exist; recover from git history if needed. Only
the neural reranker remains, as a no-op stub in `RerankStage`. Learned components
re-enter the pipeline only when the deterministic floor is stable enough to
attribute a measurable improvement to a specific model.

## Testing Philosophy

Klareco uses a **four-category testing strategy** aligned with the staged pipeline architecture.

### Test Categories

Markers are assigned by filename and documented in `pytest.ini`: `contract`
(the primary suite), `unit`, `environment`, `data`, `pipeline`, `perf`,
`accuracy` (UD parser floors need no store; QA accuracy does). Write the
failing test first.

### Running Tests

**The PRIMARY suite is `pytest -m contract`** — it tests the ORCHESTRATOR and
holds every stage to the contract (immutability, delta discipline, decodability,
attribution, no silent failures), end-to-end over a tiny in-memory store built
from the production parser/shred/schema. It needs **no production indexes**,
runs in **<1 s**, and is the inner loop. A new capability is a stage that passes
it (see `tests/contract/`, DESIGN.md → "The orchestration contract").

```bash
# THE primary suite — orchestrator conformance + golden traces (no data needed)
python -m pytest -m contract

# Regenerate the golden traces after an INTENDED behavior change
KLARECO_UPDATE_GOLDEN=1 python -m pytest tests/contract/test_golden_trace.py

# Everything CI-safe (no 49 GB indexes)
python -m pytest -m "contract or unit"

# The merge gate (needs the live store/indexes)
python -m pytest -m "perf or accuracy"

# All tests / coverage
python -m pytest
python -m pytest --cov=klareco --cov-report=html

# Skip slow tests
python -m pytest -m "not slow"
```

## Issues, discussions and docs

- **Issues** are for actionable work with a completion criterion (and, for
  capabilities, a number — see the merge gate). Check `gh issue list` before
  filing; ask the owner before filing.
- **Discussions** hold lab notes and open-ended ideas; **the wiki** (separate
  repo, `git clone https://github.com/marctjones/klareco.wiki.git`) holds
  timeless explanations.
- **`docs/`** holds only operational guides tied to code.
- Don't create `SESSION_SUMMARY.md`, `TODO_LIST.md` or other ephemeral
  tracking files; GitHub is the source of truth. Record deletions in
  `docs/DELETIONS.md` and user-visible changes in `CHANGELOG.md`.

## See Also

- `PLAN.md` - **The build & implementation plan** — architecture + the sequenced
  roadmap (Core → MVP-1 → MVP-2 → Dual-track slots) with the number that closes
  each step. Start here for "what are we building and in what order."
- `VISION.md` - Long-term thesis: decomposable contributions, attribution
- `DESIGN.md` - Active architecture: orchestrator stages, schema-first foundation, deferred work
- `README.md` - Setup and quickstart commands
- `AGENTS.md` - Repository guidelines
- `16RULES.MD` - Esperanto grammar specification (reference)
- `docs/VERSION_COMPATIBILITY.md` - Deferred v3.0 model-retraining plan
- `docs/DELETIONS.md` - What was deleted, why, and the commit to restore it from
