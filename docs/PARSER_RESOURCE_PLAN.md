# Parser improvement plan: the deterministic ceiling and the learned selector

Status: revised 2026-12-13. The two-track plan directly below is current. The
sections from "Background (2026-09-07)" onward are the earlier grammar and
resource plan; they still hold and are referenced by step.

Baseline for every number here: Prago LAS 1917/2712 (70.69%), Cairo 123/149
(82.55%), commit `ca9f74c`. Both fixtures are development-informed regression
rulers, not held-out tests (see `DESIGN.md` "Current state").

## Where the errors are (measured 2026-12-13)

Produced by `python scripts/eval/parser_error_families.py`, which classifies
every LAS error by structural cause and checks whether the gold edge was among
the parser's enumerated candidates (generator switched on for the measurement
only).

| Error family (Prago, 792 errors) | Errors | Gold edge already a candidate |
|---|---:|---:|
| Other (head of an unrelated type) | 191 | 69 |
| Label only (head right, relation wrong) | 176 | 7 |
| Attached one level too low | 139 | 85 |
| Attached to the wrong verb | 94 | 37 |
| Attached one level too high | 88 | 44 |
| Attached to a gold auxiliary instead of its head | 74 | 47 |
| Made root | 30 | 0 |
| **Total** | **792** | **289 (36%)** |

Cairo has 26 errors, mostly too-high or too-low (13) and label-only (6).

Four readings set the order of work:

1. **The verb chain is the largest single family.** 74 dependents attach to
   a modal or auxiliary rather than the verb it governs (`devi` 37, `povi` 22,
   `bezoni` 7, `esti` 8). A further 41 gold `aux` tokens are themselves wrong
   (12 labelled `cop`, 13 attached to the wrong verb). Together they are about
   110 tokens, roughly 4 points of Prago LAS. Part of it is the convention
   conflict recorded on 2026-12-12: Prago treats modals as `aux`, Cairo does
   not, so it cannot be fixed against both rulers at once. *Measured
   2026-12-13 (R1a):* projecting to Prago's convention at export recovers
   only +34 net (+58 / −24; Prago's own gold tags some modals VERB). The rest
   needs native-tree fixes: infinitive arguments attached to the modal (R2),
   `esti` labelled `cop` where gold has `aux`, and `devas esti X` chains.
2. **Label-only errors are mostly the ruler, not the parser.** The biggest
   confusion, gold `nmod` → our `obl` (26), sits on verb-headed PPs, which
   the Prago gold itself labels `nmod` 79 times and `obl` 73 times (ledger
   2026-12-13, `relative-pronoun-after-preposition-v1`). Smaller ones are
   decidable from morphology: `advcl`→`acl` (12), `conj`→`nmod` (11),
   `appos`→`nmod` (8).
3. **289 errors are selection problems.** The right edge was generated and the
   parser picked another. That is the ceiling for any selector, rule-based or
   learned: +10.7 points of Prago LAS if every one were fixed. Every
   deterministic selector tried so far regressed or was noise (local
   heuristics −14 to −47 edges, global decoder −27 to +2; ledger 2026-09-06/07).
4. **503 errors are generation problems.** The gold edge was never an option,
   so no selector can fix them. They need rules or a convention decision.

**What reaches answers.** The QA path reads the legacy frame (`subjekto`,
`verbo`, `objekto`, `aliaj`, `priskriboj`): `unified_extractor.py` alone reads
it about 100 times, and `question_classifier.py` reads the question's frame.
Rerankers I and J read the `clauses` and `dependency_arcs` tables, which are
frozen at store-build time until #807. So subject, object and verb-chain fixes
reach answers now. `nmod` and `conj` fixes mostly do not, until a consumer
reads the syntax graph.

## Track 0: rulers (a prerequisite for both tracks)

- **U1. Paired QA is now a parser gate.** Since #943, retrieval parses its top-k
  candidates fresh, so a parser change reaches answers without a store rebuild.
  The paired `multi_reranker_bench.py` run on `rebaseline_500` takes about
  8–11 minutes per arm (2026-12-13). Limit: first-stage filtering still reads
  shredded columns from the old parse until #807.
- **U2. The reviewed gold stratum (#920) is the critical path for any model.**
  It stands at 0/200. Split it document-disjoint into 100 dev and 100 locked
  test sentences. Reviewers must be Esperanto-competent outsiders working from
  English-glossed packets (`scripts/eval/build_parser_pilot.py` and the trial
  packet builder exist); the owner cannot review Esperanto.
- **U3. There is no training split.** `data/external/ud_esperanto_*` hold only
  test files (verified 2026-12-13). Any learned component trains on non-gold
  data (see "Training data" below). Prago and Cairo are never training data.

## Track R: rule work (do first)

Each step is one ledger row. Each states its number, and the paired QA run
(U1) is required wherever the frame changes.

- **R1. Represent the verb chain explicitly; project conventions only at export.**
  *Status 2026-12-13:* R1a (export projection, convention-adjusted Prago LAS
  1951/2712 = 71.94%, native unchanged at 1917) is done. R1b (frame fields
  `leksika_verbo` / `infinitivo`, consumers behind `KLARECO_LEXICAL_VERB`) is
  built and stays default-off: its paired QA run moved **nothing** (flag-on
  rows byte-identical to flag-off, n=500; ledger row 2026-12-13). That is a
  wiring result, not a verdict on the idea — every consumer it was wired into
  was dead, demoted or unreached (the bench's G_ast_aware had silently been
  BM25 since #836; fixed in the same change). 64/500 questions change frame
  verb. Before R1b is retried: wire it into a consumer that is on by default
  (for example the extractor, which reads the legacy frame), and stop tagging
  participial nouns (*fondinto*, "founder") and mis-segmented names as
  `leksika_verbo`.
  Record modal + infinitive and `esti` + participle as one chain with a
  functional head and a lexical head. The QA frame's `verbo` becomes the
  lexical verb (`fari` in `povas fari`). The CoNLL-U exporter projects the
  chain to each treebank's declared convention.
  - **Report two numbers.** Strict LAS under one frozen convention, and
    convention-adjusted LAS, the same split UPOS already reports
    (strict 82.80% / scheme-adjusted 95.09%). The headline stays strict.
  - **Targets.** The ~110 verb-chain tokens, `nsubj` (53 errors, 20 of them
    attached to an auxiliary), and paired QA answer accuracy.
  - **Risk.** Convention-adjusted numbers are softer. The QA number is the
    one that counts.
- **R2. An infinitive governs the accusative that follows it.**
  - Example: `akceptis la taskon lerni … lingvon`, where `lingvon` is the
    object of `lerni`, not of `akceptis`.
  - Targets: `obj` attached to the wrong verb (21) or one level too high
    (13). Morphology backs the rule (accusative case, infinitive `-i`).
  - Numbers: `obj` LAS (62 errors) and paired QA.
- **R3. Interrogatives must not fill the question's object slot.**
  - In the 2026-12-13 benchmark, questions such as `Kion signifas GPU?` used
    `kio` as the query object to verify facts against. That filter then
    removed everything and fell back silently.
  - Read `kazo` off the correlative, per CLAUDE.md rule 5.
  - Numbers: paired QA answer accuracy, and the count of
    "Object verification removed all facts" fallbacks per run.
  - *Status 2026-12-13: **merged, measured.*** Paired n=500: answer accuracy
    up on all 10 rerankers, CI excluding 0 on 8 (H_hybrid 32.2% → 38.0%,
    B 32.2% → 37.4%, BM25 28.4% → 32.0%). Token F1 dips by ≤0.002. Measuring first
    changed the scope:
    - The fallback warning marks a no-op: the filter returns everything.
      Junk objects matter only where `kio` matched relative-clause facts
      (*…, kio signifas…*, "…, which means…"). That happened on 5 of the 16
      junk-object questions: 1 answer became correct, none became wrong.
    - The common fallback on ordinary nouns has a different cause. The
      WHO type filter runs first and drops every generic `ACTION` fact,
      because their doer is stored in `entity`, not `aganto`, so the
      matching facts never reach object verification. Letting `ACTION`
      through, with the existing noun/name subject gate, took
      `rebaseline_500[:100]` from 52% to 61% on the BM25 pool (13 gained,
      4 lost). Measured in-process; the probe's baseline matched the
      benchmark on 100/100.
    - The 4 losses are question-typing errors: *En kiu jaro…* ("In which
      year…") is typed WHO. That is the next fix in this area.
    - Correction: these fallbacks are **not** caused by the stale store
      columns. The extractor reads freshly parsed ASTs.
- **R4. The relative-pronoun siblings of `c68f203`.**
  - Open cases: `en kiu domo li loĝas`, `en kiu ŝia familio loĝis`,
    `kies libron mi legis`. In each, the subject slot is corrupted.
  - Few fixture tokens, but the errors are in the frame that QA reads.
- **R5. Labels that morphology decides.**
  - An adverbial participle (`-ante`, `-inte`, `-onte`, passive `-ate`,
    `-ite`, `-ote`) heading a clause is
    `advcl`, not `acl`.
  - Leave the gold-inconsistent `nmod`/`obl` on verb heads alone: a
    preposition-only rule tops out at 67% against a 50% coin flip.

**Stopping rule.** Stop working on a family when its remaining errors are
mostly "gold edge already a candidate" and no grammatical signal separates the
options. That is the hand-off to Track M. The earlier P2 rule ("stop adding
rules when candidate recall is high but deterministic selection cannot improve
held-out LAS") is the same rule stated for clauses.

**Expected yield (honest).** R1 should move convention-adjusted LAS by a few
points and change the QA frame, while strict LAS moves little by design.
R2, R4 and R5 together: roughly +0.5 to +1.5 strict LAS. R3 is a QA fix
rather than a parser fix.

## Track M: a learned attachment selector (design)

### What the rules provably lack

Esperanto morphology fixes case, number, agreement, part of speech and clause
markers. It does not encode which head a prepositional phrase, adverb or
conjunct belongs to. Take `La viro vidis la virinon kun la teleskopo` ("The
man saw the woman with the telescope"): every grammatical cue is identical
under both readings. What decides it is lexical association and plausibility,
meaning which words go with which. Grammar does not carry that information.
The measured form of this claim is the 289 selection errors above, together
with the record that every deterministic selector regressed on them. That is
the residue Track M targets, and nothing else.

### Constraints (from the orchestration contract)

1. **It ranks; it never generates.** It scores only options the rules already
   produced: attachment OR-nodes left open (`fonto=None`, status
   `ambiguous_pp`) and bounded structural candidates. Case, agreement, clause
   boundaries and acyclicity filter the options before scoring. It cannot add
   or delete an edge.
2. **It is decomposable.** The rule choice is kept. The model writes its own
   choice, `fonto='modelo'` and a score, and the deterministic tree is always
   computed, so every comparison is one switch away.
3. **It is default-off and fails loudly.** An env flag switches it on. Weights
   live under `models/`. Any pretrained base model loads by local path from
   `$AI_MODELS_DIR`. A missing artifact raises an error.
4. **One interface.**
   `AttachmentSelector.score(sentence_ast, decision) -> {option_id: score}`.
   `RuleSelector` is today's behaviour exactly; a contract test proves its
   trees are identical to the current parser's.
5. **It has a latency budget.** Retrieval parses its top-k on every query, at
   about 1 ms per sentence today. A budget of about +3 ms p50 per sentence on
   CPU favours M1 below. M2 would need batching, or to run only offline.

### The model ladder (stop at the first rung that does not move the number)

- **M0. Count-based association, with no training.**
  - Hindle–Rooth-style head–preposition–noun counts from the 4.6M-sentence
    corpus, taken only from unambiguous configurations.
  - Requires R1 first: the 2026-12-12 spike found the target verb itself
    wrong in 45 of the 52 PP errors that were not noun/verb swaps.
  - Ceiling: about 24 Prago tokens for the noun-vs-verb PP decision alone.
- **M1. A feature-based ranker.**
  - Log-linear or gradient-boosted trees: CPU-only, small, with inspectable
    weights.
  - Features are what the rules already compute (distance, case, POS,
    clause membership, valency from voko-akrido and Apertium), plus M0
    counts.
- **M2. A multilingual encoder arc scorer.**
  - A biaffine head scorer over a pretrained multilingual encoder, still
    constrained to rule candidates.
  - XLM-R's CC-100 pretraining data lists Esperanto; verify this before
    relying on it.
  - Training needs a GPU (Modal is already set up); CPU inference cost must
    be measured.
- **Comparator, not a pipeline component.** Run an off-the-shelf parser
  (UDPipe 2, Trankit or Stanza multilingual, zero-shot; see
  `docs/PARSER_COMPARATOR_MATRIX.md`) on the same fixtures. It answers two
  questions: what a rules-free model scores, and how much the rules add.

### Training data (the hard part)

- **S1. Silver from unambiguous corpus contexts.** Never harvest parser output
  for decisions that are actually ambiguous.
- **S2. Other languages' UD treebanks.** For M2 only.
- **S3. Agreement silver.** Edges where Klareco and the comparator agree.
- **Gold is for evaluation only.** Model selection uses the #920 dev split;
  the #920 test split stays locked.
- **Known bias.** S1 and S3 over-represent easy cases, so a model trained on
  them learns what the rules already get right. Report accuracy separately
  on the decisions that are actually open.

### Merge gates (all must pass; otherwise the result is a research finding)

- **G1.** At least +0.5 LAS against `RuleSelector` on the #920 locked test,
  with a paired bootstrap CI that excludes 0. This is the P0 threshold below.
- **G2.** No drop below the floors in `tests/test_parser_ud_accuracy.py`.
- **G3.** Paired `rebaseline_500` answer accuracy not worse, by CI. This is
  the only number that shows the change reaches users.
- **G4.** Within the latency budget, `pytest -m contract` green, and
  attribution present on every model decision.
- **The residue measure.** Every run records how many decisions the model
  flipped and its accuracy on those flips.

**Expected yield (honest).** The upper bound is the 289 selection errors
(+10.7 Prago). Nothing yet says how much a model recovers: every selector so
far failed, and the training data is silver.

## Sequencing

1. **Now (milestone 38):** R1 → R2 → R3 → R4 → R5, one ledger row each.
2. **In parallel (owner action):** recruit outside reviewers for #920. Without
   them no rung of Track M can pass G1.
3. **Research spikes (merge-gate exempt; they produce a decision):** the
   comparator parser on the fixtures, then M0 and M1 measured on Prago,
   Cairo and paired QA (milestone 39).
4. **A shipped selector (milestone 31, dual-track slots):** only after G1 can
   be measured. M2 only if M1 moved the number and what remains is shown to
   be lexical.

---

## Background (2026-09-07)

The current parser is not yet selecting reliably among a rich deterministic
candidate set. After bounded structural, relation, and nominative-subject
candidate work, exact gold-edge recall is 76.45% on Prago and 75.84% on Cairo.
The candidate ceiling is 81.21% / 88.59% LAS respectively. This is evidence for
candidate-generation and global-selection work before it is evidence for a
semantic-model problem. The first Apertium-backed global decoder spike improves
Prago by two LAS edges with no Cairo regression, but remains offline.

The decomposition is intentionally conservative. It does not claim that every
candidate is linguistically valid; it asks whether the current parser has even
represented the gold head as an option. The measurement is produced by:

```bash
python scripts/eval/parser_oracle_decomposition.py \
  --output data/perf/parser_research/p0_oracle_decomposition.json
```

## Grammar work, in priority order

### P0: complete bounded candidate generation

Generate explicit head candidates for every nominal, modifier, coordinator,
and clause marker using only the current sentence, morphological case/number,
clause spans, punctuation, and already selected hard attachments. Preserve the
current selected tree, but expose all locally licensed alternatives in
`syntax.attachment_candidates`.

Success metrics are candidate-head recall, selected LAS, and cycle-free output.
The first gate is at least 80% gold-head candidate recall on Prago and 85% on
Cairo, with no coverage loss. This is a research measurement until a selector
improves LAS by at least 0.5 points on an unseen split.

### P0: clause spine and subject/object boundaries

Use finite-verb order, explicit subordinators, relative markers, punctuation,
and PP governance to enumerate subject and object candidates per clause. Keep
the existing agreement rules as hard constraints. Do not infer a missing
predicate or silently collapse verbless fragments.

Measure `nsubj`, `obj`, `root`, `acl`, `advcl`, and `ccomp` head recall
separately, plus overall LAS. These are the structural errors that contaminate
every later attachment decision.

### P1: lexical valency and case-role selection

Use an external lexical resource to constrain whether a verb licenses an object,
oblique, indirect object, or clausal complement. Case remains a hard signal;
valency only ranks candidates that morphology permits. Keep unresolved choices as
alternatives.

Measure `obj`, `obl`, `iobj`, `ccomp`, and `xcomp` LAS, and report the gain on
sentences whose verb has a resource-backed valency entry versus those without
one. A resource must improve the frozen score; coverage alone is insufficient.

### P1: coordination and nominal enumeration

Generate conjunct chains across punctuation, coordinators, shared prepositions,
and coordinated adjectives/verbs. Distinguish coordination from apposition,
address fragments, and PP-internal lists using clause membership and agreement.

Measure `conj` and `cc` head/label accuracy and chain completeness. Require no
regression on punctuated enumeration fixtures.

### P1: modifier scope

Enumerate local adjective, adverb, possessive, degree-particle, and PP heads.
Use agreement and clause boundaries as constraints; use proximity only as a
recorded ranking preference. Comparative `ol`/`kiel`, adverbial correlatives,
and substantivized adjectives belong here.

Measure `nmod`, `advmod`, `amod`, `case`, and `xcomp` LAS, including a separate
ambiguity rate for tokens with multiple surviving candidates.

### P2: relative and subordinate clause attachment

Model relative-clause antecedent candidates and finite subordinate heads as
bounded graphs. Relative markers, subordinators, comma boundaries, and clause
spans constrain the graph; antecedent choice remains an explicit candidate
selection problem.

Measure `acl`, `relcl`, `mark`, `advcl`, and `ccomp` by genre and sentence
length. Stop adding rules when candidate recall is high but deterministic
selection cannot improve held-out LAS.

## Lexical resources

### 1. ReVo structured lexicon

Build a versioned, fail-loudly snapshot from `scripts/acquire/acquire_revo.py`
and `scripts/acquire/acquire_revo_ontology.py`. Preserve headwords, POS,
inflection, derived forms, semantic types, synonym relations, and any explicit
valency evidence. ReVo is the primary lexical source because it is curated and
independent of the parser's own output.

Metrics: root coverage on the held-out corpus, decomposition accuracy, proper
noun false-positive rate, and LAS for resource-covered verbs/nouns.

### 2. Voko-Akrido grammatical bridge

Use `scripts/acquire/acquire_voko_akrido.py` for independently extracted POS,
transitivity, semantic classes, and proper-name roots. Keep it as a separate
producer from ReVo so disagreements are measurable rather than overwritten.

Metrics: agreement with ReVo, coverage of finite verbs, and `obj`/`obl`/`nmod`
LAS changes. Conflicting entries remain ambiguous until the sentence resolves
them.

### 3. Apertium Esperanto morphology cross-check

Use `scripts/acquire/acquire_apertium_epo.py` as an independent analyzer, not
as a source of dependency labels. Compare it with Klareco and ReVo on compounds,
affixes, participles, and function words.

Metrics: morphology/lemma accuracy, unaligned-token rate, and downstream LAS on
sentences whose analysis changes. It must not replace the native morphology
contract without a measured gain.

### 4. Corpus usage statistics

Derive frequency and attachment priors only from document-disjoint development
text. Never harvest parser predictions into the gold or root lexicon. Priors may
rank explicit candidates, but cannot delete a grammatically licensed candidate.

Metrics: held-out LAS, calibration of ambiguity choices, and error rates by
genre, sentence length, and construction.

## Decision gate for a semantic model

Do not add a model while gold-head candidate recall is low. First complete the
candidate generator and lexical bridge. A model becomes justified only when:

1. candidate recall is high on a document-disjoint held-out set;
2. the same residue persists across news, literature, dialogue, and web text;
3. independent annotation shows the residue is not missing grammar or annotation
   disagreement; and
4. a model that ranks existing candidates improves held-out LAS or a frozen
   downstream metric.

The model's permitted role is candidate ranking. Tokenization, morphology,
clause detection, and hard case/agreement constraints remain deterministic.
