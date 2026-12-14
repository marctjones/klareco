"""R3 (docs/PARSER_RESOURCE_PLAN.md): answer-slot discipline in the extractor.

1. A WHO question must keep generic ACTION facts whose doer is the subject —
   the extractor stores that doer in `fact.entity`, not arguments['aganto'].
2. An accusative interrogative or pronoun is not a query object to match.
"""
import pytest

from klareco.parser import parse
from klareco.rag.ast_slots import get_ast_object_root
from klareco.rag.extractive_answering import ExtractiveAnswerGenerator, QuestionType
from klareco.rag.unified_extractor import RelationType, UnifiedASTExtractor

pytestmark = pytest.mark.unit


def _facts(sentence):
    return [(f, {}) for f in UnifiedASTExtractor().extract(
        parse(sentence), source_sentence=sentence, mode='facts')]


def test_action_fact_doer_is_entity_not_aganto():
    # Pins the extractor convention the WHO filter depends on.
    (fact, _), = [x for x in _facts("Mikelanĝelo pentris la Sikstan Kapelon.")
                  if x[0].relation == RelationType.ACTION]
    assert fact.entity == "Mikelanĝelo"
    assert 'aganto' not in fact.arguments


def test_who_filter_keeps_action_fact_with_named_subject():
    gen = ExtractiveAnswerGenerator()
    facts = _facts("Mikelanĝelo pentris la Sikstan Kapelon.")
    kept = gen._filter_facts_by_question_type(facts, QuestionType.WHO)
    assert any(f.entity == "Mikelanĝelo" for f, _ in kept)


def test_who_filter_still_applies_the_vortspeco_gate():
    # A pronoun subject is not an answer to "who"; with a noun-subject fact
    # present, the pronoun one must be filtered out (the failsafe only
    # returns everything when NOTHING survives).
    gen = ExtractiveAnswerGenerator()
    facts = _facts("Mikelanĝelo pentris la Sikstan Kapelon.") + \
        _facts("Li pentris la Sikstan Kapelon.")
    kept = gen._filter_facts_by_question_type(facts, QuestionType.WHO)
    assert all(f.entity != "li" for f, _ in kept)


@pytest.mark.parametrize("question", [
    "Kion signifas la mallongigo USB?",   # "What does USB stand for?"
    "Kion vi vidas?",                     # "What do you see?"
])
def test_interrogative_object_is_not_a_query_object(question):
    assert get_ast_object_root(parse(question)) is None


def test_reflexive_pronoun_object_is_not_a_query_object():
    # "In which dialogue did Socrates defend himself …?"
    assert get_ast_object_root(parse("En kiu dialogo Sokrato defendis sin?")) is None


def test_noun_object_is_still_a_query_object():
    # "Who painted the Sistine Chapel?"
    assert get_ast_object_root(parse("Kiu pentris la Sikstan Kapelon?")) == "sikst"


# --- Question typing: "kiu + noun" is "which N", not "who" -----------------

import pytest
from klareco.parser import parse
from klareco.rag.ast_slots import kiu_head_noun
from klareco.orchestrator.stages.extract_generate import _answer_type
from klareco.rag.importance_scorer import QuestionType


@pytest.mark.parametrize('question, noun', [
    ('En kiu jaro naskiĝis Wayne Gretzky?', 'jar'),      # "In which year…"
    ('Kiu lando gastigis la Mondan Pokalon?', 'land'),   # "Which country…"
    ('Kiun kanton faris Pink Floyd?', 'kant'),           # "Which song…"
    ('Kiu estas la ĉefurbo de Litovio?', 'urb'),         # "Which is the capital…"
])
def test_kiu_with_a_noun_asks_for_that_noun(question, noun):
    ast = parse(question)
    assert kiu_head_noun(ast)['radiko'] == noun
    assert _answer_type('kiu', ast) == QuestionType.OTHER


def test_bare_kiu_stays_who():
    ast = parse('Kiu fondis Esperanton?')                # "Who founded Esperanto?"
    assert kiu_head_noun(ast) is None
    assert _answer_type('kiu', ast) == QuestionType.WHO


def test_other_correlatives_unchanged():
    assert _answer_type('kiam', parse('Kiam naskiĝis Zamenhof?')) == QuestionType.WHEN
