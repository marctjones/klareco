"""R1b: the frame names its content verb; consumers opt in with one flag.

`verbo` is unchanged (it carries tense/negation and drives `Kio estas X?`);
`leksika_verbo` / `infinitivo` are additive. With KLARECO_LEXICAL_VERB unset,
every consumer must behave exactly as before.
"""
import pytest

from klareco.frame_verb import infinitive_complement, lexical_verb_radiko
from klareco.parser import parse
from klareco.rag.ast_aware_reranker import _q_radiko, detect_question_type


@pytest.fixture
def lexical(monkeypatch):
    monkeypatch.setenv("KLARECO_LEXICAL_VERB", "1")


@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.delenv("KLARECO_LEXICAL_VERB", raising=False)


def test_passive_records_the_participle_and_keeps_verbo():
    ast = parse("Kiam estis fondita Tesla?")
    assert ast["verbo"]["radiko"] == "est"
    assert ast["verbo"]["tempo"] == "pasinteco"          # tense stays on verbo
    assert ast["leksika_verbo"]["radiko"] == "fond"
    assert ast["leksika_verbo"]["participo_voĉo"] == "pasiva"


def test_modal_records_the_infinitive_without_promoting_it():
    ast = parse("Kiu povas solvi la problemon?")
    assert ast["verbo"]["radiko"] == "pov"
    assert "leksika_verbo" not in ast
    assert ast["infinitivo"]["radiko"] == "solv"


def test_copula_is_not_a_chain():
    ast = parse("Kio estas la ĉefurbo de Estonio?")
    assert "leksika_verbo" not in ast and "infinitivo" not in ast


def test_default_off_is_the_old_behaviour(legacy):
    ast = parse("Kiam estis fondita Tesla?")
    assert lexical_verb_radiko(ast) == "est"
    assert _q_radiko(ast, "verbo") == "est"
    assert infinitive_complement(parse("Kiu povas solvi la problemon?")) is None


def test_flag_on_reads_the_content_verb(lexical):
    ast = parse("Kiam estis fondita Tesla?")
    assert lexical_verb_radiko(ast) == "fond"
    assert _q_radiko(ast, "verbo") == "fond"
    assert infinitive_complement(parse("Kiu povas solvi la problemon?"))["radiko"] == "solv"


def test_definitional_detection_still_reads_verbo(lexical):
    assert detect_question_type(parse("Kio estas Esperanto?")) == "KIO_DEF"
