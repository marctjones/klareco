"""Tests for klareco.document (sentence splitting + parse_document)."""
import pytest

from klareco.document import looks_multi_sentence, parse_document, split_sentences
from klareco.parser import parse

PARA = 'La hundo vidis la katon. Ĝi kuris al la domo. Poste ĝi dormis.'


def texts(s):
    return [x.text for x in split_sentences(s)]


def test_offsets_slice_back_exactly():
    s = '  ' + PARA.replace('. ', '.\n  ') + '  '
    for x in split_sentences(s):
        assert s[x.start:x.end] == x.text


def test_three_sentences():
    assert texts(PARA) == ['La hundo vidis la katon.', 'Ĝi kuris al la domo.',
                           'Poste ĝi dormis.']


def test_baseline_parse_merges_but_document_does_not():
    assert len(parse(PARA)['syntax']['roots']) == 1   # the bug being guarded
    assert looks_multi_sentence(PARA)
    doc = parse_document(PARA)
    assert doc['tipo'] == 'dokumento' and not doc['flags']
    assert len(doc['frazoj']) == 3
    for f in doc['frazoj']:
        assert len(f['ast']['syntax']['roots']) == 1
        assert PARA[f['start']:f['end']] == f['teksto']


def test_initials():
    assert texts('L. L. Zamenhof naskiĝis en Bjalistoko.') == [
        'L. L. Zamenhof naskiĝis en Bjalistoko.']


def test_numerals():
    assert texts('Li venis la 3. majo.') == ['Li venis la 3. majo.']
    # Known trade-off: a year before a capital is ambiguous; the rule never splits.
    assert texts('Li naskiĝis en 1887. Poste li foriris.') == [
        'Li naskiĝis en 1887. Poste li foriris.']


def test_abbreviations():
    assert texts('Mi havas hundojn, katojn k.t.p. Ĝi estas bona.') == [
        'Mi havas hundojn, katojn k.t.p. Ĝi estas bona.']  # closed set: no split
    assert texts('Vidu ekz. la libron.') == ['Vidu ekz. la libron.']
    assert texts('Tio estas t.e. ĝi.') == ['Tio estas t.e. ĝi.']


def test_quotes_and_guillemets():
    assert texts('Li diris: «Mi venos. Vi ankaŭ.» Poste li foriris.') == [
        'Li diris: «Mi venos. Vi ankaŭ.»', 'Poste li foriris.']
    assert len(texts('Ŝi diris: "Venu. Rapide." Ni iris.')) == 2
    assert len(texts('Unu "malfermita. Du. Tri.')) == 3   # unbalanced quote ignored


def test_ellipsis():
    assert texts('Li atendis... kaj atendis. Fino.') == [
        'Li atendis... kaj atendis.', 'Fino.']
    assert texts('Mi pensas… Eble ne.') == ['Mi pensas… Eble ne.']


def test_question_exclamation():
    assert texts('Kiu venis? Mi venis! Bone.') == ['Kiu venis?', 'Mi venis!', 'Bone.']


def test_trailing_text_without_period():
    assert texts('Mi dormas. Ni manĝas') == ['Mi dormas.', 'Ni manĝas']


def test_paragraph_break_always_splits():
    assert len(texts('Titolo\n\nLa hundo dormas')) == 2


def test_empty_and_type():
    assert split_sentences('  \n ') == []
    assert parse_document('')['flags'][0]['reason'] == 'no_sentences'
    with pytest.raises(TypeError):
        split_sentences(None)


def test_parse_failure_is_flagged(monkeypatch):
    import klareco.document as d

    def boom(t):
        raise RuntimeError('kaboom')
    monkeypatch.setattr(d, 'parse', boom)
    doc = d.parse_document('Mi dormas.')
    assert doc['frazoj'][0]['ast'] is None
    assert doc['flags'][0]['reason'] == 'parse_failed'
    assert 'kaboom' in doc['flags'][0]['exception']


def test_overlong_sentence_is_flagged():
    doc = parse_document('mi ' * 5000 + 'dormas.')
    assert doc['flags'][0]['reason'] == 'parse_failed'
    assert 'limit' in doc['flags'][0]['exception']


def test_source_hash():
    import hashlib
    assert parse_document(PARA)['source']['sha256'] == hashlib.sha256(
        PARA.encode()).hexdigest()
