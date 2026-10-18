"""
Document layer: sentence splitting and per-sentence parsing.

``klareco.parser.parse`` is a SENTENCE parser. Handed several sentences in one
string it returns one tree with one root and no error (verified 2026-10-17), and
it only rejects input over MAX_SENTENCE_CHARACTERS. This module is the loud
front door for paragraph / document input:

    split_sentences(text)    -> [Sentence(text, start, end)]   (offsets into ORIGINAL text)
    looks_multi_sentence(t)  -> bool                           (guard for callers of parse())
    parse_document(text)     -> {'tipo': 'dokumento', ...}     (one AST per sentence + flags)

Nothing here is swallowed: a sentence that cannot be parsed becomes a
``parse_failed`` flag carrying the exception text.

The splitter is purely typographic (punctuation, capitalization, quoting). It
reads no lexicon and consults no word list beyond ``_TYPOGRAPHIC_ABBREVIATIONS``.

Last Updated: 2026-10-17
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from klareco.parser import MAX_SENTENCE_CHARACTERS, parse

# Closed set of TYPOGRAPHIC abbreviations whose trailing period is written
# punctuation, not a sentence end. This is deliberately NOT an ontology list
# (CLAUDE.md: no hand-maintained word lists): it holds no semantic class, it
# is a property of the orthography itself (a dotted abbreviation is a spelling
# convention), and it cannot be derived from the store or ontology because the
# parser strips these dots before anything is indexed.
_TYPOGRAPHIC_ABBREVIATIONS = frozenset({
    'ktp', 'k.t.p', 'k.a', 'i.a', 't.e', 'p.k', 'a.k', 'ekz', 'ĉ', 'vd', 'kp',
    'nr', 'prof', 'd-ro', 's-ro', 's-ino', 's-rino', 'd-rino', 'f-ino',
    'n-ro', 'p-ro', 'vol', 'pĝ', 'inĝ', 'pp',
    # month abbreviations that are not also full words ('okt.', not 'maj.')
    'jan', 'feb', 'aŭg', 'sep', 'okt', 'nov', 'dec',
})

_TERMINATOR = re.compile(r'[.!?…]+')
_CLOSERS = '"»“”\')]'
_OPENERS = '"«„“\'([-–—'
_UPPER = 'A-ZĈĜĤĴŜŬ'
# Quoted regions: text inside is never split. An opener with no closer is ignored
# (an unbalanced quote must not swallow the rest of the document).
_QUOTED = re.compile(r'«[^»]*»|„[^“”]*[“”]|“[^”]*”|"[^"\n]*"')
_PARAGRAPH_BREAK = re.compile(r'\n[ \t]*\n')


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int   # half-open character offsets into the ORIGINAL text
    end: int


def _quoted_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _QUOTED.finditer(text)]


def _inside(run_start: int, run_end: int, spans: list[tuple[int, int]]) -> bool:
    # a terminator run that ends right at the closing quote ends the quoted
    # sentence, so it still counts as a candidate boundary
    return any(a < run_start and run_end < b - 1 for a, b in spans)


def _is_non_terminal(text: str, run_start: int, run_end: int) -> bool:
    """Is the '.'/'!'/'?' run at [run_start, run_end) NOT a sentence end?"""
    run = text[run_start:run_end]
    if '…' in run or run.count('.') >= 2:
        return True                       # ellipsis
    if run != '.':
        return False                      # '!', '?', '?!' always terminate
    ws = max(text.rfind(' ', 0, run_start), text.rfind('\n', 0, run_start),
             text.rfind('\t', 0, run_start))
    token = text[ws + 1:run_start].lstrip('"«„“\'([')
    low = token.lower()
    if not token:
        return False
    if re.fullmatch(r'\d+(\.\d+)*', token):
        return True                       # '3. majo', '1887.'
    if re.fullmatch(r'\w', token):
        return True                       # initial: 'L. L. Zamenhof'
    return low in _TYPOGRAPHIC_ABBREVIATIONS


def split_sentences(text: str) -> list[Sentence]:
    """Split text into sentences; offsets index the original, unmodified text."""
    if not isinstance(text, str):
        raise TypeError(f'split_sentences needs str, got {type(text).__name__}')
    quoted = _quoted_spans(text)
    cuts: list[int] = []          # exclusive end offsets of sentences
    for m in _PARAGRAPH_BREAK.finditer(text):
        cuts.append(m.start())
    for m in _TERMINATOR.finditer(text):
        if _inside(m.start(), m.end(), quoted):
            continue
        end = m.end()
        while end < len(text) and text[end] in _CLOSERS:
            end += 1
        nxt = end
        while nxt < len(text) and text[nxt].isspace():
            nxt += 1
        if nxt == len(text):
            continue                  # trailing end handled by the tail below
        if nxt == end:
            continue                  # no whitespace after: 'a.b', '3.14'
        if _is_non_terminal(text, m.start(), m.end()):
            continue
        if not (re.match(rf'[{_UPPER}\d]', text[nxt]) or text[nxt] in _OPENERS):
            continue                  # lowercase continuation: not a new sentence
        cuts.append(end)
    cuts = sorted(set(cuts)) + [len(text)]
    out: list[Sentence] = []
    pos = 0
    for cut in cuts:
        seg = text[pos:cut]
        stripped = seg.strip()
        if stripped:
            start = pos + (len(seg) - len(seg.lstrip()))
            out.append(Sentence(stripped, start, start + len(stripped)))
        pos = max(pos, cut)
    return out


def looks_multi_sentence(text: str) -> bool:
    """True if text holds more than one sentence and so must not go to parse()."""
    return len(split_sentences(text)) > 1


def parse_document(text: str) -> dict:
    """Parse every sentence of text. Failures are flags, never silent."""
    flags: list[dict] = []
    frazoj: list[dict] = []
    sentences = split_sentences(text)
    if not sentences:
        flags.append({'reason': 'no_sentences', 'detail': 'input has no text'})
    for i, s in enumerate(sentences):
        entry = {'indekso': i, 'teksto': s.text, 'start': s.start, 'end': s.end,
                 'ast': None}
        if len(s.text) > MAX_SENTENCE_CHARACTERS:
            flags.append({'reason': 'parse_failed', 'indekso': i,
                          'start': s.start, 'end': s.end,
                          'exception': f'ValueError: sentence is {len(s.text)} '
                                       f'characters, over the parser limit of '
                                       f'{MAX_SENTENCE_CHARACTERS}'})
        else:
            try:
                entry['ast'] = parse(s.text)
            except Exception as exc:   # recorded, not swallowed
                flags.append({'reason': 'parse_failed', 'indekso': i,
                              'start': s.start, 'end': s.end,
                              'exception': f'{type(exc).__name__}: {exc}'})
        frazoj.append(entry)
    return {
        'tipo': 'dokumento',
        'source': {'text': text,
                   'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()},
        'frazoj': frazoj,
        'flags': flags,
    }
