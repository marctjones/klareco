"""Which verb of a frame carries the meaning (R1, docs/PARSER_RESOURCE_PLAN.md).

The legacy frame's `verbo` is the first main-clause verb, which is often only
the finite auxiliary: `Kiam estis fondita Tesla?` has verbo = est, and the
meaning (`fond`) sits in the participle. The parser records the participle as
`leksika_verbo` and an infinitive complement as `infinitivo` (see
`klareco.parser._record_verb_chain`).

Consumers that want the CONTENT verb read it through these helpers, so the
switch is one flag and the before/after is a single paired benchmark:

    KLARECO_LEXICAL_VERB=1   use leksika_verbo / infinitivo
    unset or 0 (default)     behave exactly as before

Tense and negation still come from `verbo` itself: they live on the finite verb.
The flag is read on every call, so a benchmark arm can set it per process.
"""

from __future__ import annotations

import os
from typing import Optional


def lexical_verb_enabled() -> bool:
    return os.environ.get("KLARECO_LEXICAL_VERB", "0") == "1"


def lexical_verb(ast: Optional[dict]) -> Optional[dict]:
    """The frame's content verb: the participle of `estis fondita` when the flag
    is on, otherwise (and whenever there is no chain) the frame's `verbo`."""
    if not isinstance(ast, dict):
        return None
    if lexical_verb_enabled() and isinstance(ast.get("leksika_verbo"), dict):
        return ast["leksika_verbo"]
    verb = ast.get("verbo")
    return verb if isinstance(verb, dict) else None


def lexical_verb_radiko(ast: Optional[dict]) -> Optional[str]:
    verb = lexical_verb(ast)
    radiko = verb.get("radiko") if verb else None
    return radiko if isinstance(radiko, str) else None


def infinitive_complement(ast: Optional[dict]) -> Optional[dict]:
    """The infinitive complement of `verbo` (`povas SOLVI`), only when the flag is
    on. It is content the frame's slots otherwise drop."""
    if not lexical_verb_enabled() or not isinstance(ast, dict):
        return None
    inf = ast.get("infinitivo")
    return inf if isinstance(inf, dict) else None
