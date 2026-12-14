"""Answer-slot lookups on a parsed sentence AST.

Moved here 2026-12-13 from `ast_semantic_ranker.py`, a Kuzu-era ranker whose
only live function this was (the rest is in git history: see
docs/DELETIONS.md).
"""
from __future__ import annotations

from typing import Dict, Optional


def kiu_head_noun(ast: Dict) -> Optional[Dict]:
    """The noun a main-clause *kiu* asks about, or None for a bare *kiu*.

    Two shapes, both read off the dependency tree (syntax v1/v2):

    - *kiu* as a determiner: `En kiu jaro …?`, `Kiu lando gastigis …?`
      (``kiu`` has rolo ``det`` and its head is a noun);
    - *kiu* as the subject of a copula whose predicate is a noun:
      `Kiu estas la ĉefurbo de Litovio?` ("Which is the capital…?").

    Either way the question asks for an N, not for "who". A bare *kiu*
    (`Kiu fondis Esperanton?`) returns None.
    """
    if not ast or ast.get('syntax', {}).get('version') not in (1, 2):
        return None
    from klareco.syntax_graph import main_clause_tokens
    toks = {w.get('id'): w for w in ast.get('vortoj', [])}
    kiu = next((w for w in main_clause_tokens(ast)
                if w.get('vortspeco') == 'korelativo'
                and (w.get('radiko') or '').lower() == 'kiu'), None)
    if kiu is None:
        return None
    head = toks.get(kiu.get('kapo'))
    if not head or head.get('vortspeco') != 'substantivo':
        return None
    if kiu.get('rolo') == 'det':
        return head
    if kiu.get('rolo') == 'nsubj' and any(
            w.get('rolo') == 'cop' and w.get('kapo') == head.get('id')
            for w in toks.values()):
        return head
    return None


def get_ast_object_root(ast: Dict) -> Optional[str]:
    """
    Extract object root from AST.

    For questions, object is in 'aliaj' with kazo='akuzativo'
    For statements, object is in 'objekto' field
    """
    if not ast or ast.get('tipo') != 'frazo':
        return None

    # Check main object field first
    objekto = ast.get('objekto')
    if objekto:
        # Object can be vortgrupo (word group) or single vorto
        kerno = objekto.get('kerno') if objekto.get('tipo') == 'vortgrupo' else objekto
    else:
        kerno = None
    if kerno:
        # R3 (2026-12-13): an accusative interrogative or pronoun is a GAP or
        # a back-reference, not content to match. `Kion signifas USB?` gave
        # query object 'kio', which then matched relative-clause facts
        # ("…, kio signifas …") and kept the wrong ones. Decided by the
        # node's vortspeco, not a word list. No fall-through to the aliaj
        # scan: the frame HAS an object, it just names nothing.
        if kerno.get('vortspeco') in ('korelativo', 'pronomo'):
            return None
        return kerno.get('radiko')

    # For questions, check aliaj field for accusative nouns
    aliaj = ast.get('aliaj', [])
    for item in aliaj:
        if item.get('kazo') == 'akuzativo' and item.get('vortspeco') in ['substantivo', 'propra_nomo']:
            return item.get('radiko')

    return None
