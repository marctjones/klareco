"""Export-only treebank conventions (R1a, docs/PARSER_RESOURCE_PLAN.md).

The native tree keeps the modal as the clause head (`devas` -> xcomp `legi`),
which is UD-Cairo's annotation. UD-Prago makes the infinitive the head and the
modal its `aux`. The projection must change ONLY the exported rows.
"""
import copy

import pytest

from klareco.conllu import ast_to_conllu, project_convention
from klareco.parser import parse


def _rows(block: str) -> dict[str, tuple[str, int, str]]:
    out = {}
    for line in block.splitlines():
        if line and not line.startswith("#"):
            f = line.split("\t")
            out[f[1]] = (f[3], int(f[6]), f[7])
    return out


def test_native_export_keeps_the_modal_as_head():
    rows = _rows(ast_to_conllu(parse("Li devas legi la libron.")))
    assert rows["devas"][1:] == (0, "root")
    assert rows["legi"][2] == "xcomp"


def test_prago_projection_rehangs_the_chain_on_the_infinitive():
    rows = _rows(ast_to_conllu(parse("Li devas legi la libron."), convention="prago"))
    legi_id = 3
    assert rows["legi"][1:] == (0, "root")
    assert rows["devas"] == ("AUX", legi_id, "aux")
    assert rows["Li"][1:] == (legi_id, "nsubj")      # subject moves with the chain
    assert rows["."][1] == legi_id


def test_projection_never_mutates_the_ast():
    ast = parse("Zamenhof povis krei novan lingvon.")
    before = copy.deepcopy(ast)
    ast_to_conllu(ast, convention="prago")
    assert ast == before


def test_projection_leaves_non_modal_verbs_alone():
    ast = parse("Mi volas lerni Esperanton.")
    assert ast_to_conllu(ast, convention="prago") == ast_to_conllu(ast)


def test_unknown_convention_fails_loudly():
    with pytest.raises(ValueError, match="Unknown CoNLL-U convention"):
        project_convention([], "spoken")
