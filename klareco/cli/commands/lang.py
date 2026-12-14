"""
Language primitives (no retrieval):

  parse      Esperanto text -> role-annotated AST

(`translate` was removed 2026-12-13: its translator/lang_id modules no longer
exist, so it crashed. See docs/DELETIONS.md.)
"""
from __future__ import annotations

import json as _json

from klareco.cli._base import (
    EXIT_OK, add_common, emit, err, read_text_input,
)


def cmd_parse(args) -> int:
    from klareco.parser import compact_ast, parse
    try:
        ast = parse(read_text_input(args))
        if args.export_json:
            from pathlib import Path
            Path(args.export_json).write_text(
                _json.dumps(compact_ast(ast), indent=2, ensure_ascii=False) + '\n',
                encoding='utf-8',
            )
    except Exception as e:
        return err(str(e))
    if getattr(args, 'json', False) or args.format == 'json':
        print(_json.dumps(ast, indent=2, ensure_ascii=False))
    else:
        emit(args, text=(
            f"Sentence type: {ast.get('tipo', 'unknown')}\n"
            f"Subject: {ast.get('subjekto')}\n"
            f"Verb: {ast.get('verbo')}\n"
            f"Object: {ast.get('objekto')}"))
    return EXIT_OK


def register(sub) -> None:
    p = sub.add_parser('parse', help='Parse Esperanto text into an AST')
    p.add_argument('text', nargs='?', help='Esperanto text to parse')
    p.add_argument('-f', '--file', help='Read input from a file')
    p.add_argument('--format', choices=['text', 'json'], default='text')
    p.add_argument('--export-json', metavar='PATH',
                   help='Write the canonical compact AST JSON envelope to PATH')
    add_common(p)
    p.set_defaults(func=cmd_parse)
