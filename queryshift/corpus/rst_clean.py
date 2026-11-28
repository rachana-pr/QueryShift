"""Minimal reStructuredText → plain text conversion for the distractor docs.

Only what is needed for ``library/ast.rst`` and ``library/dis.rst``: drop
directive/option markup, keep object descriptions and their bodies, and
unwrap inline roles.
"""
from __future__ import annotations

import re
import textwrap

_KEEP_DIRECTIVES = {"class", "function", "method", "attribute", "data", "opcode",
                    "exception", "decorator", "describe"}
_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+([\w:-]+)::\s*(.*)$")
_LABEL = re.compile(r"^\s*\.\.\s+_[^:]+:\s*$")
_COMMENT = re.compile(r"^\s*\.\.\s*$|^\s*\.\.\s+[^\w_|]")
_OPTION = re.compile(r"^\s+:[\w-]+:.*$")
_ROLE = re.compile(r":[\w:]+:`~?([^`<]+?)(?:\s*<[^>]+>)?`")
_LITERAL = re.compile(r"``([^`]+)``")


def clean_inline(text: str) -> str:
    text = _ROLE.sub(lambda m: m.group(1).lstrip("!.").strip(), text)
    text = _LITERAL.sub(r"\1", text)
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    return text


def rst_to_text(rst: str) -> str:
    out: list[str] = []
    in_directive_header = False
    for line in rst.splitlines():
        m = _DIRECTIVE.match(line)
        if m:
            indent, name, arg = m.groups()
            in_directive_header = True
            if name in _KEEP_DIRECTIVES and arg:
                out.append(f"{indent}{arg}")
            continue
        if _LABEL.match(line) or (_COMMENT.match(line) and not line.strip().startswith("..  ")):
            continue
        if in_directive_header and _OPTION.match(line):
            continue
        in_directive_header = False
        out.append(clean_inline(line))
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return textwrap.dedent(text).strip()
