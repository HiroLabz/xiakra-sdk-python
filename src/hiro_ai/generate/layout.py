"""Emitted source, broken the way a developer would break it.

``hiro generate`` writes into the customer's repository, where the file is linted
beside hand-written code but is theirs not to edit — so a line this emitter could have
wrapped and did not is a lint failure they cannot fix. Every construct long enough to
overflow is broken here: the call's arguments first, then the annotation's subscript,
then one item to a line.

The one thing no rule here can help is a single token past the limit, since no line
break is legal inside an identifier.
"""

from __future__ import annotations

import textwrap

LINE_LIMIT = 100
INDENT = "    "
ITEM_SEPARATOR = ","
DOC_QUOTES = '"""'
NEWLINE = "\n"

_OPEN = "["
_CLOSE = "]"
_QUOTE = '"'
_ESCAPE = "\\"
_OPENERS = "[("
_CLOSERS = "])"


def fits(text: str) -> bool:
    """Whether every physical line of an emitted fragment is inside the limit."""
    return all(len(line) <= LINE_LIMIT for line in text.splitlines())


def _last_line(text: str) -> str:
    return text.rsplit(NEWLINE, 1)[-1]


def split_items(inner: str) -> list[str]:
    """The top-level comma-separated parts of one bracketed expression.

    Quote-aware because an enum value is tenant text: a comma inside one is data, and
    breaking a line there would emit source that does not parse.
    """
    items: list[str] = []
    current: list[str] = []
    depth = 0
    quoted = False
    escaped = False
    for char in inner:
        if escaped:
            escaped = False
        elif quoted and char == _ESCAPE:
            escaped = True
        elif char == _QUOTE:
            quoted = not quoted
        elif not quoted:
            if char in _OPENERS:
                depth += 1
            elif char in _CLOSERS:
                depth -= 1
            elif char == ITEM_SEPARATOR and depth == 0:
                items.append("".join(current).strip())
                current = []
                continue
        current.append(char)
    tail = "".join(current).strip()
    return [*items, tail] if tail else items


def wrap_expression(prefix: str, expression: str, indent: str, suffix: str = "") -> str:
    """``prefix`` then ``expression`` then ``suffix``, breaking the outermost subscript.

    A subscript that still does not fit once opened is either exploded one item to a
    line, or — when it holds a single item, as ``NotRequired[list[Row]]`` does — opened
    again, which is what a formatter would have produced.
    """
    line = f"{prefix}{expression}{suffix}"
    if fits(line):
        return line
    head, _, rest = expression.partition(_OPEN)
    if not rest.endswith(_CLOSE):
        return line
    inner = rest[:-1]
    nested = indent + INDENT
    items = split_items(inner)
    if fits(f"{nested}{inner}"):
        body = f"{nested}{inner}"
    elif len(items) > 1:
        body = "\n".join(f"{nested}{item}{ITEM_SEPARATOR}" for item in items)
    else:
        body = wrap_expression(nested, inner, nested)
    return f"{prefix}{head}{_OPEN}\n{body}\n{indent}{_CLOSE}{suffix}"


def wrap_call(head: str, argument: str, indent: str = "") -> str:
    """``head(argument)``, opened up a step at a time until the arguments fit.

    Only the lines this adds are measured: ``head`` may already carry a name too long
    for any limit, and exploding the arguments would not shorten it.
    """
    if fits(f"{_last_line(head)}({argument})"):
        return f"{head}({argument})"
    inner = indent + INDENT
    if fits(f"{inner}{argument}"):
        return f"{head}(\n{inner}{argument}\n{indent})"
    body = "\n".join(f"{inner}{item}{ITEM_SEPARATOR}" for item in split_items(argument))
    return f"{head}(\n{body}\n{indent})"


def binding(target: str, handle: str, output: str, argument: str, indent: str = "") -> str:
    """One ``name: Handle[Output] = Handle(argument)`` binding, broken to fit.

    Annotation last: a reader looks for the type on the same line as the name, so the
    call's arguments give way first and the subscript only opens when even the empty
    call would not fit.
    """
    head = f"{indent}{target}: {handle}[{output}] = {handle}"
    if fits(f"{head}("):
        return wrap_call(head, argument, indent)
    subscript = f"{indent}{target}: {handle}{_OPEN}\n{indent}{INDENT}{output}\n{indent}{_CLOSE}"
    return wrap_call(f"{subscript} = {handle}", argument, indent)


def docstring(text: str, indent: str) -> str:
    """A ``\"\"\"`` docstring on one line, or wrapped with its closing quotes below.

    Words are never broken: the text arrives escaped, and a break inside a ``\\n`` or a
    ``\\"`` would change what the module reads back rather than merely how it looks.
    """
    single = f"{indent}{DOC_QUOTES}{text}{DOC_QUOTES}"
    if fits(single):
        return single
    wrapper = textwrap.TextWrapper(
        width=LINE_LIMIT,
        initial_indent=f"{indent}{DOC_QUOTES}",
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return "\n".join(wrapper.wrap(text)) + f"\n{indent}{DOC_QUOTES}"
