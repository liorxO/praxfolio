from __future__ import annotations

import re

from starlette.datastructures import FormData

_KEY_PART_RE = re.compile(r"([^\[\]]+)|\[([^\]]*)\]")


def _parse_key(key: str) -> list[str]:
    return [g1 if g1 else g2 for g1, g2 in _KEY_PART_RE.findall(key)]


def _set(container: dict, parts: list[str], value: str) -> None:
    key = parts[0]
    if len(parts) == 1:
        container[key] = value
        return
    child = container.setdefault(key, {})
    _set(child, parts[1:], value)


def _listify(node):
    if isinstance(node, dict):
        node = {k: _listify(v) for k, v in node.items()}
        if node and all(k.isdigit() for k in node):
            return [node[k] for k in sorted(node, key=int)]
        return node
    return node


def nest_form(form: FormData, prefix: str) -> list:
    """Parses every form field named `prefix[...]` -- bracket-path names
    like `states[0][when][1][require][0][value]` -- into a nested list/dict
    structure, the way Rails/PHP forms do (neither Starlette's
    request.form() nor python-multipart nests these automatically). Numeric
    path segments become list indices; anything else becomes a dict key.

    Row REMOVAL in every builder template is pure client-side DOM removal
    (see static/app.js's removeRow) -- it never renumbers surviving rows, so
    indices can have gaps (e.g. 0, 2, 3 after removing row 1). Sorting
    numerically here still reconstructs the original top-to-bottom order
    regardless of the gaps, which is what matters for e.g.
    tactical-allocation's first-match-wins state order.

    Leaves are always raw strings (everything a form submits is a string) --
    callers (the per-strategy-type builder modules) are responsible for
    coercing each field to the type its target dataclass expects."""
    root: dict = {}
    prefix_marker = prefix + "["
    for key, value in form.multi_items():
        if key != prefix and not key.startswith(prefix_marker):
            continue
        parts = _parse_key(key)
        _set(root, parts, str(value))
    result = _listify(root.get(prefix, {}))
    if isinstance(result, list):
        return result
    return [] if not result else [result]
