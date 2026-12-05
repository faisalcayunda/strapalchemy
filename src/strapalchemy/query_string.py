"""Strapi query-string parser, ported from strapgorm's ``parser`` package.

Restructures untrusted ``(key, value)`` pairs into the dict shape the builders
consume. It does no schema resolution; ``QuerySpec.parse`` validates the result
against a whitelist. Unknown top-level keys are ignored so a route can mix its
own query parameters with Strapi ones.
"""

import re
from collections.abc import Iterable
from typing import Any

from strapalchemy.errors import InvalidQuery

MAX_PARAMS = 200
MAX_DEPTH = 5
MAX_SEARCH_LENGTH = 100

_KEY = re.compile(r"^([^\[\]]+)((?:\[[^\[\]]*\])*)$")
_SEGMENT = re.compile(r"\[([^\[\]]*)\]")
_LIST_KEYS = ("sort", "fields", "populate")
_PAGINATION_KEYS = {
    "page": "page",
    "pageSize": "page_size",
    "start": "start",
    "limit": "limit",
    "withCount": "with_count",
}
_KNOWN = {"filters", "pagination", "search", "_q", "page", "pageSize", *_LIST_KEYS}


def parse_query_string(pairs: Iterable[tuple[str, str]]) -> dict[str, Any]:
    """Decode Strapi query pairs, e.g. ``request.query_params.multi_items()``.

    Returns ``{"filters", "sort", "fields", "populate", "search", "pagination"}``.
    ``pagination`` holds raw strings keyed by builder names (``page``,
    ``page_size``, ``start``, ``limit``, ``with_count``); ``QuerySpec.parse``
    turns them into bounded integers.

    Raises:
        InvalidQuery: malformed brackets, nesting deeper than ``MAX_DEPTH``,
            more than ``MAX_PARAMS`` pairs, duplicate filter keys, or a search
            term longer than ``MAX_SEARCH_LENGTH``.
    """
    pairs = list(pairs)
    if len(pairs) > MAX_PARAMS:
        raise InvalidQuery(f"Too many query parameters (max {MAX_PARAMS})")

    filters: dict[str, Any] = {}
    lists: dict[str, list[tuple[int, str]]] = {k: [] for k in _LIST_KEYS}
    plain: dict[str, str] = {}
    bracketed_pagination: dict[str, str] = {}

    for raw_key, value in pairs:
        top = raw_key.split("[", 1)[0]
        if top not in _KNOWN:
            continue
        match = _KEY.match(raw_key)
        if match is None:
            raise InvalidQuery(f"Malformed query key: {raw_key}", raw_key)
        path = _SEGMENT.findall(match.group(2))
        if len(path) > MAX_DEPTH:
            raise InvalidQuery(f"Query key nested deeper than {MAX_DEPTH}: {raw_key}", raw_key)
        value = value.strip()

        if top == "filters":
            if not path or "" in path:
                raise InvalidQuery(f"Malformed filter key: {raw_key}", raw_key)
            _insert(filters, path, value, raw_key)
        elif top in _LIST_KEYS:
            lists[top].append((_list_index(path, raw_key), value))
        elif top == "pagination":
            if len(path) != 1 or path[0] not in _PAGINATION_KEYS:
                raise InvalidQuery(f"Unknown pagination key: {raw_key}", raw_key)
            bracketed_pagination.setdefault(_PAGINATION_KEYS[path[0]], value)
        else:
            if path:
                raise InvalidQuery(f"Malformed query key: {raw_key}", raw_key)
            plain.setdefault(top, value)

    search = plain.get("_q") or plain.get("search") or None
    if search is not None and len(search) > MAX_SEARCH_LENGTH:
        raise InvalidQuery(f"search exceeds {MAX_SEARCH_LENGTH} characters", "search")

    pagination = {_PAGINATION_KEYS[k]: plain[k] for k in ("page", "pageSize") if k in plain}
    pagination.update(bracketed_pagination)  # pagination[...] wins over bare page/pageSize

    populate = _flatten(lists["populate"])
    return {
        "filters": _normalize(filters) if filters else None,
        "sort": _flatten(lists["sort"]),
        "fields": _flatten(lists["fields"]),
        "populate": ["*"] if "*" in populate else populate,
        "search": search,
        "pagination": pagination,
    }


def _list_index(path: list[str], raw_key: str) -> int:
    if not path:
        return -1
    if len(path) == 1 and path[0].isdigit():
        return int(path[0])
    raise InvalidQuery(f"Malformed query key: {raw_key}", raw_key)


def _flatten(entries: list[tuple[int, str]]) -> list[str]:
    """Indexed entries (``sort[0]``) first by index, then bare ones; values comma-split."""
    indexed = sorted((e for e in entries if e[0] >= 0), key=lambda e: e[0])
    bare = [e for e in entries if e[0] < 0]
    return [part.strip() for _, v in indexed + bare for part in v.split(",") if part.strip()]


def _insert(root: dict[str, Any], path: list[str], value: str, raw_key: str) -> None:
    node = root
    for segment in path[:-1]:
        child = node.setdefault(segment, {})
        if not isinstance(child, dict):
            raise InvalidQuery(f"Conflicting filter structure at {raw_key}", raw_key)
        node = child
    if path[-1] in node:
        raise InvalidQuery(f"Duplicate filter key: {raw_key}", raw_key)
    node[path[-1]] = value


def _normalize(node: Any) -> Any:
    """Turn maps keyed exactly ``0..n-1`` into ordered lists (the ``$or``/``$and`` shape)."""
    if not isinstance(node, dict):
        return node
    node = {k: _normalize(v) for k, v in node.items()}
    if all(k.isdigit() for k in node) and sorted(map(int, node)) == list(range(len(node))):
        return [node[str(i)] for i in range(len(node))]
    return node
