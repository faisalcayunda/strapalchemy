"""Per-resource whitelist (fail-closed) and its OpenAPI parameter description."""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from strapalchemy.errors import InvalidQuery
from strapalchemy.query_string import MAX_SEARCH_LENGTH, parse_query_string
from strapalchemy.services._paths import resolve_path, resolve_relationship
from strapalchemy.services.type_converter import parse_bool

# Hard ceiling enforced by Paginator regardless of spec.
PAGE_SIZE_CEILING = 100
_LIST_OPERATORS = {"$in", "$notIn", "$between"}
_BOOL_OPERATORS = {"$null", "$notNull"}
_LOGICAL = {"$and", "$or", "$not"}


@dataclass(frozen=True)
class QuerySpec:
    """What a list endpoint lets the client filter, sort, select and populate.

    Anything not listed is rejected with ``InvalidQuery`` (same message as a
    name the model doesn't have, so clients can't probe hidden columns).

    ``filters`` maps a field path (``"status"``, ``"category.slug"``) to its
    allowed operators. Search fields come from the model's ``__searchable__``.
    """

    model: type
    filters: Mapping[str, Collection[str]] = field(default_factory=dict)
    sortable: Collection[str] = ()
    fields: Collection[str] = ()
    populate: Collection[str] = ()
    default_page_size: int = 20
    max_page_size: int = PAGE_SIZE_CEILING

    def __post_init__(self) -> None:
        if not 1 <= self.default_page_size <= self.max_page_size <= PAGE_SIZE_CEILING:
            raise ValueError(
                f"Need 1 <= default_page_size <= max_page_size <= {PAGE_SIZE_CEILING}"
            )
        for path in [*self.filters, *self.sortable, *self.fields]:
            resolve_path(self.model, path)
        for relation in self.populate:
            resolve_relationship(self.model, relation)

    def parse(self, pairs: Iterable[tuple[str, str]]) -> dict[str, Any]:
        """Parse and validate query pairs; the result feeds the builders directly."""
        query = parse_query_string(pairs)
        if query["filters"] is not None:
            self._check_filters(query["filters"], "")
        for directive in query["sort"]:
            name = directive.partition(":")[0].strip()
            if name not in self.sortable:
                raise InvalidQuery(f"Unknown sort field: {name}", "sort")
        for name in query["fields"]:
            if name not in self.fields:
                raise InvalidQuery(f"Unknown field: {name}", "fields")
        if query["populate"] == ["*"]:
            query["populate"] = list(self.populate)
        for name in query["populate"]:
            if name not in self.populate:
                raise InvalidQuery(f"Unknown relation: {name}", "populate")
        if query["search"] and not self.searchable:
            raise InvalidQuery("search is not supported on this resource", "search")
        query["pagination"] = self._pagination(query["pagination"])
        return query

    @property
    def searchable(self) -> list[str]:
        config = getattr(self.model, "__searchable__", None)
        if isinstance(config, dict):
            return list(config.get("text_fields", []))
        return list(config or [])

    def _check_filters(self, node: Any, prefix: str) -> None:
        where = prefix.rstrip(".") or None
        if not isinstance(node, dict) or not node:
            raise InvalidQuery("Filter must be a non-empty object", where)
        for key, value in node.items():
            if key in ("$and", "$or"):
                if not isinstance(value, list) or not value:
                    raise InvalidQuery(f"{key} requires a non-empty list", where)
                for item in value:
                    self._check_filters(item, prefix)
            elif key == "$not":
                self._check_filters(value, prefix)
            elif key.startswith("$"):
                if where is None or key not in self.filters.get(where, ()):
                    raise InvalidQuery(f"Unknown filter: {where}[{key}]", where)
            elif isinstance(value, dict):
                self._check_filters(value, f"{prefix}{key}.")
            else:
                raise InvalidQuery(f"Unknown filter: {prefix}{key}", f"{prefix}{key}")

    def _pagination(self, raw: dict[str, str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if "with_count" in raw:
            out["with_count"] = parse_bool(raw["with_count"])
        if "start" in raw or "limit" in raw:
            out["start"] = _int(raw.get("start", "0"), "start", 0)
            out["limit"] = min(_int(raw.get("limit"), "limit", 1, self.default_page_size), self.max_page_size)
        else:
            out["page"] = _int(raw.get("page", "1"), "page", 1)
            out["page_size"] = min(
                _int(raw.get("page_size"), "pageSize", 1, self.default_page_size), self.max_page_size
            )
        return out


def _int(value: str | None, name: str, minimum: int, default: int | None = None) -> int:
    if value is None and default is not None:
        return default
    try:
        number = int(str(value))
    except ValueError:
        raise InvalidQuery(f"{name} must be an integer", name) from None
    if number < minimum:
        raise InvalidQuery(f"{name} must be >= {minimum}", name)
    return number


def openapi_parameters(spec: QuerySpec) -> list[dict[str, Any]]:
    """OpenAPI 3.1 query parameter objects describing exactly what ``spec`` accepts."""
    params: list[dict[str, Any]] = []
    if spec.filters:
        properties = {
            path: {
                "type": "object",
                "properties": {op: _operand_schema(spec, path, op) for op in sorted(ops)},
                "additionalProperties": False,
            }
            for path, ops in spec.filters.items()
        }
        params.append(
            _param(
                "filters",
                {"type": "object", "properties": properties, "additionalProperties": False},
                style="deepObject",
                explode=True,
                description="Strapi filters, e.g. filters[status][$eq]=x. $in/$notIn/$between take comma-separated values; $and/$or take indexed objects.",
            )
        )
    if spec.sortable:
        choices = [f"{f}{d}" for f in spec.sortable for d in ("", ":asc", ":desc")]
        params.append(_list_param("sort", choices))
    if spec.fields:
        params.append(_list_param("fields", list(spec.fields)))
    if spec.populate:
        params.append(_list_param("populate", ["*", *spec.populate]))
    if spec.searchable:
        search = {"type": "string", "maxLength": MAX_SEARCH_LENGTH}
        params.append(_param("search", search, description="Case-insensitive free-text search."))
        params.append(_param("_q", search, description="Alias of search."))
    page = {"type": "integer", "minimum": 1}
    size = {"type": "integer", "minimum": 1, "maximum": spec.max_page_size, "default": spec.default_page_size}
    params.append(_param("page", {**page, "default": 1}))
    params.append(_param("pageSize", size))
    params.append(
        _param(
            "pagination",
            {
                "type": "object",
                "properties": {
                    "page": page,
                    "pageSize": size,
                    "start": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": spec.max_page_size},
                    "withCount": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
            style="deepObject",
            explode=True,
        )
    )
    return params


def _param(name: str, schema: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"name": name, "in": "query", "required": False, "schema": schema, **extra}


def _list_param(name: str, choices: list[str]) -> dict[str, Any]:
    return _param(
        name,
        {"type": "array", "items": {"type": "string", "enum": choices}},
        style="form",
        explode=False,
    )


def _operand_schema(spec: QuerySpec, path: str, op: str) -> dict[str, Any]:
    if op in _BOOL_OPERATORS:
        return {"type": "boolean"}
    if op in _LIST_OPERATORS:
        return {"type": "string", "description": "Comma-separated values"}
    if op in _LOGICAL or op.endswith("i") or "ontains" in op or "With" in op:
        return {"type": "string"}
    column, _ = resolve_path(spec.model, path)
    try:
        python_type = column.type.python_type
    except NotImplementedError:
        return {"type": "string"}
    if python_type is bool:
        return {"type": "boolean"}
    if python_type is int:
        return {"type": "integer"}
    if python_type in (float, Decimal):
        return {"type": "number"}
    if python_type is datetime:
        return {"type": "string", "format": "date-time"}
    if python_type is date:
        return {"type": "string", "format": "date"}
    return {"type": "string"}
