"""Pagination math shared by Paginator and SyncPaginator."""

from typing import Any

from sqlalchemy import Select, func, select

from strapalchemy.errors import InvalidQuery

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100


def count_query(query: Select) -> Select:
    return select(func.count()).select_from(query.order_by(None).subquery())


def cache_key(query: Select) -> str:
    compiled = query.compile()
    return f"{compiled}|{sorted(compiled.params.items(), key=lambda kv: kv[0])!r}"


def paginate(query: Select, pagination: dict[str, Any], total: int) -> tuple[Select, dict[str, Any]]:
    """Always applies a LIMIT; non-integer input raises ``InvalidQuery``."""
    offset_mode = "start" in pagination or "limit" in pagination
    if offset_mode:
        start = max(0, _int(pagination.get("start", 0), "start"))
        size = _size(pagination.get("limit", DEFAULT_PAGE_SIZE), "limit")
        page = start // size + 1
    else:
        page = max(1, _int(pagination.get("page", 1), "page"))
        size = _size(pagination.get("page_size", DEFAULT_PAGE_SIZE), "page_size")
        start = (page - 1) * size

    page_count = (total + size - 1) // size
    meta: dict[str, Any] = {
        "page": page,
        "page_size": size,
        "page_count": page_count,
        "total": total,
        "has_next": start + size < total,
        "has_previous": start > 0,
    }
    if offset_mode:
        meta = {"start": start, "limit": size, **meta}
    if pagination.get("with_count"):
        meta["with_count"] = True
    return query.offset(start).limit(size), meta


def _int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise InvalidQuery(f"{name} must be an integer", name) from None


def _size(value: Any, name: str) -> int:
    return max(1, min(MAX_PAGE_SIZE, _int(value, name)))
