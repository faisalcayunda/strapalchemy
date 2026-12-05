"""Pagination for async sessions."""

from collections import OrderedDict
from typing import Any

from sqlalchemy import Select
from sqlalchemy.ext.asyncio import AsyncSession

from strapalchemy.models.base import Base

from ._pagination import cache_key, count_query, paginate


class Paginator:
    """Page (``page``/``page_size``) or offset (``start``/``limit``) pagination.

    A LIMIT is always applied (default 20, max 100). Errors propagate; there is
    no unpaginated or whole-table-count fallback.
    """

    def __init__(self, session: AsyncSession, model: type[Base]):
        self.session = session
        self.model = model
        self._count_cache: OrderedDict[str, int] = OrderedDict()

    async def apply_pagination(
        self, query: Select, pagination: dict[str, Any] | None
    ) -> tuple[Select, dict[str, Any] | None]:
        if pagination is None:
            return query, None
        return paginate(query, pagination, await self._get_total_count(query))

    async def _get_total_count(self, query: Select) -> int:
        key = cache_key(query)
        if key not in self._count_cache:
            self._count_cache[key] = await self.session.scalar(count_query(query)) or 0
            if len(self._count_cache) > 50:
                self._count_cache.popitem(last=False)
        return self._count_cache[key]
