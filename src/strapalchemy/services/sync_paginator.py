"""Pagination for synchronous sessions."""

from collections import OrderedDict
from typing import Any

from sqlalchemy import Select
from sqlalchemy.orm import Session

from strapalchemy.models.base import Base

from ._pagination import cache_key, count_query, paginate


class SyncPaginator:
    """Synchronous counterpart of ``Paginator`` with the same API and guarantees.

    Example:
        ```python
        paginator = SyncPaginator(session, User)
        query, meta = paginator.apply_pagination(select(User), {"page": 1, "page_size": 20})
        users = session.execute(query).scalars().all()
        ```
    """

    def __init__(self, session: Session, model: type[Base]):
        self.session = session
        self.model = model
        self._count_cache: OrderedDict[str, int] = OrderedDict()

    def apply_pagination(
        self, query: Select, pagination: dict[str, Any] | None
    ) -> tuple[Select, dict[str, Any] | None]:
        if pagination is None:
            return query, None
        return paginate(query, pagination, self._get_total_count(query))

    def _get_total_count(self, query: Select) -> int:
        key = cache_key(query)
        if key not in self._count_cache:
            self._count_cache[key] = self.session.scalar(count_query(query)) or 0
            if len(self._count_cache) > 50:
                self._count_cache.popitem(last=False)
        return self._count_cache[key]
