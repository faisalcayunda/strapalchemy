"""Strict Strapi-style filter builder."""

from typing import Any

from sqlalchemy import Select, and_, inspect, not_, or_

from strapalchemy.errors import InvalidQuery
from strapalchemy.models.base import Base

from ._paths import resolve_column
from .operator_handler import OperatorHandler


class FilterBuilder:
    """Turns a Strapi filter object into a WHERE clause.

    Every field, relation and operator is resolved against the model's mapper;
    anything unknown or malformed raises ``InvalidQuery`` instead of being skipped.
    Relation filters compile to EXISTS (``has``/``any``), so they compose inside
    ``$or`` and never duplicate rows.

    Examples::

        {"name": {"$eq": "Dataset A"}}
        {"organization": {"slug": {"$in": "nike,meta"}}}
        {"organization.slug": {"$eq": "nike"}}
        {"$or": [{"status": {"$eq": "a"}}, {"age": {"$lt": 30}}]}
    """

    def __init__(self, model: type[Base]):
        self.model = model
        self.operator_handler = OperatorHandler()

    def apply_filters(self, query: Select, filters: dict[str, Any] | None) -> Select:
        if not filters:
            return query
        return query.where(self._node(self.model, filters, ""))

    def _node(self, model: type, node: Any, prefix: str) -> Any:
        where = prefix.rstrip(".") or None
        if not isinstance(node, dict) or not node:
            raise InvalidQuery("Filter must be a non-empty object", where)
        conditions = []
        for key, value in node.items():
            if key in ("$and", "$or"):
                if not isinstance(value, list) or not value:
                    raise InvalidQuery(f"{key} requires a non-empty list", where)
                parts = [self._node(model, item, prefix) for item in value]
                conditions.append(and_(*parts) if key == "$and" else or_(*parts))
            elif key == "$not":
                conditions.append(not_(self._node(model, value, prefix)))
            elif key.startswith("$"):
                raise InvalidQuery(f"Unknown operator: {key}", where)
            else:
                conditions.append(self._field(model, key, value, prefix))
        return and_(*conditions)

    def _field(self, model: type, key: str, value: Any, prefix: str) -> Any:
        name, _, rest = key.partition(".")
        if rest:
            value = {rest: value}
        relation = inspect(model).relationships.get(name)
        if relation is not None:
            inner = self._node(relation.mapper.class_, value, f"{prefix}{name}.")
            attr = relation.class_attribute
            return attr.any(inner) if relation.uselist else attr.has(inner)

        path = prefix + name
        column = resolve_column(model, name, path)
        if not isinstance(value, dict) or not value:
            raise InvalidQuery(f"Filter on {path} requires an operator object", path)
        return and_(
            *(self.operator_handler.build_condition(column, op, v) for op, v in value.items())
        )
