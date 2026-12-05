"""Strict sort builder."""

from sqlalchemy import Select, asc, desc

from strapalchemy.errors import InvalidQuery
from strapalchemy.models.base import Base

from ._paths import resolve_path


class SortBuilder:
    """Applies ``field[:asc|desc]`` directives; dotted paths outer-join their relations.

    Unknown fields or directions raise ``InvalidQuery``.
    """

    def __init__(self, model: type[Base]):
        self.model = model

    def apply_sorting(self, query: Select, sort_config: list[str] | str | None) -> Select:
        if not sort_config:
            # Stable default order so pagination is deterministic.
            if hasattr(self.model, "created_at"):
                return query.order_by(
                    desc(self.model.created_at).nulls_last(),
                    asc(self.model.id).nulls_last(),
                )
            if hasattr(self.model, "id"):
                return query.order_by(self.model.id)
            return query

        if isinstance(sort_config, str):
            sort_config = [sort_config]

        order_clauses = []
        joined: list = []
        for directive in sort_config:
            field_name, direction = self.parse_directive(directive)
            column, relations = resolve_path(self.model, field_name)
            for relation in relations:
                if relation not in joined:
                    joined.append(relation)
                    query = query.outerjoin(relation.class_attribute)
            order_clauses.append(desc(column) if direction == "desc" else asc(column))
        return query.order_by(*order_clauses)

    @staticmethod
    def parse_directive(directive: str) -> tuple[str, str]:
        field_name, _, direction = directive.partition(":")
        field_name = field_name.strip()
        direction = direction.strip().lower() or "asc"
        if not field_name or direction not in ("asc", "desc"):
            raise InvalidQuery(f"Invalid sort directive: {directive!r}", "sort")
        return field_name, direction
