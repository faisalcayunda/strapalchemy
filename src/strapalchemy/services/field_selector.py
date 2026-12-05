"""Enhanced field selection builder for queries with performance optimizations and better validation."""


from sqlalchemy import Select, inspect
from sqlalchemy.orm import joinedload, load_only, selectinload

from strapalchemy.logging.logger import logger
from strapalchemy.models.base import Base

from ._paths import resolve_column, resolve_path, resolve_relationship


class FieldSelector:
    """Enhanced field selector with performance optimizations and better validation."""

    def __init__(self, model: type[Base]):
        self.model = model
        self._selected_fields: list[str] | None = None
        # Cache for model column information
        self._column_cache: set[str] | None = None

    def apply_field_selection(self, query: Select, fields: list[str] | None) -> Select:
        """Apply enhanced field selection with performance optimizations and better validation.

        Features:
        - Unknown fields or relations raise ``InvalidQuery``
        - Automatic ID field inclusion
        - Performance monitoring
        - Proper handling of relationship fields
        - Automatic relationship loading for dotted fields

        Args:
            query: SQLAlchemy Select query
            fields: List of field names to select

        Returns:
            Modified query with field selection applied
        """
        if not fields:
            return query

        if isinstance(fields, str):
            fields = [fields]

        direct_columns = []
        relations = {}
        for field in fields:
            name, _, rest = field.partition(".")
            if rest:
                relation = resolve_relationship(self.model, name, field)
                resolve_path(relation.mapper.class_, rest)
                relations[name] = relation
            else:
                resolve_column(self.model, name)
                direct_columns.append(name)

        if direct_columns:
            # ID is required for identity mapping
            if "id" not in direct_columns and "id" in inspect(self.model).column_attrs:
                direct_columns.append("id")
            query = query.options(load_only(*(getattr(self.model, c) for c in direct_columns)))

        for relation in relations.values():
            loader = selectinload if relation.uselist else joinedload
            query = query.options(loader(relation.class_attribute))

        self._selected_fields = fields
        return query

    def _get_model_columns(self) -> set[str]:
        """Get all column names from the model with caching.

        Returns:
            Set of column names
        """
        if self._column_cache is None:
            try:
                self._column_cache = {column.name for column in self.model.__table__.columns}
            except Exception as e:
                logger.warning(f"Error getting model columns: {e}")
                self._column_cache = set()
        return self._column_cache

    @property
    def selected_fields(self) -> list[str] | None:
        """Get the currently selected fields.

        Returns:
            List of selected field names or None
        """
        return self._selected_fields
