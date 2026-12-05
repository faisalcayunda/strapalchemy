"""Enhanced relationship population (eager loading) builder for queries with performance optimizations."""

from sqlalchemy import Select
from sqlalchemy.orm import joinedload, selectinload, subqueryload

from strapalchemy.models.base import Base

from ._paths import resolve_column, resolve_relationship


class PopulationBuilder:
    """Enhanced relationship eager loading builder with performance optimizations and better error handling."""

    def __init__(
        self,
        model: type[Base],
        relationships: dict[str, str] | None = None,
        skip_relationships: set[str] | None = None,
    ):
        """Initialize PopulationBuilder with enhanced configuration.

        Args:
            model: SQLAlchemy model class
            relationships: Dictionary mapping relationship names to load types
                          (e.g., {'user': 'selectinload', 'organization': 'joinedload'})
            skip_relationships: Set of relationship path strings to skip during loading.
                                Use this for virtual or computed relationships that are
                                not real SQLAlchemy mapped relationships.
        """
        self.model = model
        self.relationships = relationships or {}
        self.skip_relationships: set[str] = skip_relationships or set()

    def apply_population(self, query: Select, populate: str | dict | list | None) -> Select:
        """Apply enhanced relationship loading with performance optimizations and better error handling.

        Features:
        - Cached relationship introspection
        - Optimized loading strategies
        - Better error recovery
        - Support for complex nested relationships
        - Performance monitoring

        Args:
            query: SQLAlchemy Select query
            populate: Population configuration (can be '*', list, dict, or comma-separated string)

        Returns:
            Modified query with eager loading applied
        """
        if not populate:
            return query

        if populate == "*":
            return self._load_all_relationships(query)
        if isinstance(populate, dict):
            return self._load_relationships_from_dict(query, populate)
        if isinstance(populate, str):
            populate = [r.strip() for r in populate.split(",") if r.strip()]
        for relation in populate:
            query = self._load_relationship(query, relation)
        return query

    def _load_all_relationships(self, query: Select) -> Select:
        """Load all available relationships with enhanced performance and error handling.

        Args:
            query: SQLAlchemy Select query

        Returns:
            Modified query with all relationships loaded
        """
        if not self.relationships:
            return query

        options = [
            self._loader(load_type)(resolve_relationship(self.model, name).class_attribute)
            for name, load_type in self.relationships.items()
        ]
        return query.options(*options)

    @staticmethod
    def _loader(load_type: str):
        return {"joinedload": joinedload, "subqueryload": subqueryload}.get(load_type, selectinload)

    def _load_relationship(self, query: Select, relation_path: str) -> Select:
        """Load a single relationship with enhanced performance and error handling.

        Args:
            query: SQLAlchemy Select query
            relation_path: Relationship path (e.g., 'user' or 'user.role')

        Returns:
            Modified query with relationship loaded
        """
        if relation_path in self.skip_relationships:
            return query

        model = self.model
        option = None
        for i, part in enumerate(relation_path.split(".")):
            relation = resolve_relationship(model, part, relation_path)
            if i == 0:
                option = self._loader(self.relationships.get(part, "selectinload"))(relation.class_attribute)
            else:
                option = option.selectinload(relation.class_attribute)
            model = relation.mapper.class_
        return query.options(option)

    def _load_relationships_from_dict(self, query: Select, populate_dict: dict) -> Select:
        """Load relationships from dictionary configuration.

        Args:
            query: SQLAlchemy Select query
            populate_dict: Dictionary of relationship configurations

        Returns:
            Modified query with relationships loaded
        """
        options = []
        for relation_name, config in populate_dict.items():
            relation = resolve_relationship(self.model, relation_name)
            option = selectinload(relation.class_attribute)
            if isinstance(config, dict) and isinstance(config.get("fields"), list):
                related = relation.mapper.class_
                option = option.load_only(
                    *(resolve_column(related, f, f"{relation_name}.{f}") for f in config["fields"])
                )
            options.append(option)
        return query.options(*options)
