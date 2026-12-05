"""Operator condition builder for query filters."""

from typing import Any

from sqlalchemy import func

from strapalchemy.errors import InvalidQuery

from .type_converter import TypeConverter, parse_bool

# Supported Strapi-style operators
STRAPI_OPERATORS: set[str] = {
    "$eq",
    "$eqi",
    "$ne",
    "$nei",
    "$lt",
    "$lte",
    "$gt",
    "$gte",
    "$in",
    "$notIn",
    "$contains",
    "$notContains",
    "$containsi",
    "$notContainsi",
    "$null",
    "$notNull",
    "$between",
    "$startsWith",
    "$startsWithi",
    "$endsWith",
    "$endsWithi",
    "$or",
    "$and",
    "$not",
}


class OperatorHandler:
    """Builds SQLAlchemy conditions from Strapi-style operators."""

    def __init__(self):
        self.type_converter = TypeConverter()
        # Dispatch table for better performance
        self._operator_handlers = {
            "$eq": self._handle_eq,
            "$eqi": self._handle_eqi,
            "$ne": self._handle_ne,
            "$nei": self._handle_nei,
            "$lt": self._handle_lt,
            "$lte": self._handle_lte,
            "$gt": self._handle_gt,
            "$gte": self._handle_gte,
            "$in": self._handle_in,
            "$notIn": self._handle_not_in,
            "$contains": self._handle_contains,
            "$notContains": self._handle_not_contains,
            "$containsi": self._handle_containsi,
            "$notContainsi": self._handle_not_containsi,
            "$startsWith": self._handle_starts_with,
            "$startsWithi": self._handle_starts_withi,
            "$endsWith": self._handle_ends_with,
            "$endsWithi": self._handle_ends_withi,
            "$null": self._handle_null,
            "$notNull": self._handle_not_null,
            "$between": self._handle_between,
        }

    def build_condition(self, model_field, operator: str, value: Any) -> Any | None:
        """Build a single operator condition for a field.

        Args:
            model_field: SQLAlchemy model field
            operator: Strapi-style operator (e.g., '$eq', '$in')
            value: Filter value

        Returns:
            SQLAlchemy condition

        Raises:
            InvalidQuery: unknown operator or operand that doesn't fit the column
        """
        handler = self._operator_handlers.get(operator)
        if handler is None:
            raise InvalidQuery(f"Unknown operator: {operator}")
        return handler(model_field, value)

    # Equality operators
    def _handle_eq(self, field, value):
        value = self.type_converter.convert_value_type(field, value)
        return field == value

    def _handle_eqi(self, field, value):
        return func.lower(field) == func.lower(str(value))

    def _handle_ne(self, field, value):
        value = self.type_converter.convert_value_type(field, value)
        return field != value

    def _handle_nei(self, field, value):
        return func.lower(field) != func.lower(str(value))

    # Comparison operators
    def _handle_lt(self, field, value):
        value = self.type_converter.convert_value_type(field, value)
        return field < value

    def _handle_lte(self, field, value):
        value = self.type_converter.convert_value_type(field, value)
        return field <= value

    def _handle_gt(self, field, value):
        value = self.type_converter.convert_value_type(field, value)
        return field > value

    def _handle_gte(self, field, value):
        value = self.type_converter.convert_value_type(field, value)
        return field >= value

    # Array operators
    def _handle_in(self, field, value):
        return field.in_(self.type_converter.convert_list_values(field, self._to_list(value)))

    def _handle_not_in(self, field, value):
        return ~field.in_(self.type_converter.convert_list_values(field, self._to_list(value)))

    # String operators
    def _handle_contains(self, field, value):
        return field.contains(str(value))

    def _handle_not_contains(self, field, value):
        return ~field.contains(str(value))

    def _handle_containsi(self, field, value):
        return func.lower(field).contains(func.lower(str(value)))

    def _handle_not_containsi(self, field, value):
        return ~func.lower(field).contains(func.lower(str(value)))

    def _handle_starts_with(self, field, value):
        return field.startswith(str(value))

    def _handle_starts_withi(self, field, value):
        return func.lower(field).startswith(func.lower(str(value)))

    def _handle_ends_with(self, field, value):
        return field.endswith(str(value))

    def _handle_ends_withi(self, field, value):
        return func.lower(field).endswith(func.lower(str(value)))

    # Null operators
    def _handle_null(self, field, value):
        return field.is_(None) if parse_bool(value) else field.isnot(None)

    def _handle_not_null(self, field, value):
        return field.isnot(None) if parse_bool(value) else field.is_(None)

    # Range operator
    def _handle_between(self, field, value):
        bounds = self._to_list(value)
        if len(bounds) != 2:
            raise InvalidQuery(f"$between requires exactly 2 values, got {value!r}")
        low, high = self.type_converter.convert_list_values(field, bounds)
        return field.between(low, high)

    @staticmethod
    def _to_list(value: Any) -> list:
        """List operands arrive as a list or a comma-separated string (``a,b,c``)."""
        if isinstance(value, (list, tuple)):
            return list(value)
        if isinstance(value, str):
            return [v.strip() for v in value.split(",")]
        return [value]

    @staticmethod
    def is_operator(key: str) -> bool:
        """Check if key is a valid operator."""
        return key in STRAPI_OPERATORS
