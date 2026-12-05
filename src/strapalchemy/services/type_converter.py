"""Strict type conversion of query-string operands to column types."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from strapalchemy.errors import InvalidQuery


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise InvalidQuery(f"Expected a boolean, got {value!r}")


class TypeConverter:
    """Converts operands to the column's Python type, raising InvalidQuery when they don't fit."""

    @staticmethod
    def convert_value_type(model_field, value: Any) -> Any:
        if value is None:
            return None
        try:
            target = model_field.type.python_type
        except (AttributeError, NotImplementedError):
            return value
        if isinstance(value, target) and not (target is not bool and isinstance(value, bool)):
            return value
        try:
            if target is bool:
                return parse_bool(value)
            if target is datetime:
                return datetime.fromisoformat(str(value))
            if target is date:
                return date.fromisoformat(str(value))
            if target in (int, float, Decimal, str):
                return target(value)
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise InvalidQuery(f"Invalid value {value!r} for {target.__name__}") from exc
        return value

    @staticmethod
    def convert_list_values(model_field, values: list) -> list:
        return [TypeConverter.convert_value_type(model_field, v) for v in values]
