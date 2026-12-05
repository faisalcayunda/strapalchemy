"""Strict resolution of field/relation names against SQLAlchemy mapper metadata."""

from typing import Any

from sqlalchemy import inspect
from sqlalchemy.orm import RelationshipProperty

from strapalchemy.errors import InvalidQuery


def resolve_column(model: type, name: str, path: str | None = None) -> Any:
    prop = inspect(model).column_attrs.get(name)
    if prop is None:
        raise InvalidQuery(f"Unknown field: {path or name}", field=path or name)
    return prop.class_attribute


def resolve_relationship(model: type, name: str, path: str | None = None) -> RelationshipProperty:
    prop = inspect(model).relationships.get(name)
    if prop is None:
        raise InvalidQuery(f"Unknown relation: {path or name}", field=path or name)
    return prop


def resolve_path(model: type, path: str) -> tuple[Any, list[RelationshipProperty]]:
    """Resolve ``"rel.rel.column"`` to the column attribute and the relationships walked."""
    *relations, leaf = path.split(".")
    walked = []
    for name in relations:
        prop = resolve_relationship(model, name, path)
        walked.append(prop)
        model = prop.mapper.class_
    return resolve_column(model, leaf, path), walked
