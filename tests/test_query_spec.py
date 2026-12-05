"""Tests for QuerySpec whitelisting, strict builders, and OpenAPI output."""

import pytest
from sqlalchemy import select

from strapalchemy import (
    FilterBuilder,
    InvalidQuery,
    Paginator,
    QuerySpec,
    SortBuilder,
    openapi_parameters,
)
from tests.models import Organization, User

SPEC = QuerySpec(
    User,
    filters={
        "status": ["$eq", "$in"],
        "age": ["$gte", "$lte"],
        "bio": ["$null"],
        "organization.slug": ["$eq"],
    },
    sortable=["name", "age", "organization.name"],
    fields=["id", "name"],
    populate=["organization"],
)


def test_parse_valid_query():
    q = SPEC.parse(
        [
            ("filters[status][$in]", "active,pending"),
            ("filters[organization][slug][$eq]", "acme"),
            ("sort", "age:desc"),
            ("populate", "*"),
            ("pageSize", "500"),
        ]
    )
    assert q["populate"] == ["organization"]
    assert q["pagination"] == {"page": 1, "page_size": 100}


def test_default_page_size_is_20():
    assert SPEC.parse([])["pagination"] == {"page": 1, "page_size": 20}


@pytest.mark.parametrize(
    "pairs",
    [
        [("filters[email][$eq]", "x")],  # real column, not whitelisted
        [("filters[status][$ne]", "x")],  # operator not allowed for field
        [("filters[nope][$eq]", "x")],
        [("filters[organization][name][$eq]", "x")],  # relation field not whitelisted
        [("filters[$or][0][email][$eq]", "x")],
        [("filters[status]", "x")],  # missing operator
        [("sort", "email:asc")],
        [("fields", "email")],
        [("populate", "posts")],
        [("page", "abc")],
        [("page", "0")],
        [("pagination[withCount]", "maybe")],
    ],
)
def test_parse_rejects_non_whitelisted(pairs):
    with pytest.raises(InvalidQuery):
        SPEC.parse(pairs)


def test_spec_rejects_unknown_paths_at_definition():
    with pytest.raises(InvalidQuery):
        QuerySpec(User, filters={"nope": ["$eq"]})
    with pytest.raises(InvalidQuery):
        QuerySpec(User, populate=["nope"])
    with pytest.raises(ValueError):
        QuerySpec(User, default_page_size=200)


def test_search_rejected_when_model_not_searchable():
    with pytest.raises(InvalidQuery):
        QuerySpec(Organization).parse([("search", "acme")])


@pytest.mark.asyncio
async def test_end_to_end_filters_and_pagination(async_session, populated_database):
    q = SPEC.parse(
        [
            ("filters[$or][0][status][$eq]", "pending"),
            ("filters[$or][1][organization][slug][$eq]", "acme"),
            ("sort", "age:asc"),
            ("pageSize", "2"),
        ]
    )
    query = FilterBuilder(User).apply_filters(select(User), q["filters"])
    query = SortBuilder(User).apply_sorting(query, q["sort"])
    query, meta = await Paginator(async_session, User).apply_pagination(query, q["pagination"])
    users = (await async_session.execute(query)).scalars().all()

    # pending: Charlie(22); acme: Jane(25), John(30)
    assert [u.name for u in users] == ["Charlie Wilson", "Jane Smith"]
    assert meta["total"] == 3
    assert meta["has_next"] is True


@pytest.mark.asyncio
async def test_in_comma_and_strict_null(async_session, populated_database):
    q = SPEC.parse([("filters[status][$in]", "inactive,pending"), ("filters[bio][$null]", "false")])
    query = FilterBuilder(User).apply_filters(select(User), q["filters"])
    users = (await async_session.execute(query)).scalars().all()
    assert {u.name for u in users} == {"Bob Johnson", "Charlie Wilson"}

    with pytest.raises(InvalidQuery):
        FilterBuilder(User).apply_filters(select(User), {"bio": {"$null": "nope"}})


def test_bad_operand_raises_instead_of_unfiltered_query():
    with pytest.raises(InvalidQuery):
        FilterBuilder(User).apply_filters(select(User), {"age": {"$gte": "not-a-number"}})
    with pytest.raises(InvalidQuery):
        FilterBuilder(User).apply_filters(select(User), {"created_at": {"$gte": "may"}})
    with pytest.raises(InvalidQuery):
        FilterBuilder(User).apply_filters(select(User), {"$or": "x"})


def test_iso_datetime_accepted():
    FilterBuilder(User).apply_filters(select(User), {"created_at": {"$gte": "2026-01-01T00:00:00Z"}})


def test_openapi_parameters():
    params = {p["name"]: p for p in openapi_parameters(SPEC)}
    assert set(params) == {"filters", "sort", "fields", "populate", "search", "_q", "page", "pageSize", "pagination"}

    filters = params["filters"]
    assert (filters["style"], filters["explode"]) == ("deepObject", True)
    props = filters["schema"]["properties"]
    assert props["age"]["properties"]["$gte"] == {"type": "integer"}
    assert props["status"]["properties"]["$in"]["type"] == "string"
    assert props["bio"]["properties"]["$null"] == {"type": "boolean"}
    assert "organization.slug" in props
    assert filters["schema"]["additionalProperties"] is False

    assert "age:desc" in params["sort"]["schema"]["items"]["enum"]
    assert params["pageSize"]["schema"]["maximum"] == 100
    assert params["search"]["schema"]["maxLength"] == 100

    bare = {p["name"] for p in openapi_parameters(QuerySpec(Organization))}
    assert bare == {"page", "pageSize", "pagination"}
