"""Tests for the Strapi query-string parser."""

import pytest

from strapalchemy import InvalidQuery, parse_query_string


def test_filters_sort_pagination_search_shapes():
    q = parse_query_string(
        [
            ("filters[status][$eq]", "published"),
            ("filters[kind][$in]", "embed,native"),
            ("filters[$or][1][title][$containsi]", "b"),
            ("filters[$or][0][title][$containsi]", "a"),
            ("filters[category][slug][$eq]", "gizi"),
            ("sort", "sort_order:asc,created_at:desc"),
            ("pagination[page]", "2"),
            ("pagination[pageSize]", "50"),
            ("search", "a,b"),
            ("unrelated", "ignored"),
        ]
    )
    assert q["filters"] == {
        "status": {"$eq": "published"},
        # $in stays a string; the operator splits commas, like strapgorm
        "kind": {"$in": "embed,native"},
        "$or": [{"title": {"$containsi": "a"}}, {"title": {"$containsi": "b"}}],
        "category": {"slug": {"$eq": "gizi"}},
    }
    assert q["sort"] == ["sort_order:asc", "created_at:desc"]
    assert q["pagination"] == {"page": "2", "page_size": "50"}
    assert q["search"] == "a,b"  # search is never comma-split


def test_plain_pagination_and_q_alias():
    q = parse_query_string([("page", "3"), ("pageSize", "10"), ("_q", "gizi")])
    assert q["pagination"] == {"page": "3", "page_size": "10"}
    assert q["search"] == "gizi"


def test_bracketed_pagination_wins_over_plain():
    q = parse_query_string([("page", "1"), ("pagination[page]", "4")])
    assert q["pagination"] == {"page": "4"}


def test_indexed_lists_and_populate_wildcard():
    q = parse_query_string(
        [("sort[1]", "b:desc"), ("sort[0]", "a"), ("populate", "category,*"), ("fields", "id,title")]
    )
    assert q["sort"] == ["a", "b:desc"]
    assert q["populate"] == ["*"]
    assert q["fields"] == ["id", "title"]


def test_empty_query():
    assert parse_query_string([]) == {
        "filters": None,
        "sort": [],
        "fields": [],
        "populate": [],
        "search": None,
        "pagination": {},
    }


@pytest.mark.parametrize(
    "key",
    [
        "filters[]",
        "filters[a][",
        "filters[a]]",
        "filters",
        "filters[a][b][c][d][e][f]",  # depth 6 > 5
        "pagination[bogus]",
        "sort[x]",
        "search[0]",
    ],
)
def test_malformed_keys_rejected(key):
    with pytest.raises(InvalidQuery):
        parse_query_string([(key, "1")])


def test_param_limit():
    with pytest.raises(InvalidQuery):
        parse_query_string([("sort", "a")] * 201)


def test_search_length_limit():
    parse_query_string([("search", "x" * 100)])
    with pytest.raises(InvalidQuery):
        parse_query_string([("search", "x" * 101)])


def test_conflicting_and_duplicate_filters_rejected():
    with pytest.raises(InvalidQuery):
        parse_query_string([("filters[a]", "x"), ("filters[a][$eq]", "y")])
    with pytest.raises(InvalidQuery):
        parse_query_string([("filters[a][$eq]", "x"), ("filters[a][$eq]", "y")])
