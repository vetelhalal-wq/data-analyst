"""Unit tests for the data-analyst tools' logic (no network, no model)."""

import json
from pathlib import Path

import pytest

import main
from main import (
    Aggregation,
    Dataset,
    FilterCondition,
    _parse_delimited,
    _parse_json,
    describe_columns,
    filter_rows,
    group_by_aggregate,
    load_dataset,
)

ROWS = [
    {"city": "Paris", "country": "FR", "revenue": 100, "units": 3, "discount": None},
    {"city": "Paris", "country": "FR", "revenue": 50, "units": 2, "discount": 5},
    {"city": "Lyon", "country": "FR", "revenue": 200, "units": 5, "discount": 10},
    {"city": "Berlin", "country": "DE", "revenue": 150, "units": 4, "discount": None},
]


@pytest.fixture(autouse=True)
def dataset():
    main._DATASETS["local"] = Dataset("https://example.com/sales.csv", [dict(r) for r in ROWS], list(ROWS[0]))
    yield
    main._DATASETS.clear()


def test_parse_delimited_comma_and_semicolon():
    rows = _parse_delimited("a,b\n1,x\n,y\n", "f.csv")
    assert rows == [{"a": 1, "b": "x"}, {"a": None, "b": "y"}]
    rows = _parse_delimited("a;b\n1;x\n", "f.csv")
    assert rows == [{"a": 1, "b": "x"}]


def test_parse_delimited_tsv_by_extension():
    rows = _parse_delimited("a\tb\n1\tx\n", "f.tsv")
    assert rows == [{"a": 1, "b": "x"}]


def test_parse_json_list_of_objects():
    rows = _parse_json(json.dumps([{"a": 1}, {"a": 2, "b": "z"}]))
    assert rows == [{"a": 1, "b": None}, {"a": 2, "b": "z"}]


def test_parse_json_rejects_non_tabular():
    with pytest.raises(Exception, match="tabular"):
        _parse_json(json.dumps({"a": 1}))


def test_load_dataset_rejects_non_http():
    with pytest.raises(Exception, match="http"):
        load_dataset(url="file:///etc/passwd")


def test_describe_columns_all():
    result = describe_columns()
    assert result["row_count"] == 4
    by_name = {c["column"]: c for c in result["columns"]}
    assert by_name["revenue"]["type"] == "integer"
    assert by_name["revenue"]["min"] == 50
    assert by_name["revenue"]["max"] == 200
    assert by_name["revenue"]["mean"] == 125
    assert by_name["revenue"]["median"] == 125
    assert by_name["city"]["distinct"] == 3
    assert by_name["discount"]["nulls"] == 2


def test_describe_single_column_unknown():
    with pytest.raises(Exception, match="No column"):
        describe_columns(column="nope")


def test_filter_rows_numeric_and_contains():
    result = filter_rows(conditions=[FilterCondition(column="revenue", operator="gte", value=100)])
    assert result["matching_rows"] == 3
    result = filter_rows(conditions=[FilterCondition(column="city", operator="contains", value="ari")])
    assert result["matching_rows"] == 2
    result = filter_rows(conditions=[FilterCondition(column="discount", operator="is_null", value=None)])
    assert result["matching_rows"] == 2


def test_filter_rows_unknown_column():
    with pytest.raises(Exception, match="No column"):
        filter_rows(conditions=[FilterCondition(column="nope", operator="eq", value=1)])


def test_group_by_sum_mean_count():
    result = group_by_aggregate(
        group_by=["city"],
        aggregations=[
            Aggregation(column="revenue", function="sum"),
            Aggregation(column="revenue", function="mean"),
            Aggregation(function="count"),
        ],
    )
    assert result["group_count"] == 3
    by_city = {g["city"]: g for g in result["groups"]}
    assert by_city["Paris"]["sum_revenue"] == 150
    assert by_city["Paris"]["mean_revenue"] == 75
    assert by_city["Paris"]["count"] == 2
    assert by_city["Berlin"]["sum_revenue"] == 150
    assert result["rows_in"] == 4


def test_group_by_order_and_filters():
    result = group_by_aggregate(
        group_by=["country"],
        aggregations=[Aggregation(column="revenue", function="sum")],
        filters=[FilterCondition(column="revenue", operator="gt", value=60)],
        order_by="value_desc",
    )
    assert result["rows_in"] == 3
    assert result["groups"][0]["country"] == "FR"
    assert result["groups"][0]["sum_revenue"] == 300


def test_group_by_nunique_and_group_order():
    result = group_by_aggregate(
        group_by=["country"],
        aggregations=[Aggregation(column="city", function="nunique")],
        order_by="group",
    )
    assert result["groups"][0]["country"] == "DE"
    assert result["groups"][0]["nunique_city"] == 1


def test_group_by_non_numeric_sum_raises():
    with pytest.raises(Exception, match="non-numeric"):
        group_by_aggregate(
            group_by=["country"], aggregations=[Aggregation(column="city", function="sum")]
        )
