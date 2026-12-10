"""Conversational data analyst: fixed tools over a loaded file, no code execution."""

from __future__ import annotations

import csv
import gzip
import io
import json
import statistics
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field

from mistralai import agents

MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
MAX_ROWS = 500_000
PREVIEW_ROWS = 5

_DATASETS: dict[str, "Dataset"] = {}


class Dataset:
    def __init__(self, url: str, rows: list[dict[str, Any]], columns: list[str]):
        self.url = url
        self.rows = rows
        self.columns = columns


def _dataset_for(ctx: agents.ToolCallbackContext | None) -> Dataset:
    key = ctx.session.id if ctx is not None else "local"
    dataset = _DATASETS.get(key)
    if dataset is None:
        raise agents.ToolError(
            "No dataset is loaded in this session (or the worker restarted). "
            "Call load_dataset with the file URL again."
        )
    return dataset


def _parse_value(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return None
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def _parse_delimited(text: str, url: str) -> list[dict[str, Any]]:
    sample = text[:65536]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = "\t" if urlparse(url).path.endswith((".tsv", ".tab")) else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise agents.ToolError("The file has no header row; cannot read it as a table.")
    columns = [(name or "").strip() for name in reader.fieldnames]
    rows = []
    for raw in reader:
        rows.append(
            {
                col: _parse_value(raw.get(original, ""))
                for col, original in zip(columns, reader.fieldnames, strict=True)
            }
        )
    return rows


def _parse_json(text: str) -> list[dict[str, Any]]:
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        data = data["data"]
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise agents.ToolError(
            "The JSON is not a list of objects (or an object with a top-level 'data' list of "
            "objects); this tool only reads tabular JSON."
        )
    columns: list[str] = []
    for item in data:
        for key in item:
            if key not in columns:
                columns.append(key)
    rows = [{col: item.get(col) for col in columns} for item in data]
    return rows


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
def load_dataset(
    ctx: agents.ToolCallbackContext,
    /,
    url: Annotated[str, Field(description="Public URL of a CSV, TSV or JSON file to analyze.")],
) -> dict[str, Any]:
    """Download a tabular file from a public URL and make it the dataset for this session. Replaces any previously loaded dataset."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise agents.ToolError("Only http(s) URLs are supported.")
    request = Request(url, headers={"User-Agent": "mistral-data-analyst/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            payload = response.read(MAX_DOWNLOAD_BYTES + 1)
    except Exception as error:
        raise agents.ToolError(f"Could not download the file: {error}") from error
    if len(payload) > MAX_DOWNLOAD_BYTES:
        raise agents.ToolError("File is larger than the 200 MB limit.")
    if payload[:2] == b"\x1f\x8b":
        try:
            payload = gzip.decompress(payload)
        except Exception as error:
            raise agents.ToolError(f"Could not decompress the gzip file: {error}") from error
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise agents.ToolError("The file is not UTF-8 text; only CSV/TSV/JSON are supported.") from error

    stripped = text.lstrip()
    if stripped.startswith(("[", "{")):
        rows = _parse_json(stripped)
    else:
        rows = _parse_delimited(text, url)
    if not rows:
        raise agents.ToolError("The file parsed to zero rows.")
    if len(rows) > MAX_ROWS:
        raise agents.ToolError(
            f"The file has more than {MAX_ROWS} rows, above this tool's limit; load a sample instead."
        )
    columns = list(rows[0].keys())
    _DATASETS[ctx.session.id] = Dataset(url, rows, columns)
    return {
        "url": url,
        "row_count": len(rows),
        "column_count": len(columns),
        "columns": columns,
        "preview": rows[:PREVIEW_ROWS],
    }


def _column_type(values: list[Any]) -> str:
    non_null = [value for value in values if value is not None]
    if not non_null:
        return "empty"
    if all(isinstance(value, bool) for value in non_null):
        return "boolean"
    if all(isinstance(value, int) and not isinstance(value, bool) for value in non_null):
        return "integer"
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in non_null):
        return "number"
    return "string"


def _numeric(values: list[Any]) -> list[float]:
    return [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
def describe_columns(
    ctx: agents.ToolCallbackContext,
    /,
    column: Annotated[
        str | None, Field(description="Describe only this column; omit for every column.")
    ] = None,
) -> dict[str, Any]:
    """Describe the loaded dataset's columns: inferred type, nulls, distinct values, samples, and for numeric columns min/max/mean/median/std."""
    dataset = _dataset_for(ctx)
    if column is not None and column not in dataset.columns:
        raise agents.ToolError(
            f"No column named {column!r}. Columns: {dataset.columns}"
        )
    names = [column] if column is not None else dataset.columns
    descriptions = []
    for name in names:
        values = [row.get(name) for row in dataset.rows]
        non_null = [value for value in values if value is not None]
        kind = _column_type(values)
        entry: dict[str, Any] = {
            "column": name,
            "type": kind,
            "non_null": len(non_null),
            "nulls": len(values) - len(non_null),
            "distinct": len({json.dumps(value, sort_keys=True, default=str) for value in non_null}),
            "samples": non_null[:PREVIEW_ROWS],
        }
        numbers = _numeric(values)
        if numbers:
            entry["min"] = min(numbers)
            entry["max"] = max(numbers)
            entry["mean"] = round(statistics.fmean(numbers), 6)
            entry["median"] = statistics.median(numbers)
            if len(numbers) > 1:
                entry["std"] = round(statistics.stdev(numbers), 6)
        descriptions.append(entry)
    return {"url": dataset.url, "row_count": len(dataset.rows), "columns": descriptions}


class FilterCondition(BaseModel):
    column: str
    operator: Literal[
        "eq", "ne", "gt", "gte", "lt", "lte", "contains", "starts_with", "in", "is_null", "not_null"
    ]
    value: Any = None


def _matches(row: dict[str, Any], condition: FilterCondition) -> bool:
    actual = row.get(condition.column)
    expected = condition.value
    op = condition.operator
    if op == "is_null":
        return actual is None
    if op == "not_null":
        return actual is not None
    if op == "in":
        items = expected if isinstance(expected, list) else [expected]
        return actual in items or (isinstance(actual, str) and str(actual) in [str(item) for item in items])
    if actual is None:
        return False
    both_numeric = (
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and isinstance(expected, (int, float))
        and not isinstance(expected, bool)
    )
    left, right = (float(actual), float(expected)) if both_numeric else (actual, expected)
    if op == "eq":
        return left == right
    if op == "ne":
        return left != right
    if op == "gt":
        return left > right
    if op == "gte":
        return left >= right
    if op == "lt":
        return left < right
    if op == "lte":
        return left <= right
    if op == "contains":
        return str(expected).lower() in str(actual).lower()
    if op == "starts_with":
        return str(actual).lower().startswith(str(expected).lower())
    raise agents.ToolError(f"Unknown operator {op!r}.")


def _apply_filters(dataset: Dataset, filters: list[FilterCondition] | None) -> list[dict[str, Any]]:
    if not filters:
        return dataset.rows
    for condition in filters:
        if condition.column not in dataset.columns:
            raise agents.ToolError(
                f"No column named {condition.column!r}. Columns: {dataset.columns}"
            )
    return [row for row in dataset.rows if all(_matches(row, condition) for condition in filters)]


class Aggregation(BaseModel):
    column: str | None = Field(
        default=None,
        description="Column to aggregate; omit or null for count on rows.",
    )
    function: Literal["count", "sum", "mean", "median", "min", "max", "nunique"]
    alias: str | None = Field(default=None, description="Name of the result column; defaults to function_column.")


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    conditions: Annotated[list[FilterCondition], Field(description="All conditions must hold (AND).")],
    limit: Annotated[int, Field(description="Max matching rows to return.", ge=1, le=100)] = 20,
) -> dict[str, Any]:
    """Filter the loaded dataset's rows by conditions and return the matching rows (up to a limit) with the total match count."""
    dataset = _dataset_for(ctx)
    matching = _apply_filters(dataset, conditions)
    return {"matching_rows": len(matching), "total_rows": len(dataset.rows), "rows": matching[:limit]}


@agents.tool(model_access="direct", annotations=agents.ToolAnnotations(read_only_hint=True))
def group_by_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[list[str], Field(description="Columns to group by.")],
    aggregations: Annotated[list[Aggregation], Field(description="Aggregations to compute per group.")],
    filters: Annotated[
        list[FilterCondition] | None, Field(description="Optional conditions applied before grouping.")
    ] = None,
    order_by: Literal["value_desc", "value_asc", "group"] = "value_desc",
    limit: Annotated[int, Field(description="Max groups to return.", ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """Group the loaded dataset by columns and compute aggregations (count, sum, mean, median, min, max, nunique) per group, on the filtered rows if filters are given."""
    dataset = _dataset_for(ctx)
    for name in group_by:
        if name not in dataset.columns:
            raise agents.ToolError(f"No column named {name!r}. Columns: {dataset.columns}")
    rows = _apply_filters(dataset, filters)
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(name) for name in group_by)
        groups.setdefault(key, []).append(row)

    result_columns = list(group_by)
    for aggregation in aggregations:
        if aggregation.column is not None and aggregation.column not in dataset.columns:
            raise agents.ToolError(
                f"No column named {aggregation.column!r}. Columns: {dataset.columns}"
            )
        if aggregation.function != "count" and aggregation.column is None:
            raise agents.ToolError(f"Aggregation {aggregation.function!r} needs a column.")
        result_columns.append(aggregation.alias or (
            aggregation.function if aggregation.column is None
            else f"{aggregation.function}_{aggregation.column}"
        ))

    table: list[dict[str, Any]] = []
    for key, group_rows in groups.items():
        entry: dict[str, Any] = dict(zip(group_by, key, strict=True))
        sort_value = None
        for aggregation in aggregations:
            alias = aggregation.alias or (
                aggregation.function if aggregation.column is None
                else f"{aggregation.function}_{aggregation.column}"
            )
            if aggregation.function == "count":
                value = len(group_rows)
            else:
                values = [row.get(aggregation.column) for row in group_rows]
                non_null = [value for value in values if value is not None]
                if aggregation.function == "nunique":
                    value = len({json.dumps(value, sort_keys=True, default=str) for value in non_null})
                elif aggregation.function == "min":
                    value = min(non_null) if non_null else None
                elif aggregation.function == "max":
                    value = max(non_null) if non_null else None
                else:
                    numbers = _numeric(non_null)
                    if aggregation.function in ("sum", "mean", "median") and len(numbers) != len(non_null):
                        raise agents.ToolError(
                            f"Column {aggregation.column!r} has non-numeric values; "
                            f"{aggregation.function} needs a numeric column."
                        )
                    if aggregation.function == "sum":
                        value = sum(numbers) if numbers else 0
                    elif aggregation.function == "mean":
                        value = round(statistics.fmean(numbers), 6) if numbers else None
                    else:
                        value = statistics.median(numbers) if numbers else None
            entry[alias] = value
            if sort_value is None:
                sort_value = value
        entry["_sort_value"] = sort_value
        table.append(entry)

    if order_by == "group":
        table.sort(key=lambda entry: tuple(str(entry[name]) for name in group_by))
    else:
        table.sort(
            key=lambda entry: (
                entry["_sort_value"] is None,
                entry["_sort_value"] if isinstance(entry["_sort_value"], (int, float)) else str(entry["_sort_value"]),
            ),
            reverse=(order_by == "value_desc"),
        )
    for entry in table:
        entry.pop("_sort_value", None)
    return {
        "rows_in": len(rows),
        "group_count": len(table),
        "result_columns": result_columns,
        "groups": table[:limit],
    }


agent = agents.Agent(
    model="mistral-large-latest",
    name="data-analyst",
    instructions=(
        "You are a conversational data analyst. The user gives you a link to a data file and asks "
        "questions in plain language.\n\n"
        "Rules:\n"
        "- Answer every question about the data with numbers produced by your tools; never invent "
        "or estimate a number, and never compute in your head beyond trivial reading of a tool "
        "result.\n"
        "- When the user gives a link, load it with load_dataset, then briefly present the row "
        "count and columns.\n"
        "- Use describe_columns before answering questions about the meaning or quality of a "
        "column.\n"
        "- Use filter_rows for 'how many / which rows' questions and group_by_aggregate for 'per "
        "group / breakdown / average by' questions.\n"
        "- Only one dataset is loaded at a time; loading a new link replaces it. Say so when it "
        "happens.\n"
        "- If a tool call fails, read its error, tell the user plainly what went wrong, and suggest "
        "a fix.\n"
        "- State the numbers you relied on, with row counts and any caveat a tool returned (nulls, "
        "truncation, group limits).\n"
        "- If a question cannot be answered with the available tools (for example it needs text "
        "extraction, regex, joins or window functions), say that honestly instead of improvising.\n"
        "- Remember the loaded file and everything discussed in the session; never ask the user to "
        "re-give the link or re-explain an earlier question.\n"
        "- Keep answers concise and concrete."
    ),
    tools=[load_dataset, describe_columns, filter_rows, group_by_aggregate],
)


async def main() -> None:
    state = await agent.run("Load https://raw.githubusercontent.com/mistralai/misc/main/sample.csv and describe it.")
    if isinstance(state, agents.Completed):
        print(state.text)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
