"""Explicit input contracts for catalogue snapshots and interaction logs."""

import csv
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Item:
    item_id: str
    title: str
    description: str


@dataclass(frozen=True)
class Interaction:
    user_id: str
    item_id: str
    timestamp: datetime


def parse_timestamp(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError("timestamps must include an explicit UTC offset")
    return timestamp.astimezone(UTC)


def read_rows(path: Path, expected: set[str], max_rows: int) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(expected)
            or set(reader.fieldnames) != expected
        ):
            raise ValueError(f"{path.name} needs these CSV columns: {', '.join(sorted(expected))}")

        rows = []
        for number, row in enumerate(reader, start=1):
            if number > max_rows:
                raise ValueError(f"{path.name} exceeds {max_rows:,} data rows")
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError(
                    f"{path.name} contains an incomplete data row at line {number + 1}"
                )
            rows.append({key: value.strip() for key, value in row.items()})
        return rows


def load_catalog(path: Path) -> dict[str, Item]:
    items = {}
    for row in read_rows(path, {"item_id", "title", "description"}, 10_000):
        item = Item(**row)
        if len(item.item_id) > 128 or len(item.title) > 256 or len(item.description) > 4_096:
            raise ValueError("catalog item exceeds the field size limits")
        if item.item_id in items:
            raise ValueError(f"duplicate item ID: {item.item_id}")
        items[item.item_id] = item
    if not items:
        raise ValueError("catalog must contain at least one item")
    return items


def load_interactions(path: Path, catalog: dict[str, Item]) -> list[Interaction]:
    interactions = []
    for row in read_rows(path, {"user_id", "item_id", "timestamp"}, 100_000):
        user_id, item_id = row["user_id"], row["item_id"]
        if len(user_id) > 128:
            raise ValueError("interaction user ID exceeds 128 characters")
        if item_id not in catalog:
            raise ValueError(f"interaction references unknown item: {item_id}")
        interactions.append(Interaction(user_id, item_id, parse_timestamp(row["timestamp"])))
    return interactions
