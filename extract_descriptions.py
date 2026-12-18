"""Build the description index independently of the web application."""

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable

from service.vector_store import DEFAULT_DB, build_index

FIELDS = ("id", "area", "rooms", "floor", "total_floors", "price", "description")
MISSING = {"", "none", "null", "nan", "n/a", "—", "-"}


def _number(value: str | None, integer: bool) -> int | float | None:
    try:
        number = float((value or "").replace(",", "."))
    except ValueError:
        return None
    if not math.isfinite(number) or (integer and not number.is_integer()):
        return None
    return int(number) if integer else number


def extract_descriptions(rows: Iterable[dict]) -> Iterable[dict]:
    """Keep the first usable listing for each ID and normalized description."""
    identifiers, descriptions = set(), set()
    for row in rows:
        identifier = (row["id"] or "").strip()
        description = " ".join((row["description"] or "").split())
        key = description.casefold().replace("ё", "е")
        if identifier.casefold() in MISSING or key in MISSING:
            continue
        if identifier in identifiers or key in descriptions:
            continue
        identifiers.add(identifier)
        descriptions.add(key)
        values = {name: _number(row[name], name != "area") for name in FIELDS[1:-1]}
        yield {"id": identifier, **values, "description": description}


def index_csv(source: Path, destination: Path) -> int:
    if source.resolve() == destination.resolve():
        raise ValueError("Укажите для базы путь, отличный от исходного CSV.")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        missing = set(FIELDS).difference(rows.fieldnames or ())
        if missing:
            raise ValueError("Нет обязательных полей " + ", ".join(sorted(missing)))
        return build_index(extract_descriptions(rows), destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать векторный индекс описаний квартир.")
    parser.add_argument("--input", type=Path, default=Path("features/listings.csv"))
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    try:
        count = index_csv(args.input, args.db)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f"Проиндексировано объявлений — {count}. База {args.db}")


if __name__ == "__main__":
    main()
