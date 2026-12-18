"""Build independent training and retrieval datasets from the restored workbooks."""

import argparse
import csv
import re
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

from service.predict import validate

COLUMNS = ("id", "area", "rooms", "floor", "total_floors", "price")
HEADERS = {
    "href": "sNO6x href",
    "rooms": "s6KKu",
    "area": "s6KKu 2",
    "floor": "s6KKu 3",
    "price": "s5oAg",
    "description": "s7NDB",
    "location": "sS4xs",
}


def rows(path):
    with closing(load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
        records = book.active.values
        headers = next(records)
        if path.name.startswith("domclick") and set(HEADERS.values()).difference(headers):
            raise ValueError(f"{path.name} — изменились заголовки таблицы")
        for record in records:
            yield dict(zip(headers, record))


def clean_text(value):
    """Drop contact-bearing fragments before local indexing."""
    text = " ".join(str(value or "").replace("\\n", " ").split())
    text = re.sub(r"(?:https?://|www\.)\S+|\S*@\S+|(?:\+?\d[\s().-]*){7,}", " ", text)
    return " ".join(text.split())


def parse_offer(row):
    fields = {k: str(row[v] or "") for k, v in HEADERS.items()}
    if not re.search(r"\bмосква\b", fields["location"], re.I):
        return None
    key = re.search(r"/card/[a-z_]+__(\d+)", fields["href"])
    rooms = re.search(r"(\d+)\s*-\s*комн", fields["rooms"], re.I)
    area = re.search(r"(\d+(?:[.,]\d+)?)\s*м", fields["area"])
    floor = re.search(r"(\d+)\s*/\s*(\d+)", fields["floor"])
    price = re.sub(r"\D", "", fields["price"])
    if not (key and area and floor and price and int(price) > 0):
        return None
    if not rooms and "студи" not in fields["rooms"].lower():
        return None
    try:
        values = validate(
            {
                "area": area[1].replace(",", "."),
                "rooms": rooms[1] if rooms else 0,
                "floor": floor[1],
                "total_floors": floor[2],
            }
        )
    except ValueError:
        return None
    return {
        "id": key[1],
        **values,
        "price": int(price),
        "description": clean_text(fields["description"]),
    }


def merge_offers(records):
    """Prefer a row with a longer available description when IDs repeat."""
    unique = {}
    seen = invalid = 0
    for row in records:
        seen += 1
        item = parse_offer(row)
        if item is None:
            invalid += 1
            continue
        old = unique.get(item["id"])
        if old is None or len(item["description"]) > len(old["description"]):
            unique[item["id"]] = item
    return list(unique.values()), seen, invalid


def save(path, columns, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description="Подготовка выборок для модели и поиска")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("features"))
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    source = args.data / "moscow.xlsx"
    if source.is_file():
        training = []
        for row in rows(source):
            if not row.get("price") or row["price"] <= 0:
                raise ValueError("Цена должна быть положительной")
            training.append({"id": row["id"], **validate(row), "price": row["price"]})
        save(args.output / "train.csv", COLUMNS, training)
        print(f"Обучение. Подготовлено {len(training)} строк.")
    elif args.train_only:
        parser.error("Нужен data/moscow.xlsx. Запустите python fetch_moscow.py.")
    if not args.train_only:
        books = sorted(args.data.glob("domclick*.xlsx"))
        if not books:
            parser.error("Восстановите XLSX Домклик через dvc pull или укажите --train-only.")
        offers, seen, invalid = merge_offers(row for path in books for row in rows(path))
        filled = sum(bool(o["description"]) for o in offers)
        save(args.output / "listings.csv", (*COLUMNS, "description"), offers)
        print(
            f"Домклик. Всего {seen}, отброшено {invalid}, повторов {seen - invalid - len(offers)}, "
            f"уникальных {len(offers)}, с описанием {filled}."
        )


if __name__ == "__main__":
    main()
