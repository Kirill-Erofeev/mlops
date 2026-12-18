"""Prepare Moscow secondary-market data from Moscow Housing Price Dataset v1 (MIT).

Source: https://www.kaggle.com/datasets/egorkainov/moscow-housing-price-dataset
The source reports November 2023 as the collection month.
"""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import requests
from openpyxl import Workbook

URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "egorkainov/moscow-housing-price-dataset?datasetVersionNumber=1"
)
CSV_SHA256 = "bebe5887b23ce255bf69536fd1dc0d5f38e6d7588984c4d281c6ae6756da64ed"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "moscow.xlsx"
HEADER = ("id", "area", "rooms", "floor", "total_floors", "price")
MIN_AREA_PER_ROOM = 6


def read_source(archive: Path | None) -> str:
    """Verify the uncompressed CSV so that changes to ZIP metadata are harmless."""
    if archive is None:
        with requests.get(URL, timeout=(10, 30)) as response:
            response.raise_for_status()
            source = io.BytesIO(response.content)
    else:
        source = archive
    with ZipFile(source) as bundle:
        if bundle.getinfo("data.csv").file_size != 2_213_857:
            raise ValueError("Размер data.csv отличается от версии 1")
        data = bundle.read("data.csv")
    if hashlib.sha256(data).hexdigest() != CSV_SHA256:
        raise ValueError("Контрольная сумма data.csv отличается от версии 1")
    return data.decode("utf-8-sig")


def integer(value: str) -> int:
    """Accept the source's decimal notation for whole numbers without rounding."""
    number = float(value)
    if not number.is_integer():
        raise ValueError("Вместо целого числа в источнике получено дробное")
    return int(number)


def prepare_rows(text: str) -> list[tuple]:
    """Use one-based CSV record numbers, including the header, as stable IDs."""
    rows = []
    seen = set()
    reader = csv.DictReader(io.StringIO(text))
    for row_id, item in enumerate(reader, start=2):
        if item["Region"] != "Moscow" or item["Apartment type"] != "Secondary":
            continue
        area = float(item["Area"])
        rooms = integer(item["Number of rooms"])
        floor = integer(item["Floor"])
        total = integer(item["Number of floors"])
        price = integer(item["Price"])
        if rooms < 1 or price <= 0 or not 1 <= floor <= total:
            continue
        # A heuristic for implausible room counts, such as six rooms in 20 m².
        if area < MIN_AREA_PER_ROOM * rooms:
            continue
        # Equal features alone do not identify an apartment. Keep distinct prices.
        values = (area, rooms, floor, total, price)
        if values not in seen:
            seen.add(values)
            rows.append((row_id, *values))
    return rows


def save_workbook(rows: list[tuple], output: Path) -> None:
    """Replace the target only after a complete workbook is available."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "moscow"
    sheet.append(HEADER)
    for row in rows:
        sheet.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as file:
        temporary = Path(file.name)
    try:
        workbook.save(temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Собрать XLSX с квартирами вторичного рынка Москвы"
    )
    parser.add_argument("--archive", type=Path, help="Локальный ZIP с Kaggle версии 1")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Путь для записи XLSX")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".xlsx":
        parser.error("Расширение выходного файла должно быть .xlsx")
    try:
        text = read_source(args.archive)
    except (requests.RequestException, BadZipFile, KeyError, OSError, ValueError):
        parser.error(
            "Не удалось получить или проверить data.csv. Укажите ZIP версии 1 через --archive."
        )
    rows = prepare_rows(text)
    if len(rows) != 8_925:
        parser.error("Для версии 1 после очистки ожидается 8 925 записей")
    save_workbook(rows, args.output)
    groups = {row[1:5] for row in rows}
    print(f"Готово. Записей {len(rows)}, уникальных сочетаний признаков {len(groups)}")


if __name__ == "__main__":
    main()
