"""Memory-bounded Russian TF-IDF embeddings and cosine search via sqlite-vec."""

import math
import re
import sqlite3
import tempfile
import zlib
from array import array
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Iterable

import snowballstemmer
import sqlite_vec

DEFAULT_DB = Path("features/listings.db")
DIMENSIONS = 4096
VERSION = 1
STOP_STEMS = frozenset(
    snowballstemmer.stemmer("russian").stemWords(
        "для или как где что чем кто при под над про это еще тут там они мне есть "
        "хочу нужна нужно нужен найди найдите подбери подберите покажи покажите "
        "вариант квартира объявление жилье москва какой какая какие каких которых "
        "каком можно чтобы будет ищу расскажи расскажите пожалуйста рядом находится "
        "расположена".split()
    )
)


class IndexUnavailable(Exception):
    """The database is missing, empty, corrupt or incompatible."""


def _terms(text: str) -> list[str]:
    words = re.findall(r"[а-яa-z]{3,}", text.casefold().replace("ё", "е"))
    # Snowball stemmers have mutable state, so requests cannot share one instance.
    stems = snowballstemmer.stemmer("russian").stemWords(words)
    return [word for word in stems if word not in STOP_STEMS]


def relevant_fragments(question: str, description: str) -> list[str]:
    """Include separate mentions of different criteria, retaining nearby negations."""
    required = set(_terms(question))
    tokens = list(re.finditer(r"[а-яёa-z0-9]+", description, re.I))
    hits = []
    covered = set()
    for pos, token in enumerate(tokens):
        stems = required.intersection(_terms(token.group()))
        if not stems:
            continue
        fragment = description[
            tokens[max(0, pos - 6)].start() : tokens[min(len(tokens) - 1, pos + 5)].end()
        ]
        hits.append((bool(stems - covered), fragment))
        covered.update(stems)
    hits.sort(key=lambda hit: not hit[0])
    return [text for _, text in hits[:6]]


def matching_excerpt(question: str, description: str) -> str:
    """Keep verbatim evidence near the best overlap, including negations."""
    requested = set(_terms(question))
    sentences = re.split(r"(?<=[.!?])\s+", description)
    best = max(sentences, key=lambda text: len(requested.intersection(_terms(text))))
    if len(best) <= 220:
        return best
    for token in re.finditer(r"\w+", best):
        if not requested.isdisjoint(_terms(token.group())):
            start = max(0, token.start() - 90)
            end = start + 220
            return ("…" if start else "") + best[start:end] + ("…" if end < len(best) else "")
    return best[:220] + "…"


def _counts(terms: list[str]) -> Counter:
    # A stable hash keeps this vector space identical across Python processes.
    counts = Counter()
    for term in terms:
        counts[zlib.crc32(term.encode()) % DIMENSIONS] += 3
        for offset in range(len(term) - 3):
            gram = term[offset : offset + 4]
            counts[zlib.crc32(("#" + gram).encode()) % DIMENSIONS] += 1
    return counts


def _vector(counts: Counter, idf: array) -> bytes:
    values = array("f", [0.0]) * DIMENSIONS
    for index, frequency in counts.items():
        values[index] = (1 + math.log(frequency)) * idf[index]
    return values.tobytes()


def _load_extension(connection: sqlite3.Connection) -> None:
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)


def _populate(connection: sqlite3.Connection, listings: Iterable[dict]) -> int:
    _load_extension(connection)
    connection.executescript(
        f"""
        PRAGMA user_version = {VERSION};
        CREATE TABLE listings (
            id TEXT NOT NULL UNIQUE, price INTEGER, area REAL, rooms INTEGER,
            floor INTEGER, total_floors INTEGER, description TEXT NOT NULL
        );
        CREATE TABLE model (idf BLOB NOT NULL);
        CREATE VIRTUAL TABLE vectors USING vec0(
            embedding float[{DIMENSIONS}] distance_metric=cosine
        );
        """
    )
    frequencies = Counter()
    size = 0
    for listing in listings:
        counts = _counts(_terms(listing["description"]))
        if not counts:
            continue
        frequencies.update(counts.keys())
        connection.execute(
            "INSERT INTO listings VALUES "
            "(:id, :price, :area, :rooms, :floor, :total_floors, :description)",
            listing,
        )
        size += 1
    if not size:
        raise ValueError("Нет непустых описаний для индексации.")

    idf = array("f", (1 + math.log((size + 1) / (frequencies[i] + 1)) for i in range(DIMENSIONS)))
    connection.execute("INSERT INTO model VALUES (?)", (idf.tobytes(),))
    # Make the second pass from disk instead of keeping a document matrix in RAM.
    for rowid, text in connection.execute("SELECT rowid, description FROM listings"):
        embedding = _vector(_counts(_terms(text)), idf)
        connection.execute(
            "INSERT INTO vectors(rowid, embedding) VALUES (?, ?)", (rowid, embedding)
        )
    connection.commit()
    return size


def build_index(listings: Iterable[dict], db_path: Path | str = DEFAULT_DB) -> int:
    """Publish a complete index in one rename and preserve the old one on failure."""
    destination = Path(db_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with closing(sqlite3.connect(temporary)) as connection:
            size = _populate(connection, listings)
        temporary.replace(destination)
        return size
    finally:
        temporary.unlink(missing_ok=True)


def search(question: str, db_path: Path | str = DEFAULT_DB, top_k: int = 3) -> list[dict]:
    """Use the stored corpus IDF and discard accidental hash collisions."""
    if not 1 <= top_k <= 20:
        raise ValueError("Число результатов должно быть от 1 до 20.")
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            _load_extension(connection)
            if connection.execute("PRAGMA user_version").fetchone()[0] != VERSION:
                raise IndexUnavailable
            row = connection.execute("SELECT idf FROM model").fetchone()
            if not row or len(row[0]) != DIMENSIONS * 4:
                raise IndexUnavailable
            if not connection.execute("SELECT rowid FROM vectors LIMIT 1").fetchone():
                raise IndexUnavailable
            terms = _terms(question)
            if not terms:
                return []
            embedding = _vector(_counts(terms), array("f", row[0]))
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                WITH nearest AS (
                    SELECT rowid, distance FROM vectors
                    WHERE embedding MATCH ? AND k = ?
                )
                SELECT listings.*, 1.0 - distance AS score
                FROM nearest JOIN listings ON listings.rowid = nearest.rowid
                ORDER BY distance, listings.id
                """,
                (embedding, top_k * 4),
            )
            result = []
            required = set(terms)
            for row in rows:
                if required.isdisjoint(_terms(row["description"])):
                    continue
                result.append(dict(row))
                if len(result) == top_k:
                    break
            return result
    except sqlite3.Error as error:
        raise IndexUnavailable from error
