"""Grounded apartment search, with explicit opt-in to a cloud Haystack pipeline."""

import os
import re
from pathlib import Path

import requests

from service.vector_store import (
    DEFAULT_DB,
    IndexUnavailable,
    matching_excerpt,
    relevant_fragments,
    search,
)

PROVIDERS = {
    "blockrun": ("https://blockrun.ai/api/v1/chat/completions", "nvidia/nemotron-3.5-lightning"),
}
PROMPT = """
Ответь на русском языке на вопрос о квартирах в Москве в 2–4 предложениях.
Пользуйся только приведёнными фактами. После каждого утверждения укажи номер
объявления в квадратных скобках. Если нужного свойства нет в данных, прямо скажи,
что оно не указано. Многоточие обозначает пропуск, не связывай слова через него.
Учитывай отрицания и не додумывай расстояния. Не упоминай контакты или адреса.
Вопрос (после удаления лишних данных) — {{ question }}
{% for item in documents %}
[{{ loop.index }}] {{ item }}
{% endfor %}
Отвечай только по-русски. Пример ссылки на первое объявление — [1].
"""

# Only literal housing terms can leave the machine. Names, links, IDs, free-form
# sentences and phone numbers are never copied into the cloud prompt.
HOUSING_WORDS = frozenset(
    """
    квартиры квартира квартир квартиру комнат комната комнаты комнатами комнатах
    однокомнатная двухкомнатная трехкомнатная студия студии студию евродвушка
    изолированные изолированная отдельная смежные просторная большая светлая
    окна окном окон двор дворе двором улицу вид видом тихий тихая зеленый
    кухня кухни кухней кухне гостиная спальня гардеробная кладовая
    балкон балконом балкона балконов балконе балконы лоджия лоджией лоджии терраса террасой выход
    ванная душ санузел санузлом санузла раздельный совмещенный
    ремонтом ремонт ремонта отделка отделкой отделки мебели мебель мебелью евроремонт евроремонтом
    требуется требует нуждается полностью частично свежим качественным дизайнерским косметическим
    техникой техника техники кондиционер кондиционером холодильник стиральная машина
    дизайнерский косметический капитальный евро новый хорошее состояние
    потолки потолков высокие высота площадь площадью общая жилая
    подземная парковка парковкой парковки паркинг паркинга паркингом
    лифт лифтом лифта лифты пассажирский грузовой консьерж охрана охраной
    закрытая территория детская площадка школы школа школой сад садик детский
    поликлиника магазины магазин центр метро станции станция остановка мцд мцк
    расстояние далеко близко рядом близости пешком ходьбы транспортом транспорте
    парк парком парка сквер лес лесом леса река рекой набережная набережной
    цена стоимость стоит дешевле дороже рублей этаж этаже этажа этажей
    бассейн бассейна бассейном спортзал спортзалом фитнес площадки стадион
    последний первый дом доме дома кирпичный панельный монолитный новостройка
    минут минуты минуте минутах мин метров метрах метра км транспорт авто машине
""".split()
)
CONNECTORS = frozenset(
    """
    а и или есть нет не без с со в во на для до от у из по за под через рядом
    где как какая какие каких какой сколько ли только можно примерно более менее
    двух три два один одна несколько десять пять
""".split()
)
UNITS = frozenset(
    "минут минуты минуте минутах мин метров метрах метра км этаж этаже этажа этажей "
    "комнат комнаты балкон балкона балконов".split()
)


class ChatError(Exception):
    """A message that can be shown to the user without exposing internal details."""

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def _safe_excerpt(text: str, limit: int) -> str:
    tokens = re.findall(r"[а-я]+|\d+|[^\s]", text.casefold().replace("ё", "е"))
    safe = []
    for index, token in enumerate(tokens):
        if token in HOUSING_WORDS or token in CONNECTORS:
            safe.append(token)
        elif (
            token.isdecimal()
            and len(token) <= 3
            and index + 1 < len(tokens)
            and tokens[index + 1] in UNITS
        ):
            safe.append(token)
        elif safe and safe[-1] != "…":
            safe.append("…")
        if len(safe) >= limit:
            break
    if HOUSING_WORDS.isdisjoint(safe):
        return ""
    return " ".join(safe).strip(" …")


def _context(document: dict, question: str) -> str:
    fields = {
        "price": "цена в рублях",
        "area": "площадь в м²",
        "rooms": "комнат",
        "floor": "этаж",
        "total_floors": "этажей в доме",
    }
    facts = [
        f"{label} {document[key]}"
        for key, label in fields.items()
        if isinstance(document[key], (float, int))
    ]
    fragments = relevant_fragments(question, document["description"])
    filtered = dict.fromkeys(_safe_excerpt(fragment, 30) for fragment in fragments)
    facts.extend(text for text in filtered if text)
    return ", ".join(facts)


def _generate(prompt: str, provider: str) -> str:
    endpoint, model = PROVIDERS[provider]
    timeout = min(60.0, max(1.0, float(os.getenv("RAG_TIMEOUT", "15"))))
    # Do not let requests attach credentials from a local netrc file.
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            endpoint,
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer only in Russian, in Cyrillic. Cite sources using [1], [2] or [3].",
                    },
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 1000,
                "temperature": 0.1,
            },
            timeout=(3, timeout),
            allow_redirects=False,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Пустой ответ модели.")
    return content.strip()


def _cloud_answer(provider: str, question: str, documents: list[dict]) -> str:
    # The offline path does not need to import Haystack or load its integrations.
    os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"
    from haystack import Pipeline, component
    from haystack.components.builders import PromptBuilder

    @component
    class CloudGenerator:
        @component.output_types(answer=str)
        def run(self, prompt: str) -> dict:
            return {"answer": _generate(prompt, provider)}

    pipeline = Pipeline()
    pipeline.add_component("prompt", PromptBuilder(template=PROMPT, required_variables="*"))
    pipeline.add_component("generator", CloudGenerator())
    pipeline.connect("prompt.prompt", "generator.prompt")
    data = {"question": question, "documents": [_context(doc, question) for doc in documents]}
    answer = pipeline.run({"prompt": data})["generator"]["answer"]
    if len(re.findall("[а-яё]", answer, re.I)) <= len(re.findall("[a-z]", answer, re.I)):
        raise ValueError("Нужен ответ на русском языке.")
    references = re.findall(r"\[(\d+)\]", answer)
    if not references or any(not 1 <= int(i) <= len(documents) for i in references):
        raise ValueError("Модель сослалась на неизвестное объявление.")
    return answer


def ask(question: str, db_path: Path | str = DEFAULT_DB, top_k: int = 3, *, provider=None) -> dict:
    """Return original local listings alongside the model answer or search status."""
    if not isinstance(question, str) or not question.strip():
        raise ChatError("Введите вопрос о квартире.")
    if len(question) > 1000:
        raise ChatError("Сократите вопрос до 1000 символов.")
    try:
        documents = search(question, db_path, top_k)
    except IndexUnavailable:
        raise ChatError(
            "Индекс описаний недоступен. Запустите python extract_descriptions.py.", 503
        ) from None

    result = {"mode": "search", "documents": documents}
    if not documents:
        return {**result, "answer": "В описаниях нет сведений по этому запросу."}
    if provider is None:
        provider = os.getenv("RAG_PROVIDER", "offline").strip().lower()
    criteria = _safe_excerpt(question, 80)
    if provider not in PROVIDERS:
        status = "Облачная модель отключена."
    elif not criteria:
        status = "Вопрос не передан в облако после фильтрации данных."
    else:
        try:
            answer = _cloud_answer(provider, criteria, documents)
            return {"mode": "cloud", "answer": answer, "documents": documents}
        except Exception:
            # Haystack wraps network and provider exceptions. Never echo their payloads.
            status = "Облачная модель недоступна."
    excerpts = [
        f"[{index}] {matching_excerpt(question, doc['description'])}"
        for index, doc in enumerate(documents, 1)
    ]
    answer = f"{status} Локальный поиск нашёл фрагменты описаний.\n" + "\n".join(excerpts)
    return {**result, "answer": answer}
