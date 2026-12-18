import math
from pathlib import Path

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)
LIMITS = {"area": (1, 2000), "rooms": (0, 30), "floor": (1, 200), "total_floors": (1, 200)}


def validate(payload):
    """Accept HTML numeric strings as well as JSON numbers, without integer truncation."""
    if not isinstance(payload, dict):
        raise ValueError("Ожидается объект JSON.")
    cleaned = {}
    for field, (low, high) in LIMITS.items():
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, (str, float, int)):
            raise ValueError(f"Заполните поле {field}.")
        try:
            number = float(value)
        except (ValueError, OverflowError):
            raise ValueError(f"Введите число в поле {field}.") from None
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"Поле {field} должно быть от {low} до {high}.")
        if field != "area" and not number.is_integer():
            raise ValueError(f"Для {field} нужно целое число.")
        cleaned[field] = number if field == "area" else int(number)
    if cleaned["floor"] > cleaned["total_floors"]:
        raise ValueError("Этаж квартиры выше этажности дома.")
    return cleaned


def build_features(area, rooms, floor, total_floors):
    """Encode studios with all room indicators off and pool 3+ rooms."""
    return [
        float(area),
        total_floors,
        int(rooms == 1),
        int(rooms == 2),
        int(rooms >= 3),
        int(floor == 1),
        int(floor == total_floors),
    ]


def baseline_const(rows):
    return [10_000_000 for _ in rows]


def get_predictor(name):
    if name == "baseline_const":
        return baseline_const
    if name == "trained":
        import joblib

        model_path = Path(__file__).resolve().parents[1] / "features" / "model.joblib"
        if not model_path.is_file():
            raise FileNotFoundError("Нет обученной модели. Запустите python train.py.")
        # The path is fixed to a local training output, never a request parameter.
        model = joblib.load(model_path)
        if model.n_features_in_ != len(FEATURES):
            raise ValueError("Схема признаков изменилась. Повторите обучение.")
        return model.predict
    raise ValueError(f"Неизвестная модель {name}")
