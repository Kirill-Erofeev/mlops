# Метр · оценка квартир в Москве

Учебное Flask-приложение для вторичного рынка Москвы. Оно принимает площадь, число комнат, этаж и этажность дома и выводит цену предложения в рублях. Базовый режим `baseline_const` всегда возвращает 10 млн ₽ и служит для проверки API.

Основа — [проект курса MLOps, ревизия e572e67](https://github.com/labintsev/mlops/tree/e572e67). Сохранены назначение формы, имена полей и контракт успешного ответа. Код и интерфейс реализованы заново. Для локального запуска авторизация по умолчанию отключена. При необходимости укажите `API_TOKEN` в локальном `.env`.

## Запуск в PowerShell

Нужны Git и Python 3.12. Выполняйте команды в корне проекта.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m service.app
```

Откройте [форму расчёта](http://127.0.0.1:5500/). По умолчанию загружается локальная модель, если обучение уже выполнено. При первом запуске доступен демонстрационный режим. Для получения прогноза по реальным данным следуйте [инструкции обучения](Семинар%2020.11.2026/README.md).

Пример для второго терминала при отключённой авторизации

```powershell
$body = @{ area = 62.5; rooms = 2; floor = 6; total_floors = 12 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:5500/api/numbers -Method Post -ContentType application/json -Body $body
```

`POST /api/numbers` возвращает `{"status":"success","data":10000000}` для базового режима. При ошибке ввода сервис возвращает HTTP 400. Если задан токен, нужен заголовок `Authorization: Bearer <токен>`.

## Проверки

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```

## Лабораторные работы

1. [Проектирование сервиса](Семинар%2006.11.2026/README.md) · [Дизайн-документ](design_doc.md)
2. [Данные и DVC](Семинар%2013.11.2026/README.md)
3. [Обучение и MLflow](Семинар%2020.11.2026/README.md)
4. [Мониторинг и GitHub Actions](Семинар%2027.11.2026/README.md)
