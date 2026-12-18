"""Use tiny token fixtures and a mocked HTTP client; no external service is needed."""

import json

import pytest
import requests

from extract_descriptions import extract_descriptions, index_csv
from service.app import create_app
from service.llm_chat import ChatError, ask
from service.vector_store import build_index, search


@pytest.fixture(autouse=True)
def isolate_http(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.delenv("RAG_PROVIDER", raising=False)
    monkeypatch.delenv("RAG_TIMEOUT", raising=False)
    monkeypatch.setattr(requests.Session, "request", deny)


@pytest.fixture
def index(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text(
        "id,area,rooms,floor,total_floors,price,description\n"
        "001,42.5,2,4,9,123,метро 5 минут пешком source_marker\n"
        "002,,,,,,балконом\n"
        "003,,,,,,  МЕТРО  5 минут пешком source_marker \n"
        "002,,,,,,метро\n"
        "004,,,,,,NaN\n"
        ",,,,,,парк\n",
        encoding="utf-8-sig",
    )
    db = tmp_path / "index.db"
    assert index_csv(source, db) == 2
    return db


def test_rebuild_keeps_link_and_prevents_duplicates(index):
    before = search("метро", index)
    assert len(before) == 1
    assert {key: value for key, value in before[0].items() if key != "score"} == {
        "id": "001",
        "price": 123,
        "area": 42.5,
        "rooms": 2,
        "floor": 4,
        "total_floors": 9,
        "description": "метро 5 минут пешком source_marker",
    }
    assert 0 < before[0]["score"] <= 1
    assert index_csv(index.with_name("input.csv"), index) == 2
    assert search("метро", index) == before
    assert len(search("метро балкон", index, top_k=1)) == 1
    assert len(search("метро балкон", index, top_k=2)) == 2


def test_failed_rebuild_keeps_old_index(index):
    with pytest.raises(ValueError, match="Нет непустых"):
        build_index(extract_descriptions([]), index)
    assert search("метро", index)[0]["id"] == "001"
    source = index.with_name("input.csv")
    with pytest.raises(ValueError, match="CSV"):
        index_csv(source, source)


def test_missing_or_empty_index_is_not_created_by_chat(tmp_path):
    db = tmp_path / "missing.db"
    with pytest.raises(ChatError, match="extract_descriptions"):
        ask("метро", db)
    assert not db.exists()
    db.touch()
    with pytest.raises(ChatError, match="Индекс"):
        ask("метро", db)
    assert db.stat().st_size == 0


def test_search_uses_inflection_and_reports_absence(index, monkeypatch):
    result = ask("Есть ли балкон?", index)
    assert result["mode"] == "search"
    assert "отключена" in result["answer"]
    assert result["documents"][0]["id"] == "002"
    assert result["documents"][0]["area"] is None
    json.dumps(result, allow_nan=False)

    monkeypatch.setenv("RAG_PROVIDER", "blockrun")
    missing = ask("Есть ли бассейн?", index)
    assert not missing["documents"]
    assert "нет сведений" in missing["answer"]
    with pytest.raises(ChatError, match="Введите"):
        ask(" ", index)


def test_haystack_cloud_prompt_excludes_free_text_and_ids(index, monkeypatch):
    calls = []

    def post(session, url, **kwargs):
        calls.append((url, kwargs))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {"choices": [{"message": {"content": "До метро 5 минут пешком [1]."}}]}
        ).encode()
        return response

    monkeypatch.setenv("RAG_PROVIDER", "blockrun")
    monkeypatch.setattr(requests.Session, "post", post)
    result = ask("Сколько минут до метро? private_marker@example.invalid", index)
    assert result["mode"] == "cloud"
    assert result["answer"] == "До метро 5 минут пешком [1]."
    assert result["documents"][0]["id"] == "001"
    ((url, kwargs),) = calls
    assert url == "https://blockrun.ai/api/v1/chat/completions"
    assert kwargs["timeout"] == (3, 15)
    assert not kwargs["allow_redirects"]
    prompt = kwargs["json"]["messages"][-1]["content"]
    assert "метро 5 минут пешком" in prompt
    assert "сколько минут до метро" in prompt
    assert "001" not in prompt and "private" not in prompt and "example" not in prompt
    assert "source" not in prompt and "marker" not in prompt


def test_timeout_preserves_sources(index, monkeypatch):
    calls = []

    def timeout(session, url, **kwargs):
        calls.append(url)
        raise requests.Timeout("internal diagnostics")

    monkeypatch.setenv("RAG_PROVIDER", "blockrun")
    monkeypatch.setattr(requests.Session, "post", timeout)
    result = ask("метро", index)
    assert calls == ["https://blockrun.ai/api/v1/chat/completions"]
    assert result["mode"] == "search"
    assert "недоступна" in result["answer"]
    assert "internal" not in result["answer"]
    assert result["documents"][0]["id"] == "001"


def test_chat_api_requires_explicit_opt_in(index):
    app = create_app(
        {
            "TESTING": True,
            "API_TOKEN": "",
            "MODEL_NAME": "baseline_const",
            "RAG_PROVIDER": "blockrun",
            "LISTINGS_DB": index,
        }
    )
    client = app.test_client()
    assert "Подбор квартир" in client.get("/chat").text
    for data in (None, [], {}, {"question": " "}, {"question": "я" * 1001}):
        assert client.post("/api/chat", json=data).status_code == 400
    for cloud in (None, False, "true"):
        response = client.post("/api/chat", json={"question": "метро", "cloud": cloud})
        assert response.status_code == 200
        assert response.json["mode"] == "search"
        assert response.json["documents"][0]["id"] == "001"
    app.config["LISTINGS_DB"] = index.with_name("absent.db")
    response = client.post("/api/chat", json={"question": "метро"})
    assert response.status_code == 503
    assert "extract_descriptions" in response.json["error"]


@pytest.mark.parametrize("reply", ["Парк рядом [9].", "Парк рядом.", "The flat has a balcony [1]."])
def test_chat_api_handles_invalid_answers(index, monkeypatch, reply):
    def post(session, url, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    client = create_app(
        {
            "TESTING": True,
            "API_TOKEN": "fixture",
            "MODEL_NAME": "baseline_const",
            "RAG_PROVIDER": "blockrun",
            "LISTINGS_DB": index,
        }
    ).test_client()
    data = {"question": "метро", "cloud": True}
    assert client.post("/api/chat", json=data).status_code == 401
    result = client.post("/api/chat", headers={"Authorization": "Bearer fixture"}, json=data).json
    assert result["mode"] == "search"
    assert reply not in result["answer"]


def test_multiple_criteria_preserve_negation():
    from service.vector_store import relevant_fragments

    text = "Квартира без ремонта. " + "Хорошая планировка. " * 12 + "Есть балкон."
    snippets = relevant_fragments("с ремонтом и балконом", text)
    assert any("без ремонта" in fragment for fragment in snippets)
    assert any("балкон" in fragment for fragment in snippets)
