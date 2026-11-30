"""Serving the built frontend, its security headers, and the OpenAPI file it is typed from."""

from pathlib import Path

from fastapi.testclient import TestClient

from learning_agent.api import FRONTEND_DIR
from learning_agent.api.app import create_app
from learning_agent.api.openapi import OPENAPI_FILE, openapi_json
from learning_agent.chat.answer import Answer


def _refused(question: str) -> Answer:
    return Answer("refused", "out_of_scope", "Không có.", [], [], [], 0.3, "v1", None)


def _client(static_dir: Path | None) -> TestClient:
    return TestClient(create_app(_refused, ping_db=lambda: True, static_dir=static_dir))


def test_the_built_page_is_served_next_to_the_api(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>demo</title>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    client = _client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200 and "<title>demo</title>" in page.text
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/api/health").json() == {"db": True}  # the API wins over the files
    assert client.post("/api/ask", json={"question": "q"}).json()["status"] == "refused"


def test_without_a_build_the_root_says_how_to_build(tmp_path: Path) -> None:
    for static_dir in (None, tmp_path / "missing"):
        response = _client(static_dir).get("/")
        assert response.status_code == 404
        assert "npm run build" in response.text


def test_every_response_forbids_foreign_scripts(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html>", encoding="utf-8")
    client = _client(tmp_path)
    for response in (client.get("/"), client.get("/api/health")):
        assert response.headers["content-security-policy"].startswith("default-src 'self'")
        assert response.headers["x-content-type-options"] == "nosniff"


def test_the_committed_openapi_file_matches_the_app() -> None:
    # Regenerate with `python -m learning_agent.api.openapi`, then `npm run gen:types`
    assert OPENAPI_FILE == FRONTEND_DIR / "openapi.json"
    assert OPENAPI_FILE.read_text(encoding="utf-8") == openapi_json()


def test_the_page_route_is_not_part_of_the_api_schema() -> None:
    assert '"/api/ask"' in openapi_json() and '"/"' not in openapi_json()
