"""The web app reads an artifact's ETag cross-origin, so it can send it back as If-Match on a save.

A browser hides every response header a cross-origin answer does not expose, so without
Access-Control-Expose-Headers the editor never sees the version it read and cannot guard its
write. Every answer to the web app's origin, a 412 included, exposes ETag.
"""
from __future__ import annotations

from fastapi import HTTPException
from fastapi.testclient import TestClient

from ._routes import unmount

ORIGIN = "https://workspace.example.test"


def _client(monkeypatch):
    from mantle import main
    monkeypatch.setattr(main, "_CORS_ORIGINS", [ORIGIN])
    return main, TestClient(main.app, raise_server_exceptions=False)


def test_an_answer_to_the_web_app_exposes_etag(monkeypatch):
    _, c = _client(monkeypatch)
    r = c.get("/status", headers={"Origin": ORIGIN})
    exposed = [h.strip().lower() for h in r.headers.get("access-control-expose-headers", "").split(",")]
    assert "etag" in exposed


def test_a_stale_write_refusal_exposes_its_current_etag(monkeypatch):
    main, c = _client(monkeypatch)

    async def stale():
        raise HTTPException(412, detail="The artifact changed since that version.",
                            headers={"ETag": '"current"'})

    main.app.add_api_route("/__test_stale", stale, methods=["PATCH"])
    try:
        r = c.patch("/__test_stale", headers={"Origin": ORIGIN})
    finally:
        unmount(main.app, "/__test_stale")
    assert r.status_code == 412
    assert r.headers.get("etag") == '"current"'
    assert "etag" in r.headers.get("access-control-expose-headers", "").lower()
