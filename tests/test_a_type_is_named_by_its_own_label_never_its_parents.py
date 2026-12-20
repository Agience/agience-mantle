"""A type's label is its own: a child type that gives none is not called by its parent's name, so two types never
share one through inheritance. Every other field is inherited as before."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mantle.services import types_service


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_a_child_without_a_label_takes_its_parents_fields_but_not_its_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "types"
    _write(root / "application" / "json" / "type.json",
           {"content_type": "application/json", "version": 1, "ui": {"label": "JSON", "icon": "braces"}})
    _write(root / "application" / "vnd.example.plan+json" / "type.json",
           {"content_type": "application/vnd.example.plan+json", "version": 1, "inherits": ["application/json"]})
    _write(root / "application" / "vnd.example.note+json" / "type.json",
           {"content_type": "application/vnd.example.note+json", "version": 1, "inherits": ["application/json"],
            "ui": {"label": "Note"}})
    monkeypatch.setenv("AGIENCE_TYPES_PATHS", str(root))
    monkeypatch.setenv("AGIENCE_TYPES_DISABLE_BUILTIN", "1")

    plan = types_service.resolve_type_definition("application/vnd.example.plan+json")
    note = types_service.resolve_type_definition("application/vnd.example.note+json")

    assert plan.definition["ui"]["icon"] == "braces"
    assert "label" not in plan.definition["ui"]
    assert note.definition["ui"] == {"label": "Note", "icon": "braces"}
