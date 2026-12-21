"""Verification tests for Skill 01 (Calming the Body and Mind) restructuring."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]  # tests/ -> backend/
OUTPUT_DIR = BACKEND_DIR.parent / "output"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import auth as auth_module
from auth import create_access_token
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService
import server as server_module


@pytest.fixture
def skill1_data():
    with (OUTPUT_DIR / "content_skills.json").open("r", encoding="utf-8") as f:
        skills = json.load(f)
    return next(s for s in skills if s["skill_id"] == "skill_01")


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_skill1_db")
    store.is_available = False
    store._check_or_reconnect = lambda: False

    fake_user_store = SimpleNamespace(
        is_available=True,
        is_token_revoked=lambda token: False,
        find_by_id=lambda sid: {"student_id": sid, "role": "student"},
        ensure_student_id=lambda user: user,
    )
    monkeypatch.setattr(auth_module, "get_user_store", lambda: fake_user_store)
    monkeypatch.setattr(server_module, "learning_store", store)
    monkeypatch.setattr(server_module, "progress_service", ProgressService())
    monkeypatch.setattr(
        server_module,
        "_safety_gate",
        lambda: SimpleNamespace(check_message=lambda *a, **kw: (None, 200)),
    )

    token = create_access_token({
        "_id": "STU-S1-TEST",
        "student_id": "STU-S1-TEST",
        "username": "s1_student",
        "email": "s1@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_skill1_json_has_six_objectives_and_valid_required_items(skill1_data):
    assert len(skill1_data["objectives"]) == 6
    assert skill1_data.get("quiz", {}).get("item_id") == "quiz_01_final"

    grounding_count = 0
    for obj in skill1_data["objectives"]:
        assert "quiz" not in obj or obj["quiz"] is None
        req = obj.get("required_items", [])
        assert not any(str(r).startswith("quiz_01_") for r in req)
        for act in obj.get("activities", []):
            if act.get("category") == "grounding_practice":
                grounding_count += 1
                assert act.get("optional") is True
                assert act["item_id"] not in req

    assert grounding_count == 4
    obj1 = skill1_data["objectives"][0]
    assert "video_01_01" in obj1["required_items"]
    assert obj1["videos"][0]["url"] == "/Videos/calming-body-mind.mp4.mp4"


def test_skill1_progress_completes_without_quizzes_or_optional_grounding():
    service = ProgressService()
    progress_doc = {
        "skill_id": "skill_01",
        "completed_item_ids": [
            "content_01_01",
            "video_01_01",
            "activity_01_01_viva_bodymap",
            "reflection_01_01",
        ],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }
    summary = service.calculate([progress_doc])
    s1 = next(s for s in summary["skills"] if s["skill_id"] == "skill_01")
    obj1 = next(o for o in s1["objectives"] if o["objective_id"] == "obj_01_01")

    assert obj1["completed"] is True
    assert obj1["progress"] == 100.0
    assert obj1["missing_required_item_ids"] == []


def test_skill1_partial_completion_tracks_remaining_without_blocking_on_quiz():
    service = ProgressService()
    progress_doc = {
        "skill_id": "skill_01",
        "completed_item_ids": ["content_01_02", "quiz_01_02"],
        "completed_objective_ids": [],
        "quiz_scores": {"quiz_01_02": 50},
    }
    summary = service.calculate([progress_doc])
    s1 = next(s for s in summary["skills"] if s["skill_id"] == "skill_01")
    obj2 = next(o for o in s1["objectives"] if o["objective_id"] == "obj_01_02")

    assert obj2["completed"] is False
    assert obj2["quiz_passed"] is True
    assert "quiz_01_02" not in obj2["missing_required_item_ids"]


def test_skill1_optional_grounding_does_not_change_required_progress(isolated_client):
    client, headers, _ = isolated_client
    resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_01",
            "item_id": "grounding_01_02",
            "item_type": "activity",
            "source": "skills_page",
            "completion_evidence": {
                "version": 1,
                "kind": "interactive",
                "payload": {"completed": True, "source": "html_activity"},
            },
        },
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert "grounding_01_02" in data["completed_item_ids"]
    assert "obj_01_02" not in data["completed_objective_ids"]
