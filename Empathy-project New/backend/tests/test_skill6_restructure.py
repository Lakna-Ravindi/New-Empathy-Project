"""Verification tests for Skill 6 (Forgiveness and Gratitude) content and progress."""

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
def skill6_data():
    with (OUTPUT_DIR / "content_skills.json").open("r", encoding="utf-8") as f:
        skills = json.load(f)
    return next(s for s in skills if s["skill_id"] == "skill_06")


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_skill6_db")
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
        "_id": "STU-S6-TEST",
        "student_id": "STU-S6-TEST",
        "username": "s6_student",
        "email": "s6@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_skill6_content_endpoint_returns_six_objectives(isolated_client):
    client, headers, _ = isolated_client
    resp = client.get("/api/content/skills/skill_06", headers=headers)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["skill_id"] == "skill_06"
    assert [o["objective_id"] for o in data["objectives"]] == [
        "obj_06_01",
        "obj_06_02",
        "obj_06_03",
        "obj_06_04",
        "obj_06_05",
        "obj_06_06",
    ]


def test_skill6_required_items_and_90_percent_quiz_progression(skill6_data, isolated_client):
    client, headers, _ = isolated_client

    # Fail quiz_06_01 with 50% (1/2) -> should not complete quiz or objective
    resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_06",
            "item_id": "quiz_06_01",
            "item_type": "quiz",
            "answers": {
                "q_06_01_01": "Letting go of anger and resentment and replacing them with more helpful feelings",
                "q_06_01_02": "Yes, completely",
            },
        },
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["quiz_score"] == 50
    assert body["quiz_passed"] is False
    assert "quiz_06_01" not in body["completed_item_ids"]

    # Complete all required activities/videos/quizzes across all 6 objectives
    for obj in skill6_data["objectives"]:
        for act in obj.get("activities", []):
            r = client.post(
                "/api/progress/item-complete",
                json={"skill_id": "skill_06", "item_id": act["item_id"], "item_type": "activity"},
                headers=headers,
            )
            assert r.status_code == 200
        for vid in obj.get("videos", []):
            r = client.post(
                "/api/progress/item-complete",
                json={"skill_id": "skill_06", "item_id": vid["item_id"], "item_type": "video"},
                headers=headers,
            )
            assert r.status_code == 200
        quiz = obj["quiz"]
        answers = {q["question_id"]: q["answer"] for q in quiz["questions"]}
        r = client.post(
            "/api/progress/item-complete",
            json={"skill_id": "skill_06", "item_id": quiz["item_id"], "item_type": "quiz", "answers": answers},
            headers=headers,
        )
        assert r.status_code == 200
        qbody = r.get_json()
        assert qbody["quiz_score"] == 100
        assert qbody["quiz_passed"] is True
        assert qbody["objective_completed"] is True

    # Optional reflection and grounding practice also succeed
    r_ref = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_06",
            "item_id": "reflection_06_01",
            "item_type": "reflection",
            "reflection": "Forgiveness helps me let go of resentment.",
        },
        headers=headers,
    )
    assert r_ref.status_code == 200
    assert "reflection_06_01" in r_ref.get_json()["completed_item_ids"]

    r_g = client.post(
        "/api/progress/item-complete",
        json={"skill_id": "skill_06", "item_id": "grounding_06_01", "item_type": "activity"},
        headers=headers,
    )
    assert r_g.status_code == 200
    assert r_g.get_json()["skill_completed"] is True
