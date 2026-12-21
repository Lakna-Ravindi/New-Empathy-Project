"""Verification tests for Skill 04 (Self-Compassion) rebuild."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTS_DIR.parent
OUTPUT_DIR = BACKEND_DIR.parent / "output"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import auth as auth_module
from auth import create_access_token
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService
import server as server_module


@pytest.fixture
def skill4_data():
    with (OUTPUT_DIR / "content_skills.json").open("r", encoding="utf-8") as f:
        skills = json.load(f)
    return next(s for s in skills if s["skill_id"] == "skill_04")


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_skill4_db")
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
        "_id": "STU-S4-TEST",
        "student_id": "STU-S4-TEST",
        "username": "s4_student",
        "email": "s4@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_skill4_json_has_seven_objectives_no_quizzes_and_no_duplicates(skill4_data):
    assert len(skill4_data["objectives"]) == 7
    assert (skill4_data.get("quiz") or {}).get("item_id") == "quiz_04_final"

    seen_ids = set()
    grounding_count = 0
    interactive_count = 0
    for obj in skill4_data["objectives"]:
        assert obj.get("quiz") is None
        assert obj.get("videos") == []
        req = obj.get("required_items", [])
        assert not any(str(r).startswith("quiz_04_") for r in req)
        for act in obj.get("activities", []):
            if act.get("category") == "grounding_practice":
                grounding_count += 1
                assert act.get("optional") is True
                assert act["item_id"] not in req
            else:
                interactive_count += 1
                assert act["item_id"] in req
        items_to_check = [
            *obj.get("learning_content", []),
            *obj.get("videos", []),
            *obj.get("activities", []),
        ]
        if obj.get("reflection") is not None:
            items_to_check.append(obj["reflection"])
        for item in items_to_check:
            assert item["item_id"] not in seen_ids
            seen_ids.add(item["item_id"])

    assert grounding_count == 3
    assert interactive_count == 8

    obj1 = next(o for o in skill4_data["objectives"] if o["objective_id"] == "obj_04_01")
    assert obj1.get("reflection") is None
    act1 = next(a for a in obj1["activities"] if a["item_id"] == "activity_04_01")
    assert act1["display_category"] == "Video-Based Activity"

    obj4 = next(o for o in skill4_data["objectives"] if o["objective_id"] == "obj_04_06")
    checkin = next(a for a in obj4["activities"] if a["item_id"] == "activity_04_06_self_compassion_checkin")
    assert checkin["display_category"] == "Multiple Choice Activity"
    assert checkin["activity_mode"] == "multiple_choice"
    assert checkin["rendering_method"] == "html"
    assert checkin["content_path"] == "/activities/skill_04/activity_04_06_self_compassion_checkin.html"


def test_skill4_objective_completes_via_required_items_without_missing_video():
    service = ProgressService()
    progress_doc = {
        "skill_id": "skill_04",
        "completed_item_ids": [
            "content_04_01",
            "activity_04_01",
        ],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }
    summary = service.calculate([progress_doc])
    s4 = next(s for s in summary["skills"] if s["skill_id"] == "skill_04")
    obj1 = next(o for o in s4["objectives"] if o["objective_id"] == "obj_04_01")

    assert obj1["completed"] is True
    assert obj1["progress"] == 100.0
    assert obj1["missing_required_item_ids"] == []


def test_skill4_optional_grounding_persists_without_completing_objective(isolated_client):
    client, headers, _ = isolated_client
    resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_04",
            "item_id": "grounding_04_01",
            "item_type": "activity",
            "source": "skills_page",
            "reflection_text": "I paused, noticed my shoulders relaxing, and felt calmer.",
        },
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert "grounding_04_01" in data["completed_item_ids"]
    assert "obj_04_01" not in data["completed_objective_ids"]


def test_skill4_mark_as_read_and_multiple_choice_checkin_flow(isolated_client):
    client, headers, _ = isolated_client

    # Mark learning content as read (Mark as Read)
    read_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_04",
            "item_id": "content_04_01",
            "item_type": "text",
            "objective_id": "obj_04_01",
            "source": "skills_page",
            "completion_evidence": {
                "version": 1,
                "kind": "content_read",
                "payload": {"acknowledged": True},
            },
        },
        headers=headers,
    )
    assert read_resp.status_code == 200
    assert "content_04_01" in read_resp.get_json()["completed_item_ids"]

    # Complete recreated Multiple Choice Activity (My Self-Compassion Check-in)
    mc_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_04",
            "item_id": "activity_04_06_self_compassion_checkin",
            "item_type": "activity",
            "objective_id": "obj_04_06",
            "source": "skills_page",
            "completion_evidence": {
                "version": 1,
                "kind": "multiple_choice",
                "payload": {"answers": {"sc1": "B", "sc2": "B"}},
            },
        },
        headers=headers,
    )
    assert mc_resp.status_code == 200
    assert "activity_04_06_self_compassion_checkin" in mc_resp.get_json()["completed_item_ids"]

    # Removed item is no longer accepted
    removed_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_04",
            "item_id": "activity_04_02_fact_or_thought",
            "item_type": "activity",
            "source": "skills_page",
        },
        headers=headers,
    )
    assert removed_resp.status_code == 400


def test_skill4_required_activity_still_requires_completion_evidence(isolated_client):
    client, headers, _ = isolated_client

    missing_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_04",
            "item_id": "activity_04_01",
            "item_type": "activity",
            "objective_id": "obj_04_01",
            "source": "skills_page",
        },
        headers=headers,
    )
    assert missing_resp.status_code == 422

    valid_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_04",
            "item_id": "activity_04_01",
            "item_type": "activity",
            "objective_id": "obj_04_01",
            "source": "skills_page",
            "completion_evidence": {
                "version": 1,
                "kind": "interactive",
                "payload": {"completed": True},
            },
        },
        headers=headers,
    )
    assert valid_resp.status_code == 200
    assert "activity_04_01" in valid_resp.get_json()["completed_item_ids"]
