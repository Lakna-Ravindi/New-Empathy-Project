"""Verification tests for Skill 03 (Emotional Awareness) restructuring."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BACKEND_DIR.parent / "output"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import auth as auth_module
from auth import create_access_token
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService
import server as server_module


@pytest.fixture
def skill3_data():
    with (OUTPUT_DIR / "content_skills.json").open("r", encoding="utf-8") as f:
        skills = json.load(f)
    return next(s for s in skills if s["skill_id"] == "skill_03")


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_skill3_db")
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
        "_id": "STU-S3-TEST",
        "student_id": "STU-S3-TEST",
        "username": "s3_student",
        "email": "s3@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_01_objectives_and_required_items(skill3_data):
    expected_ids = [f"obj_03_0{i}" for i in range(1, 7)]
    assert [o["objective_id"] for o in skill3_data["objectives"]] == expected_ids

    by_id = {o["objective_id"]: o for o in skill3_data["objectives"]}
    assert by_id["obj_03_01"]["required_items"] == ["activity_03_01", "quiz_03_01"]
    assert by_id["obj_03_02"]["required_items"] == ["activity_03_02", "quiz_03_02"]
    assert by_id["obj_03_03"]["required_items"] == ["activity_03_03", "quiz_03_03"]
    assert by_id["obj_03_04"]["required_items"] == ["activity_03_04", "quiz_03_04"]
    assert by_id["obj_03_05"]["required_items"] == ["video_03_01", "Video-Based_Activity_03_01", "quiz_03_05"]
    assert by_id["obj_03_06"]["required_items"] == ["activity_03_07", "grounding_03_01", "quiz_03_06"]


def test_02_quiz_90_percent_threshold_and_retry(isolated_client):
    client, headers, _ = isolated_client

    # Complete activity_03_01 first
    r1 = client.post(
        "/api/progress/item-complete",
        json={"skill_id": "skill_03", "item_id": "activity_03_01", "item_type": "activity"},
        headers=headers,
    )
    assert r1.status_code == 200

    # Fail quiz_03_01 (50% < 90%)
    r_fail = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_03",
            "item_id": "quiz_03_01",
            "item_type": "quiz",
            "answers": {
                "q_03_01_01": "Being aware of mental experiences and differentiating beneficial and potentially harmful states",
                "q_03_01_02": "It means ignoring negative emotions",
            },
        },
        headers=headers,
    )
    assert r_fail.status_code == 200
    fail_data = r_fail.get_json()
    assert fail_data["quiz_passed"] is False
    assert fail_data["quiz_score"] == 50
    assert "quiz_03_01" not in fail_data["completed_item_ids"]
    assert "obj_03_01" not in fail_data["completed_objective_ids"]

    # Retry and pass quiz_03_01 (100% >= 90%)
    r_pass = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_03",
            "item_id": "quiz_03_01",
            "item_type": "quiz",
            "answers": {
                "q_03_01_01": "Being aware of mental experiences and differentiating beneficial and potentially harmful states",
                "q_03_01_02": "It involves observing thoughts and feelings with less attachment",
            },
        },
        headers=headers,
    )
    assert r_pass.status_code == 200
    pass_data = r_pass.get_json()
    assert pass_data["quiz_passed"] is True
    assert pass_data["quiz_score"] == 100
    assert "quiz_03_01" in pass_data["completed_item_ids"]
    assert "obj_03_01" in pass_data["completed_objective_ids"]


def test_03_video_video_activity_grounding_and_reflection_completion(skill3_data, isolated_client):
    client, headers, _ = isolated_client

    # Reflection saves text
    r_ref = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_03",
            "item_id": "reflection_03_01",
            "item_type": "reflection",
            "reflection_text": "I sometimes overlook tightness in my shoulders when stressed.",
        },
        headers=headers,
    )
    assert r_ref.status_code == 200
    assert "reflection_03_01" in r_ref.get_json()["completed_item_ids"]

    # obj_03_05: video_03_01 + Video-Based_Activity_03_01 + quiz_03_05 required
    for item_id, item_type in [
        ("video_03_01", "video"),
        ("Video-Based_Activity_03_01", "activity"),
    ]:
        resp = client.post(
            "/api/progress/item-complete",
            json={"skill_id": "skill_03", "item_id": item_id, "item_type": item_type},
            headers=headers,
        )
        assert resp.status_code == 200

    # Pass quiz_03_05 -> obj_03_05 completes
    r_q5 = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_03",
            "item_id": "quiz_03_05",
            "item_type": "quiz",
            "answers": {
                "q_03_05_01": "Choose whether to respond in a beneficial or harmful way",
                "q_03_05_02": "Precondition, Event, Perception Database, Trigger, Emotional Response, Action",
            },
        },
        headers=headers,
    )
    assert r_q5.status_code == 200
    q5_data = r_q5.get_json()
    assert q5_data["quiz_passed"] is True
    assert "obj_03_05" in q5_data["completed_objective_ids"]

    # obj_03_06: activity_03_07 + grounding_03_01 + quiz_03_06 required
    resp_act = client.post(
        "/api/progress/item-complete",
        json={"skill_id": "skill_03", "item_id": "activity_03_07", "item_type": "activity"},
        headers=headers,
    )
    assert resp_act.status_code == 200
    resp_gnd = client.post(
        "/api/progress/item-complete",
        json={"skill_id": "skill_03", "item_id": "grounding_03_01", "item_type": "activity"},
        headers=headers,
    )
    assert resp_gnd.status_code == 200
    r_q6 = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_03",
            "item_id": "quiz_03_06",
            "item_type": "quiz",
            "answers": {
                "q_03_06_01": "Placing his feet on the floor and taking a slow breath",
                "q_03_06_02": "To help pause and regulate the emotional response",
            },
        },
        headers=headers,
    )
    assert r_q6.status_code == 200
    assert "obj_03_06" in r_q6.get_json()["completed_objective_ids"]
