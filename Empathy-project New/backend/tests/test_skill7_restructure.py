"""Comprehensive verification tests for Skill 7 (Empathic Concern) restructuring."""

import json
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BACKEND_DIR.parent / "output"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from types import SimpleNamespace
import auth as auth_module
from auth import create_access_token
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService
from knowledge.objective_mapper import CANONICAL_OBJECTIVE_IDS
import server as server_module


@pytest.fixture
def skill7_data():
    with (OUTPUT_DIR / "content_skills.json").open("r", encoding="utf-8") as f:
        skills = json.load(f)
    return next(s for s in skills if s["skill_id"] == "skill_07")


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_skill7_db")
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
        "_id": "STU-S7-TEST",
        "student_id": "STU-S7-TEST",
        "username": "s7_student",
        "email": "s7@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_01_objective_order_and_ids(skill7_data):
    expected = [
        ("obj_07_01", "Define empathy and differentiate it from sympathy."),
        ("obj_07_02", "Identify the two types of empathy: affective and cognitive empathy."),
        ("obj_07_03", "Identify thinking traps against empathy."),
        ("obj_07_04", "Recognize the significance of Empathic Concern."),
        ("obj_07_05", "Explain empathic distress and the strategies to reduce it."),
        ("obj_07_06", "Apply strategies to cultivate sympathetic joy."),
    ]
    actual = [(o["objective_id"], o["objective_title"]) for o in skill7_data["objectives"]]
    assert actual == expected
    assert CANONICAL_OBJECTIVE_IDS["skill_07"] == {
        1: "obj_07_01",
        2: "obj_07_02",
        3: "obj_07_03",
        4: "obj_07_04",
        5: "obj_07_05",
        6: "obj_07_06",
    }


def test_02_activities_reflections_and_quizzes_structure(skill7_data):
    by_id = {o["objective_id"]: o for o in skill7_data["objectives"]}
    for i in range(1, 7):
        oid = f"obj_07_0{i}"
        obj = by_id[oid]
        assert obj["reflection"]["item_id"] == f"reflection_07_0{i}"
        assert obj["reflection"]["optional"] is True
        assert obj["quiz"]["item_id"] == f"quiz_07_0{i}"
        assert obj["quiz"]["passing_score"] == 90
        assert len(obj["learning_content"]) >= 3
        assert len(obj["required_items"]) >= 2

    card_sort = next(a for a in by_id["obj_07_02"]["activities"] if a["item_id"] == "activity_07_02")
    assert card_sort["activity_mode"] == "multi_bucket_drag_drop"
    assert card_sort["buckets"] == ["Affective Empathy", "Cognitive Empathy"]
    assert len(card_sort["items"]) == 4

    dulani_dialogue = next(a for a in by_id["obj_07_06"]["activities"] if a["item_id"] == "activity_07_06")
    assert dulani_dialogue["activity_mode"] == "interactive_dialogue"
    assert len(dulani_dialogue["dialogue_lines"]) == 17

    dulani_match = next(a for a in by_id["obj_07_06"]["activities"] if a["item_id"] == "activity_07_07")
    assert dulani_match["activity_mode"] == "matching"
    assert len(dulani_match["pairs"]) == 4

    grounding = next(a for a in by_id["obj_07_06"]["activities"] if a["item_id"] == "grounding_07_01")
    assert grounding["activity_mode"] == "guided_practice_steps"
    assert len(grounding["steps"]) == 5


def test_03_progress_completion_and_quiz_threshold(skill7_data, isolated_client):
    client, headers, _ = isolated_client

    # Save a reflection
    ref_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_07",
            "item_id": "reflection_07_01",
            "item_type": "reflection",
            "reflection": "Empathy helped me understand my friend's stress.",
        },
        headers=headers,
    )
    assert ref_resp.status_code == 200
    assert "reflection_07_01" in ref_resp.get_json()["completed_item_ids"]

    # Complete all required activities and pass all 6 objective quizzes at >= 90%
    for obj in skill7_data["objectives"]:
        for act in obj.get("activities", []):
            if act["item_id"] in obj["required_items"]:
                r = client.post(
                    "/api/progress/item-complete",
                    json={"skill_id": "skill_07", "item_id": act["item_id"], "item_type": "activity"},
                    headers=headers,
                )
                assert r.status_code == 200

        quiz = obj["quiz"]
        # Fail attempt first
        wrong_answers = {q["question_id"]: "WRONG" for q in quiz["questions"]}
        fail_r = client.post(
            "/api/progress/item-complete",
            json={
                "skill_id": "skill_07",
                "item_id": quiz["item_id"],
                "item_type": "quiz",
                "answers": wrong_answers,
            },
            headers=headers,
        )
        assert fail_r.status_code == 200
        assert fail_r.get_json()["quiz_passed"] is False

        # Pass attempt
        good_answers = {q["question_id"]: q["answer"] for q in quiz["questions"]}
        pass_r = client.post(
            "/api/progress/item-complete",
            json={
                "skill_id": "skill_07",
                "item_id": quiz["item_id"],
                "item_type": "quiz",
                "answers": good_answers,
            },
            headers=headers,
        )
        assert pass_r.status_code == 200
        pass_data = pass_r.get_json()
        assert pass_data["quiz_passed"] is True
        assert pass_data["quiz_score"] == 100

    assert pass_data["skill_completed"] is True
