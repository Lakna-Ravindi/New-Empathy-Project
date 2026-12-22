"""Comprehensive verification tests for Skill 8 (Compassion) restructuring."""

import json
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]  # tests/ -> backend/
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
def skill8_data():
    with (OUTPUT_DIR / "content_skills.json").open("r", encoding="utf-8") as f:
        skills = json.load(f)
    return next(s for s in skills if s["skill_id"] == "skill_08")


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_skill8_db")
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
        "_id": "STU-S8-TEST",
        "student_id": "STU-S8-TEST",
        "username": "s8_student",
        "email": "s8@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_01_objective_order_and_ids(skill8_data):
    expected = [
        ("obj_08_01", "Define Compassion"),
        ("obj_08_02", "Identify Thinking Traps to Compassion"),
        ("obj_08_03", "Recognize Compassion Is Not a Weakness"),
        ("obj_08_04", "Explain the Three Necessary Components of Compassion"),
        ("obj_08_05", "Demonstrate Techniques for Different Groups"),
    ]
    actual = [(o["objective_id"], o["objective_title"]) for o in skill8_data["objectives"]]
    assert actual == expected
    assert CANONICAL_OBJECTIVE_IDS["skill_08"] == {
        1: "obj_08_01",
        2: "obj_08_02",
        3: "obj_08_03",
        4: "obj_08_04",
        5: "obj_08_05",
    }


def test_02_existing_activity_mappings(skill8_data):
    by_id = {o["objective_id"]: o for o in skill8_data["objectives"]}
    obj3_videos = [v["item_id"] for v in by_id["obj_08_03"].get("videos", [])]
    obj3_acts = [a["item_id"] for a in by_id["obj_08_03"].get("activities", [])]
    obj4_acts = [a["item_id"] for a in by_id["obj_08_04"].get("activities", [])]

    assert "video_08_01" in obj3_videos
    assert "Video-Based_Activity_08_03" in obj3_acts
    assert "Activity_08_02" in obj4_acts


def test_03_objective_reflections_and_submission(skill8_data, isolated_client):
    by_id = {o["objective_id"]: o for o in skill8_data["objectives"]}
    for i in range(1, 6):
        oid = f"obj_08_0{i}"
        ref = by_id[oid]["reflection"]
        assert ref["item_id"] == f"reflection_08_0{i}"
        assert ref["optional"] is True
        assert len(ref["questions"]) == 3

    client, headers, _ = isolated_client
    resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_08",
            "item_id": "reflection_08_01",
            "item_type": "reflection",
            "reflection": "Compassion means wanting to help ease someone else's struggle.",
        },
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert "reflection_08_01" in data["completed_item_ids"]
    assert data["reflections"]["reflection_08_01"].startswith("Compassion means")


def test_04_optional_grounding_practices(skill8_data):
    expected_titles = {
        "obj_08_01": "Pause and Notice",
        "obj_08_02": "Notice, Name and Reconsider",
        "obj_08_03": "Pause Before Responding",
        "obj_08_04": "Notice, Care and Act",
        "obj_08_05": "Expanding Compassion",
    }
    by_id = {o["objective_id"]: o for o in skill8_data["objectives"]}
    for oid, title in expected_titles.items():
        practices = [
            a for a in by_id[oid]["activities"]
            if a.get("category") == "grounding_practice"
        ]
        assert len(practices) == 1
        assert practices[0]["title"] == title
        assert practices[0]["optional"] is True
        assert practices[0]["item_id"] not in by_id[oid]["required_items"]


def test_05_three_new_interactive_activities(skill8_data):
    by_id = {o["objective_id"]: o for o in skill8_data["objectives"]}

    trap_act = next(a for a in by_id["obj_08_02"]["activities"] if a["item_id"] == "activity_08_02_thinking_traps")
    assert trap_act["activity_mode"] == "multi_bucket_drag_drop"
    assert set(trap_act["buckets"]) == {
        "Compassion as Weakness",
        "Not Seeing Common Humanity",
        "In-Group Bias",
        "Powerlessness",
    }
    assert len(trap_act["items"]) == 4

    cw_act = next(a for a in by_id["obj_08_03"]["activities"] if a["item_id"] == "activity_08_03_compassion_or_weakness")
    assert cw_act["activity_mode"] == "scenario_choice"
    assert len(cw_act["scenarios"]) >= 3

    ca_act = next(a for a in by_id["obj_08_05"]["activities"] if a["item_id"] == "activity_08_05_compassionate_action")
    assert ca_act["activity_mode"] == "scenario_choice"
    assert len(ca_act["scenarios"]) == 4


def test_06_to_13_final_quiz_gating_scoring_retry_and_no_old_quizzes(skill8_data, isolated_client):
    # No objective-level quizzes remain in Skill 8
    for obj in skill8_data["objectives"]:
        assert "quiz" not in obj or obj["quiz"] is None

    final_quiz = skill8_data["quiz"]
    assert final_quiz["item_id"] == "quiz_08_final"
    # Project requirement: 90% to pass. The approved curriculum JSON is not edited
    # (it may store a lower value); the enforced threshold and the value the API
    # reports must be 90.
    assert ProgressService.effective_quiz_passing_score(final_quiz.get("passing_score")) == 90
    assert ProgressService.decorate_completion_policies(skill8_data)["quiz"]["passing_score"] == 90
    assert 10 <= len(final_quiz["questions"]) <= 15
    covered_objs = {q["objective_id"] for q in final_quiz["questions"]}
    assert covered_objs == {"obj_08_01", "obj_08_02", "obj_08_03", "obj_08_04", "obj_08_05"}

    client, headers, _ = isolated_client

    # Final quiz is locked before mandatory items are completed
    locked_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_08",
            "item_id": "quiz_08_final",
            "item_type": "quiz",
            "answers": {q["question_id"]: q["answer"] for q in final_quiz["questions"]},
        },
        headers=headers,
    )
    assert locked_resp.status_code == 403

    # Complete all mandatory items (without completing reflections or grounding practices!)
    mandatory_items = [
        ("content_08_01", "text"),
        ("content_08_02", "text"),
        ("activity_08_02_thinking_traps", "activity"),
        ("content_08_03", "text"),
        ("video_08_01", "video"),
        ("Video-Based_Activity_08_03", "activity"),
        ("activity_08_03_compassion_or_weakness", "activity"),
        ("content_08_04", "text"),
        ("Activity_08_02", "activity"),
        ("content_08_05", "text"),
        ("activity_08_05_compassionate_action", "activity"),
    ]
    for item_id, item_type in mandatory_items:
        r = client.post(
            "/api/progress/item-complete",
            json={"skill_id": "skill_08", "item_id": item_id, "item_type": item_type},
            headers=headers,
        )
        assert r.status_code == 200

    # Fail quiz attempt (< 90%) -> saved as attempt, skill not completed
    wrong_answers = {q["question_id"]: "WRONG" for q in final_quiz["questions"]}
    fail_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_08",
            "item_id": "quiz_08_final",
            "item_type": "quiz",
            "answers": wrong_answers,
        },
        headers=headers,
    )
    assert fail_resp.status_code == 200
    fail_data = fail_resp.get_json()
    assert fail_data["quiz_passed"] is False
    assert fail_data["skill_completed"] is False
    assert fail_data["quiz_score"] == 0

    # Pass quiz attempt (>= 90%) -> skill completed without needing reflections or grounding
    good_answers = {q["question_id"]: q["answer"] for q in final_quiz["questions"]}
    pass_resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": "skill_08",
            "item_id": "quiz_08_final",
            "item_type": "quiz",
            "answers": good_answers,
        },
        headers=headers,
    )
    assert pass_resp.status_code == 200
    pass_data = pass_resp.get_json()
    assert pass_data["quiz_passed"] is True
    assert pass_data["quiz_score"] == 100
    assert pass_data["skill_completed"] is True
