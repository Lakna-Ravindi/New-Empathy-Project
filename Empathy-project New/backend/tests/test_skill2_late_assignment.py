"""Verification tests for Skill 2 (Ethical Mindfulness) Late Assignment Submission flow."""

import json
import re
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
from agents.tools.curriculum_tools import (
    get_learning_activity,
    retrieve_approved_seek_content,
)
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService
import server as server_module


@pytest.fixture
def skill2_data():
    with (OUTPUT_DIR / "content_skills.json").open("r", encoding="utf-8") as f:
        skills = json.load(f)
    return next(s for s in skills if s["skill_id"] == "skill_02")


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_skill2_db")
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
        "_id": "STU-S2-TEST",
        "student_id": "STU-S2-TEST",
        "username": "s2_student",
        "email": "s2@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_skill2_objective_relationship_and_no_duplicate_video(skill2_data):
    by_id = {o["objective_id"]: o for o in skill2_data["objectives"]}
    assert "obj_02_05" in by_id
    assert "analyz" in by_id["obj_02_05"]["objective_title"].lower()

    all_video_ids = [
        v["item_id"]
        for obj in skill2_data["objectives"]
        for v in obj.get("videos", [])
    ]
    assert all_video_ids.count("video_02_02") == 1
    assert any(v["item_id"] == "video_02_02" for v in by_id["obj_02_05"].get("videos", []))

    assert not any(
        a["item_id"] == "activity_02_04_late_assignment"
        for a in by_id["obj_02_02"].get("activities", [])
    )
    assert any(
        a["item_id"] == "activity_02_04_late_assignment"
        for a in by_id["obj_02_05"].get("activities", [])
    )

    assert any(
        lc["item_id"] == "content_02_03_attention_stability"
        and "Attention Stability and Metacognitive Awareness" in lc.get("title", "")
        for lc in by_id["obj_02_03"].get("learning_content", [])
    )


def test_late_assignment_video_based_activity_and_debrief(skill2_data):
    by_id = {o["objective_id"]: o for o in skill2_data["objectives"]}
    act = next(
        a for a in by_id["obj_02_05"]["activities"]
        if a["item_id"] == "activity_02_04_late_assignment"
    )
    assert act["title"] == "Late Assignment Submission"
    assert act["display_category"] == "Video-Based Activity"
    assert act["requires_video"] == "video_02_02"
    assert act["activity_mode"] == "interactive_dialogue"
    assert not act.get("dialogue_lines")

    expected_debrief = {
        "Heedfulness": "Notices the urge and the potential harm before acting.",
        "Mindfulness": "Recalls the value that should guide the reply.",
        "Awareness": "Monitors tone and words in the present moment and adjusts.",
    }
    actual_debrief = {row["component"]: row["detail"] for row in act["breakdown_rows"]}
    assert actual_debrief == expected_debrief

    reflection = by_id["obj_02_05"]["reflection"]
    assert reflection["item_id"] == "reflection_02_05"
    assert reflection["display_category"] == "Video-Based Activity"
    assert reflection["requires_video"] == "video_02_02"
    assert reflection["question"] == (
        "You are participating in a team activity and notice that you are suddenly "
        "becoming overly aggressive and competitive. How will you apply awareness here?"
    )


def test_skill2_progress_persistence(isolated_client):
    client, headers, _ = isolated_client

    for item_id, item_type, extra in [
        ("video_02_02", "video", {}),
        ("activity_02_04_late_assignment", "activity", {
            "activity_payload": {
                "selections": {
                    "moment_heedfulness": "Heedfulness",
                    "moment_mindfulness": "Mindfulness",
                    "moment_awareness": "Awareness",
                }
            }
        }),
        ("reflection_02_05", "reflection", {
            "reflection": "I will pause, notice my competitive tone, and listen to my teammates."
        }),
        ("content_02_03_attention_stability", "text", {}),
    ]:
        resp = client.post(
            "/api/progress/item-complete",
            json={"skill_id": "skill_02", "item_id": item_id, "item_type": item_type, **extra},
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert item_id in data["completed_item_ids"]

    prog_resp = client.get("/api/progress/skill_02", headers=headers)
    assert prog_resp.status_code == 200
    prog = prog_resp.get_json()
    for item_id in (
        "video_02_02",
        "activity_02_04_late_assignment",
        "reflection_02_05",
        "content_02_03_attention_stability",
    ):
        assert item_id in prog["completed_item_ids"]
    assert "pause, notice my competitive tone" in prog["reflections"]["reflection_02_05"]


def test_chatbot_curriculum_retrieval_for_late_assignment():
    scenario_hits = retrieve_approved_seek_content(
        query="Late assignment submission Dilan Kavindi",
        skill_id="skill_02",
        objective_id="obj_02_05",
        limit=5,
    )
    assert any("Dilan" in (h.get("content") or "") or "Late assignment" in (h.get("title") or "") for h in scenario_hits)

    debrief_hits = retrieve_approved_seek_content(
        query="Notices the urge and the potential harm before acting Heedfulness Mindfulness Awareness",
        skill_id="skill_02",
        objective_id="obj_02_05",
        limit=5,
    )
    assert any("Heedfulness" in (h.get("content") or "") for h in debrief_hits)

    reflection_hits = retrieve_approved_seek_content(
        query="overly aggressive and competitive apply awareness team activity",
        skill_id="skill_02",
        objective_id="obj_02_05",
        limit=5,
    )
    assert any("overly aggressive and competitive" in (h.get("content") or "") for h in reflection_hits)

    activity = get_learning_activity(
        skill_id="skill_02",
        objective_id="obj_02_05",
        activity_id="activity_02_04_late_assignment",
    )
    assert activity["id"] == "activity_02_04_late_assignment"
    assert activity["objective_id"] == "obj_02_05"
    assert activity["display_category"] == "Video-Based Activity"
    assert len(activity["breakdown_rows"]) == 3
