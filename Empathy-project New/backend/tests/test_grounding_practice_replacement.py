"""QA tests for the 9 Grounding Practice (Personal Practice) activity replacements."""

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


TARGET_ITEMS = [
    ("skill_02", "obj_02_01", "activity_02_05_moment_handled_differently"),
    ("skill_02", "obj_02_02", "activity_02_06_pause_remember_notice"),
    ("skill_02", "obj_02_03", "activity_02_07_bring_attention_back"),
    ("skill_02", "obj_02_04", "activity_02_08_one_activity_full_attention"),
    ("skill_02", "obj_02_05", "activity_02_09_before_you_react"),
    ("skill_03", "obj_03_06", "activity_03_07"),
    ("skill_04", "obj_04_01", "grounding_04_01"),
    ("skill_04", "obj_04_05", "grounding_04_05"),
    ("skill_04", "obj_04_07", "grounding_04_07"),
]


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_gp_replacement_db")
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
        "_id": "STU-GP-TEST",
        "student_id": "STU-GP-TEST",
        "username": "gp_student",
        "email": "gp@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_all_nine_grounding_practices_metadata_and_policy():
    content_skills = json.loads((OUTPUT_DIR / "content_skills.json").read_text(encoding="utf-8"))
    progress_structure = json.loads((OUTPUT_DIR / "progress_structure.json").read_text(encoding="utf-8"))

    for skill_id, objective_id, item_id in TARGET_ITEMS:
        skill = next(s for s in content_skills if s["skill_id"] == skill_id)
        obj = next(o for o in skill["objectives"] if o["objective_id"] == objective_id)
        matches = [a for a in obj["activities"] if a["item_id"] == item_id]
        assert len(matches) == 1
        item = matches[0]
        assert item["type"] == "practice"
        assert item["display_category"] == "Personal Practice"
        assert item["category"] == "grounding_practice"
        assert item["practice_subtype"] == "Grounding Practice"
        assert item["activity_subtype"] == "Grounding Practice"
        assert item["activity_mode"] == "guided_practice_steps"
        assert ProgressService.completion_evidence_policy(item) == "interactive"

        chapter = next(
            c for c in progress_structure["chapters"]
            if (c.get("chapter_id") or c.get("skill_id")) == skill_id
        )
        p_obj = next(o for o in chapter["objectives"] if o["objective_id"] == objective_id)
        p_matches = [it for it in p_obj["items"] if it["item_id"] == item_id]
        assert len(p_matches) == 1
        p_item = p_matches[0]
        assert p_item["type"] == "practice"
        assert p_item["display_category"] == "Personal Practice"
        assert p_item["activity_subtype"] == "Grounding Practice"
        assert ProgressService.completion_evidence_policy(p_item) == "interactive"


@pytest.mark.parametrize("skill_id,objective_id,item_id", TARGET_ITEMS)
def test_grounding_practice_completion_and_persistence(isolated_client, skill_id, objective_id, item_id):
    client, headers, _ = isolated_client
    resp = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": skill_id,
            "objective_id": objective_id,
            "item_id": item_id,
            "item_type": "practice",
            "source": "skills_page",
            "completion_evidence": {
                "version": 1,
                "kind": "interactive",
                "payload": {
                    "completed": True,
                    "checked_steps": {"0": True, "1": True, "2": True},
                    "responses": {"0": "I paused and noticed my breathing."},
                },
            },
        },
        headers=headers,
    )
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    assert item_id in data["completed_item_ids"]

    summary_resp = client.get(f"/api/progress/{skill_id}", headers=headers)
    assert summary_resp.status_code == 200
    summary = summary_resp.get_json()
    assert item_id in summary["completed_item_ids"]
