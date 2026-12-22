import json
from pathlib import Path

import pytest

from learning.progress_service import CompletionEvidenceError, ProgressService


ROOT = Path(__file__).resolve().parents[2]
CONTENT_SKILLS_PATH = ROOT / "output" / "content_skills.json"
PROGRESS_STRUCTURE_PATH = ROOT / "output" / "progress_structure.json"
ITEM_ID = "activity_05_04_01_recognize_reduce_bias"


def test_content_skills_has_recognize_reduce_bias_under_obj_05_04():
    data = json.loads(CONTENT_SKILLS_PATH.read_text(encoding="utf-8"))
    skill_05 = next(skill for skill in data if skill["skill_id"] == "skill_05")
    obj_05_04 = next(
        obj for obj in skill_05["objectives"] if obj["objective_id"] == "obj_05_04"
    )
    activity = next(
        act for act in obj_05_04["activities"] if act["item_id"] == ITEM_ID
    )

    assert activity["title"] == "Recognize and Reduce Bias"
    assert activity["activity_type"] == "draganddrop_activity"
    assert activity["activity_mode"] == "categorize_drag_drop"
    assert activity["duration"] == "7 minutes"
    assert activity["rendering_method"] == "html"
    assert (
        activity["content_path"]
        == "/activities/skill_05/activity_05_04_01_recognize_reduce_bias.html"
    )
    assert len(activity["categories"]) == 3
    assert [c["category_id"] for c in activity["categories"]] == [
        "explicit_bias",
        "implicit_bias",
        "weaken_bias",
    ]
    assert len(activity["draggable_items"]) == 8
    assert activity["reflection"]["required"] is False
    assert activity["reflection"]["response_type"] == "text"
    assert activity["completion_message"].startswith("Great work!")


def test_progress_structure_and_service_evidence_for_recognize_reduce_bias():
    structure = json.loads(PROGRESS_STRUCTURE_PATH.read_text(encoding="utf-8"))
    ch5 = next(ch for ch in structure["chapters"] if ch["chapter_id"] == "skill_05")
    obj4 = next(o for o in ch5["objectives"] if o["objective_id"] == "obj_05_04")
    item = next(i for i in obj4["items"] if i["item_id"] == ITEM_ID)

    service = ProgressService(structure=structure)
    assert ProgressService.completion_evidence_policy(item) == "interactive"

    receipt = ProgressService.validate_completion_evidence(
        item,
        {
            "version": 1,
            "kind": "interactive",
            "payload": {
                "completed": True,
                "source": "html_activity",
                "item_id": ITEM_ID,
            },
        },
    )
    assert receipt == {"version": 1, "kind": "interactive", "verified": True}

    with pytest.raises(CompletionEvidenceError):
        ProgressService.validate_completion_evidence(
            item,
            {
                "version": 1,
                "kind": "interactive",
                "payload": {"completed": False},
            },
        )

    incomplete_summary = service.calculate([])
    incomplete_obj4 = next(
        o
        for s in incomplete_summary["skills"]
        if s["skill_id"] == "skill_05"
        for o in s["objectives"]
        if o["objective_id"] == "obj_05_04"
    )
    assert incomplete_obj4["completed"] is False
    assert ITEM_ID in incomplete_obj4["missing_required_item_ids"]

    complete_summary = service.calculate(
        [{"skill_id": "skill_05", "completed_item_ids": [ITEM_ID]}]
    )
    complete_obj4 = next(
        o
        for s in complete_summary["skills"]
        if s["skill_id"] == "skill_05"
        for o in s["objectives"]
        if o["objective_id"] == "obj_05_04"
    )
    assert complete_obj4["completed"] is True
    assert complete_obj4["activity_completed"] is True
    assert complete_obj4["progress"] == 100.0
    assert complete_obj4["missing_required_item_ids"] == []
