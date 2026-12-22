import json
from pathlib import Path

import pytest

from learning.progress_service import CompletionEvidenceError, ProgressService


ROOT = Path(__file__).resolve().parents[2]
CONTENT_SKILLS_PATH = ROOT / "output" / "content_skills.json"
PROGRESS_STRUCTURE_PATH = ROOT / "output" / "progress_structure.json"
ITEM_ID = "activity_08_03_01_three_components_compassion"


def test_content_skills_has_three_components_compassion_under_obj_08_03():
    data = json.loads(CONTENT_SKILLS_PATH.read_text(encoding="utf-8"))
    skill_08 = next(skill for skill in data if skill["skill_id"] == "skill_08")
    obj_08_03 = next(
        obj for obj in skill_08["objectives"] if obj["objective_id"] == "obj_08_03"
    )
    activity = next(
        act for act in obj_08_03["activities"] if act["item_id"] == ITEM_ID
    )

    assert activity["title"] == "The Three Components of Compassion"
    assert activity["activity_type"] == "draganddrop_activity"
    assert activity["activity_mode"] == "categorize_drag_drop"
    assert activity["duration"] == "5 minutes"
    assert activity["rendering_method"] == "html"
    assert (
        activity["content_path"]
        == "/activities/skill_08/activity_08_03_01_three_components_compassion.html"
    )
    assert len(activity["categories"]) == 3
    assert [c["category_id"] for c in activity["categories"]] == [
        "noticing_suffering",
        "empathic_concern",
        "sense_of_agency",
    ]
    assert len(activity["draggable_items"]) == 6
    assert all(item["feedback"] for item in activity["draggable_items"])
    assert activity["completion_message"].startswith("Excellent!")
    assert "three components" in activity["reflection_question"]


def test_progress_structure_and_service_evidence_for_three_components_compassion():
    structure = json.loads(PROGRESS_STRUCTURE_PATH.read_text(encoding="utf-8"))
    ch8 = next(ch for ch in structure["chapters"] if ch["chapter_id"] == "skill_08")
    obj3 = next(o for o in ch8["objectives"] if o["objective_id"] == "obj_08_03")
    item = next(i for i in obj3["items"] if i["item_id"] == ITEM_ID)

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
    incomplete_obj3 = next(
        o
        for s in incomplete_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_03"
    )
    assert incomplete_obj3["completed"] is False
    assert ITEM_ID in incomplete_obj3["missing_required_item_ids"]

    partial_summary = service.calculate(
        [{"skill_id": "skill_08", "completed_item_ids": [ITEM_ID]}]
    )
    partial_obj3 = next(
        o
        for s in partial_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_03"
    )
    assert ITEM_ID not in partial_obj3["missing_required_item_ids"]

    complete_summary = service.calculate(
        [
            {
                "skill_id": "skill_08",
                "completed_item_ids": [ITEM_ID, "Activity_08_02", "content_08_03"],
            }
        ]
    )
    complete_obj3 = next(
        o
        for s in complete_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_03"
    )
    assert complete_obj3["completed"] is True
    assert complete_obj3["activity_completed"] is True
    assert complete_obj3["progress"] == 100.0
    assert complete_obj3["missing_required_item_ids"] == []
