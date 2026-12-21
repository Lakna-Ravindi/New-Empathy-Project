import json
from pathlib import Path

import pytest

from learning.progress_service import CompletionEvidenceError, ProgressService


ROOT = Path(__file__).resolve().parents[2]
CONTENT_SKILLS_PATH = ROOT / "output" / "content_skills.json"
PROGRESS_STRUCTURE_PATH = ROOT / "output" / "progress_structure.json"
ITEM_ID = "activity_05_05_01_practice_impartiality"


def test_content_skills_has_practice_impartiality_under_obj_05_05():
    data = json.loads(CONTENT_SKILLS_PATH.read_text(encoding="utf-8"))
    skill_05 = next(skill for skill in data if skill["skill_id"] == "skill_05")
    obj_05_05 = next(
        obj for obj in skill_05["objectives"] if obj["objective_id"] == "obj_05_05"
    )
    activity = next(
        act for act in obj_05_05["activities"] if act["item_id"] == ITEM_ID
    )

    assert activity["title"] == "Practice the Steps of Impartiality"
    assert activity["activity_type"] == "ordering_activity"
    assert activity["activity_mode"] == "sequence_ordering"
    assert activity["duration"] == "5–7 minutes"
    assert activity["rendering_method"] == "html"
    assert (
        activity["content_path"]
        == "/activities/skill_05/activity_05_05_01_practice_impartiality.html"
    )
    assert len(activity["ordering_items"]) == 6
    assert [step["correct_order"] for step in activity["ordering_items"]] == [1, 2, 3, 4, 5, 6]
    assert activity["reflection"]["required"] is False
    assert activity["reflection"]["response_type"] == "text"
    assert activity["completion_message"].startswith("Well done!")


def test_progress_structure_and_service_evidence_for_practice_impartiality():
    structure = json.loads(PROGRESS_STRUCTURE_PATH.read_text(encoding="utf-8"))
    ch5 = next(ch for ch in structure["chapters"] if ch["chapter_id"] == "skill_05")
    obj5 = next(o for o in ch5["objectives"] if o["objective_id"] == "obj_05_05")
    item = next(i for i in obj5["items"] if i["item_id"] == ITEM_ID)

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
    incomplete_obj5 = next(
        o
        for s in incomplete_summary["skills"]
        if s["skill_id"] == "skill_05"
        for o in s["objectives"]
        if o["objective_id"] == "obj_05_05"
    )
    assert incomplete_obj5["completed"] is False
    assert ITEM_ID in incomplete_obj5["missing_required_item_ids"]

    complete_summary = service.calculate(
        [{"skill_id": "skill_05", "completed_item_ids": [ITEM_ID]}]
    )
    complete_obj5 = next(
        o
        for s in complete_summary["skills"]
        if s["skill_id"] == "skill_05"
        for o in s["objectives"]
        if o["objective_id"] == "obj_05_05"
    )
    assert complete_obj5["completed"] is True
    assert complete_obj5["activity_completed"] is True
    assert complete_obj5["progress"] == 100.0
    assert complete_obj5["missing_required_item_ids"] == []
