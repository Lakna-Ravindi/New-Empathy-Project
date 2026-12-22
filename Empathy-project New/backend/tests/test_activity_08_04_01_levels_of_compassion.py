import json
from pathlib import Path

import pytest

from learning.progress_service import CompletionEvidenceError, ProgressService


ROOT = Path(__file__).resolve().parents[2]
CONTENT_SKILLS_PATH = ROOT / "output" / "content_skills.json"
PROGRESS_STRUCTURE_PATH = ROOT / "output" / "progress_structure.json"
ITEM_ID = "activity_08_04_01_levels_of_compassion"


def test_content_skills_has_levels_of_compassion_under_obj_08_04():
    data = json.loads(CONTENT_SKILLS_PATH.read_text(encoding="utf-8"))
    skill_08 = next(skill for skill in data if skill["skill_id"] == "skill_08")
    obj_08_04 = next(
        obj for obj in skill_08["objectives"] if obj["objective_id"] == "obj_08_04"
    )
    activity = next(
        act for act in obj_08_04["activities"] if act["item_id"] == ITEM_ID
    )

    assert activity["title"] == "From Wishing to Engaged Compassion"
    assert activity["activity_type"] == "ordering_activity"
    assert activity["activity_mode"] == "scenario_classification"
    assert activity["duration"] == "7 minutes"
    assert activity["rendering_method"] == "html"
    assert (
        activity["content_path"]
        == "/activities/skill_08/activity_08_04_01_levels_of_compassion.html"
    )
    assert len(activity["levels"]) == 3
    assert [lv["level_id"] for lv in activity["levels"]] == [
        "wishing_compassion",
        "aspiring_compassion",
        "engaged_compassion",
    ]
    assert len(activity["scenarios"]) == 6
    assert all(s["feedback"] for s in activity["scenarios"])
    assert activity["completion_message"].startswith("Well done!")
    assert "balanced with self-compassion" in activity["important_note"]
    assert "level of compassion" in activity["reflection_question"]


def test_progress_structure_and_service_evidence_for_levels_of_compassion():
    structure = json.loads(PROGRESS_STRUCTURE_PATH.read_text(encoding="utf-8"))
    ch8 = next(ch for ch in structure["chapters"] if ch["chapter_id"] == "skill_08")
    obj4 = next(o for o in ch8["objectives"] if o["objective_id"] == "obj_08_04")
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
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_04"
    )
    assert incomplete_obj4["completed"] is False
    assert ITEM_ID in incomplete_obj4["missing_required_item_ids"]

    partial_summary = service.calculate(
        [{"skill_id": "skill_08", "completed_item_ids": [ITEM_ID]}]
    )
    partial_obj4 = next(
        o
        for s in partial_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_04"
    )
    assert ITEM_ID not in partial_obj4["missing_required_item_ids"]

    complete_summary = service.calculate(
        [{"skill_id": "skill_08", "completed_item_ids": [ITEM_ID, "content_08_04"]}]
    )
    complete_obj4 = next(
        o
        for s in complete_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_04"
    )
    assert complete_obj4["completed"] is True
    assert complete_obj4["activity_completed"] is True
    assert complete_obj4["progress"] == 100.0
    assert complete_obj4["missing_required_item_ids"] == []
