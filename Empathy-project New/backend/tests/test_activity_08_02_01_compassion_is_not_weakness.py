import json
from pathlib import Path

import pytest

from learning.progress_service import CompletionEvidenceError, ProgressService


ROOT = Path(__file__).resolve().parents[2]
CONTENT_SKILLS_PATH = ROOT / "output" / "content_skills.json"
PROGRESS_STRUCTURE_PATH = ROOT / "output" / "progress_structure.json"
ITEM_ID = "activity_08_02_01_compassion_is_not_weakness"


def test_content_skills_has_compassion_is_not_weakness_under_obj_08_02():
    data = json.loads(CONTENT_SKILLS_PATH.read_text(encoding="utf-8"))
    skill_08 = next(skill for skill in data if skill["skill_id"] == "skill_08")
    obj_08_02 = next(
        obj for obj in skill_08["objectives"] if obj["objective_id"] == "obj_08_02"
    )
    activity = next(
        act for act in obj_08_02["activities"] if act["item_id"] == ITEM_ID
    )

    assert activity["title"] == "Is Compassion a Weakness?"
    assert activity["activity_type"] == "multiple_choice_activity"
    assert activity["activity_mode"] == "scenario_based_multiple_choice"
    assert activity["duration"] == "6 minutes"
    assert activity["rendering_method"] == "html"
    assert (
        activity["content_path"]
        == "/activities/skill_08/activity_08_02_01_compassion_is_not_weakness.html"
    )
    assert len(activity["questions"]) == 4
    for q in activity["questions"]:
        assert len(q["options"]) == 3
        assert sum(1 for o in q["options"] if o["is_correct"]) == 1
        assert all(o["feedback"] for o in q["options"])
    assert activity["completion_message"].startswith("Great work!")
    assert "needs and boundaries" in activity["reflection_question"]


def test_progress_structure_and_service_evidence_for_compassion_is_not_weakness():
    structure = json.loads(PROGRESS_STRUCTURE_PATH.read_text(encoding="utf-8"))
    ch8 = next(ch for ch in structure["chapters"] if ch["chapter_id"] == "skill_08")
    obj2 = next(o for o in ch8["objectives"] if o["objective_id"] == "obj_08_02")
    item = next(i for i in obj2["items"] if i["item_id"] == ITEM_ID)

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
    incomplete_obj2 = next(
        o
        for s in incomplete_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_02"
    )
    assert incomplete_obj2["completed"] is False
    assert ITEM_ID in incomplete_obj2["missing_required_item_ids"]

    partial_summary = service.calculate(
        [{"skill_id": "skill_08", "completed_item_ids": [ITEM_ID]}]
    )
    partial_obj2 = next(
        o
        for s in partial_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_02"
    )
    assert ITEM_ID not in partial_obj2["missing_required_item_ids"]

    complete_summary = service.calculate(
        [
            {
                "skill_id": "skill_08",
                "completed_item_ids": [
                    ITEM_ID,
                    "Video-Based_Activity_08_03",
                    "content_08_02",
                ],
            }
        ]
    )
    complete_obj2 = next(
        o
        for s in complete_summary["skills"]
        if s["skill_id"] == "skill_08"
        for o in s["objectives"]
        if o["objective_id"] == "obj_08_02"
    )
    assert complete_obj2["completed"] is True
    assert complete_obj2["activity_completed"] is True
    assert complete_obj2["progress"] == 100.0
    assert complete_obj2["missing_required_item_ids"] == []
