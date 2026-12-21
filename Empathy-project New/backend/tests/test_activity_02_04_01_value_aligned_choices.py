import json
from pathlib import Path

import pytest

from learning.progress_service import CompletionEvidenceError, ProgressService


ROOT = Path(__file__).resolve().parents[2]
CONTENT_SKILLS_PATH = ROOT / "output" / "content_skills.json"
PROGRESS_STRUCTURE_PATH = ROOT / "output" / "progress_structure.json"
ITEM_ID = "activity_02_04_01_value_aligned_choices"


def test_content_skills_has_value_aligned_choices_under_obj_02_04():
    data = json.loads(CONTENT_SKILLS_PATH.read_text(encoding="utf-8"))
    skill_02 = next(skill for skill in data if skill["skill_id"] == "skill_02")
    obj_02_04 = next(
        obj for obj in skill_02["objectives"] if obj["objective_id"] == "obj_02_04"
    )
    activity = next(
        act for act in obj_02_04["activities"] if act["item_id"] == ITEM_ID
    )

    assert activity["title"] == "Choose What Reflects Your Values"
    assert activity["activity_type"] == "multiple_choice_activity"
    assert activity["activity_mode"] == "scenario_based_multiple_choice"
    assert activity["duration"] == "7 minutes"
    assert activity["rendering_method"] == "html"
    assert (
        activity["content_path"]
        == "/activities/skill_02/activity_02_04_01_value_aligned_choices.html"
    )
    assert len(activity["scenarios"]) == 4
    assert [s["correct_answer"] for s in activity["scenarios"]] == ["a", "b", "c", "d"]
    assert activity["reflection"]["required"] is True
    assert activity["reflection"]["response_type"] == "text"
    assert activity["completion_feedback"].startswith("You have explored how ethical mindfulness")


def test_progress_structure_and_service_evidence_for_value_aligned_choices():
    structure = json.loads(PROGRESS_STRUCTURE_PATH.read_text(encoding="utf-8"))
    ch2 = next(ch for ch in structure["chapters"] if ch["chapter_id"] == "skill_02")
    obj4 = next(o for o in ch2["objectives"] if o["objective_id"] == "obj_02_04")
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
        if s["skill_id"] == "skill_02"
        for o in s["objectives"]
        if o["objective_id"] == "obj_02_04"
    )
    assert incomplete_obj4["completed"] is False
    assert ITEM_ID in incomplete_obj4["missing_required_item_ids"]

    complete_summary = service.calculate(
        [{"skill_id": "skill_02", "completed_item_ids": [ITEM_ID]}]
    )
    complete_obj4 = next(
        o
        for s in complete_summary["skills"]
        if s["skill_id"] == "skill_02"
        for o in s["objectives"]
        if o["objective_id"] == "obj_02_04"
    )
    assert complete_obj4["completed"] is True
    assert complete_obj4["activity_completed"] is True
    assert complete_obj4["progress"] == 100.0
    assert complete_obj4["missing_required_item_ids"] == []
