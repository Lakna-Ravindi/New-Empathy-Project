from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from agents.tools.curriculum_tools import select_objective_recommendations


def test_reflection_pending_recommends_reflection_and_queues_regular_activity():
    res = select_objective_recommendations(
        skill_id="skill_04",
        objective_id="obj_04_02",
        query_terms={"thinking", "trap"},
        completed_item_ids=[],
    )
    assert res["personal_practice"] is not None
    assert res["personal_practice"]["id"] == "reflection_04_02"
    assert res["personal_practice"]["type"] == "reflection"
    assert res["personal_practice"]["display_category"] == "Personal Practice"
    assert res["personal_practice"]["practice_subtype"] == "Reflection"
    assert res["personal_practice_completed"] is False
    assert res["followup_activity"] is not None
    assert res["followup_activity"]["id"] == "activity_04_02_spot_thinking_trap"
    assert res["followup_activity"]["objective_id"] == "obj_04_02"


def test_grounding_practice_pending_recommends_grounding_and_queues_regular_activity():
    res = select_objective_recommendations(
        skill_id="skill_04",
        objective_id="obj_04_01",
        query_terms={"inner", "voice"},
        completed_item_ids=[],
    )
    assert res["personal_practice"] is not None
    assert res["personal_practice"]["id"] == "grounding_04_01"
    assert res["personal_practice"]["category"] == "grounding_practice"
    assert res["personal_practice"]["display_category"] == "Personal Practice"
    assert res["personal_practice"]["practice_subtype"] == "Grounding Practice"
    assert res["personal_practice_completed"] is False
    assert res["followup_activity"] is not None
    assert res["followup_activity"]["objective_id"] == "obj_04_01"
    assert res["followup_activity"]["id"] in {"activity_04_01", "activity_04_01_change_inner_voice"}
    if res["followup_activity"]["id"] == "activity_04_01":
        assert res["followup_activity"]["asset_path"] == "/Lumi/skill_04/Skill%2004%20-%20Activity%2001.html"

    # Also verify activity_04_01 directly preserves asset_path when activity_04_01_change_inner_voice is completed
    res_html = select_objective_recommendations(
        skill_id="skill_04",
        objective_id="obj_04_01",
        completed_item_ids=["grounding_04_01", "activity_04_01_change_inner_voice"],
    )
    assert res_html["followup_activity"]["id"] == "activity_04_01"
    assert res_html["followup_activity"]["asset_path"] == "/Lumi/skill_04/Skill%2004%20-%20Activity%2001.html"


def test_personal_practice_already_completed_skips_to_regular_activity():
    res = select_objective_recommendations(
        skill_id="skill_04",
        objective_id="obj_04_02",
        completed_item_ids=["reflection_04_02"],
    )
    assert res["personal_practice"] is None
    assert res["personal_practice_completed"] is True
    assert res["followup_activity"] is not None
    assert res["followup_activity"]["id"] == "activity_04_02_spot_thinking_trap"


def test_both_completed_returns_no_unnecessary_recommendation_and_stays_in_objective():
    res = select_objective_recommendations(
        skill_id="skill_04",
        objective_id="obj_04_02",
        completed_item_ids=["reflection_04_02", "activity_04_02_spot_thinking_trap"],
    )
    assert res["personal_practice"] is None
    assert res["personal_practice_completed"] is True
    assert res["followup_activity"] is None


def test_no_followup_activity_returns_graceful_none():
    res = select_objective_recommendations(
        skill_id="skill_04",
        objective_id="obj_04_05",
        completed_item_ids=["activity_04_05_impact_map"],
    )
    assert res["personal_practice"] is not None
    assert res["personal_practice"]["id"] == "grounding_04_05"
    assert res["followup_activity"] is None


def test_grounding_practice_is_not_classified_as_pending_reflection_in_orchestrator():
    orchestrator_src = (BACKEND_DIR / "agents" / "orchestrator.py").read_text(encoding="utf-8")
    assert 'str(final_rec_activity.get("type") or "").lower() == "reflection"' in orchestrator_src
    assert 'str(final_rec_activity.get("category") or "").lower() != "grounding_practice"' in orchestrator_src
    assert 'state.metadata.pop("pending_reflection", None)' in orchestrator_src


def test_progress_service_calculate_exposes_completed_item_ids_for_planner():
    from learning.progress_service import ProgressService
    service = ProgressService()
    calculated = service.calculate([{"skill_id": "skill_04", "completed_item_ids": ["reflection_04_02"]}])
    skill4 = next(s for s in calculated["skills"] if s["skill_id"] == "skill_04")
    assert "reflection_04_02" in skill4["completed_item_ids"]


def test_grounding_practice_uses_interactive_policy_not_reflection_receipt():
    from learning.progress_service import ProgressService
    policy = ProgressService.completion_evidence_policy({
        "item_id": "grounding_04_01",
        "type": "practice",
        "category": "grounding_practice",
        "activity_mode": "guided_practice_steps",
        "interaction_type": "combined",
    })
    assert policy == "interactive"

    reflection_policy = ProgressService.completion_evidence_policy({
        "item_id": "reflection_04_02",
        "type": "reflection",
        "category": "reflection",
    })
    assert reflection_policy == "reflection_receipt"

    structured_policy = ProgressService.completion_evidence_policy({
        "item_id": "activity_04_05_impact_map",
        "type": "activity",
        "activity_mode": "structured_prompts",
        "interaction_type": "reflective",
    })
    assert structured_policy == "interactive"

    scenario_policy = ProgressService.completion_evidence_policy({
        "item_id": "activity_04_01_change_inner_voice",
        "type": "activity",
        "activity_mode": "scenario_choice",
        "interaction_type": "practical",
    })
    assert scenario_policy == "multiple_choice"
