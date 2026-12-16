import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.orchestrator import EmpathyOrchestrator
from agents.validator import AgentResponseValidator
from learning.pedagogical_controller import node_summary


def test_node_summary_preserves_approved_activity_fields():
    node = {
        "id": "activity_01_02",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "type": "activity",
        "title": "What Would You Do?",
        "content": "Read the situation and choose the response that shows the most empathy.",
        "scenario": "Your friend is sitting alone and looks upset.",
        "instructions": "Read the situation and choose the response that shows the most empathy.",
        "options": [{"id": "A", "text": "Option A"}, {"id": "B", "text": "Option B"}],
        "best_answer": "B",
        "feedback": {"correct": "Good choice!", "A": "Not quite."},
        "duration": "5 minutes",
        "interaction_type": "practical",
        "page": 4,
    }
    summary = node_summary(node)
    for field in (
        "id",
        "skill_id",
        "objective_id",
        "type",
        "title",
        "content",
        "scenario",
        "instructions",
        "options",
        "best_answer",
        "feedback",
        "duration",
        "interaction_type",
        "page",
    ):
        assert summary.get(field) == node[field]


def test_client_sanitization_strips_best_answer_and_keeps_activity_fields():
    rec_activity = {
        "id": "activity_01_02",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "type": "activity",
        "title": "What Would You Do?",
        "content": "Read the situation and choose the response that shows the most empathy.",
        "scenario": "Your friend is sitting alone and looks upset.",
        "instructions": "Read the situation and choose the response that shows the most empathy.",
        "options": [{"id": "A", "text": "Option A"}, {"id": "B", "text": "Option B"}],
        "best_answer": "B",
        "feedback": {"correct": "Good choice!", "A": "Not quite."},
        "duration": "5 minutes",
        "interaction_type": "practical",
        "progress_item_id": "activity_01_02",
        "progress_item_type": "activity",
        "progress_objective_id": "obj_01_02",
    }
    payload = {
        "steps": [
            {"step": 1, "type": "direct_answer", "content": "Answer"},
            {"step": 2, "type": "learning_objective", "content": "Objective"},
            {
                "step": 3,
                "type": "activity",
                "content": "Try this activity.",
                "activity": {
                    "id": "activity_01_02",
                    "title": "What Would You Do?",
                    "type": "activity",
                    "interaction_type": "practical",
                },
            },
            {"step": 4, "type": "practice_check", "content": "Check", "question_type": "true_false", "question": "Q?", "correct_answer": True},
        ],
        "learning_context": {"recommended_activity": dict(rec_activity)},
    }

    AgentResponseValidator.attach_progress_metadata(payload, rec_activity)
    EmpathyOrchestrator._sanitize_client_activity(payload)

    step_act = payload["steps"][2]["activity"]
    ctx_act = payload["learning_context"]["recommended_activity"]

    assert "best_answer" not in step_act
    assert "best_answer" not in ctx_act
    assert step_act["scenario"] == rec_activity["scenario"]
    assert step_act["instructions"] == rec_activity["instructions"]
    assert step_act["options"] == rec_activity["options"]
    assert step_act["feedback"] == rec_activity["feedback"]
    assert step_act["progress_item_id"] == "activity_01_02"


def test_four_baskets_and_skill_08_fields_preserved_without_best_answer():
    from agents.tools.curriculum_tools import get_learning_activity

    baskets = get_learning_activity("skill_01", "obj_01_03", "activity_01_03_baskets")
    assert baskets["activity_mode"] == "multi_bucket_drag_drop"
    assert len(baskets["buckets"]) == 4
    assert len(baskets["items"]) >= 1
    assert baskets["self_categorize"] is True

    mcq = get_learning_activity("skill_08", "obj_08_02", "Video-Based_Activity_08_03")
    assert mcq["question"]
    assert len(mcq["options"]) >= 3
    payload = {"learning_context": {"recommended_activity": dict(mcq)}, "steps": []}
    EmpathyOrchestrator._sanitize_client_activity(payload)
    assert "best_answer" not in payload["learning_context"]["recommended_activity"]
