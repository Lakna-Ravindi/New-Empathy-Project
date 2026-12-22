"""Phase 2 – AssessmentAgent & EmpathyOrchestrator Integration Tests."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from agents.definitions import LearningPlannerOutput, TutorOutput
from agents.definitions.assessment_agent import AssessmentAgent, AssessmentInput
from agents.orchestrator import EmpathyOrchestrator
from agents.router import AgentRouter, StudentIntent
from agents.state import AgentState, LearningStage
from agents.tools import get_default_tool_registry
from agents.tools.evaluation_tools import evaluate_student_response


@pytest.fixture
def mock_store():
    store = MagicMock()
    store.get_all_progress.return_value = []
    store.get_progress.return_value = {
        "skill_id": "skill_01",
        "completed_item_ids": ["activity_01_02"],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }
    store.save_interaction.return_value = "int-p2-001"
    store.list_interactions.return_value = []
    store.get_conversation.return_value = None
    store.get_interaction.return_value = {
        "interaction_id": "int-p2-001",
        "learning_context": {
            "skill": {"id": "skill_01"},
            "learning_objective": {"id": "obj_01_02"},
        },
        "learning_steps": [
            {"step": 1, "type": "direct_answer", "content": "Explanation"},
            {"step": 2, "type": "learning_objective", "content": "Resilient Zone"},
            {"step": 3, "type": "activity", "content": "Activity"},
            {
                "step": 4,
                "type": "practice_check",
                "question": "Being in the resilient zone helps us manage stress calmly.",
                "options": ["True", "False"],
                "correct_answer": True,
            },
        ],
    }
    store.complete_item.return_value = {
        "skill_id": "skill_01",
        "completed_item_ids": ["activity_01_02"],
        "completed_objective_ids": [],
    }
    store.complete_objective.return_value = {
        "skill_id": "skill_01",
        "completed_item_ids": ["activity_01_02"],
        "completed_objective_ids": ["obj_01_02"],
    }
    return store


# =====================================================================
# 1. Router & Orchestrator Routing Tests
# =====================================================================


def test_router_routes_practice_check_and_reflection_to_assessment_agent():
    state = AgentState(student_id="STU-1", conversation_id="conv-1")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-1",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "What is the resilient zone?",
        "correct_answer": True,
    }

    res_short = AgentRouter.classify_intent("True", state=state)
    assert res_short["intent"] == StudentIntent.PRACTICE_CHECK.value
    assert res_short["route_target"] == "assessment_agent"

    res_semantic = AgentRouter.classify_intent("It is the zone where we feel balanced and calm", state=state)
    assert res_semantic["intent"] == StudentIntent.PRACTICE_CHECK.value
    assert res_semantic["route_target"] == "assessment_agent"

    res_refl = AgentRouter.classify_intent("Reflection: I noticed my shoulders felt tense before exams.", state=state)
    assert res_refl["intent"] == StudentIntent.REFLECTION.value
    assert res_refl["route_target"] == "assessment_agent"


def test_orchestrator_routes_practice_check_to_assessment_agent(mock_store, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "false")
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-p2")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "Being in the resilient zone helps us manage stress calmly.",
        "correct_answer": True,
    }

    payload, status = orch.orchestrate_turn(
        student_id="STU-1",
        authenticated_student_id="STU-1",
        message="True",
        conversation_id="conv-p2",
    )

    assert status == 200
    assert payload["active_agent"] == "assessment_agent"
    assert payload["assessment"]["outcome"] == "correct"
    assert payload["assessment"]["verified"] is True
    assert payload["assessment"]["objective_completion_eligible"] is True
    # Feature flag is false -> progress not mutated in chat turn
    assert payload["assessment"]["progress_mutation_applied"] is False
    mock_store.complete_objective.assert_not_called()


def test_orchestrator_reflection_never_completes_objective(mock_store, monkeypatch):
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-refl")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_reflection"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "activity_id": "activity_01_02",
        "prompt": "Reflect on a time you felt stressed.",
    }

    payload, status = orch.orchestrate_turn(
        student_id="STU-1",
        authenticated_student_id="STU-1",
        message="Reflection: Today I noticed my breathing was fast when I felt stressed.",
        conversation_id="conv-refl",
    )

    assert status == 200
    assert payload["active_agent"] == "assessment_agent"
    assert payload["assessment"]["outcome"] == "reflective_acknowledged"
    assert payload["assessment"]["objective_completion_eligible"] is False
    assert payload["assessment"]["objective_completed"] is False
    persisted_context = mock_store.save_interaction.call_args.kwargs["learning_context"]
    stored_assessment = persisted_context["_assessment_result"]
    assert stored_assessment["verified"] is True
    assert stored_assessment["metadata"]["submission_type"] == "reflection"
    assert stored_assessment["metadata"]["skill_id"] == "skill_01"
    assert stored_assessment["metadata"]["answer_fingerprint"]
    assert payload["interaction_id"] == "int-p2-001"
    mock_store.complete_objective.assert_not_called()

    duplicate, duplicate_status = orch.orchestrate_turn(
        student_id="STU-1",
        authenticated_student_id="STU-1",
        message="Reflection: Today I noticed my breathing was fast when I felt stressed.",
        conversation_id="conv-refl",
    )
    assert duplicate_status == 200
    assert duplicate["duplicate_submission"] is True
    assert duplicate["interaction_id"] == payload["interaction_id"]
    assert mock_store.save_interaction.call_count == 1
    mock_store.complete_objective.assert_not_called()


def test_verified_reflection_remains_pending_when_assessment_persistence_fails(mock_store, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-refl-persist-failure")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_reflection"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "activity_id": "activity_01_02",
        "prompt": "Reflect on a time you felt stressed.",
    }
    mock_store.save_interaction.side_effect = RuntimeError("assessment persistence unavailable")

    payload, status = orch.orchestrate_turn(
        student_id="STU-1",
        authenticated_student_id="STU-1",
        message="Reflection: I noticed my breathing slow down when I practiced.",
        conversation_id="conv-refl-persist-failure",
    )

    assert status == 503
    assert payload["error"] == "The reflection assessment could not be saved. Please retry."
    assert state.metadata["pending_reflection"]["activity_id"] == "activity_01_02"
    assert "last_completed_assessment" not in state.metadata
    mock_store.complete_objective.assert_not_called()


def test_combined_activity_reflection_uses_pending_assessment_flow(mock_store, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")
    orch = EmpathyOrchestrator(learning_store=mock_store)
    orch.planner_agent.execute = MagicMock(return_value=LearningPlannerOutput(
        skill={"id": "skill_01", "title": "Self-awareness"},
        learning_objective={"id": "obj_01_02", "title": "Notice emotions"},
        recommended_activity={
            "id": "activity_01_02",
            "progress_item_id": "activity_01_02",
            "type": "activity",
            "interaction_type": "combined",
            "title": "Notice your reactions",
            "content": "Reflect on a recent emotional response.",
        },
        relevant_chunks=[],
        recommended_next_action="complete_activity",
        detected_emotion="",
        pending_objectives_count=1,
    ))
    orch.tutor_agent.execute = MagicMock(return_value=TutorOutput(
        answer="Notice the feelings and thoughts that arise.",
        suggested_questions=[],
        steps=[{"type": "direct_answer", "content": "Notice your feelings."}],
        skill_id="skill_01",
        objective_id="obj_01_02",
    ))

    initial, initial_status = orch.orchestrate_turn(
        student_id="STU-1",
        authenticated_student_id="STU-1",
        message="How can I notice my reactions?",
        conversation_id="conv-combined-reflection",
    )
    state = orch.state_manager.get_state("STU-1", "conv-combined-reflection")

    assert initial_status == 200
    assert initial["active_agent"] == "tutor_agent"
    assert state.metadata["pending_reflection"]["activity_id"] == "activity_01_02"

    mock_store.get_interaction.return_value = {
        "interaction_id": initial["interaction_id"],
        "learning_context": {
            "skill": {"id": "skill_01"},
            "learning_objective": {"id": "obj_01_02"},
        },
        "learning_steps": [],
    }
    reflection, reflection_status = orch.orchestrate_turn(
        student_id="STU-1",
        authenticated_student_id="STU-1",
        message="Reflection: I noticed my shoulders tensing when I felt under pressure.",
        conversation_id="conv-combined-reflection",
    )

    assert reflection_status == 200
    assert reflection["active_agent"] == "assessment_agent"
    assert reflection["assessment"]["outcome"] == "reflective_acknowledged"
    assert reflection["assessment"]["objective_completion_eligible"] is False
    assert reflection["assessment"]["objective_completed"] is False
    assert "pending_reflection" not in state.metadata
    mock_store.complete_objective.assert_not_called()


def test_orchestrator_handles_missing_objective_context_safely(mock_store):
    orch = EmpathyOrchestrator(learning_store=mock_store)
    payload, status = orch.orchestrate_turn(
        student_id="STU-1",
        authenticated_student_id="STU-1",
        message="Answer: True",
        conversation_id="conv-empty",
    )

    assert status == 200
    assert payload["active_agent"] == "assessment_agent"
    assert payload["learning_context"]["status"] == "assessment_context_missing"
    mock_store.complete_objective.assert_not_called()


def test_orchestrator_existing_greeting_and_curriculum_intents_still_work(mock_store):
    orch = EmpathyOrchestrator(learning_store=mock_store)
    g_payload, g_status = orch.orchestrate_turn("STU-1", "STU-1", "Hello", conversation_id="conv-g")
    assert g_status == 200
    assert g_payload["active_agent"] == "system"

    e_payload, e_status = orch.orchestrate_turn("STU-1", "STU-1", "What are the 8 SEEK skills?", conversation_id="conv-8")
    assert e_status == 200
    assert e_payload["learning_context"]["status"] == "eight_skills_list"


# =====================================================================
# 2. AssessmentAgent & Semantic Evaluation Tests
# =====================================================================


def test_assessment_agent_correct_incorrect_empty_invalid_and_partial(mock_store, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent = AssessmentAgent(tool_registry=get_default_tool_registry())

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_store), \
         patch("agents.tools.evaluation_tools.get_default_learning_store", return_value=mock_store):
        # Correct
        out_ok = agent.execute(AssessmentInput(
            student_id="STU-1",
            authenticated_student_id="STU-1",
            submission_type="quick_check",
            student_answer=True,
            objective_id="obj_01_02",
            skill_id="skill_01",
            interaction_id="int-p2-001",
            commit_progress=False,
        ))
        assert out_ok.verified is True
        assert out_ok.outcome == "correct"

        # Incorrect
        out_bad = agent.execute(AssessmentInput(
            student_id="STU-1",
            authenticated_student_id="STU-1",
            submission_type="quick_check",
            student_answer=False,
            objective_id="obj_01_02",
            skill_id="skill_01",
            interaction_id="int-p2-001",
            commit_progress=False,
        ))
        assert out_bad.verified is False
        assert out_bad.outcome == "incorrect"
        assert out_bad.objective_completion_eligible is False

        # Empty
        out_empty = agent.execute(AssessmentInput(
            student_id="STU-1",
            authenticated_student_id="STU-1",
            submission_type="quick_check",
            student_answer="   ",
            objective_id="obj_01_02",
            skill_id="skill_01",
            interaction_id="int-p2-001",
            commit_progress=False,
        ))
        assert out_empty.verified is False
        assert out_empty.outcome == "incorrect"

        # Partially correct (deterministic semantic overlap with resilient zone chunks)
        out_partial = agent.execute(AssessmentInput(
            student_id="STU-1",
            authenticated_student_id="STU-1",
            submission_type="quick_check",
            student_answer="resilient zone emotional balance",
            objective_id="obj_01_02",
            skill_id="skill_01",
            interaction_id="int-p2-001",
            commit_progress=False,
        ))
        assert out_partial.outcome in {"partially_correct", "correct"}
        assert out_partial.feedback

    # Invalid objective_id
    with pytest.raises(Exception):
        agent.execute(AssessmentInput(
            student_id="STU-1",
            authenticated_student_id="STU-1",
            submission_type="quick_check",
            student_answer=True,
            objective_id="obj_99_99",
            skill_id="skill_01",
            commit_progress=False,
        ))


def test_assessment_semantic_evaluation_with_gemini_and_failure_fallback(mock_store, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gemini_payload = {
        "outcome": "correct",
        "verified": True,
        "score": 95.0,
        "feedback": "Great explanation in your own words!",
        "explanation": "You accurately described staying balanced in the resilient zone.",
        "strengths": ["Clear explanation of emotional balance"],
        "areas_for_improvement": [],
        "suggested_next_step": "continue_to_next_objective",
        "objective_completion_eligible": True,
    }

    with patch("agents.tools.evaluation_tools._try_gemini_semantic_evaluation", return_value=gemini_payload):
        res = evaluate_student_response(
            student_id="STU-1",
            authenticated_student_id="STU-1",
            objective_id="obj_01_02",
            submission_type="quick_check",
            student_answer="It is when your nervous system stays balanced so you can handle stress.",
            skill_id="skill_01",
            interaction_id="int-p2-001",
            learning_store=mock_store,
        )
        assert res["verified"] is True
        assert res["outcome"] == "correct"
        assert res["strengths"] == ["Clear explanation of emotional balance"]

    # Simulate external LLM failure -> safe fallback without crash
    with patch("agents.tools.evaluation_tools._try_gemini_semantic_evaluation", return_value=None):
        res_fallback = evaluate_student_response(
            student_id="STU-1",
            authenticated_student_id="STU-1",
            objective_id="obj_01_02",
            submission_type="quick_check",
            student_answer="Completely unrelated answer about pizza",
            skill_id="skill_01",
            interaction_id="int-p2-001",
            learning_store=mock_store,
        )
        assert res_fallback["verified"] is False
        assert res_fallback["outcome"] == "incorrect"


# =====================================================================
# 3. Progress & Feature Flag Tests
# =====================================================================


def test_progress_commits_only_when_eligible_and_flag_enabled(mock_store, monkeypatch):
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")
    mock_store.get_progress.return_value["completed_item_ids"] = [
        "content_01_02",
        "activity_01_02_sensation_words",
        "reflection_01_02",
    ]
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-flag-on")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "Being in the resilient zone helps us manage stress calmly.",
        "correct_answer": True,
    }

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_store), \
         patch("agents.tools.evaluation_tools.get_default_learning_store", return_value=mock_store):
        # Ineligible (False) -> no completion
        bad_payload, _ = orch.orchestrate_turn("STU-1", "STU-1", "False", conversation_id="conv-flag-on")
        assert bad_payload["assessment"]["objective_completed"] is False
        mock_store.complete_objective.assert_not_called()

        # Eligible (True) -> completes objective
        ok_payload, _ = orch.orchestrate_turn("STU-1", "STU-1", "True", conversation_id="conv-flag-on")
        assert ok_payload["assessment"]["verified"] is True
        assert ok_payload["assessment"]["objective_completed"] is True
        mock_store.complete_objective.assert_called_once()

        saved_interactions = mock_store.save_interaction.call_count
        duplicate_payload, duplicate_status = orch.orchestrate_turn(
            "STU-1",
            "STU-1",
            "True",
            conversation_id="conv-flag-on",
        )
        assert duplicate_status == 200
        assert duplicate_payload["duplicate_submission"] is True
        assert duplicate_payload["assessment"]["outcome"] == "correct"
        assert mock_store.complete_objective.call_count == 1
        assert mock_store.save_interaction.call_count == saved_interactions


def test_invalid_quick_check_answer_does_not_complete_or_clear_pending_state(mock_store, monkeypatch):
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-invalid-answer")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "Being in the resilient zone helps us manage stress calmly.",
        "correct_answer": True,
    }

    payload, status = orch.orchestrate_turn(
        "STU-1",
        "STU-1",
        "Maybe",
        conversation_id="conv-invalid-answer",
    )

    assert status == 200
    assert payload["assessment"]["outcome"] == "incorrect"
    assert payload["assessment"]["verified"] is False
    assert "pending_practice_check" in state.metadata
    mock_store.complete_objective.assert_not_called()


def test_multiple_choice_quick_check_is_evaluated_from_persisted_interaction(mock_store, monkeypatch):
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")
    mock_store.get_interaction.return_value["learning_steps"][-1] = {
        "step": 4,
        "type": "practice_check",
        "question_type": "multiple_choice",
        "question": "What helps us notice emotions before they escalate?",
        "options": ["Tracking triggers", "Ignoring feelings", "Blaming others"],
        "correct_answer": "Tracking triggers",
    }
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-mcq")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "What helps us notice emotions before they escalate?",
        "options": ["Tracking triggers", "Ignoring feelings", "Blaming others"],
        "correct_answer": "Tracking triggers",
    }

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_store), \
         patch("agents.tools.evaluation_tools.get_default_learning_store", return_value=mock_store):
        payload, status = orch.orchestrate_turn(
            "STU-1",
            "STU-1",
            "Tracking triggers",
            conversation_id="conv-mcq",
        )

    assert status == 200
    assert payload["assessment"]["outcome"] == "correct"
    assert payload["assessment"]["verified"] is True


def test_reflection_pending_state_survives_unrelated_question_and_reflection_is_not_completion(
    mock_store,
    monkeypatch,
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-reflection-resume")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_reflection"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "activity_id": "activity_01_02",
        "prompt": "Reflect on a time you felt stressed.",
    }

    unrelated_payload, unrelated_status = orch.orchestrate_turn(
        "STU-1",
        "STU-1",
        "Can you tell me a joke?",
        conversation_id="conv-reflection-resume",
    )
    assert unrelated_status == 200
    assert unrelated_payload["active_agent"] != "assessment_agent"
    assert "pending_reflection" in state.metadata

    reflection_payload, reflection_status = orch.orchestrate_turn(
        "STU-1",
        "STU-1",
        "Reflection: I noticed my breathing became faster when I felt stressed.",
        conversation_id="conv-reflection-resume",
    )
    assert reflection_status == 200
    assert reflection_payload["assessment"]["outcome"] == "reflective_acknowledged"
    assert reflection_payload["assessment"]["objective_completion_eligible"] is False
    assert reflection_payload["assessment"]["objective_completed"] is False
    assert "pending_reflection" not in state.metadata
    saved_interactions = mock_store.save_interaction.call_count
    duplicate_payload, duplicate_status = orch.orchestrate_turn(
        "STU-1",
        "STU-1",
        "Reflection: I noticed my breathing became faster when I felt stressed.",
        conversation_id="conv-reflection-resume",
    )
    assert duplicate_status == 200
    assert duplicate_payload["duplicate_submission"] is True
    assert duplicate_payload["assessment"]["outcome"] == "reflective_acknowledged"
    assert mock_store.save_interaction.call_count == saved_interactions
    mock_store.complete_objective.assert_not_called()


def test_interrupted_practice_check_can_resume_after_support_turn(mock_store, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    orch = EmpathyOrchestrator(learning_store=mock_store)
    state = orch.state_manager.get_or_create_state("STU-1", "conv-practice-resume")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "Being in the resilient zone helps us manage stress calmly.",
        "correct_answer": True,
    }

    support_payload, support_status = orch.orchestrate_turn(
        "STU-1",
        "STU-1",
        "I'm stressed about my exams and need someone to listen.",
        conversation_id="conv-practice-resume",
    )
    assert support_status == 200
    assert support_payload["active_agent"] != "assessment_agent"
    assert "pending_practice_check" in state.metadata

    resumed_payload, resumed_status = orch.orchestrate_turn(
        "STU-1",
        "STU-1",
        "True",
        conversation_id="conv-practice-resume",
    )
    assert resumed_status == 200
    assert resumed_payload["assessment"]["outcome"] == "correct"


def test_flask_api_learning_response_assessment_integration(mock_store, monkeypatch):
    """End-to-end API test: /api/learning-response -> Orchestrator -> AssessmentAgent."""
    import server
    from auth import create_access_token

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "false")

    token = create_access_token({
        "_id": "STU-1",
        "student_id": "STU-1",
        "username": "stu1",
        "email": "stu1@example.com",
        "role": "student",
    })
    test_orch = EmpathyOrchestrator(learning_store=mock_store)
    state = test_orch.state_manager.get_or_create_state("STU-1", "conv-http-p2")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "Being in the resilient zone helps us manage stress calmly.",
        "correct_answer": True,
    }

    mock_gate = MagicMock()
    mock_gate.check_message.return_value = (None, 200)
    mock_user = {
        "_id": "STU-1",
        "student_id": "STU-1",
        "username": "stu1",
        "email": "stu1@example.com",
        "role": "student",
    }
    mock_auth_store = MagicMock()
    mock_auth_store.is_available = True
    mock_auth_store.is_token_revoked.return_value = False
    mock_auth_store.find_by_id.return_value = mock_user
    mock_auth_store.ensure_student_id.return_value = mock_user

    with patch.object(server, "orchestrator", test_orch), \
         patch.object(server, "_safety_gate", return_value=mock_gate), \
         patch("auth.get_user_store", return_value=mock_auth_store):
        client = server.app.test_client()
        resp = client.post(
            "/api/learning-response",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "True",
                "answer_style": "short",
                "conversation_id": "conv-http-p2",
            },
        )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["active_agent"] == "assessment_agent"
    assert data["assessment"]["outcome"] == "correct"
    assert data["assessment"]["verified"] is True
    assert data["assessment"]["objective_completion_eligible"] is True
    assert data["assessment"]["progress_mutation_applied"] is False


def test_safety_gate_423_preserves_payload_and_does_not_consume_pending_assessment(monkeypatch):
    import server
    from auth import create_access_token

    token = create_access_token({
        "_id": "STU-1",
        "student_id": "STU-1",
        "username": "stu1",
        "email": "stu1@example.com",
        "role": "student",
    })
    state = server.orchestrator.state_manager.get_or_create_state("STU-1", "conv-safety-p2")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-p2-001",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "Being in the resilient zone helps us manage stress calmly.",
        "correct_answer": True,
    }

    gate_payload = {
        "error": "safety_restriction",
        "message": "Please reach out for support.",
        "access_restricted": True,
        "screening_required": True,
        "urgent_guidance": "Contact a trusted counsellor.",
    }
    mock_gate = MagicMock()
    mock_gate.check_message.return_value = (gate_payload, 423)
    mock_user = {
        "_id": "STU-1",
        "student_id": "STU-1",
        "username": "stu1",
        "email": "stu1@example.com",
        "role": "student",
    }
    mock_auth_store = MagicMock()
    mock_auth_store.is_available = True
    mock_auth_store.is_token_revoked.return_value = False
    mock_auth_store.find_by_id.return_value = mock_user
    mock_auth_store.ensure_student_id.return_value = mock_user

    with patch.object(server, "_safety_gate", return_value=mock_gate), \
         patch("auth.get_user_store", return_value=mock_auth_store), \
         patch.object(server.orchestrator, "orchestrate_turn") as orchestrate_turn:
        client = server.app.test_client()
        response = client.post(
            "/api/learning-response",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "True",
                "answer_style": "short",
                "conversation_id": "conv-safety-p2",
            },
        )

    assert response.status_code == 423
    assert response.get_json() == gate_payload
    orchestrate_turn.assert_not_called()
    assert "pending_practice_check" in state.metadata
