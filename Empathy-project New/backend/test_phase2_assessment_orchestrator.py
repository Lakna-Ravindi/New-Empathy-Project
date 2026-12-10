"""Phase 2 – AssessmentAgent & EmpathyOrchestrator Integration Tests."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest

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
