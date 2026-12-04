"""Focused regression tests for LearningPlannerAgent and EmpathyOrchestrator no_match handling."""

from unittest.mock import MagicMock, patch

import pytest

from agents.definitions import (
    EmotionalSupportOutput,
    GeneralEmpathyOutput,
    LearningPlannerAgent,
    LearningPlannerInput,
    LearningPlannerOutput,
    TutorOutput,
)
from agents.orchestrator import EmpathyOrchestrator
from agents.state import AgentState, LearningStage
from agents.tools import get_default_tool_registry


@pytest.fixture
def mock_learning_store():
    store = MagicMock()
    store.get_all_progress.return_value = [
        {
            "skill_id": "skill_01",
            "completed_item_ids": [],
            "completed_objective_ids": [],
        }
    ]
    store.list_interactions.return_value = []
    store.save_interaction.return_value = "interaction-no-match-001"
    return store


def test_planner_returns_no_match_without_default_skill(mock_learning_store):
    """Planner must return no_match with None skill/objective instead of defaulting to skill_01."""
    registry = get_default_tool_registry()
    planner = LearningPlannerAgent(tool_registry=registry)
    state = AgentState(student_id="STU-NM-1")

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store):
        output = planner.execute(
            LearningPlannerInput(
                student_id="STU-NM-1",
                authenticated_student_id="STU-NM-1",
                student_question="My friend is going through a difficult time. How can I support them?",
                current_skill_id="skill_01",
            ),
            state=state,
        )

    assert isinstance(output, LearningPlannerOutput)
    assert output.status == "no_match"
    assert output.to_dict()["status"] == "no_match"
    assert output.skill is None
    assert output.learning_objective is None
    assert output.recommended_activity is None
    assert output.relevant_chunks == []
    assert output.recommended_next_action == "no_match"
    # Must not set current_skill_id or current_objective_id on no_match
    assert state.current_skill_id is None
    assert state.current_objective_id is None


def test_planner_does_not_run_semantic_or_progress_fallback_on_explicit_no_match(mock_learning_store):
    """When process_student_question returns no_match, semantic_search and content/activity tools must not run."""
    registry = get_default_tool_registry()
    planner = LearningPlannerAgent(tool_registry=registry)

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch("agents.definitions.learning_planner_agent.process_student_question", return_value={"status": "no_match"}), \
         patch("agents.definitions.learning_planner_agent.semantic_search") as mock_semantic, \
         patch.object(planner, "call_tool", wraps=planner.call_tool) as spy_call_tool:
        output = planner.execute(
            LearningPlannerInput(
                student_id="STU-NM-2",
                authenticated_student_id="STU-NM-2",
                student_question="Unrelated general question",
                current_skill_id="skill_01",
            )
        )

    assert output.status == "no_match"
    assert output.skill is None
    assert output.learning_objective is None
    mock_semantic.assert_not_called()
    called_tool_names = [call.args[0] for call in spy_call_tool.call_args_list]
    assert "retrieve_approved_seek_content" not in called_tool_names
    assert "get_learning_activity" not in called_tool_names


def test_orchestrator_routes_no_match_to_general_empathy_without_tutor_or_progress_mutation(mock_learning_store):
    """Orchestrator must route planner no_match to GeneralEmpathyAgent, skip TutorAgent, save chat, and not mutate progress."""
    mock_general_empathy = MagicMock()
    mock_general_empathy.execute.return_value = GeneralEmpathyOutput(
        response="It sounds like you really care about your friend. Being present and listening can mean a lot.",
        role="general_empathy_agent",
    )

    orchestrator = EmpathyOrchestrator(
        learning_store=mock_learning_store,
        general_empathy_agent=mock_general_empathy,
    )

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch.object(orchestrator.tutor_agent, "execute", side_effect=AssertionError("TutorAgent must not be called")) as mock_tutor:
        payload, status_code = orchestrator.orchestrate_turn(
            student_id="STU-NM-3",
            authenticated_student_id="STU-NM-3",
            message="My friend is going through a difficult time. How can I support them?",
            answer_style="short",
            conversation_id="conv-nm-3",
        )

    assert status_code == 200
    assert payload["active_agent"] == "general_empathy_agent"
    assert payload["role"] == "general_empathy_agent"
    assert payload["conversation_id"] == "conv-nm-3"
    assert payload["learning_context"]["status"] == "emotional_support"
    assert payload["learning_context"]["skill"] is None
    assert payload["steps"] == []
    assert payload["interaction_id"] == "interaction-no-match-001"

    mock_tutor.assert_not_called()
    mock_general_empathy.execute.assert_called_once()

    # Conversation must be saved without mutating student learning progress
    mock_learning_store.save_interaction.assert_called_once()
    save_kwargs = mock_learning_store.save_interaction.call_args.kwargs
    assert save_kwargs["conversation_id"] == "conv-nm-3"
    assert save_kwargs["learning_steps"] == []
    mock_learning_store.record_learning_event.assert_not_called()
    mock_learning_store.complete_item.assert_not_called()
    mock_learning_store.complete_objective.assert_not_called()

    state = orchestrator.state_manager.get_state("STU-NM-3", "conv-nm-3")
    assert state is not None
    assert state.current_learning_stage == LearningStage.COMPLETED


def test_support_then_tutor_with_no_match_skips_support_and_tutor(mock_learning_store):
    """Dual-intent support_then_tutor with planner no_match must route to GeneralEmpathyAgent without calling support_agent or TutorAgent."""
    mock_general_empathy = MagicMock()
    mock_general_empathy.execute.return_value = GeneralEmpathyOutput(
        response="I'm here with you while you carry that stress.",
        role="general_empathy_agent",
    )

    orchestrator = EmpathyOrchestrator(
        learning_store=mock_learning_store,
        general_empathy_agent=mock_general_empathy,
    )

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch.object(orchestrator.support_agent, "execute", side_effect=AssertionError("support_agent must not be called")) as mock_support, \
         patch.object(orchestrator.tutor_agent, "execute", side_effect=AssertionError("TutorAgent must not be called")) as mock_tutor:
        payload, status_code = orchestrator.orchestrate_turn(
            student_id="STU-STT-NM",
            authenticated_student_id="STU-STT-NM",
            message="I'm so upset, how can I support my friend?",
            conversation_id="conv-stt-nm",
        )

    assert status_code == 200
    assert payload["active_agent"] == "general_empathy_agent"
    assert payload["learning_context"]["status"] == "emotional_support"
    mock_support.assert_not_called()
    mock_tutor.assert_not_called()
    mock_general_empathy.execute.assert_called_once()


def test_support_then_tutor_with_valid_learning_path_preserves_support_intro(mock_learning_store):
    """Dual-intent support_then_tutor with valid SEEK path must still run support_agent then TutorAgent."""
    orchestrator = EmpathyOrchestrator(learning_store=mock_learning_store)
    support_out = EmotionalSupportOutput(
        empathetic_acknowledgment="It makes sense that you're feeling stressed.",
        gentle_transition_offer="Would you like to try a grounding step?",
        readiness_for_learning=True,
        support_message="It makes sense that you're feeling stressed.",
        emotional_context={"detected_emotion": "anxious"},
    )
    tutor_out = TutorOutput(
        answer="It makes sense that you're feeling stressed. Grounding helps calm the nervous system.",
        suggested_questions=["What helps you notice body sensations?"],
        steps=[{"step": 1, "type": "direct_answer", "content": "Grounding helps."}],
        skill_id="skill_01",
        objective_id="obj_01_02",
    )

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch("agents.orchestrator.AgentRouter.classify_intent", return_value={
             "intent": "emotional_distress",
             "detected_emotion": "anxious",
             "route_target": "support_then_tutor",
             "confidence": 0.85,
         }), \
         patch.object(orchestrator.support_agent, "execute", return_value=support_out) as mock_support, \
         patch.object(orchestrator.tutor_agent, "execute", return_value=tutor_out) as mock_tutor:
        payload, status_code = orchestrator.orchestrate_turn(
            student_id="STU-STT-OK",
            authenticated_student_id="STU-STT-OK",
            message="I'm overwhelmed and want to learn grounding.",
            conversation_id="conv-stt-ok",
        )

    assert status_code == 200
    assert payload["active_agent"] == "tutor_agent"
    assert payload["learning_context"]["status"] == "learning_path_selected"
    mock_support.assert_called_once()
    mock_tutor.assert_called_once()
    assert mock_tutor.call_args.args[0].support_intro == "It makes sense that you're feeling stressed."


def test_general_empathy_branch_none_returns_safe_503_without_tutor(mock_learning_store):
    """If _execute_general_empathy_branch returns None, orchestrator must return 503 and never call TutorAgent."""
    orchestrator = EmpathyOrchestrator(learning_store=mock_learning_store)

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch.object(orchestrator, "_execute_general_empathy_branch", return_value=None), \
         patch.object(orchestrator.tutor_agent, "execute", side_effect=AssertionError("TutorAgent must not be called")) as mock_tutor:
        payload, status_code = orchestrator.orchestrate_turn(
            student_id="STU-NONE",
            authenticated_student_id="STU-NONE",
            message="My friend is going through a difficult time. How can I support them?",
            conversation_id="conv-none",
        )

    assert status_code == 503
    assert payload == {"error": "The empathy-support service is currently unavailable."}
    mock_tutor.assert_not_called()
