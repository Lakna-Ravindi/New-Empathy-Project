import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents.orchestrator import EmpathyOrchestrator
from agents.state import AgentStateManager


def _make_orchestrator():
    store = Mock()
    store.get_conversation_state.return_value = None
    store.get_recent_interactions.return_value = []
    store.save_interaction.return_value = "int-pp-fb-1"
    progress = Mock()
    return EmpathyOrchestrator(
        learning_store=store,
        progress_service=progress,
        state_manager=AgentStateManager(),
    )


def test_personal_practice_feedback_returns_gemini_response():
    orch = _make_orchestrator()
    mock_client = Mock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({
            "answer": "Distinguishing forgiveness from condoning the harm shows strong emotional clarity."
        })
    )

    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}), \
         patch("agents.definitions.tutor_agent.genai.Client", return_value=mock_client):
        payload, status = orch.orchestrate_turn(
            student_id="stu-1",
            authenticated_student_id="stu-1",
            message="Forgiveness means letting go of anger without saying what they did was okay.",
            conversation_id="conv-fb-1",
            personal_practice_context={
                "phase": "feedback",
                "skill": {"id": "skill_06", "title": "Forgiveness"},
                "learning_objective": {"id": "obj_06_01", "title": "List strategies to practice forgiveness."},
                "practice_title": "Personal Reflection",
                "practice_prompt": "What does forgiveness mean to you?",
                "student_response": "Forgiveness means letting go of anger without saying what they did was okay.",
            },
        )

    assert status == 200
    assert payload["personal_practice_feedback"] is True
    assert payload["steps"] == []
    assert "emotional clarity" in payload["response"]
    mock_client.models.generate_content.assert_called_once()


def test_personal_practice_feedback_returns_503_when_gemini_unavailable():
    orch = _make_orchestrator()
    with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
        payload, status = orch.orchestrate_turn(
            student_id="stu-1",
            authenticated_student_id="stu-1",
            message="My reflection.",
            conversation_id="conv-fb-err",
            personal_practice_context={
                "phase": "feedback",
                "skill": {"id": "skill_06", "title": "Forgiveness"},
                "learning_objective": {"id": "obj_06_01", "title": "List strategies to practice forgiveness."},
                "student_response": "My reflection.",
            },
        )
    assert status == 503
    assert "error" in payload


def test_reflection_assess_hydrates_pending_reflection_and_verifies():
    orch = _make_orchestrator()
    payload, status = orch.orchestrate_turn(
        student_id="stu-1",
        authenticated_student_id="stu-1",
        message="Reflection: Forgiveness means choosing to let go of resentment without condoning harm.",
        conversation_id="conv-refl-assess",
        personal_practice_context={
            "phase": "reflection_assess",
            "skill_id": "skill_06",
            "objective_id": "obj_06_01",
            "item_id": "reflection_06_01",
            "practice_title": "Personal Reflection",
            "practice_prompt": "What does forgiveness mean to you?",
        },
    )
    assert status == 200
    assert payload.get("assessment", {}).get("verified") is True
    assert payload.get("interaction_id") == "int-pp-fb-1"
