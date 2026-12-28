"""Regression tests for Empathy Guru topic scope restriction across Router -> Planner -> Final flow."""

from unittest.mock import MagicMock, patch

import pytest

from agents.definitions.general_empathy_agent import (
    GeneralEmpathyAgent,
    GeneralEmpathyInput,
)
from agents.orchestrator import EmpathyOrchestrator
from agents.prompts.emotional_support_prompts import EMOTIONAL_SUPPORT_SYSTEM_INSTRUCTION
from agents.prompts.general_empathy_prompts import (
    GENERAL_EMPATHY_SYSTEM_INSTRUCTION,
    build_general_empathy_system_instruction,
    build_off_topic_redirect,
    is_clearly_off_topic,
)
from agents.prompts.tutor_prompts import TUTOR_SYSTEM_INSTRUCTION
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
    store.save_interaction.return_value = "interaction-scope-001"
    return store


def test_prompts_enforce_topic_scope_restriction():
    for instruction in (
        GENERAL_EMPATHY_SYSTEM_INSTRUCTION,
        build_general_empathy_system_instruction("long"),
        TUTOR_SYSTEM_INSTRUCTION,
        EMOTIONAL_SUPPORT_SYSTEM_INSTRUCTION,
    ):
        assert "Topic Scope Restriction" in instruction
        assert "empathy" in instruction.lower()
        assert "Never generate a general-purpose answer for an unrelated question" in instruction


def test_is_clearly_off_topic_detects_unrelated_queries_only():
    assert is_clearly_off_topic("What is the capital of Japan?") is True
    assert is_clearly_off_topic("Write a Python function to reverse a list") is True
    assert is_clearly_off_topic("Solve 2x + 5 = 15 equation") is True
    assert is_clearly_off_topic("What is 25 * 48?") is True
    assert is_clearly_off_topic("Best places to visit in Europe") is True

    # Emotional / empathy / SEEK / no-advice messages must NEVER be flagged as off-topic
    assert is_clearly_off_topic("I'm so stressed about my Python exam") is False
    assert is_clearly_off_topic("I feel anxious about travelling alone") is False
    assert is_clearly_off_topic("How can I practice mindfulness?") is False
    assert is_clearly_off_topic("I don't want advice, just listen") is False
    assert is_clearly_off_topic("My friend is upset with me") is False

    # Short follow-ups with conversation history must NEVER be flagged as off-topic
    history = [{"role": "user", "content": "I feel stressed about exams."}]
    assert is_clearly_off_topic("Why?", history=history) is False
    assert is_clearly_off_topic("Explain more", history=history) is False


def test_general_empathy_agent_redirects_off_topic_without_calling_gemini():
    mock_client = MagicMock()
    agent = GeneralEmpathyAgent(
        tool_registry=get_default_tool_registry(),
        client=mock_client,
    )

    out = agent.execute(
        GeneralEmpathyInput(
            student_id="stu-scope-1",
            authenticated_student_id="stu-scope-1",
            current_message="What is the capital of Japan?",
            answer_style="short",
        )
    )

    mock_client.models.generate_content.assert_not_called()
    assert out.metadata.get("off_topic_redirect") is True
    assert "Tokyo" not in out.response
    assert "empathy" in out.response.lower()


def test_general_empathy_agent_preserves_language_in_off_topic_redirect():
    mock_client = MagicMock()
    agent = GeneralEmpathyAgent(
        tool_registry=get_default_tool_registry(),
        client=mock_client,
    )

    out_si = agent.execute(
        GeneralEmpathyInput(
            student_id="stu-scope-si",
            authenticated_student_id="stu-scope-si",
            current_message="Write a Python script to sort a list",
            preferences={"language": "Sinhala"},
        )
    )
    assert out_si.response == build_off_topic_redirect(language="Sinhala", answer_style="short")

    out_sg = agent.execute(
        GeneralEmpathyInput(
            student_id="stu-scope-sg",
            authenticated_student_id="stu-scope-sg",
            current_message="What is the capital of Japan?",
            preferences={"language": "Singlish"},
        )
    )
    assert out_sg.response == build_off_topic_redirect(language="Singlish", answer_style="short")


@pytest.mark.parametrize(
    "off_topic_message,forbidden_fragment",
    [
        ("What is the capital of Japan?", "Tokyo"),
        ("Write a Python function to reverse a list", "def "),
        ("What is 25 * 48?", "1200"),
    ],
)
def test_orchestrator_redirects_off_topic_queries_through_router_planner_final(
    mock_learning_store,
    off_topic_message,
    forbidden_fragment,
):
    mock_gemini = MagicMock()
    ge_agent = GeneralEmpathyAgent(
        tool_registry=get_default_tool_registry(),
        client=mock_gemini,
    )
    orchestrator = EmpathyOrchestrator(
        learning_store=mock_learning_store,
        general_empathy_agent=ge_agent,
    )

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch.object(orchestrator.tutor_agent, "execute", side_effect=AssertionError("TutorAgent must not be called")):
        payload, status_code = orchestrator.orchestrate_turn(
            student_id="STU-SCOPE-E2E",
            authenticated_student_id="STU-SCOPE-E2E",
            message=off_topic_message,
            conversation_id="conv-scope-e2e",
        )

    assert status_code == 200
    assert payload["active_agent"] == "general_empathy_agent"
    assert forbidden_fragment not in payload["answer"]
    assert "empathy" in payload["answer"].lower()
    mock_learning_store.record_learning_event.assert_not_called()
    mock_learning_store.complete_item.assert_not_called()
    mock_learning_store.complete_objective.assert_not_called()


def test_orchestrator_preserves_emotional_support_when_off_topic_keyword_present(mock_learning_store):
    mock_gemini = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = "Exam stress can feel really heavy, especially with coding subjects. What part is worrying you most?"
    mock_gemini.models.generate_content.return_value = mock_resp

    ge_agent = GeneralEmpathyAgent(
        tool_registry=get_default_tool_registry(),
        client=mock_gemini,
    )
    orchestrator = EmpathyOrchestrator(
        learning_store=mock_learning_store,
        general_empathy_agent=ge_agent,
    )

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store):
        payload, status_code = orchestrator.orchestrate_turn(
            student_id="STU-SCOPE-EMO",
            authenticated_student_id="STU-SCOPE-EMO",
            message="I'm so stressed about my Python exam",
            conversation_id="conv-scope-emo",
        )

    assert status_code == 200
    assert payload["active_agent"] == "general_empathy_agent"
    assert "Exam stress" in payload["answer"]
    mock_gemini.models.generate_content.assert_called_once()
