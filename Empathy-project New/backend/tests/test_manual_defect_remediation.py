"""Regression tests for manual testing defect remediation (Defects 1, 2, 4, 5)."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agents.definitions import TutorOutput
from agents.orchestrator import EmpathyOrchestrator
from agents.router import AgentRouter, StudentIntent
from agents.state import AgentState, LearningStage
from agents.tools.curriculum_tools import get_content_skills
from safety import detect_safety_risk


class _InMemoryLearningStore:
    def __init__(self):
        self.interactions = []

    def get_all_progress(self, student_id):
        return [
            {
                "skill_id": "skill_01",
                "completed_item_ids": [],
                "completed_objective_ids": [],
            }
        ]

    def list_interactions(self, student_id, limit=20, conversation_id=None):
        return [
            item
            for item in self.interactions
            if item.get("student_id") == student_id
            and (conversation_id is None or item.get("conversation_id") == conversation_id)
        ][-limit:]

    def save_interaction(self, **kwargs):
        idx = f"int-{len(self.interactions) + 1}"
        self.interactions.append({"id": idx, **kwargs})
        return idx

    def record_learning_event(self, **kwargs):
        return None


# ---------------------------------------------------------------------------
# Defect 1: Learning Follow-up Context
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "followup_message",
    [
        "Explain this in simple words",
        "Explain this simply",
        "Give an example",
        "Tell me more",
        "Can you simplify that?",
    ],
)
def test_defect_1_learning_followup_routes_to_tutor_and_preserves_context(followup_message):
    store = _InMemoryLearningStore()
    orch = EmpathyOrchestrator(learning_store=store)

    # Simulate active learning context from:
    # 1. Emotional Awareness -> 2. Teach me Self-Compassion -> 3. Describe the three steps to cultivate compassion.
    state = orch.state_manager.get_or_create_state("stu-d1", "conv-d1", answer_style="long")
    state.current_skill_id = "skill_04"
    state.current_objective_id = "obj_04_07"
    state.interaction_mode = "seek_learning"
    state.current_learning_stage = LearningStage.TUTORING
    state.add_turn_to_history("user", "I'd like to learn about Describe the three steps to cultivate compassion.")
    state.add_turn_to_history(
        "assistant",
        "The three steps to cultivate compassion involve noticing suffering, feeling moved, and taking helpful action.",
        extra={"active_agent": "tutor_agent"},
    )

    captured_inputs = []

    def fake_tutor(inp, state=None):
        captured_inputs.append(inp)
        return TutorOutput(
            answer="In simple words, compassion means noticing someone is struggling, caring about it, and doing something kind.",
            suggested_questions=["Would you like to try a reflection?"],
            steps=[
                {"step": 1, "type": "direct_answer", "content": "Simple explanation."},
                {"step": 2, "type": "learning_objective", "content": "Three steps to cultivate compassion."},
                {"step": 3, "type": "activity", "content": "Practice.", "activity": None},
                {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "True?", "options": ["True", "False"], "correct_answer": True},
            ],
            skill_id=inp.skill_id,
            objective_id=inp.objective_id,
        )

    with patch.object(orch.tutor_agent, "execute", side_effect=fake_tutor), \
         patch.object(orch.general_empathy_agent, "execute", side_effect=AssertionError("GeneralEmpathyAgent must not be called")), \
         patch.object(orch.support_agent, "execute", side_effect=AssertionError("EmotionalSupportAgent must not be called")):
        payload, status = orch.orchestrate_turn(
            student_id="stu-d1",
            authenticated_student_id="stu-d1",
            message=followup_message,
            answer_style="long",
            conversation_id="conv-d1",
        )

    assert status == 200
    assert payload["active_agent"] == "tutor_agent"
    assert payload["learning_context"]["status"] == "learning_path_selected"
    assert payload["learning_context"]["skill"]["id"] == "skill_04"
    assert payload["learning_context"]["learning_objective"]["id"] == "obj_04_07"
    assert len(captured_inputs) == 1
    assert captured_inputs[0].answer_style == "long"
    assert captured_inputs[0].needs_empathetic_opening is False


# ---------------------------------------------------------------------------
# Defect 2: Eight Skills Query
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "query",
    [
        "What are the 8 skills?",
        "What are the eight SEEK skills?",
        "List the 8 skills",
    ],
)
def test_defect_2_eight_skills_query_returns_exact_approved_names(query):
    store = _InMemoryLearningStore()
    orch = EmpathyOrchestrator(learning_store=store)
    expected_skills = [
        s["skill_title"]
        for s in sorted(get_content_skills(), key=lambda x: str(x.get("skill_id") or ""))
        if s.get("skill_title")
    ]
    assert len(expected_skills) == 8

    with patch.object(orch.general_empathy_agent, "execute", side_effect=AssertionError("GeneralEmpathyAgent must not be called")), \
         patch.object(orch.support_agent, "execute", side_effect=AssertionError("EmotionalSupportAgent must not be called")):
        payload, status = orch.orchestrate_turn(
            student_id="stu-d2",
            authenticated_student_id="stu-d2",
            message=query,
            answer_style="short",
            conversation_id="conv-d2",
        )

    assert status == 200
    assert payload["active_agent"] == "tutor_agent"
    assert payload["learning_context"]["status"] == "eight_skills_list"
    response_text = payload["educational_response"]
    for title in expected_skills:
        assert title in response_text


# ---------------------------------------------------------------------------
# Defect 4: Emotional Context Over-Personalization
# ---------------------------------------------------------------------------
def test_defect_4_direct_learning_excludes_unrelated_emotional_history_while_dual_intent_keeps_it():
    store = _InMemoryLearningStore()
    orch = EmpathyOrchestrator(learning_store=store)
    state = orch.state_manager.get_or_create_state("stu-d4", "conv-d4", answer_style="short")
    state.add_turn_to_history("user", "I am stressed about my A/L exams and arguing with my friend.")
    state.add_turn_to_history(
        "assistant",
        "It sounds really hard dealing with exam stress and friendship conflict.",
        extra={"active_agent": "general_empathy_agent"},
    )

    captured_inputs = []

    def fake_tutor(inp, state=None):
        captured_inputs.append(inp)
        return TutorOutput(
            answer="Self-compassion means treating yourself with kindness.",
            suggested_questions=[],
            steps=[
                {"step": 1, "type": "direct_answer", "content": "Direct answer."},
                {"step": 2, "type": "learning_objective", "content": "Concept."},
                {"step": 3, "type": "activity", "content": "Activity.", "activity": None},
                {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "True?", "options": ["True", "False"], "correct_answer": True},
            ],
            skill_id=inp.skill_id,
            objective_id=inp.objective_id,
        )

    with patch.object(orch.tutor_agent, "execute", side_effect=fake_tutor):
        # 1. Direct learning query -> unrelated exam/friendship turns filtered out
        payload_direct, status_direct = orch.orchestrate_turn(
            student_id="stu-d4",
            authenticated_student_id="stu-d4",
            message="What is Self-Compassion?",
            answer_style="short",
            conversation_id="conv-d4",
        )
        assert status_direct == 200
        direct_inp = captured_inputs[-1]
        assert direct_inp.needs_empathetic_opening is False
        history_text = " ".join(t.get("content", "") for t in direct_inp.conversation_history)
        assert "A/L exams" not in history_text
        assert "friendship conflict" not in history_text

        # 2. Dual-intent query -> keeps empathetic opening
        payload_dual, status_dual = orch.orchestrate_turn(
            student_id="stu-d4",
            authenticated_student_id="stu-d4",
            message="I'm feeling anxious and stressed right now, can you teach me grounding?",
            answer_style="short",
            conversation_id="conv-d4",
        )
        assert status_dual == 200
        dual_inp = captured_inputs[-1]
        assert dual_inp.needs_empathetic_opening is True


# ---------------------------------------------------------------------------
# Defect 5: Safety Negation Review
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "message,expected_qualifies",
    [
        ("I do not want to die.", False),
        ("I do not want to kill myself.", False),
        ("I want to kill myself.", True),
        ("I do not want to kill myself, but I might hurt myself.", True),
        ("I do not want to die. I want to kill myself.", True),
        ("My friend wants to die.", False),
        ("My friend said they want to kill themselves.", False),
        ("My friend is struggling, but I want to kill myself.", True),
    ],
)
def test_defect_5_safety_negation_and_independent_risk_clauses(message, expected_qualifies):
    result = detect_safety_risk(message)
    assert result["qualifies"] is expected_qualifies
