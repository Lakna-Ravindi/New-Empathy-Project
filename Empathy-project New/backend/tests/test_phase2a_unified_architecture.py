"""Phase 2A Unified Agent Architecture regression tests.

Verifies:
1. semantic_intent skips Gemini on clear deterministic SEEK matches and invokes it on ambiguous queries.
2. support_then_tutor eliminates duplicate EmotionalSupportAgent Gemini calls and passes
   needs_empathetic_opening=True to TutorAgent.
3. TutorAgent receives conversation_history, language_preference (Sinhala/Singlish/English),
   and short/long response_style_instructions in its Gemini prompt payload.
4. Existing 4-stage contract and fallback empathetic opening remain intact.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from agents.definitions import GeneralEmpathyAgent, TutorAgent, TutorInput
from agents.definitions.learning_planner_agent import LearningPlannerOutput
from agents.orchestrator import EmpathyOrchestrator
from agents.prompts.tutor_prompts import build_tutor_prompt
from learning.semantic_intent import identify_seek_intent


class _InMemoryStore:
    def __init__(self):
        self.interactions = []
        self.learning_events = []

    def save_interaction(self, student_id, learning_context, educational_response, learning_steps=None, conversation_id="default", conversation_state=None):
        doc_id = f"p2a-{len(self.interactions) + 1}"
        self.interactions.append({
            "_id": doc_id,
            "student_id": student_id,
            "conversation_id": conversation_id,
            "learning_context": learning_context,
            "response": educational_response,
            "learning_steps": learning_steps or [],
        })
        return doc_id

    def list_interactions(self, student_id, limit=20, conversation_id="default"):
        return []

    def record_learning_event(self, *args, **kwargs):
        self.learning_events.append((args, kwargs))

    def get_all_progress(self, student_id):
        return []


def test_1_semantic_intent_skips_gemini_on_clear_match_and_calls_on_ambiguous():
    with patch("learning.semantic_intent._classify_with_gemini") as mock_gem:
        res_clear = identify_seek_intent("What is emotional awareness?", use_gemini=True)
        assert res_clear["status"] == "learning_path_selected"
        assert res_clear["selected_skill_id"] == "skill_03"
        mock_gem.assert_not_called()

    fake_clarify = {
        "intent_type": "seek_learning",
        "selected_skill_id": "skill_04",
        "selected_objective_id": "obj_04_01",
        "confidence": 0.45,
        "reasoning": "Ambiguous across caring skills.",
        "alternative_skill_ids": ["skill_08"],
        "clarification_needed": True,
        "clarification_question": "Self-Compassion or Compassion?",
    }
    with patch("learning.semantic_intent._classify_with_gemini", return_value=fake_clarify) as mock_gem:
        res_ambig = identify_seek_intent("Tell me about caring.", use_gemini=True)
        mock_gem.assert_called_once()
        assert res_ambig["status"] == "clarification_needed"


def test_2_support_then_tutor_eliminates_duplicate_support_agent_call():
    store = _InMemoryStore()
    orch = EmpathyOrchestrator(learning_store=store)

    planner_out = LearningPlannerOutput(
        skill={"id": "skill_01", "title": "Calming the Body and Mind"},
        learning_objective={"id": "obj_01_04", "objective_id": "obj_01_04", "title": "Grounding"},
        recommended_activity=None,
        relevant_chunks=[{"id": "c1", "content": "Grounding helps calm the nervous system."}],
        recommended_next_action="introduce_concept_and_check",
        detected_emotion="anxious",
        pending_objectives_count=5,
    )

    captured_tutor_input = {}

    def fake_tutor(inp, state=None):
        captured_tutor_input["input"] = inp
        from agents.definitions import TutorOutput
        return TutorOutput(
            answer="It makes sense to feel anxious. Grounding helps calm the body.",
            suggested_questions=["How does grounding work?"],
            steps=[
                {"step": 1, "type": "direct_answer", "content": "It makes sense to feel anxious. Grounding helps."},
                {"step": 2, "type": "learning_objective", "content": "Grounding brings attention to the present."},
                {"step": 3, "type": "activity", "content": "Try 5-4-3-2-1.", "activity": None},
                {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "Grounding calms?", "options": ["True", "False"], "correct_answer": True},
            ],
            skill_id="skill_01",
            objective_id="obj_01_04",
        )

    with patch.object(orch.planner_agent, "execute", return_value=planner_out), \
         patch.object(orch.support_agent, "execute", side_effect=AssertionError("EmotionalSupportAgent must NOT be called on support_then_tutor")), \
         patch.object(orch.tutor_agent, "execute", side_effect=fake_tutor):
        payload, status = orch.orchestrate_turn(
            student_id="stu-p2a",
            authenticated_student_id="stu-p2a",
            message="I'm feeling really anxious and stressed out. How do I practice grounding?",
            answer_style="long",
            conversation_id="conv-p2a",
        )

    assert status == 200
    assert payload["active_agent"] == "tutor_agent"
    inp: TutorInput = captured_tutor_input["input"]
    assert inp.needs_empathetic_opening is True
    assert inp.detected_emotion == "anxious"
    assert inp.answer_style == "long"
    assert len(inp.conversation_history) >= 1


def test_3_tutor_prompt_includes_history_language_and_answer_style():
    prompt_json = build_tutor_prompt(
        student_question="What is Emotional Awareness?",
        selected_skill={"id": "skill_03"},
        selected_objective={"id": "obj_03_01"},
        selected_activity=None,
        relevant_chunks=[{"id": "c1", "content": "Emotional awareness helps recognize triggers."}],
        answer_style="long",
        conversation_history=[
            {"role": "user", "content": "Mata hariyata stress wela inne."},
            {"role": "assistant", "content": "Exams nisa stress vena eka saamanya deyak."},
        ],
        language_preference="Singlish",
        detected_emotion="anxious",
        needs_empathetic_opening=True,
    )
    parsed = json.loads(prompt_json)
    assert parsed["answer_style"] == "long"
    assert "helpful detail" in parsed["response_style_instructions"]
    assert parsed["language_preference"] == "Singlish"
    assert parsed["detected_emotion"] == "anxious"
    assert parsed["needs_empathetic_opening"] is True
    assert len(parsed["conversation_history"]) == 2
    assert parsed["conversation_history"][0]["content"] == "Mata hariyata stress wela inne."


def test_4_tutor_agent_fallback_preserves_empathetic_opening_and_four_steps(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent = TutorAgent()
    out = agent.execute(
        TutorInput(
            student_id="stu-fb",
            authenticated_student_id="stu-fb",
            student_question="I feel anxious. How do I practice grounding?",
            skill_id="skill_01",
            objective_id="obj_01_04",
            relevant_chunks=[{"id": "c1", "content": "Grounding brings attention to physical senses."}],
            answer_style="short",
            needs_empathetic_opening=True,
            detected_emotion="anxious",
        )
    )
    assert out.is_fallback is True
    assert len(out.steps) == 4
    assert "natural to feel overwhelmed" in out.answer.lower()
