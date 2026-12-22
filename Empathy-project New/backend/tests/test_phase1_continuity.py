"""Phase 1 Conversation State and Continuity tests.

Covers all 8 required Phase 1 scenarios:
1. Student requests no advice, then sends another emotional message.
2. Student explicitly changes their no-advice preference.
3. English conversation followed by Sinhala (no premature permanent lock on a single turn).
4. Singlish conversation continuity (persisted after consistent turns and wired to prompt).
5. General conversation followed by SEEK learning.
6. SEEK learning followed by general conversation.
7. Greeting does not erase existing conversation preferences or active learning state.
8. A completed response does not incorrectly reset learning state.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agents.definitions import GeneralEmpathyAgent, TutorOutput
from agents.definitions.learning_planner_agent import LearningPlannerOutput
from agents.orchestrator import EmpathyOrchestrator
from agents.state import AgentState, LearningStage


class _InMemoryStore:
    def __init__(self):
        self.interactions = []
        self.learning_events = []

    def save_interaction(
        self,
        student_id,
        learning_context,
        educational_response,
        learning_steps=None,
        conversation_id="default",
    ):
        doc_id = f"int-{len(self.interactions) + 1}"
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
        return [
            i for i in reversed(self.interactions)
            if i["student_id"] == student_id and i["conversation_id"] == conversation_id
        ][:limit]

    def record_learning_event(self, *args, **kwargs):
        self.learning_events.append((args, kwargs))

    def get_all_progress(self, student_id):
        return []


def _mock_gemini_client(reply_text="I hear how heavy things feel right now."):
    client = MagicMock()
    candidate = MagicMock()
    candidate.finish_reason = "STOP"
    result = MagicMock()
    result.candidates = [candidate]
    result.text = reply_text
    client.models.generate_content.return_value = result
    return client


def _build_orchestrator(mock_client):
    store = _InMemoryStore()
    ge_agent = GeneralEmpathyAgent(client=mock_client, fallback_on_error=True)
    orch = EmpathyOrchestrator(
        learning_store=store,
        general_empathy_agent=ge_agent,
    )
    return orch, store


def test_1_no_advice_persists_across_emotional_turns():
    client = _mock_gemini_client("I am here with you and just listening.")
    orch, _ = _build_orchestrator(client)

    _, status1 = orch.orchestrate_turn(
        student_id="stu-1",
        authenticated_student_id="stu-1",
        message="I don't want advice. Just listen.",
        conversation_id="conv-no-advice",
    )
    assert status1 == 200

    state = orch.state_manager.get_state("stu-1", "conv-no-advice")
    assert state.no_advice_requested is True

    _, status2 = orch.orchestrate_turn(
        student_id="stu-1",
        authenticated_student_id="stu-1",
        message="I'm stressed about my exams and everything feels heavy.",
        conversation_id="conv-no-advice",
    )
    assert status2 == 200
    assert state.no_advice_requested is True

    second_call_kwargs = client.models.generate_content.call_args_list[-1].kwargs
    final_user_text = second_call_kwargs["contents"][-1]["parts"][0]["text"]
    assert "NO ADVICE" in final_user_text


def test_2_student_explicitly_changes_no_advice_preference():
    client = _mock_gemini_client("Thank you for letting me know. Let's look at this together.")
    orch, _ = _build_orchestrator(client)

    orch.orchestrate_turn(
        student_id="stu-2",
        authenticated_student_id="stu-2",
        message="Please no advice right now, just listen.",
        conversation_id="conv-change",
    )
    state = orch.state_manager.get_state("stu-2", "conv-change")
    assert state.no_advice_requested is True

    orch.orchestrate_turn(
        student_id="stu-2",
        authenticated_student_id="stu-2",
        message="Okay, you can give me advice now. I'm feeling overwhelmed.",
        conversation_id="conv-change",
    )
    assert state.no_advice_requested is False

    second_call_kwargs = client.models.generate_content.call_args_list[-1].kwargs
    final_user_text = second_call_kwargs["contents"][-1]["parts"][0]["text"]
    assert "NO ADVICE" not in final_user_text


def test_3_english_followed_by_single_sinhala_does_not_lock_permanently():
    client = _mock_gemini_client("මම ඔබට සවන් දෙමින් ඉන්නවා.")
    orch, _ = _build_orchestrator(client)

    # Two English turns establish English
    orch.orchestrate_turn("stu-3", "stu-3", "I feel a bit stressed today.", conversation_id="conv-lang")
    orch.orchestrate_turn("stu-3", "stu-3", "School has been really busy.", conversation_id="conv-lang")
    state = orch.state_manager.get_state("stu-3", "conv-lang")
    assert state.language_preference == "English"

    # Single Sinhala turn must NOT permanently flip language_preference to Sinhala
    orch.orchestrate_turn("stu-3", "stu-3", "මට ගොඩක් මහන්සියි.", conversation_id="conv-lang")
    assert state.language_preference == "English"


def test_4_singlish_conversation_continuity():
    client = _mock_gemini_client("Exams nisa stress vena eka saamanya deyak.")
    orch, _ = _build_orchestrator(client)

    orch.orchestrate_turn(
        "stu-4", "stu-4",
        "Mata hariyata stress wela inne exam nisa.",
        conversation_id="conv-singlish",
    )
    state = orch.state_manager.get_state("stu-4", "conv-singlish")
    # Single Singlish turn does not prematurely lock permanent preference
    assert state.language_preference is None

    # Second consecutive Singlish turn confirms Singlish preference
    orch.orchestrate_turn(
        "stu-4", "stu-4",
        "Mage hithata godak barak danenawa dan.",
        conversation_id="conv-singlish",
    )
    assert state.language_preference == "Singlish"

    # Subsequent neutral/short turn still passes Singlish preference to GeneralEmpathy prompt
    orch.orchestrate_turn(
        "stu-4", "stu-4",
        "Hmm okay.",
        conversation_id="conv-singlish",
    )
    last_kwargs = client.models.generate_content.call_args_list[-1].kwargs
    final_user_text = last_kwargs["contents"][-1]["parts"][0]["text"]
    assert "[LANGUAGE PREFERENCE: Respond in Singlish.]" in final_user_text


def test_5_and_6_switch_general_to_seek_and_back():
    client = _mock_gemini_client("That sounds really stressful right now.")
    orch, _ = _build_orchestrator(client)

    # 5. General conversation -> SEEK learning
    orch.orchestrate_turn("stu-5", "stu-5", "I'm stressed about my exams.", conversation_id="conv-switch")
    state = orch.state_manager.get_state("stu-5", "conv-switch")
    assert state.interaction_mode == "general"
    assert state.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT

    planner_out = LearningPlannerOutput(
        skill={"id": "skill_03", "title": "Emotional Awareness"},
        learning_objective={"id": "obj_03_01", "objective_id": "obj_03_01", "title": "Understanding Emotions"},
        recommended_activity={"id": "act_03_01", "title": "Notice Triggers", "type": "reflection", "interaction_type": "reflective"},
        relevant_chunks=[{"id": "c1", "content": "Emotional awareness helps us recognize triggers."}],
        recommended_next_action="proceed_to_activity",
        detected_emotion="calm",
        pending_objectives_count=5,
    )
    tutor_out = TutorOutput(
        answer="Emotional awareness is noticing your emotions as they arise.",
        suggested_questions=["How do triggers work?"],
        steps=[
            {"step": 1, "type": "direct_answer", "content": "Emotional awareness is noticing your emotions."},
            {"step": 2, "type": "learning_objective", "content": "Recognize triggers early."},
            {"step": 3, "type": "activity", "content": "Try this reflection.", "activity": {"id": "act_03_01", "title": "Notice Triggers", "type": "reflection", "interaction_type": "reflective"}},
            {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "Awareness helps?", "options": ["True", "False"], "correct_answer": True},
        ],
        skill_id="skill_03",
        objective_id="obj_03_01",
    )

    with patch.object(orch.planner_agent, "execute", return_value=planner_out), \
         patch.object(orch.tutor_agent, "execute", side_effect=lambda inp, state=None: (setattr(state, "current_learning_stage", LearningStage.TUTORING) if state else None) or tutor_out):
        payload, status = orch.orchestrate_turn(
            "stu-5", "stu-5", "What is Emotional Awareness?", conversation_id="conv-switch"
        )
        assert status == 200
        assert payload["active_agent"] == "tutor_agent"
        assert state.interaction_mode == "seek_learning"
        assert state.current_skill_id == "skill_03"
        assert state.current_objective_id == "obj_03_01"
        assert state.current_learning_stage == LearningStage.TUTORING

    # 6. SEEK learning -> general conversation
    payload2, status2 = orch.orchestrate_turn(
        "stu-5", "stu-5", "My friend is upset with me.", conversation_id="conv-switch"
    )
    assert status2 == 200
    assert payload2["active_agent"] == "general_empathy_agent"
    assert state.interaction_mode == "general"
    assert state.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT


def test_7_greeting_preserves_preferences_and_learning_state():
    client = _mock_gemini_client("I'm listening.")
    orch, _ = _build_orchestrator(client)

    orch.orchestrate_turn("stu-7", "stu-7", "No advice please, just listen.", conversation_id="conv-greet")
    orch.orchestrate_turn("stu-7", "stu-7", "Speak in Sinhala please.", conversation_id="conv-greet")
    state = orch.state_manager.get_state("stu-7", "conv-greet")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_01"
    state.current_learning_stage = LearningStage.TUTORING
    state.interaction_mode = "seek_learning"

    payload, status = orch.orchestrate_turn("stu-7", "stu-7", "Hi", conversation_id="conv-greet")
    assert status == 200
    assert payload["learning_context"]["status"] == "greeting"
    assert state.no_advice_requested is True
    assert state.language_preference == "Sinhala"
    assert state.current_skill_id == "skill_01"
    assert state.current_objective_id == "obj_01_01"
    assert state.current_learning_stage == LearningStage.TUTORING
    assert state.interaction_mode == "seek_learning"


def test_8_completed_response_does_not_reset_learning_state():
    client = _mock_gemini_client("Take your time, I am right here.")
    orch, _ = _build_orchestrator(client)

    # Emotional support response completes without setting LearningStage.COMPLETED
    _, status = orch.orchestrate_turn(
        "stu-8", "stu-8", "I had a rough day today.", conversation_id="conv-lifecycle"
    )
    assert status == 200
    state = orch.state_manager.get_state("stu-8", "conv-lifecycle")
    assert state.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT
    assert state.current_learning_stage != LearningStage.COMPLETED

    # Serialization roundtrip preserves Phase 1 state fields
    serialized = state.to_dict()
    restored = AgentState.from_dict(serialized)
    assert restored.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT
    assert restored.interaction_mode == "general"
    assert restored.no_advice_requested is False
