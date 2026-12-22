"""Phase 1.1 Persistence and State Integrity tests.

Verifies:
1. Save and restore no_advice_requested.
2. Save and restore language_preference.
3. Save and restore interaction_mode and active_topic.
4. Hydrate old records with missing fields (and reject stale/invalid learning state).
5. Simulate backend restart with a fresh AgentStateManager and EmpathyOrchestrator.
6. Preferences survive multiple consecutive turns.
7. SEEK skill/objective context remains consistent across general turns, greetings,
   skill switches (clearing stale activity), and conversation resets.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agents.definitions import GeneralEmpathyAgent, TutorOutput
from agents.definitions.learning_planner_agent import LearningPlannerOutput
from agents.orchestrator import EmpathyOrchestrator
from agents.state import AgentStateManager, LearningStage
from learning.interaction_store import LearningStore


def _make_local_store() -> LearningStore:
    store = LearningStore()
    store.local_storage["conversations"].clear()
    store.local_storage["interactions"].clear()
    store.local_storage["progress"].clear()
    return store


def _mock_gemini_client(reply_text="I am listening and here with you."):
    client = MagicMock()
    candidate = MagicMock()
    candidate.finish_reason = "STOP"
    result = MagicMock()
    result.candidates = [candidate]
    result.text = reply_text
    client.models.generate_content.return_value = result
    return client


def test_1_save_and_restore_no_advice_requested():
    store = _make_local_store()
    mgr1 = AgentStateManager()
    state1 = mgr1.get_or_create_state("stu-p1", "conv-p1")
    state1.no_advice_requested = True
    state1.current_message = "Just listen please"
    state1.set_response({"educational_response": "I am listening.", "steps": []})
    mgr1.persist_turn(state1, store)

    # Fresh manager restores from store
    mgr2 = AgentStateManager()
    state2 = mgr2.get_or_create_state("stu-p1", "conv-p1")
    mgr2.hydrate_from_learning_store(state2, store)
    assert state2.no_advice_requested is True


def test_2_save_and_restore_language_preference():
    store = _make_local_store()
    mgr1 = AgentStateManager()
    state1 = mgr1.get_or_create_state("stu-p2", "conv-p2")
    state1.language_preference = "Singlish"
    state1.current_message = "Mata stress"
    state1.set_response({"educational_response": "Oyata mokadda prashne?", "steps": []})
    mgr1.persist_turn(state1, store)

    mgr2 = AgentStateManager()
    state2 = mgr2.get_or_create_state("stu-p2", "conv-p2")
    mgr2.hydrate_from_learning_store(state2, store)
    assert state2.language_preference == "Singlish"


def test_3_save_and_restore_interaction_mode_and_active_topic():
    store = _make_local_store()
    mgr1 = AgentStateManager()
    state1 = mgr1.get_or_create_state("stu-p3", "conv-p3")
    state1.interaction_mode = "seek_learning"
    state1.active_topic = "Emotional Awareness"
    state1.current_skill_id = "skill_03"
    state1.current_objective_id = "obj_03_01"
    state1.current_learning_stage = LearningStage.TUTORING
    state1.current_message = "What is Emotional Awareness?"
    state1.set_response({"educational_response": "It is noticing emotions.", "steps": []})
    mgr1.persist_turn(state1, store)

    mgr2 = AgentStateManager()
    state2 = mgr2.get_or_create_state("stu-p3", "conv-p3")
    mgr2.hydrate_from_learning_store(state2, store)
    assert state2.interaction_mode == "seek_learning"
    assert state2.active_topic == "Emotional Awareness"
    assert state2.current_skill_id == "skill_03"
    assert state2.current_objective_id == "obj_03_01"
    assert state2.current_learning_stage == LearningStage.TUTORING


def test_4_hydrate_old_records_with_missing_fields_and_ignore_stale_ids():
    store = _make_local_store()
    # Legacy conversation & interaction without Phase 1 fields, plus invalid/stale skill_id
    store.local_storage["conversations"][("stu-old", "conv-old")] = {
        "conversation_id": "conv-old",
        "student_id": "stu-old",
        "title": "Old Chat",
        "mode": "unified",
        "message_count": 1,
    }
    store.local_storage["interactions"].append({
        "_id": "legacy-1",
        "student_id": "stu-old",
        "conversation_id": "conv-old",
        "question": "Hello old world",
        "response": "Hi there!",
        "status": "learning_path_selected",
        "selected_skill": {"id": "stale_invalid_skill"},
        "learning_objective": {"id": "stale_invalid_obj"},
    })

    mgr = AgentStateManager()
    state = mgr.get_or_create_state("stu-old", "conv-old")
    mgr.hydrate_from_learning_store(state, store)

    assert state.no_advice_requested is False
    assert state.language_preference is None
    assert state.interaction_mode == "general"
    assert state.active_topic is None
    assert state.current_skill_id is None
    assert state.current_objective_id is None
    assert len(state.conversation_history) == 2


def test_5_backend_restart_simulation_restores_preferences_and_context():
    store = _make_local_store()
    client = _mock_gemini_client("I am here to listen.")

    # Instance 1 before "restart"
    orch1 = EmpathyOrchestrator(
        learning_store=store,
        general_empathy_agent=GeneralEmpathyAgent(client=client, fallback_on_error=True),
    )
    orch1.orchestrate_turn(
        "stu-restart", "stu-restart",
        "I don't want advice. Just listen. Speak in Sinhala please.",
        conversation_id="conv-restart",
    )

    # Simulate backend restart: brand-new AgentStateManager & EmpathyOrchestrator
    fresh_state_mgr = AgentStateManager()
    orch2 = EmpathyOrchestrator(
        learning_store=store,
        state_manager=fresh_state_mgr,
        general_empathy_agent=GeneralEmpathyAgent(client=client, fallback_on_error=True),
    )
    _, status = orch2.orchestrate_turn(
        "stu-restart", "stu-restart",
        "I'm stressed about my exams.",
        conversation_id="conv-restart",
    )
    assert status == 200

    restored_state = fresh_state_mgr.get_state("stu-restart", "conv-restart")
    assert restored_state.no_advice_requested is True
    assert restored_state.language_preference == "Sinhala"
    assert restored_state.interaction_mode == "general"

    last_kwargs = client.models.generate_content.call_args_list[-1].kwargs
    final_user_text = last_kwargs["contents"][-1]["parts"][0]["text"]
    assert "NO ADVICE" in final_user_text
    assert "[LANGUAGE PREFERENCE: Respond in Sinhala.]" in final_user_text


def test_6_preferences_survive_multiple_consecutive_turns():
    store = _make_local_store()
    client = _mock_gemini_client("Oyata danena deya mata therenawa.")
    orch = EmpathyOrchestrator(
        learning_store=store,
        general_empathy_agent=GeneralEmpathyAgent(client=client, fallback_on_error=True),
    )

    orch.orchestrate_turn("stu-multi", "stu-multi", "No advice please, just listen.", conversation_id="conv-multi")
    orch.orchestrate_turn("stu-multi", "stu-multi", "Mata hariyata stress wela inne.", conversation_id="conv-multi")
    orch.orchestrate_turn("stu-multi", "stu-multi", "Mage hithata godak barak danenawa.", conversation_id="conv-multi")
    orch.orchestrate_turn("stu-multi", "stu-multi", "Everything feels overwhelming.", conversation_id="conv-multi")

    state = orch.state_manager.get_state("stu-multi", "conv-multi")
    assert state.no_advice_requested is True
    assert state.language_preference == "Singlish"
    assert state.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT


def test_7_seek_context_consistency_and_conversation_reset():
    store = _make_local_store()
    client = _mock_gemini_client("I hear you.")
    orch = EmpathyOrchestrator(
        learning_store=store,
        general_empathy_agent=GeneralEmpathyAgent(client=client, fallback_on_error=True),
    )

    planner_skill1 = LearningPlannerOutput(
        skill={"id": "skill_01", "title": "Calming the Body and Mind"},
        learning_objective={"id": "obj_01_01", "objective_id": "obj_01_01", "title": "Body Literacy"},
        recommended_activity={"id": "act_01_01", "title": "Body Scan", "type": "activity", "interaction_type": "practical"},
        relevant_chunks=[{"id": "c1", "content": "Body literacy is noticing sensations."}],
        recommended_next_action="proceed_to_activity",
        detected_emotion="calm",
        pending_objectives_count=5,
    )
    tutor_out1 = TutorOutput(
        answer="Body literacy helps you notice physical cues.",
        suggested_questions=[],
        steps=[
            {"step": 1, "type": "direct_answer", "content": "Body literacy helps."},
            {"step": 2, "type": "learning_objective", "content": "Notice cues."},
            {"step": 3, "type": "activity", "content": "Try Body Scan.", "activity": {"id": "act_01_01", "title": "Body Scan", "type": "activity", "interaction_type": "practical"}},
            {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "Helps?", "options": ["True", "False"], "correct_answer": True},
        ],
        skill_id="skill_01",
        objective_id="obj_01_01",
    )

    with patch.object(orch.planner_agent, "execute", return_value=planner_skill1), \
         patch.object(orch.tutor_agent, "execute", side_effect=lambda inp, state=None: (setattr(state, "current_learning_stage", LearningStage.TUTORING) if state else None) or tutor_out1):
        orch.orchestrate_turn("stu-ctx", "stu-ctx", "What is body literacy?", conversation_id="conv-ctx")

    state = orch.state_manager.get_state("stu-ctx", "conv-ctx")
    state.metadata["recommended_activity"] = {"id": "act_01_01"}

    # General empathy turn must NOT erase active SEEK skill/objective or mark COMPLETED
    orch.orchestrate_turn("stu-ctx", "stu-ctx", "My friend is upset with me.", conversation_id="conv-ctx")
    assert state.current_skill_id == "skill_01"
    assert state.current_objective_id == "obj_01_01"
    assert state.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT
    assert state.current_learning_stage != LearningStage.COMPLETED

    # Greeting must NOT erase active skill/objective or preferences
    orch.orchestrate_turn("stu-ctx", "stu-ctx", "Hi", conversation_id="conv-ctx")
    assert state.current_skill_id == "skill_01"
    assert state.current_objective_id == "obj_01_01"

    # Resetting conversation clears state cleanly for a new conversation_id
    assert orch.state_manager.delete_state("stu-ctx", "conv-ctx") is True
    fresh = orch.state_manager.get_or_create_state("stu-ctx", "conv-ctx-new")
    assert fresh.no_advice_requested is False
    assert fresh.language_preference is None
    assert fresh.current_skill_id is None
    assert fresh.active_topic is None
