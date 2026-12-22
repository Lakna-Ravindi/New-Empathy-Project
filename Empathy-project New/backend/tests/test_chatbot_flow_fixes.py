"""Regression tests for EmpathyGuru chatbot flow fixes (routing, hydration, pending_reflection)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from agents.orchestrator import EmpathyOrchestrator
from agents.router import AgentRouter, StudentIntent
from agents.state import AgentState, LearningStage


def test_clarification_phrases_route_to_tutor_not_practice_check():
    state = AgentState(student_id="stu-1", conversation_id="conv-clarify")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_03"
    state.current_learning_stage = LearningStage.TUTORING
    state.interaction_mode = "seek_learning"
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-1",
        "skill_id": "skill_01",
        "objective_id": "obj_01_03",
        "question": "True or false: The resilient zone means zero stress.",
        "correct_answer": False,
    }

    for phrase in (
        "I don't understand this part",
        "I'm confused about the second part",
        "Explain it differently please",
        "Can you clarify what that means",
        "It doesn't make sense to me",
    ):
        decision = AgentRouter.classify_intent(phrase, state=state)
        assert decision["intent"] == StudentIntent.CURRICULUM_INQUIRY.value, phrase
        assert decision["route_target"] == "tutor_agent", phrase
        assert decision.get("is_learning_followup") is True, phrase


def test_cold_state_hydrates_from_learning_store_even_when_history_is_sent(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    mock_store = MagicMock()
    mock_store.get_all_progress.return_value = []
    mock_store.get_progress.return_value = {
        "student_id": "stu-hydrate",
        "skill_id": "skill_01",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }
    mock_store.get_conversation.return_value = {
        "conversation": {
            "conversation_id": "conv-reopen",
            "current_skill_id": "skill_01",
            "current_objective_id": "obj_01_03",
            "current_learning_stage": "tutoring",
            "interaction_mode": "seek_learning",
        }
    }
    mock_store.list_interactions.return_value = [
        {
            "_id": "int-prev",
            "conversation_id": "conv-reopen",
            "question": "What is the resilient zone?",
            "response": "The resilient zone is your balanced state.",
            "selected_skill": {"id": "skill_01", "title": "Skill 1"},
            "learning_objective": {"id": "obj_01_03", "objective_id": "obj_01_03"},
        }
    ]
    mock_store.save_interaction.return_value = "int-new"

    orch = EmpathyOrchestrator(learning_store=mock_store)
    payload, status = orch.orchestrate_turn(
        student_id="stu-hydrate",
        authenticated_student_id="stu-hydrate",
        message="Explain this differently",
        conversation_id="conv-reopen",
        history=[
            {"role": "user", "content": "What is the resilient zone?"},
            {"role": "assistant", "content": "The resilient zone is your balanced state."},
        ],
    )

    assert status == 200
    assert payload["active_agent"] == "tutor_agent"
    assert payload["learning_context"]["skill"]["id"] == "skill_01"
    assert payload["learning_context"]["learning_objective"]["id"] == "obj_01_03"


def test_new_objective_title_after_self_compassion_routes_to_tutor_not_practice_check(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    mock_store = MagicMock()
    mock_store.get_all_progress.return_value = []
    mock_store.get_progress.return_value = {
        "student_id": "stu-obj-switch",
        "skill_id": "skill_04",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }
    mock_store.get_conversation.return_value = None
    mock_store.list_interactions.return_value = []
    mock_store.save_interaction.return_value = "int-switch"

    orch = EmpathyOrchestrator(learning_store=mock_store)
    p1, s1 = orch.orchestrate_turn(
        student_id="stu-obj-switch",
        authenticated_student_id="stu-obj-switch",
        message="Define self-compassion.",
        conversation_id="conv-switch",
    )
    assert s1 == 200
    assert p1["active_agent"] == "tutor_agent"
    assert p1["learning_context"]["learning_objective"]["id"] == "obj_04_01"

    p2, s2 = orch.orchestrate_turn(
        student_id="stu-obj-switch",
        authenticated_student_id="stu-obj-switch",
        message="Identify the different thinking traps and how they impact well-being.",
        conversation_id="conv-switch",
    )
    assert s2 == 200
    assert p2["active_agent"] == "tutor_agent"
    assert p2["learning_context"]["skill"]["id"] == "skill_04"
    assert p2["learning_context"]["learning_objective"]["id"] == "obj_04_02"


def test_genuine_quick_check_answers_still_route_to_assessment_agent():
    state = AgentState(student_id="stu-qc", conversation_id="conv-qc")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_02"
    state.current_learning_stage = LearningStage.TUTORING
    state.metadata["pending_practice_check"] = {
        "interaction_id": "int-1",
        "skill_id": "skill_01",
        "objective_id": "obj_01_02",
        "question": "True or false: Body literacy involves noticing sensations.",
        "options": ["True", "False"],
        "correct_answer": True,
    }

    tf_decision = AgentRouter.classify_intent("True", state=state)
    assert tf_decision["intent"] == StudentIntent.PRACTICE_CHECK.value
    assert tf_decision["route_target"] == "assessment_agent"

    sem_decision = AgentRouter.classify_intent("It is the zone where we feel balanced and calm", state=state)
    assert sem_decision["intent"] == StudentIntent.PRACTICE_CHECK.value
    assert sem_decision["route_target"] == "assessment_agent"


def _make_offline_store():
    from unittest.mock import patch
    from learning.interaction_store import LearningStore

    with patch("learning.interaction_store.MongoClient", side_effect=Exception("offline-test")):
        store = LearningStore(uri="mongodb://invalid-test:27017", database_name="test_db")
    store._check_or_reconnect = lambda: False
    return store


def test_pending_quick_check_survives_restart_retry_completion_and_duplicate(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "false")
    store = _make_offline_store()
    sid = "STU-RESTART-QC"
    cid = "conv-restart-qc"

    orch1 = EmpathyOrchestrator(learning_store=store)
    p1, s1 = orch1.orchestrate_turn(sid, sid, "What is the resilient zone?", conversation_id=cid)
    assert s1 == 200
    assert p1["active_agent"] == "tutor_agent"
    state1 = orch1.state_manager.get_state(sid, cid)
    correct_str = "True" if state1.metadata["pending_practice_check"]["correct_answer"] is True else "False"
    wrong_str = "False" if correct_str == "True" else "True"

    # Restart 1: new orchestrator + empty AgentStateManager, submit incorrect answer -> stays pending
    orch2 = EmpathyOrchestrator(learning_store=store)
    p_wrong, s_wrong = orch2.orchestrate_turn(sid, sid, wrong_str, conversation_id=cid)
    assert s_wrong == 200
    assert p_wrong["active_agent"] == "assessment_agent"
    assert p_wrong["assessment"]["outcome"] == "incorrect"
    assert orch2.state_manager.get_state(sid, cid).metadata.get("pending_practice_check") is not None

    # Restart 2: submit correct answer -> completes & clears pending_practice_check
    orch3 = EmpathyOrchestrator(learning_store=store)
    p_ok, s_ok = orch3.orchestrate_turn(sid, sid, correct_str, conversation_id=cid)
    assert s_ok == 200
    assert p_ok["active_agent"] == "assessment_agent"
    assert p_ok["assessment"]["outcome"] == "correct"
    assert p_ok["assessment"]["verified"] is True
    assert orch3.state_manager.get_state(sid, cid).metadata.get("pending_practice_check") is None

    # Restart 3: duplicate submission returns duplicate_submission=True; unrelated check returns assessment_not_pending
    orch4 = EmpathyOrchestrator(learning_store=store)
    p_dup, s_dup = orch4.orchestrate_turn(sid, sid, correct_str, conversation_id=cid)
    assert s_dup == 200
    assert p_dup["duplicate_submission"] is True
    assert p_dup["assessment"]["outcome"] == "correct"
    assert orch4.state_manager.get_state(sid, cid).metadata.get("pending_practice_check") is None

    orch5 = EmpathyOrchestrator(learning_store=store)
    p_after, s_after = orch5.orchestrate_turn(sid, sid, f"answer: {wrong_str}", conversation_id=cid)
    assert s_after == 200
    assert p_after["assessment_status"] == "assessment_not_pending"


def test_pending_reflection_survives_restart_and_clears_on_completion(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    store = _make_offline_store()
    sid = "STU-RESTART-REFL"
    cid = "conv-restart-refl"

    orch1 = EmpathyOrchestrator(learning_store=store)
    p1, s1 = orch1.orchestrate_turn(
        sid,
        sid,
        "Identify the different thinking traps and how they impact well-being.",
        conversation_id=cid,
    )
    assert s1 == 200
    assert p1["active_agent"] == "tutor_agent"
    assert orch1.state_manager.get_state(sid, cid).metadata.get("pending_reflection") is not None

    # Restart 1: submit reflection -> AssessmentAgent evaluates & clears pending_reflection
    orch2 = EmpathyOrchestrator(learning_store=store)
    refl_text = "Reflection: Perfectionism makes me feel anxious when I make small mistakes."
    p2, s2 = orch2.orchestrate_turn(sid, sid, refl_text, conversation_id=cid)
    assert s2 == 200
    assert p2["active_agent"] == "assessment_agent"
    assert p2["assessment"]["outcome"] == "reflective_acknowledged"
    assert p2["assessment"]["verified"] is True
    assert orch2.state_manager.get_state(sid, cid).metadata.get("pending_reflection") is None

    # Restart 2: duplicate reflection returns duplicate_submission=True; new reflection is assessment_not_pending
    orch3 = EmpathyOrchestrator(learning_store=store)
    p_dup, s_dup = orch3.orchestrate_turn(sid, sid, refl_text, conversation_id=cid)
    assert s_dup == 200
    assert p_dup["duplicate_submission"] is True
    assert orch3.state_manager.get_state(sid, cid).metadata.get("pending_reflection") is None

    orch4 = EmpathyOrchestrator(learning_store=store)
    p_new, s_new = orch4.orchestrate_turn(
        sid,
        sid,
        "Reflection: Another unrelated reflection.",
        conversation_id=cid,
    )
    assert s_new == 200
    assert p_new["assessment_status"] == "assessment_not_pending"


def test_client_conversation_apis_never_expose_pending_assessment_or_correct_answer(monkeypatch):
    from unittest.mock import patch
    import server
    from auth import create_access_token

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    store = _make_offline_store()
    sid = "STU-CLIENT-SAFE"
    cid = "conv-client-safe"

    orch = EmpathyOrchestrator(learning_store=store)
    _, s1 = orch.orchestrate_turn(sid, sid, "What is the resilient zone?", conversation_id=cid)
    assert s1 == 200

    # Internal hydration still sees pending_practice_check
    internal = store.get_conversation(sid, cid, include_internal_state=True)
    assert isinstance(internal["conversation"].get("pending_practice_check"), dict)
    assert "correct_answer" in internal["conversation"]["pending_practice_check"]

    # Default store calls & HTTP APIs must strip pending_* and last_completed_assessment
    public_conv = store.get_conversation(sid, cid)
    for forbidden in ("pending_practice_check", "pending_reflection", "last_completed_assessment"):
        assert forbidden not in public_conv["conversation"]
    for listed in store.list_conversations(sid):
        for forbidden in ("pending_practice_check", "pending_reflection", "last_completed_assessment"):
            assert forbidden not in listed

    token = create_access_token({
        "_id": sid,
        "student_id": sid,
        "username": "stusafe",
        "email": "stusafe@example.com",
        "role": "student",
    })
    mock_user = {
        "_id": sid,
        "student_id": sid,
        "username": "stusafe",
        "email": "stusafe@example.com",
        "role": "student",
    }
    mock_auth = MagicMock()
    mock_auth.is_available = True
    mock_auth.is_token_revoked.return_value = False
    mock_auth.find_by_id.return_value = mock_user
    mock_auth.ensure_student_id.return_value = mock_user

    with patch.object(server, "learning_store", store), patch("auth.get_user_store", return_value=mock_auth):
        client = server.app.test_client()
        resp = client.get(f"/api/conversations/{cid}", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        conv_json = resp.get_json()["conversation"]
        for forbidden in ("pending_practice_check", "pending_reflection", "last_completed_assessment"):
            assert forbidden not in conv_json
