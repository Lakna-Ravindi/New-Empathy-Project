"""Phase 1 regression tests for Empathy Guru objective-wise learning flow."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from agents.definitions.learning_planner_agent import LearningPlannerAgent, LearningPlannerInput
from agents.orchestrator import EmpathyOrchestrator
from agents.router import AgentRouter, StudentIntent
from agents.state import AgentState, LearningStage
from agents.tools.curriculum_tools import retrieve_approved_seek_content
from learning.gemini_responder import _fallback_response
from learning.progress_service import ProgressService


class _InMemoryLearningStore:
    """Minimal in-memory LearningStore for deterministic orchestrator tests."""

    def __init__(self):
        self.interactions: List[Dict[str, Any]] = []
        self.progress: Dict[tuple, Dict[str, Any]] = {}
        self.conversations: Dict[tuple, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []

    def get_all_progress(self, student_id: str) -> List[Dict[str, Any]]:
        return [dict(doc) for (sid, _), doc in self.progress.items() if sid == student_id]

    def get_progress(self, student_id: str, skill_id: str) -> Dict[str, Any]:
        key = (student_id, skill_id)
        if key not in self.progress:
            self.progress[key] = {
                "student_id": student_id,
                "skill_id": skill_id,
                "completed_item_ids": [],
                "completed_objective_ids": [],
                "quiz_scores": {},
                "learning_events": [],
            }
        return dict(self.progress[key])

    def save_interaction(
        self,
        student_id: str,
        learning_context: Dict[str, Any],
        educational_response: str,
        learning_steps: Optional[List[Dict[str, Any]]] = None,
        conversation_id: str = "default",
        conversation_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        iid = f"int_{uuid4().hex[:10]}"
        self.interactions.append({
            "_id": iid,
            "student_id": student_id,
            "conversation_id": conversation_id,
            "learning_context": learning_context,
            "educational_response": educational_response,
            "learning_steps": learning_steps or [],
            "conversation_state": conversation_state or {},
        })
        if conversation_state is not None:
            self.conversations[(student_id, conversation_id)] = {
                "student_id": student_id,
                "conversation_id": conversation_id,
                "conversation_state": conversation_state,
            }
        return iid

    def get_interaction(self, student_id: str, interaction_id: str):
        for doc in self.interactions:
            if doc["student_id"] == student_id and doc["_id"] == interaction_id:
                return doc
        return None

    def get_conversation(self, student_id: str, conversation_id: str, message_limit: int = 200):
        return self.conversations.get((student_id, conversation_id))

    def list_interactions(self, student_id: str, limit: int = 100, conversation_id: Optional[str] = None):
        return [
            i for i in self.interactions
            if i["student_id"] == student_id
            and (conversation_id is None or i["conversation_id"] == conversation_id)
        ][-limit:]

    def record_learning_event(self, student_id, skill_id, item_id, objective_id=None, source="chatbot", status="introduced"):
        self.events.append({
            "student_id": student_id,
            "skill_id": skill_id,
            "item_id": item_id,
            "objective_id": objective_id,
            "source": source,
            "status": status,
        })

    def complete_item(self, student_id, skill_id, item_id, objective_id=None, item_type="activity", quiz_score=None, source="chatbot", **kwargs):
        doc = self.get_progress(student_id, skill_id)
        if item_id and item_id not in doc["completed_item_ids"]:
            doc["completed_item_ids"].append(item_id)
        if objective_id and objective_id not in doc["completed_objective_ids"]:
            doc["completed_objective_ids"].append(objective_id)
        if quiz_score is not None and objective_id:
            doc["quiz_scores"][objective_id] = quiz_score
        self.progress[(student_id, skill_id)] = doc
        return doc


def test_retrieve_approved_seek_content_strict_objective():
    chunks = retrieve_approved_seek_content(
        query="Can you explain this in simpler words?",
        skill_id="skill_01",
        objective_id="obj_01_03",
        limit=5,
    )
    assert chunks, "Expected approved chunks for obj_01_03"
    assert all(c["skill_id"] == "skill_01" for c in chunks)
    assert all(c["objective_id"] == "obj_01_03" for c in chunks)


def test_router_learning_followup_without_question_mark_not_quiz():
    state = AgentState(student_id="stu_1", conversation_id="c_1")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_03"
    state.current_learning_stage = LearningStage.TUTORING
    state.interaction_mode = "seek_learning"
    state.metadata["pending_practice_check"] = {
        "question": "True or False: The resilient zone means zero stress.",
        "correct_answer": False,
    }

    res = AgentRouter.classify_intent("Give me an example", state=state)
    assert res["intent"] == StudentIntent.CURRICULUM_INQUIRY.value
    assert res["route_target"] == "tutor_agent"
    assert res["is_learning_followup"] is True


def test_planner_next_objective_stays_in_current_skill():
    store = _InMemoryLearningStore()
    from agents.tools.progress_tools import set_default_learning_store, set_default_progress_service
    set_default_learning_store(store)
    set_default_progress_service(ProgressService())

    state = AgentState(student_id="stu_next", conversation_id="c_next")
    state.current_skill_id = "skill_01"
    state.current_objective_id = "obj_01_01"

    planner = LearningPlannerAgent()
    out = planner.execute(
        LearningPlannerInput(
            student_id="stu_next",
            authenticated_student_id="stu_next",
            student_question="Move to the next objective",
            current_skill_id="skill_01",
        ),
        state=state,
    )
    assert out.skill["id"] == "skill_01"
    assert out.learning_objective["id"] != "obj_01_01"
    assert out.learning_objective["id"].startswith("obj_01_")


def test_planner_activity_strictly_matches_target_objective():
    store = _InMemoryLearningStore()
    from agents.tools.progress_tools import set_default_learning_store, set_default_progress_service
    set_default_learning_store(store)
    set_default_progress_service(ProgressService())

    state = AgentState(student_id="stu_act", conversation_id="c_act")
    planner = LearningPlannerAgent()
    out = planner.execute(
        LearningPlannerInput(
            student_id="stu_act",
            authenticated_student_id="stu_act",
            student_question="What is the resilient zone?",
        ),
        state=state,
    )
    assert out.learning_objective["id"] == "obj_01_03"
    if out.recommended_activity:
        assert out.recommended_activity.get("objective_id") == "obj_01_03"


def test_orchestrator_sets_and_clears_pending_reflection(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    store = _InMemoryLearningStore()
    orch = EmpathyOrchestrator(learning_store=store, progress_service=ProgressService())
    sid = "stu_ref"
    cid = "conv_ref"

    # obj_04_02 has reflective activity/reflection_04_02: ask about Thinking Traps
    p1, s1 = orch.orchestrate_turn(sid, sid, "What are thinking traps and how do they impact well-being?", answer_style="short", conversation_id=cid)
    assert s1 == 200
    state = orch.state_manager.get_state(sid, cid)
    assert state.metadata.get("pending_reflection"), "Expected pending_reflection to be set for reflective activity"

    # Submit a plain-text reflection (no explicit 'Reflection:' prefix)
    p2, s2 = orch.orchestrate_turn(
        sid,
        sid,
        "I noticed that getting a new phone made me happy for a week and then the feeling faded.",
        answer_style="short",
        conversation_id=cid,
    )
    assert s2 == 200
    assert p2["active_agent"] == "assessment_agent"
    assert not state.metadata.get("pending_reflection")


def test_quick_check_preserves_required_activity_gate_cleanly(monkeypatch):
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    store = _InMemoryLearningStore()
    orch = EmpathyOrchestrator(learning_store=store, progress_service=ProgressService())
    sid = "stu_gate"
    cid = "conv_gate"

    p1, s1 = orch.orchestrate_turn(sid, sid, "What is the resilient zone?", answer_style="short", conversation_id=cid)
    assert s1 == 200
    state = orch.state_manager.get_state(sid, cid)
    state.metadata["pending_practice_check"] = {
        "interaction_id": p1["interaction_id"],
        "skill_id": p1["learning_context"]["skill"]["id"],
        "objective_id": p1["learning_context"]["learning_objective"]["id"],
        "activity_id": p1["learning_context"]["recommended_activity"].get("progress_item_id")
        or p1["learning_context"]["recommended_activity"].get("id"),
        "question": "True or false: The resilient zone is a state of balance.",
        "options": ["True", "False"],
        "correct_answer": True,
    }
    pending_pc = state.metadata["pending_practice_check"]
    correct_ans = "True" if pending_pc["correct_answer"] is True else "False"

    p2, s2 = orch.orchestrate_turn(sid, sid, correct_ans, answer_style="short", conversation_id=cid)
    assert s2 == 200
    assert p2["active_agent"] == "assessment_agent"
    assert p2["assessment"]["objective_completed"] is False
    assert p2["assessment"]["progress_mutation_applied"] is False
    assert "Tool 'update_student_progress' failed" not in p2["educational_response"]


def test_resume_learning_preserves_active_skill_and_objective(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    store = _InMemoryLearningStore()
    orch = EmpathyOrchestrator(learning_store=store, progress_service=ProgressService())
    sid = "stu_resume"
    cid = "conv_resume"

    p1, _ = orch.orchestrate_turn(sid, sid, "What is the resilient zone?", answer_style="short", conversation_id=cid)
    assert p1["learning_context"]["learning_objective"]["id"] == "obj_01_03"

    # Interrupt with emotional distress / unrelated conversation
    p2, _ = orch.orchestrate_turn(
        sid,
        sid,
        "I am feeling really stressed and overwhelmed about my exams today.",
        answer_style="short",
        conversation_id=cid,
    )
    assert p2["active_agent"] == "general_empathy_agent"

    # Resume learning
    p3, _ = orch.orchestrate_turn(sid, sid, "Okay, I'm ready to continue learning.", answer_style="short", conversation_id=cid)
    assert p3["active_agent"] == "tutor_agent"
    assert p3["learning_context"]["skill"]["id"] == "skill_01"
    assert p3["learning_context"]["learning_objective"]["id"] == "obj_01_03"


def test_fallback_response_avoids_duplicate_direct_answer_and_objective():
    lc = {
        "student_question": "What is body literacy?",
        "learning_objective": {"id": "obj_01_01", "title": "Body Literacy – Recognize bodily sensations and emotional states."},
        "recommended_activity": {"id": "activity_01_01_viva_bodymap", "title": "Viva Voce Body Map", "type": "activity", "content": "Notice your sensations."},
        "question_relevant_content": [
            {"id": "c1", "content": "Body literacy is the ability to understand and interpret sensations in our bodies."},
        ],
    }
    res = _fallback_response(lc, answer_style="short")
    assert len(res["steps"]) == 1
    assert res["steps"][0]["type"] == "direct_answer"
    assert res["steps"][0]["content"] == res["answer"]
