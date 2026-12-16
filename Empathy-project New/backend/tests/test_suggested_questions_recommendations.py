"""Tests for deterministic Next Objective + Another Incomplete Objective suggestions."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from agents.definitions.tutor_agent import TutorOutput
from agents.orchestrator import EmpathyOrchestrator
from agents.state import AgentStateManager
from learning.interaction_store import LearningStore
from learning.learning_recommendation_service import (
    recommend_objective_suggestions,
    select_objective_recommendations,
)
from learning.progress_service import ProgressService


class _InMemoryLearningStore(LearningStore):
    """Lightweight in-memory LearningStore for deterministic recommendation tests."""

    def __init__(self, progress_by_student=None):
        self._progress = progress_by_student or {}
        self._interactions = []

    def get_all_progress(self, student_id):
        return list(self._progress.get(student_id, []))

    def get_progress(self, student_id, skill_id):
        for doc in self._progress.get(student_id, []):
            if doc.get("skill_id") == skill_id:
                return dict(doc)
        return {"student_id": student_id, "skill_id": skill_id, "completed_item_ids": [], "completed_objective_ids": [], "quiz_scores": {}}

    def save_interaction(self, student_id, learning_context, educational_response, learning_steps, conversation_id="default", conversation_state=None):
        self._interactions.append({
            "student_id": student_id,
            "learning_context": learning_context,
            "educational_response": educational_response,
            "conversation_id": conversation_id,
        })
        return f"int_{len(self._interactions)}"

    def record_learning_event(self, **kwargs):
        return None

    def list_interactions(self, student_id, limit=20, conversation_id=None):
        return []


class _FailingLearningStore(_InMemoryLearningStore):
    def get_all_progress(self, student_id):
        raise RuntimeError("Database unavailable")


def _all_skill_completed_docs(progress_service: ProgressService):
    docs = []
    for chapter in progress_service.get_structure().get("chapters", []):
        docs.append({
            "skill_id": chapter["chapter_id"],
            "completed_objective_ids": [o["objective_id"] for o in chapter.get("objectives", [])],
            "completed_item_ids": [],
            "quiz_scores": {},
        })
    return docs


def test_next_and_another_incomplete_objective_in_curriculum_order():
    ps = ProgressService()
    # skill_01 canonical order: obj_01_01, obj_01_05, obj_01_02, obj_01_06, obj_01_03, obj_01_04
    result = select_objective_recommendations(
        student_id="stu_1",
        current_skill_id="skill_01",
        current_objective_id="obj_01_01",
        progress_service=ps,
        progress_documents=[],
    )

    assert result["next_objective"]["objective_id"] == "obj_01_05"
    assert result["another_objective"]["objective_id"] == "obj_01_02"
    assert len(result["suggested_questions"]) == 2
    assert result["suggested_questions"][0].startswith("Can you explain the next objective about ")
    assert result["suggested_questions"][1].startswith("Can you help me understand the objective about ")
    assert result["suggested_questions"][0] != result["suggested_questions"][1]


def test_skips_completed_objectives_and_excludes_current_objective():
    ps = ProgressService()
    # obj_01_05 (next after obj_01_01) and obj_01_02 are completed -> should pick obj_01_06 and obj_01_03
    docs = [{
        "skill_id": "skill_01",
        "completed_objective_ids": ["obj_01_05", "obj_01_02"],
        "completed_item_ids": [],
        "quiz_scores": {},
    }]
    result = select_objective_recommendations(
        student_id="stu_1",
        current_skill_id="skill_01",
        current_objective_id="obj_01_01",
        progress_service=ps,
        progress_documents=docs,
    )

    assert result["next_objective"]["objective_id"] == "obj_01_06"
    assert result["another_objective"]["objective_id"] == "obj_01_03"
    rec_ids = {result["next_objective"]["objective_id"], result["another_objective"]["objective_id"]}
    assert "obj_01_01" not in rec_ids
    assert "obj_01_05" not in rec_ids
    assert "obj_01_02" not in rec_ids


def test_only_one_eligible_incomplete_objective_remaining():
    ps = ProgressService()
    docs = _all_skill_completed_docs(ps)
    # Leave only obj_08_05 incomplete while current objective is obj_08_04
    for doc in docs:
        if doc["skill_id"] == "skill_08":
            doc["completed_objective_ids"] = [
                oid for oid in doc["completed_objective_ids"] if oid != "obj_08_05"
            ]

    result = select_objective_recommendations(
        student_id="stu_1",
        current_skill_id="skill_08",
        current_objective_id="obj_08_04",
        progress_service=ps,
        progress_documents=docs,
    )

    assert result["next_objective"]["objective_id"] == "obj_08_05"
    assert result["another_objective"] is None
    assert len(result["suggested_questions"]) == 1


def test_all_objectives_completed_returns_empty_suggestions():
    ps = ProgressService()
    docs = _all_skill_completed_docs(ps)

    result = select_objective_recommendations(
        student_id="stu_1",
        current_skill_id="skill_08",
        current_objective_id="obj_08_05",
        progress_service=ps,
        progress_documents=docs,
    )

    assert result["next_objective"] is None
    assert result["another_objective"] is None
    assert result["suggested_questions"] == []


def test_current_skill_completed_advances_to_other_incomplete_skills():
    ps = ProgressService()
    docs = [{
        "skill_id": "skill_01",
        "completed_objective_ids": [
            "obj_01_01", "obj_01_05", "obj_01_02", "obj_01_06", "obj_01_03", "obj_01_04"
        ],
        "completed_item_ids": [],
        "quiz_scores": {},
    }]

    result = select_objective_recommendations(
        student_id="stu_1",
        current_skill_id="skill_01",
        current_objective_id="obj_01_04",
        progress_service=ps,
        progress_documents=docs,
    )

    assert result["next_objective"]["skill_id"] == "skill_02"
    assert result["next_objective"]["objective_id"] == "obj_02_01"
    assert result["another_objective"]["skill_id"] == "skill_02"
    assert result["another_objective"]["objective_id"] == "obj_02_02"
    assert len(result["suggested_questions"]) == 2


def test_no_current_objective_uses_progress_and_curriculum_order():
    ps = ProgressService()
    docs = [{
        "skill_id": "skill_01",
        "completed_objective_ids": ["obj_01_01"],
        "completed_item_ids": [],
        "quiz_scores": {},
    }]

    result = select_objective_recommendations(
        student_id="stu_1",
        current_skill_id=None,
        current_objective_id=None,
        progress_service=ps,
        progress_documents=docs,
    )

    assert result["next_objective"]["objective_id"] == "obj_01_05"
    assert result["another_objective"]["objective_id"] == "obj_01_02"


def test_missing_or_unavailable_progress_data_falls_back_gracefully():
    ps = ProgressService()
    failing_store = _FailingLearningStore()

    suggestions = recommend_objective_suggestions(
        student_id="stu_missing",
        current_skill_id="skill_01",
        current_objective_id="obj_01_01",
        learning_store=failing_store,
        progress_service=ps,
    )

    assert len(suggestions) == 2
    assert "Vocabulary" in suggestions[0] or "vocabulary" in suggestions[0]
    assert suggestions[0] != suggestions[1]


def test_orchestrator_returns_deterministic_objective_suggestions_ignoring_tutor_gemini_suggestions():
    ps = ProgressService()
    store = _InMemoryLearningStore({
        "student_1": [{
            "skill_id": "skill_01",
            "completed_objective_ids": ["obj_01_05"],
            "completed_item_ids": [],
            "quiz_scores": {},
        }]
    })
    orchestrator = EmpathyOrchestrator(
        learning_store=store,
        progress_service=ps,
        state_manager=AgentStateManager(),
    )

    fake_tutor_output = TutorOutput(
        answer="Body literacy helps you recognize sensations.",
        suggested_questions=["Invented Gemini Question 1?", "Invented Gemini Question 2?"],
        steps=[
            {"step": 1, "type": "direct_answer", "content": "Direct answer."},
            {"step": 2, "type": "learning_objective", "content": "Objective content."},
            {"step": 3, "type": "activity", "content": "Try this.", "activity": {"id": "act_1", "title": "Act", "type": "activity", "interaction_type": "practical"}},
            {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "True?", "options": ["True", "False"], "correct_answer": True},
        ],
        skill_id="skill_01",
        objective_id="obj_01_01",
        is_fallback=False,
    )

    with patch.object(orchestrator.tutor_agent, "execute", return_value=fake_tutor_output):
        payload, status = orchestrator.orchestrate_turn(
            student_id="student_1",
            authenticated_student_id="student_1",
            message="What is body literacy?",
            answer_style="short",
            conversation_id="conv_sug_test",
        )

    assert status == 200
    suggestions = payload["suggested_questions"]
    assert len(suggestions) == 2
    # obj_01_05 is completed, so next after obj_01_01 is obj_01_02 (equilibrium) and then obj_01_06 (resilience zone)
    assert "equilibrium" in suggestions[0].lower()
    assert "resilience zone" in suggestions[1].lower()
    assert "Invented Gemini Question" not in suggestions[0]
