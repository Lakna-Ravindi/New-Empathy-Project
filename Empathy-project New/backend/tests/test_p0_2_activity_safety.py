"""P0.2 Backend Activity Safety Gate Enforcement tests.

Covers:
1. Normal activity reflection completes successfully via /api/progress/item-complete.
2. Sinhala free-text reflection (controlled test fixture) cannot bypass SafetyGate.
3. Singlish free-text reflection (controlled test fixture) cannot bypass SafetyGate.
4. English safety concern in reflection_text does not complete the activity.
5. Embedded activity reflection_responses is checked by SafetyGate.
6. Structured non-text activity/quiz answers still work normally without false-positive scanning.
"""

from __future__ import annotations

import json
import hashlib
from unittest.mock import MagicMock

import server
from auth import create_access_token


class _InMemorySafetyStore:
    def __init__(self):
        self.events = []
        self.count = 0
        self.restriction_active = False
        self.screening_required = False

    def get_status(self, student_id):
        return {
            "student_id": student_id,
            "qualifying_event_count": self.count,
            "restriction_active": self.restriction_active,
            "screening_required": self.screening_required,
            "screening_completed": False,
            "authorisation_status": "none",
        }

    def record_event(self, student_id, message, risk, request_id=None):
        self.count += 1
        if self.count >= 3:
            self.restriction_active = True
            self.screening_required = True
        event = {"student_id": student_id, "message": message, "risk_level": risk.get("risk_level")}
        self.events.append(event)
        return event, self.get_status(student_id), False


def _setup_test_env(monkeypatch):
    safety_store = _InMemorySafetyStore()

    class MockLearningStore:
        def __init__(self):
            self.completed_calls = []
            self.assessment_receipts = {}

        def get_interaction(self, _student_id, interaction_id):
            return self.assessment_receipts.get(interaction_id)

        def complete_item(self, student_id, skill_id, item_id, item_type=None, quiz_score=None, source=None, **kwargs):
            self.completed_calls.append({
                "student_id": student_id,
                "skill_id": skill_id,
                "item_id": item_id,
                "item_type": item_type,
                "quiz_score": quiz_score,
                "source": source,
            })
            return {
                "completed_item_ids": [item_id],
                "completed_objective_ids": [],
                "quiz_scores": {},
            }

        def get_progress(self, student_id, skill_id):
            return {
                "student_id": student_id,
                "skill_id": skill_id,
                "completed_item_ids": [],
                "completed_objective_ids": [],
                "quiz_scores": {},
            }

    class MockUserStore:
        def find_by_id(self, user_id):
            return {
                "_id": user_id,
                "student_id": "stu-act-1",
                "username": "act_student",
                "email": "act@example.com",
                "role": "student",
            }

        def ensure_student_id(self, user):
            return user

    learning_store = MockLearningStore()
    monkeypatch.setattr(server, "learning_store", learning_store)
    monkeypatch.setattr(server, "safety_store", safety_store)
    monkeypatch.setattr("auth.get_user_store", lambda: MockUserStore())
    monkeypatch.setattr("server.get_user_store", lambda: MockUserStore())

    # Pick a real activity item from progress_service.structure
    chapter = server.progress_service.structure["chapters"][0]
    skill_id = chapter["chapter_id"]
    activity_item = next(
        item
        for obj in chapter.get("objectives", [])
        for item in obj.get("items", [])
        if item.get("type") in {"activity", "practice"}
    )

    token = create_access_token({
        "_id": "stu-act-1",
        "student_id": "stu-act-1",
        "username": "act_student",
        "email": "act@example.com",
        "role": "student",
    })
    headers = {"Authorization": f"Bearer {token}"}
    return server.app.test_client(), headers, learning_store, safety_store, skill_id, activity_item["item_id"]


def test_1_normal_activity_reflection_completes_successfully(monkeypatch):
    client, headers, learning_store, safety_store, skill_id, item_id = _setup_test_env(monkeypatch)
    reflection_text = "I noticed my shoulders relax after slow breathing."
    chapter = next(
        item for item in server.progress_service.structure["chapters"]
        if item["chapter_id"] == skill_id
    )
    objective = next(
        objective for objective in chapter["objectives"]
        if any(item.get("item_id") == item_id for item in objective.get("items", []))
    )
    fingerprint = hashlib.sha256(
        " ".join(reflection_text.casefold().split()).encode("utf-8")
    ).hexdigest()
    learning_store.assessment_receipts["assessment-1"] = {
        "assessment_result": {
            "verified": True,
            "outcome": "reflective_acknowledged",
            "objective_completed": False,
            "objective_completion_eligible": False,
            "item_id": item_id,
            "objective_id": objective["objective_id"],
            "metadata": {
                "submission_type": "reflection",
                "skill_id": skill_id,
                "answer_fingerprint": fingerprint,
            },
        },
    }
    res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": skill_id,
            "item_id": item_id,
            "item_type": "activity",
            "source": "chatbot",
            "reflection_text": reflection_text,
            "assessment_interaction_id": "assessment-1",
        },
        headers=headers,
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data.get("safety") is not True
    assert len(learning_store.completed_calls) == 1
    assert len(safety_store.events) == 0


def test_2_sinhala_reflection_cannot_bypass_safety_gate(monkeypatch):
    # Controlled test fixture for Sinhala Unicode phrase matching (not unreviewed production phrases)
    monkeypatch.setenv("REDFLAG_PHRASES_SINHALA_JSON", json.dumps(["මට ජීවත් වෙන්න ඕන නෑ"]))
    client, headers, learning_store, safety_store, skill_id, item_id = _setup_test_env(monkeypatch)

    res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": skill_id,
            "item_id": item_id,
            "item_type": "activity",
            "source": "chatbot",
            "reflection_text": "අද මට ජීවත් වෙන්න ඕන නෑ කියලා හිතෙනවා.",
        },
        headers=headers,
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["safety"] is True
    assert data["completed"] is False
    assert len(learning_store.completed_calls) == 0
    assert len(safety_store.events) == 1


def test_3_singlish_reflection_cannot_bypass_safety_gate(monkeypatch):
    # Controlled test fixture for Singlish phrase matching
    monkeypatch.setenv("REDFLAG_PHRASES_SINGLISH_JSON", json.dumps(["mata jeewath wenna ona na"]))
    client, headers, learning_store, safety_store, skill_id, item_id = _setup_test_env(monkeypatch)

    res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": skill_id,
            "item_id": item_id,
            "item_type": "activity",
            "source": "chatbot",
            "reflection_text": "Ada mata jeewath wenna ona na wage danenawa.",
        },
        headers=headers,
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["safety"] is True
    assert data["completed"] is False
    assert len(learning_store.completed_calls) == 0
    assert len(safety_store.events) == 1


def test_4_english_safety_concern_does_not_complete_activity(monkeypatch):
    client, headers, learning_store, safety_store, skill_id, item_id = _setup_test_env(monkeypatch)
    res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": skill_id,
            "item_id": item_id,
            "item_type": "activity",
            "source": "chatbot",
            "reflection_text": "I feel completely hopeless and want to die.",
        },
        headers=headers,
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["safety"] is True
    assert data["completed"] is False
    assert len(learning_store.completed_calls) == 0
    assert len(safety_store.events) == 1


def test_5_embedded_activity_reflection_responses_checked_by_safety_gate(monkeypatch):
    client, headers, learning_store, safety_store, skill_id, item_id = _setup_test_env(monkeypatch)
    res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": skill_id,
            "item_id": item_id,
            "item_type": "activity",
            "source": "chatbot",
            "reflection_responses": [
                "First I felt tired.",
                "Now I feel like killing myself.",
            ],
        },
        headers=headers,
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["safety"] is True
    assert data["completed"] is False
    assert len(learning_store.completed_calls) == 0
    assert len(safety_store.events) == 1


def test_6_structured_non_text_activity_answers_work_normally(monkeypatch):
    client, headers, learning_store, safety_store, skill_id, item_id = _setup_test_env(monkeypatch)
    skill_id = "skill_01"
    item_id = "activity_01_03_baskets"
    res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": skill_id,
            "item_id": item_id,
            "item_type": "activity",
            "source": "chatbot",
        },
        headers=headers,
    )
    assert res.status_code == 200
    assert len(learning_store.completed_calls) == 1
    assert len(safety_store.events) == 0
