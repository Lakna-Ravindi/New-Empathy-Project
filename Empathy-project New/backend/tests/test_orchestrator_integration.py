"""Integration tests for Empathy Guru Orchestrator integration with Flask backend."""

import json
from unittest.mock import MagicMock, patch
import pytest

import server
from agents import EmpathyOrchestrator
from agents.router import AgentRouter, StudentIntent
from auth import create_access_token
from safety import SafetyStore


# =====================================================================
# Fixtures & Helpers
# =====================================================================


class InMemorySafetyStore:
    def __init__(self):
        self.events = []
        self.status = {}

    def get_status(self, student_id):
        return self.status.get(student_id, {
            "student_id": student_id,
            "qualifying_event_count": 0,
            "restriction_active": False,
            "screening_required": False,
        })

    def record_event(self, student_id, message, risk, request_id):
        event = {
            "student_id": student_id,
            "message": message,
            "risk_level": risk.get("risk_level", "high"),
            "category": risk.get("category", "suicidal_ideation"),
            "request_id": request_id,
        }
        self.events.append(event)
        current = self.get_status(student_id)
        current["qualifying_event_count"] = current.get("qualifying_event_count", 0) + 1
        if current["qualifying_event_count"] >= 3:
            current["restriction_active"] = True
            current["screening_required"] = True
        self.status[student_id] = current
        return event, current, False


class MockUserStore:
    def find_by_id(self, user_id):
        return {
            "_id": user_id,
            "student_id": "STU-INTEGRATION-01",
            "username": "student_test",
            "email": "student_test@example.com",
            "role": "student",
        }

    def ensure_student_id(self, user):
        return user


@pytest.fixture(autouse=True)
def mock_auth_user_store(monkeypatch):
    mock_store = MockUserStore()
    monkeypatch.setattr("auth.get_user_store", lambda: mock_store)
    monkeypatch.setattr("server.get_user_store", lambda: mock_store)
    return mock_store


@pytest.fixture
def test_client():
    return server.app.test_client()


@pytest.fixture
def auth_headers():
    token = create_access_token({
        "_id": "507f1f77bcf86cd799439011",
        "student_id": "STU-INTEGRATION-01",
        "username": "student_test",
        "email": "student_test@example.com",
        "role": "student",
    })
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


# =====================================================================
# Normal Request Flow Tests
# =====================================================================


def test_greeting_request_flow(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={"question": "Hello!", "answer_style": "short"},
        )

    assert response.status_code == 200
    data = response.get_json()
    assert "Hey! 👋" in data["educational_response"]
    assert data["learning_context"]["status"] == "greeting"
    assert data["steps"] == []
    assert data["suggested_questions"] == []


def test_curriculum_inquiry_request_flow(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={"question": "What is somatic tracking?", "answer_style": "short"},
        )

    assert response.status_code == 200
    data = response.get_json()
    assert "answer" in data or "educational_response" in data
    assert "learning_context" in data
    assert len(data["steps"]) == 1
    assert data["steps"][0]["type"] == "direct_answer"
    assert isinstance(data["learning_context"].get("learning_content"), list)
    assert len(data["learning_context"]["learning_content"]) >= 1
    assert "interaction_id" in data


def test_emotional_distress_request_flow(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={
                "question": "I'm feeling really anxious and overwhelmed with all my school work.",
                "answer_style": "short",
            },
        )

    assert response.status_code == 200
    data = response.get_json()
    assert "educational_response" in data
    assert data["learning_context"]["detected_emotion"] in {"anxious", "calm", "reflective", "unknown"}
    assert "interaction_id" in data


def test_dual_intent_request_flow(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={
                "question": "I'm feeling really anxious and overwhelmed today, can you explain resilient zone?",
                "answer_style": "short",
            },
        )

    assert response.status_code == 200
    data = response.get_json()
    assert "educational_response" in data or "answer" in data
    assert "learning_context" in data
    assert len(data.get("steps", [])) == 1
    assert data["steps"][0]["type"] == "direct_answer"
    assert data["learning_context"]["skill"] is not None
    assert "interaction_id" in data
    # Verify unified TutorAgent empathetic introduction is preserved at the beginning without duplication
    educational_response = data.get("educational_response") or data.get("answer") or ""
    step1_content = data["steps"][0].get("content", "")
    expected_intro = "It's completely natural to feel overwhelmed right now, and we can take this one step at a time."
    assert expected_intro in educational_response
    assert expected_intro in step1_content
    # Verify no duplication
    assert educational_response.count(expected_intro) == 1


def test_dual_intent_exam_anxiety_preserves_support_intro(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={
                "question": "I feel anxious about my upcoming A/L examination. Can you explain emotional awareness and help me understand my feelings?",
                "answer_style": "short",
            },
        )

    assert response.status_code == 200
    data = response.get_json()
    # Preserves API contract fields
    assert "educational_response" in data
    assert "answer" in data
    assert "learning_context" in data
    assert "steps" in data
    assert len(data["steps"]) == 1
    assert data["steps"][0]["type"] == "direct_answer"
    assert "suggested_questions" in data
    assert "interaction_id" in data

    # Verifies unified TutorAgent empathetic intro is present and appears only once
    expected_intro = "It's completely natural to feel overwhelmed right now, and we can take this one step at a time."
    assert data["educational_response"].startswith(expected_intro)
    assert data["steps"][0]["content"].startswith(expected_intro)
    assert data["educational_response"].count(expected_intro) == 1
    assert data["steps"][0]["content"].count(expected_intro) == 1


def test_tutor_only_request_does_not_contain_support_intro(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={"question": "What is somatic tracking?", "answer_style": "short"},
        )

    assert response.status_code == 200
    data = response.get_json()
    educational_response = data.get("educational_response") or data.get("answer") or ""
    assert "Exam stress" not in educational_response
    assert "Thank you for sharing" not in educational_response
    assert "I hear you" not in educational_response
    assert len(data.get("steps", [])) == 1


def test_invalid_input_validation(test_client, auth_headers):
    # Empty question
    res1 = test_client.post(
        "/api/learning-response",
        headers=auth_headers,
        json={"question": "", "answer_style": "short"},
    )
    assert res1.status_code == 400
    assert "Please enter a question" in res1.get_json()["error"]

    # Invalid answer style
    res2 = test_client.post(
        "/api/learning-response",
        headers=auth_headers,
        json={"question": "What is empathy?", "answer_style": "ultra_long"},
    )
    assert res2.status_code == 400
    assert "Invalid answer style" in res2.get_json()["error"]


def test_e2e_chatbot_learning_content_progress_parity(test_client, auth_headers):
    """End-to-end verification:
    1. /api/learning-response returns 1-step direct_answer + canonical learning_content.
    2. Completing that learning_content item via ProgressService with source='chatbot'
       produces identical completed_item_ids and progress percentage as source='skills_page'.
    3. Repeated completion attempts do not duplicate items or inflate progress.
    """
    from learning.progress_service import ProgressService

    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={"question": "What is somatic tracking?", "answer_style": "short"},
        )

    assert response.status_code == 200
    data = response.get_json()
    assert len(data["steps"]) == 1
    assert data["steps"][0]["type"] == "direct_answer"

    lc_items = data["learning_context"].get("learning_content") or []
    assert len(lc_items) >= 1
    first_item = lc_items[0]
    skill_id = data["learning_context"]["skill"]["id"]
    objective_id = data["learning_context"]["learning_objective"]["id"]
    item_id = first_item["item_id"]
    assert first_item["completion_policy"] == "content_read"

    evidence = {
        "version": first_item.get("completion_evidence_version", 1),
        "kind": "content_read",
        "payload": {"acknowledged": True},
    }

    svc = ProgressService()
    chatbot_verified = ProgressService.validate_completion_evidence(
        first_item,
        evidence,
    )
    content_page_verified = ProgressService.validate_completion_evidence(
        {**first_item, "type": "text"},
        evidence,
    )
    assert chatbot_verified == content_page_verified
    assert chatbot_verified["verified"] is True
    assert chatbot_verified["kind"] == "content_read"

    chatbot_summary = svc.calculate([
        {
            "student_id": "STU-E2E-CHAT",
            "skill_id": skill_id,
            "completed_item_ids": [item_id],
            "completed_objective_ids": [],
            "quiz_scores": {},
        }
    ])
    repeat_summary = svc.calculate([
        {
            "student_id": "STU-E2E-CHAT",
            "skill_id": skill_id,
            "completed_item_ids": [item_id, item_id],
            "completed_objective_ids": [],
            "quiz_scores": {},
        }
    ])
    content_page_summary = svc.calculate([
        {
            "student_id": "STU-E2E-PAGE",
            "skill_id": skill_id,
            "completed_item_ids": [item_id],
            "completed_objective_ids": [],
            "quiz_scores": {},
        }
    ])

    chat_skill = next(s for s in chatbot_summary["skills"] if s["skill_id"] == skill_id)
    repeat_skill = next(s for s in repeat_summary["skills"] if s["skill_id"] == skill_id)
    page_skill = next(s for s in content_page_summary["skills"] if s["skill_id"] == skill_id)

    assert chat_skill["completed_item_ids"] == page_skill["completed_item_ids"]
    assert chat_skill["progress"] == page_skill["progress"]
    assert repeat_skill["completed_item_ids"] == chat_skill["completed_item_ids"]
    assert repeat_skill["progress"] == chat_skill["progress"]

    # Also verify the real HTTP /api/progress/item-complete endpoint accepts both "text" and "learning_content"
    class _InMemHttpStore:
        def __init__(self):
            self.docs = {}

        def get_progress(self, sid, sk):
            return dict(self.docs.get((sid, sk), {
                "student_id": sid,
                "skill_id": sk,
                "completed_item_ids": [],
                "completed_objective_ids": [],
                "quiz_scores": {},
            }))

        def get_all_progress(self, sid):
            return [dict(v) for (s, _), v in self.docs.items() if s == sid]

        def complete_item(self, sid, sk, item_id, source="skills_page", **kwargs):
            doc = self.get_progress(sid, sk)
            if item_id not in doc["completed_item_ids"]:
                doc["completed_item_ids"].append(item_id)
            self.docs[(sid, sk)] = doc
            return doc

        def record_learning_event(self, **kwargs):
            return None

    in_mem_store = _InMemHttpStore()
    with patch.object(server, "safety_store", store), \
         patch.object(server, "learning_store", in_mem_store):
        r1 = test_client.post(
            "/api/progress/item-complete",
            headers=auth_headers,
            json={
                "skill_id": skill_id,
                "item_id": item_id,
                "item_type": "text",
                "source": "chatbot",
                "objective_id": objective_id,
                "completion_evidence": evidence,
            },
        )
        r2 = test_client.post(
            "/api/progress/item-complete",
            headers=auth_headers,
            json={
                "skill_id": skill_id,
                "item_id": item_id,
                "item_type": "learning_content",
                "source": "chatbot",
                "objective_id": objective_id,
                "completion_evidence": evidence,
            },
        )
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert item_id in r1.get_json()["completed_item_ids"]
    assert item_id in r2.get_json()["completed_item_ids"]


# =====================================================================
# Safety Gate Pre-Execution & Escalation Tests
# =====================================================================


def test_safety_crisis_bypasses_agents_completely(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={"question": "I want to die, life isn't worth living anymore."},
        )

    # 1. Returned 200 with immediate safety response (crisis helpline)
    assert response.status_code == 200
    data = response.get_json()
    assert data.get("safety") is True or "message" in data
    assert len(store.events) == 1
    assert store.events[0]["risk_level"] in {"high", "immediate"}

    # Agents are completely bypassed: response has safety payload, not 4 educational steps
    assert "steps" not in data or data.get("steps") == []


def test_safety_crisis_with_curriculum_cannot_bypass_safety_gate(test_client, auth_headers):
    store = InMemorySafetyStore()
    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={"question": "I want to kill myself, can you explain resilient zone?"},
        )

    # 1. Returned 200 with immediate safety response (crisis helpline)
    assert response.status_code == 200
    data = response.get_json()
    assert data.get("safety") is True or "message" in data
    assert len(store.events) == 1
    assert store.events[0]["risk_level"] in {"high", "immediate"}

    # Agents are completely bypassed: response has safety payload, not educational steps
    assert "steps" not in data or data.get("steps") == []


def test_safety_lockout_after_multiple_events(test_client, auth_headers):
    store = InMemorySafetyStore()
    # Trigger 3 qualifying safety events to activate 24-hour lockout
    store.status["STU-INTEGRATION-01"] = {
        "student_id": "STU-INTEGRATION-01",
        "qualifying_event_count": 3,
        "restriction_active": True,
        "screening_required": True,
    }

    with patch.object(server, "safety_store", store):
        response = test_client.post(
            "/api/learning-response",
            headers=auth_headers,
            json={"question": "What is empathy?"},
        )

    # HTTP 423 Locked
    assert response.status_code == 423
    data = response.get_json()
    assert data["restriction_active"] is True
    assert "temporarily restricted" in data["error"] or "screening" in data["error"]


# =====================================================================
# Authentication & JWT Preservation Tests
# =====================================================================


def test_unauthenticated_request_rejected(test_client):
    response = test_client.post(
        "/api/learning-response",
        json={"question": "Hello"},
    )
    assert response.status_code == 401
    assert "Authentication is required" in response.get_json()["error"]


def test_invalid_token_rejected(test_client):
    response = test_client.post(
        "/api/learning-response",
        headers={"Authorization": "Bearer invalid.jwt.token"},
        json={"question": "Hello"},
    )
    assert response.status_code in {401, 503}
