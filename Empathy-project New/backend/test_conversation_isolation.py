"""Tests for end-to-end New Chat and conversation isolation across store, orchestrator, and APIs."""

import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import server
from agents.definitions.general_empathy_agent import GeneralEmpathyOutput
from agents.orchestrator import EmpathyOrchestrator
from agents.state import AgentState, AgentStateManager
from auth import create_access_token
from learning.interaction_store import LearningStore


def _make_offline_learning_store():
    """Create a LearningStore backed by in-memory storage (no live Mongo required)."""
    with patch("learning.interaction_store.MongoClient", side_effect=Exception("offline-test")):
        store = LearningStore(uri="mongodb://invalid-test:27017", database_name="test_db")
    return store


def test_learning_store_separates_conversations_and_preserves_legacy_records():
    store = _make_offline_learning_store()
    student_id = "STU-ISO-1"

    # Legacy interaction without explicit conversation_id (defaults to "default")
    store.local_storage["interactions"].append({
        "_id": "legacy-1",
        "student_id": student_id,
        "question": "Legacy question",
        "status": "learning_path_selected",
        "response": "Legacy answer",
        "timestamp": store._now(),
    })

    conv_a = store.create_conversation(student_id, title="First Chat")
    conv_b = store.create_conversation(student_id, title="Second Chat")
    assert conv_a["conversation_id"] != conv_b["conversation_id"]

    store.save_interaction(
        student_id=student_id,
        learning_context={"student_question": "Message in A", "status": "general_empathy"},
        educational_response="Reply in A",
        conversation_id=conv_a["conversation_id"],
    )
    store.save_interaction(
        student_id=student_id,
        learning_context={"student_question": "Message in B", "status": "learning_path_selected"},
        educational_response="Reply in B",
        conversation_id=conv_b["conversation_id"],
    )

    a_msgs = store.list_interactions(student_id, conversation_id=conv_a["conversation_id"])
    b_msgs = store.list_interactions(student_id, conversation_id=conv_b["conversation_id"])
    all_msgs = store.list_interactions(student_id)

    assert len(a_msgs) == 1
    assert a_msgs[0]["question"] == "Message in A"
    assert len(b_msgs) == 1
    assert b_msgs[0]["question"] == "Message in B"
    # Legacy record + both new conversations are preserved
    assert len(all_msgs) == 3

    convs = store.list_conversations(student_id)
    conv_ids = {c["conversation_id"] for c in convs}
    assert conv_a["conversation_id"] in conv_ids
    assert conv_b["conversation_id"] in conv_ids

    reopened_a = store.get_conversation(student_id, conv_a["conversation_id"])
    assert reopened_a is not None
    assert len(reopened_a["messages"]) == 1
    assert reopened_a["messages"][0]["question"] == "Message in A"


def test_state_manager_hydrate_only_loads_matching_conversation():
    store = _make_offline_learning_store()
    student_id = "STU-ISO-2"

    store.save_interaction(
        student_id=student_id,
        learning_context={"student_question": "Secret from conv 1", "status": "general_empathy"},
        educational_response="Response 1",
        conversation_id="conv-1",
    )
    store.save_interaction(
        student_id=student_id,
        learning_context={"student_question": "Topic in conv 2", "status": "general_empathy"},
        educational_response="Response 2",
        conversation_id="conv-2",
    )

    manager = AgentStateManager()
    state_2 = manager.get_or_create_state(student_id, conversation_id="conv-2")
    manager.hydrate_from_learning_store(state_2, store, interaction_limit=10)
    contents_2 = [t["content"] for t in state_2.conversation_history]
    assert "Topic in conv 2" in contents_2
    assert "Secret from conv 1" not in contents_2

    state_new = manager.get_or_create_state(student_id, conversation_id="conv-new")
    manager.hydrate_from_learning_store(state_new, store, interaction_limit=10)
    assert state_new.conversation_history == []


def test_orchestrator_isolates_seek_and_empathy_conversations():
    store = _make_offline_learning_store()
    orchestrator = EmpathyOrchestrator(learning_store=store)
    student_id = "STU-ISO-3"

    captured_histories = []

    def fake_ge_execute(input_data, state=None):
        captured_histories.append(list(input_data.conversation_history))
        return GeneralEmpathyOutput(response="I hear you and I am here to listen.")

    with patch.object(orchestrator.general_empathy_agent, "execute", side_effect=fake_ge_execute):
        # Turn in conversation 1 (general empathy)
        p1, s1 = orchestrator.orchestrate_turn(
            student_id=student_id,
            authenticated_student_id=student_id,
            message="I am stressed about my math exam.",
            conversation_id="conv-empathy-1",
        )
        assert s1 == 200
        assert p1["conversation_id"] == "conv-empathy-1"

        # Turn in conversation 2 (SEEK learning)
        p2, s2 = orchestrator.orchestrate_turn(
            student_id=student_id,
            authenticated_student_id=student_id,
            message="What is the resilient zone?",
            conversation_id="conv-seek-2",
        )
        assert s2 == 200
        assert p2["conversation_id"] == "conv-seek-2"

        # New chat conversation 3 (general empathy) must NOT see conv-1 or conv-2
        p3, s3 = orchestrator.orchestrate_turn(
            student_id=student_id,
            authenticated_student_id=student_id,
            message="I feel tired today.",
            conversation_id="conv-empathy-3",
        )
        assert s3 == 200
        assert p3["conversation_id"] == "conv-empathy-3"

    # In conv-3, history only contains the current user message, never conv-1 or conv-2
    assert len(captured_histories) == 2
    conv3_history_text = " ".join(item.get("content", "") for item in captured_histories[1])
    assert "math exam" not in conv3_history_text
    assert "resilient zone" not in conv3_history_text


class TestConversationIsolationAPI:
    @pytest.fixture
    def isolated_env(self, monkeypatch):
        store = _make_offline_learning_store()
        orch = EmpathyOrchestrator(learning_store=store)

        class InMemorySafetyStore:
            def __init__(self):
                self.restriction_active = False
                self.screening_required = False
                self.count = 0

            def get_status(self, student_id):
                return {
                    "student_id": student_id,
                    "qualifying_event_count": self.count,
                    "restriction_active": self.restriction_active,
                    "screening_required": self.screening_required,
                }

            def record_event(self, student_id, message, risk, request_id):
                self.count += 1
                return {"student_id": student_id, "message": message, "risk_level": "high"}, self.get_status(student_id), False

        class MockUserStore:
            def find_by_id(self, user_id):
                return {
                    "_id": user_id,
                    "student_id": "STU-API-ISO",
                    "username": "iso_student",
                    "email": "iso@example.com",
                    "role": "student",
                }

            def ensure_student_id(self, user):
                return user

        safety_store = InMemorySafetyStore()
        monkeypatch.setattr(server, "learning_store", store)
        monkeypatch.setattr(server, "orchestrator", orch)
        monkeypatch.setattr(server, "safety_store", safety_store)
        monkeypatch.setattr("auth.get_user_store", lambda: MockUserStore())
        monkeypatch.setattr("server.get_user_store", lambda: MockUserStore())

        token = create_access_token({
            "_id": "507f1f77bcf86cd799439022",
            "student_id": "STU-API-ISO",
            "username": "iso_student",
            "email": "iso@example.com",
            "role": "student",
        })
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        return server.app.test_client(), headers, store, safety_store

    def test_new_chat_creates_isolated_conversations_and_reopens(self, isolated_env):
        client, headers, store, _ = isolated_env

        r1 = client.post("/api/conversations", headers=headers, json={"title": "Chat One"})
        r2 = client.post("/api/conversations", headers=headers, json={"title": "Chat Two"})
        assert r1.status_code == 201
        assert r2.status_code == 201
        conv1 = r1.get_json()["conversation_id"]
        conv2 = r2.get_json()["conversation_id"]
        assert conv1 != conv2

        seen_histories = []

        def fake_ge(input_data, state=None):
            seen_histories.append(list(input_data.conversation_history))
            return GeneralEmpathyOutput(response="Thank you for sharing that with me.")

        with patch.object(server.general_empathy_agent, "execute", side_effect=fake_ge):
            res1 = client.post(
                "/api/general-empathy-chat",
                headers=headers,
                json={"message": "My dog is sick today.", "conversation_id": conv1},
            )
            assert res1.status_code == 200
            assert res1.get_json()["conversation_id"] == conv1

            # New chat conv2 must have empty history
            res2 = client.post(
                "/api/general-empathy-chat",
                headers=headers,
                json={"message": "I want to talk about school.", "conversation_id": conv2},
            )
            assert res2.status_code == 200
            assert res2.get_json()["conversation_id"] == conv2

        assert seen_histories[0] == []
        assert seen_histories[1] == []

        # Reopen conv1 and verify only conv1's message is returned
        reopen = client.get(f"/api/conversations/{conv1}", headers=headers)
        assert reopen.status_code == 200
        reopen_data = reopen.get_json()
        assert len(reopen_data["messages"]) == 1
        assert reopen_data["messages"][0]["question"] == "My dog is sick today."

        # List conversations returns both
        listed = client.get("/api/conversations", headers=headers)
        assert listed.status_code == 200
        listed_ids = {c["conversation_id"] for c in listed.get_json()["conversations"]}
        assert conv1 in listed_ids
        assert conv2 in listed_ids

        # Filtered learning history
        hist1 = client.get(f"/api/learning-history?conversation_id={conv1}", headers=headers)
        assert hist1.status_code == 200
        assert len(hist1.get_json()["interactions"]) == 1
        assert hist1.get_json()["interactions"][0]["question"] == "My dog is sick today."

    def test_safety_restriction_preserved_across_new_chat(self, isolated_env):
        client, headers, _, safety_store = isolated_env
        safety_store.restriction_active = True

        conv_res = client.post("/api/conversations", headers=headers, json={})
        assert conv_res.status_code == 201
        new_conv_id = conv_res.get_json()["conversation_id"]

        blocked_seek = client.post(
            "/api/learning-response",
            headers=headers,
            json={"question": "What is empathy?", "conversation_id": new_conv_id},
        )
        assert blocked_seek.status_code == 423

        blocked_ge = client.post(
            "/api/general-empathy-chat",
            headers=headers,
            json={"message": "Hello", "conversation_id": new_conv_id},
        )
        assert blocked_ge.status_code == 423
