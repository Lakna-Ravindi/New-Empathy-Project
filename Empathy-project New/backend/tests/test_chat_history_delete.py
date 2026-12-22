"""Tests for deleting conversations in LearningStore and Flask API."""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import server
from auth import create_access_token
from learning.interaction_store import LearningStore


def _make_offline_learning_store():
    with patch("learning.interaction_store.MongoClient", side_effect=Exception("offline-test")):
        store = LearningStore(uri="mongodb://invalid-test:27017", database_name="test_db")
    store._check_or_reconnect = lambda: False
    return store


def test_delete_conversation_removes_only_target_conversation_and_student_scope():
    store = _make_offline_learning_store()
    student_a = "STU-DEL-A"
    student_b = "STU-DEL-B"

    conv_a1 = store.create_conversation(student_a, title="Chat A1")
    conv_a2 = store.create_conversation(student_a, title="Chat A2")
    conv_b1 = store.create_conversation(student_b, conversation_id=conv_a1["conversation_id"], title="Chat B1")

    store.save_interaction(
        student_id=student_a,
        learning_context={"student_question": "Q A1", "status": "general_empathy"},
        educational_response="R A1",
        conversation_id=conv_a1["conversation_id"],
    )
    store.save_interaction(
        student_id=student_a,
        learning_context={"student_question": "Q A2", "status": "general_empathy"},
        educational_response="R A2",
        conversation_id=conv_a2["conversation_id"],
    )
    store.save_interaction(
        student_id=student_b,
        learning_context={"student_question": "Q B1", "status": "general_empathy"},
        educational_response="R B1",
        conversation_id=conv_b1["conversation_id"],
    )

    assert store.delete_conversation(student_a, conv_a1["conversation_id"]) is True
    assert store.delete_conversation(student_a, conv_a1["conversation_id"]) is False

    assert store.get_conversation(student_a, conv_a1["conversation_id"]) is None
    assert store.list_interactions(student_a, conversation_id=conv_a1["conversation_id"]) == []

    # Student A's other conversation and Student B's conversation remain intact
    assert store.get_conversation(student_a, conv_a2["conversation_id"]) is not None
    assert len(store.list_interactions(student_a, conversation_id=conv_a2["conversation_id"])) == 1
    assert store.get_conversation(student_b, conv_b1["conversation_id"]) is not None
    assert len(store.list_interactions(student_b, conversation_id=conv_b1["conversation_id"])) == 1


def test_delete_conversation_endpoint_handles_success_and_not_found(monkeypatch):
    store = _make_offline_learning_store()
    student_id = "STU-DEL-HTTP"
    conv = store.create_conversation(student_id, title="Deletable Chat")
    store.save_interaction(
        student_id=student_id,
        learning_context={"student_question": "Hello", "status": "general_empathy"},
        educational_response="Hi",
        conversation_id=conv["conversation_id"],
    )

    class MockUserStore:
        def find_by_id(self, user_id):
            return {
                "_id": user_id,
                "student_id": student_id,
                "username": "deluser",
                "email": "deluser@example.com",
                "role": "student",
            }

        def ensure_student_id(self, user):
            return user

    monkeypatch.setattr(server, "learning_store", store)
    monkeypatch.setattr("auth.get_user_store", lambda: MockUserStore())
    monkeypatch.setattr("server.get_user_store", lambda: MockUserStore())

    token = create_access_token({
        "_id": student_id,
        "student_id": student_id,
        "username": "deluser",
        "email": "deluser@example.com",
        "role": "student",
    })
    headers = {"Authorization": f"Bearer {token}"}

    client = server.app.test_client()

    res = client.delete(f"/api/conversations/{conv['conversation_id']}", headers=headers)
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["deleted"] is True
    assert payload["conversation_id"] == conv["conversation_id"]

    # Deleting again returns 404
    res_missing = client.delete(f"/api/conversations/{conv['conversation_id']}", headers=headers)
    assert res_missing.status_code == 404
