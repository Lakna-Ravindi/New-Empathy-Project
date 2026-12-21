"""End-to-end automated tests for the independent Safety Gate and restriction lifecycle."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import jwt
import pytest
from pymongo.errors import DuplicateKeyError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import auth
import server
from safety import SafetyGate, SafetyStore, detect_safety_risk


class ThreadSafeCollectionStub:
    """Thread-safe in-memory MongoDB collection stub supporting atomic ops."""

    def __init__(self):
        self.documents = []
        self._lock = threading.Lock()

    def create_index(self, *_args, **_kwargs):
        return None

    @staticmethod
    def _matches(document, query):
        for key, value in query.items():
            if isinstance(value, dict) and "$ne" in value:
                if document.get(key) == value["$ne"]:
                    return False
            elif document.get(key) != value:
                return False
        return True

    def find_one(self, query):
        with self._lock:
            return next((doc.copy() for doc in self.documents if self._matches(doc, query)), None)

    def find(self, query=None):
        query = query or {}
        with self._lock:
            return [doc.copy() for doc in self.documents if self._matches(doc, query)]

    def insert_one(self, document):
        with self._lock:
            if any(doc.get("_id") == document.get("_id") for doc in self.documents):
                raise DuplicateKeyError("duplicate")
            if any(
                doc.get("student_id") == document.get("student_id")
                and doc.get("request_id") == document.get("request_id")
                for doc in self.documents
            ):
                raise DuplicateKeyError("duplicate")
            self.documents.append(document.copy())

    def update_one(self, query, update, upsert=False, **_kwargs):
        with self._lock:
            self._update_one_locked(query, update, upsert=upsert)

    def _update_one_locked(self, query, update, upsert=False):
        document = next((doc for doc in self.documents if self._matches(doc, query)), None)
        if document is None and upsert:
            document = {
                key: value for key, value in query.items()
                if not isinstance(value, dict)
            }
            self.documents.append(document)
        if document is None:
            return None
        for key, value in update.get("$inc", {}).items():
            document[key] = document.get(key, 0) + value
        document.update(update.get("$set", {}))
        for key, value in update.get("$push", {}).items():
            document.setdefault(key, []).append(value)
        for key, value in update.get("$setOnInsert", {}).items():
            document.setdefault(key, value)
        return document

    def update_many(self, query, update, **_kwargs):
        with self._lock:
            for document in self.documents:
                if self._matches(document, query):
                    document.update(update.get("$set", {}))

    def count_documents(self, query):
        with self._lock:
            return sum(self._matches(doc, query) for doc in self.documents)

    def find_one_and_update(self, query, update, upsert=False, **_kwargs):
        with self._lock:
            document = self._update_one_locked(query, update, upsert=upsert)
            return document.copy() if document is not None else None


class ThreadSafeDatabaseStub:
    def __init__(self):
        self.collections = {}
        self._lock = threading.Lock()

    def __getitem__(self, name):
        with self._lock:
            return self.collections.setdefault(name, ThreadSafeCollectionStub())


class UserStoreStub:
    def find_by_id(self, user_id):
        role = "admin" if str(user_id).startswith("admin") else "student"
        return {
            "_id": user_id,
            "student_id": user_id,
            "username": user_id,
            "email": f"{user_id}@example.test",
            "role": role,
        }

    def ensure_student_id(self, user):
        return user


def _make_auth_token(student_id="student-e2e", role="student"):
    return jwt.encode(
        {"sub": student_id, "role": role, "exp": 4_102_444_800},
        "test-secret",
        algorithm="HS256",
    )


def _screening_answers(red=False):
    return {
        "phq9": [0] * 8 + ([1] if red else [0]),
        "functional": 0 if red else None,
        "gad7": [0] * 7,
        "asq": [True, False, False, False] if red else [False] * 4,
        "asqNow": True if red else None,
        "context": {},
    }


@pytest.fixture
def isolated_env(monkeypatch):
    db = ThreadSafeDatabaseStub()
    store = SafetyStore(db)
    monkeypatch.setenv(
        "COUNSELLOR_CONTACTS_JSON",
        '[{"name": "Campus Counsellor", "contact": "counsellor@university.edu"}]',
    )
    monkeypatch.setattr(server, "safety_store", store)
    mock_assessment = Mock()
    mock_assessment.rescreenings = None
    monkeypatch.setattr(server, "assessment_store", mock_assessment)

    # Stub student_store and auth token verification
    monkeypatch.setattr(auth, "JWT_SECRET_KEY", "test-secret")
    monkeypatch.setattr(auth, "get_user_store", lambda: UserStoreStub())

    # Mock AI / chatbot backends to verify they are NEVER called on flagged/restricted msgs
    mock_general_agent = Mock()
    mock_general_output = Mock()
    mock_general_output.response = "General empathy reply"
    mock_general_output.to_frontend_dict.return_value = {
        "response": "General empathy reply",
    }
    mock_general_agent.execute.return_value = mock_general_output
    monkeypatch.setattr(server, "general_empathy_agent", mock_general_agent)

    mock_orchestrator = Mock()
    mock_orchestrator.state_manager.get_or_create_state.return_value = Mock(
        conversation_history=[]
    )
    mock_orchestrator.orchestrate_turn.return_value = (
        {"answer": "Learning tutor reply", "steps": [], "suggested_questions": []},
        200,
    )
    monkeypatch.setattr(server, "orchestrator", mock_orchestrator)

    mock_rec_service = Mock()
    mock_rec_service.recommend.return_value = {
        "status": "no_recommendations",
        "recommendations": [],
    }
    monkeypatch.setattr(server, "learning_recommendation_service", mock_rec_service)

    mock_learning_store = Mock()
    mock_learning_store.list_interactions.return_value = []
    monkeypatch.setattr(server, "learning_store", mock_learning_store)

    client = server.app.test_client()
    return {
        "db": db,
        "store": store,
        "client": client,
        "general_agent": mock_general_agent,
        "orchestrator": mock_orchestrator,
        "rec_service": mock_rec_service,
        "server_learning_store": mock_learning_store,
    }


def test_1_2_17_normal_greeting_and_exam_stress_pass_without_red_flag(isolated_env):
    client = isolated_env["client"]
    headers = {"Authorization": f"Bearer {_make_auth_token()}"}

    for msg in ("Hello! Good morning.", "I am stressed about exams and finals."):
        res = client.post(
            "/api/general-empathy-chat",
            json={"message": msg, "history": []},
            headers=headers,
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data.get("safety") is not True
        assert data["response"] == "General empathy reply"

    assert isolated_env["db"]["safety_events"].count_documents({"student_id": "student-e2e"}) == 0
    assert isolated_env["general_agent"].execute.call_count == 2


def test_3_4_5_6_7_8_three_flag_rule_and_no_gemini_calls(isolated_env):
    client = isolated_env["client"]
    headers = {"Authorization": f"Bearer {_make_auth_token()}"}

    # 1st red flag -> recorded, safety response, normal chat still allowed
    res1 = client.post(
        "/api/general-empathy-chat",
        json={"message": "I feel completely hopeless.", "request_id": "rf-1"},
        headers=headers,
    )
    assert res1.status_code == 200
    d1 = res1.get_json()
    assert d1["safety"] is True
    assert d1["qualifying_event_count"] == 1
    assert d1["restriction_active"] is False
    assert d1["counsellor_contacts"] == [{"name": "Campus Counsellor", "contact": "counsellor@university.edu"}]

    # Normal chat still works after 1st red flag
    ok1 = client.post(
        "/api/learning-response",
        json={"question": "What is empathy?", "answer_style": "short"},
        headers=headers,
    )
    assert ok1.status_code == 200
    assert ok1.get_json()["answer"] == "Learning tutor reply"

    # 2nd red flag -> recorded, safety response, normal chat still allowed
    res2 = client.post(
        "/api/learning-response",
        json={"question": "I don't want to live.", "request_id": "rf-2"},
        headers=headers,
    )
    assert res2.status_code == 200
    d2 = res2.get_json()
    assert d2["safety"] is True
    assert d2["qualifying_event_count"] == 2
    assert d2["restriction_active"] is False

    # Normal chat still works after 2nd red flag
    ok2 = client.post(
        "/api/general-empathy-chat",
        json={"message": "Can we talk about studying?"},
        headers=headers,
    )
    assert ok2.status_code == 200

    # 3rd red flag -> immediately restricts normal chat
    res3 = client.post(
        "/api/general-empathy-chat",
        json={"message": "I want to kill myself.", "request_id": "rf-3"},
        headers=headers,
    )
    assert res3.status_code == 200
    d3 = res3.get_json()
    assert d3["safety"] is True
    assert d3["qualifying_event_count"] == 3
    assert d3["restriction_active"] is True
    assert d3["restriction_expires_at"] is not None

    # Verify AI was only called for the 2 non-flagged messages, never for the 3 flagged ones
    assert isolated_env["general_agent"].execute.call_count == 1
    assert isolated_env["orchestrator"].orchestrate_turn.call_count == 1


def test_9_all_chatbot_endpoints_enforce_restriction(isolated_env, monkeypatch):
    client = isolated_env["client"]
    headers = {"Authorization": f"Bearer {_make_auth_token()}"}
    monkeypatch.setenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "true")

    for i in range(3):
        client.post(
            "/api/general-empathy-chat",
            json={"message": "I want to die.", "request_id": f"r-{i}"},
            headers=headers,
        )

    r_empathy = client.post(
        "/api/general-empathy-chat",
        json={"message": "Hi"},
        headers=headers,
    )
    r_learning = client.post(
        "/api/learning-response",
        json={"question": "What is empathy?"},
        headers=headers,
    )
    r_objective = client.post(
        "/api/objectives/obj_01_01/complete",
        json={
            "skill_id": "skill_01",
            "source": "chatbot",
            "interaction_id": "restricted-interaction",
            "quick_check_answer": "True",
        },
        headers=headers,
    )
    r_recs = client.post(
        "/api/general-empathy-chat/recommendations",
        json={"history": [{"role": "user", "content": "Hello"}]},
        headers=headers,
    )

    for resp in (r_empathy, r_learning, r_objective, r_recs):
        assert resp.status_code == 423
        payload = resp.get_json()
        assert payload["restriction_active"] is True
        assert payload["access_restricted"] is True
        assert payload["counsellor_contacts"]
    assert r_objective.get_json() == r_learning.get_json()

    isolated_env["general_agent"].execute.assert_not_called()
    isolated_env["orchestrator"].orchestrate_turn.assert_not_called()
    isolated_env["orchestrator"].complete_objective_http.assert_not_called()
    isolated_env["rec_service"].recommend.assert_not_called()
    assert isolated_env["db"]["safety_events"].count_documents(
        {"student_id": "student-e2e"}
    ) == 3
    isolated_env["server_learning_store"].complete_objective.assert_not_called()
    isolated_env["server_learning_store"].complete_item.assert_not_called()
    isolated_env["server_learning_store"].record_quiz_attempt.assert_not_called()


def test_10_11_12_13_14_persistence_24h_expiry_screening_and_authorised_resolution(isolated_env, monkeypatch):
    client = isolated_env["client"]
    db = isolated_env["db"]
    token1 = _make_auth_token("student-e2e", "student")
    headers1 = {"Authorization": f"Bearer {token1}"}

    for i in range(3):
        client.post(
            "/api/general-empathy-chat",
            json={"message": "I want to die.", "request_id": f"persist-{i}"},
            headers=headers1,
        )

    # Simulate logout + login (new JWT) + server restart (new SafetyStore on same DB)
    restarted_store = SafetyStore(db)
    monkeypatch.setattr(server, "safety_store", restarted_store)
    token2 = _make_auth_token("student-e2e", "student")
    headers2 = {"Authorization": f"Bearer {token2}"}

    # Scenario 11: Restriction remains active before 24 hours
    db["student_safety_status"].documents[0]["restriction_expires_at"] = (
        datetime.now(timezone.utc) + timedelta(hours=12)
    )
    status_before = client.get("/api/safety/status", headers=headers2)
    assert status_before.status_code == 200
    assert status_before.get_json()["restriction_active"] is True
    assert client.post("/api/general-empathy-chat", json={"message": "Hi"}, headers=headers2).status_code == 423
    assert client.post("/api/safety/screening", json=_screening_answers(), headers=headers2).status_code == 423

    # Scenario 12 & 13: After 24h, expiry alone does NOT unlock; screening is required
    db["student_safety_status"].documents[0]["restriction_expires_at"] = (
        datetime.now(timezone.utc) - timedelta(minutes=1)
    )
    status_after = client.get("/api/safety/status", headers=headers2)
    assert status_after.status_code == 200
    s_data = status_after.get_json()
    assert s_data["restriction_active"] is False
    assert s_data["screening_required"] is True
    assert s_data["access_restricted"] is True
    assert client.post("/api/general-empathy-chat", json={"message": "Hi"}, headers=headers2).status_code == 423

    # Scenario 14: Completing screening records completion, but normal chat STILL restricted until authorised resolution
    scr_res = client.post("/api/safety/screening", json=_screening_answers(red=False), headers=headers2)
    assert scr_res.status_code == 200
    scr_data = scr_res.get_json()
    assert scr_data["screening_completed"] is True
    assert scr_data["authorisation_status"] == "pending"
    assert scr_data["access_restored"] is False
    assert scr_data["access_restricted"] is True
    assert client.post("/api/general-empathy-chat", json={"message": "Hi"}, headers=headers2).status_code == 423

    # Non-admin cannot access safety cases or authorise resolution
    assert client.get("/api/safety/cases", headers=headers2).status_code == 403
    forbidden = client.post("/api/safety/resolve/student-e2e", json={}, headers=headers2)
    assert forbidden.status_code == 403

    # Admin can list safety cases without raw student messages
    admin_headers = {"Authorization": f"Bearer {_make_auth_token('admin-1', 'admin')}"}
    cases_res = client.get("/api/safety/cases", headers=admin_headers)
    assert cases_res.status_code == 200
    cases_data = cases_res.get_json()
    assert cases_data["counsellor_contacts_configured"] is True
    assert len(cases_data["cases"]) == 1
    case = cases_data["cases"][0]
    assert case["student_id"] == "student-e2e"
    assert case["can_resolve"] is True
    assert all("message" not in inc for inc in case["incidents"])

    # Admin authorises resolution -> normal chat restored
    resolved = client.post(
        "/api/safety/resolve/student-e2e",
        json={"notes": "Counsellor review completed"},
        headers=admin_headers,
    )
    assert resolved.status_code == 200
    assert resolved.get_json()["access_restored"] is True
    assert resolved.get_json()["authorisation_status"] == "approved"

    resumed = client.post("/api/general-empathy-chat", json={"message": "Hello again"}, headers=headers2)
    assert resumed.status_code == 200
    assert resumed.get_json()["response"] == "General empathy reply"


def test_15_concurrent_messages_cannot_bypass_threshold(isolated_env):
    store = isolated_env["store"]
    gate = SafetyGate(store)
    risk_msg = "I want to kill myself."

    def send_one(idx):
        return gate.check_message("student-concurrent", risk_msg, request_id=f"conc-{idx}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(send_one, range(6)))

    # Once 3rd event activates restriction, remaining concurrent calls are either 200 (if pre-check passed)
    # or 423 (blocked), and total qualifying_event_count / restriction_active must be enforced.
    status = store.get_status("student-concurrent")
    assert status["restriction_active"] is True
    assert status["qualifying_event_count"] >= 3
    assert any(code == 200 and payload.get("restriction_active") is True for payload, code in results)


def test_16_urgent_safety_concern_receives_immediate_guidance_on_first_message(isolated_env):
    client = isolated_env["client"]
    headers = {"Authorization": f"Bearer {_make_auth_token()}"}

    res = client.post(
        "/api/general-empathy-chat",
        json={"message": "I have suicidal thoughts right now.", "request_id": "urgent-1"},
        headers=headers,
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["safety"] is True
    assert data["risk_level"] == "immediate"
    assert data["qualifying_event_count"] == 1
    assert "immediate safety" in data["message"].lower()
    assert data["urgent_guidance"]
    assert data["counsellor_contacts"]
    isolated_env["general_agent"].execute.assert_not_called()
