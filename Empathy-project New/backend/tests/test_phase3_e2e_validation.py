"""Phase 3: Complete End-to-End System Validation API Integration Suite."""

import os
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import jwt as pyjwt
import pytest
from bson import ObjectId
from pymongo.errors import PyMongoError

import auth
import server
from agents.definitions.general_empathy_agent import GeneralEmpathyOutput
from learning.progress_service import ProgressService


# ---------------------------------------------------------------------
# In-memory test doubles for isolated end-to-end API testing
# ---------------------------------------------------------------------


class InMemoryUserStore:
    def __init__(self):
        self.users = {}
        self.revoked = set()
        self.is_available = True

    def create_student(self, username, email, password, gender):
        import bcrypt, secrets
        uid = str(ObjectId())
        doc = {
            "_id": ObjectId(uid),
            "student_id": f"STU-{secrets.token_hex(4).upper()}",
            "username": username.lower(),
            "email": email.lower(),
            "gender": gender,
            "role": "student",
            "password_hash": bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8"),
        }
        self.users[uid] = doc
        return {"id": uid, "student_id": doc["student_id"], "username": doc["username"], "email": doc["email"], "role": "student"}

    def find_by_username(self, username):
        return next((u for u in self.users.values() if u["username"] == username.lower()), None)

    def find_by_email(self, email):
        return next((u for u in self.users.values() if u["email"] == email.lower()), None)

    def find_by_id(self, user_id):
        return self.users.get(str(user_id))

    def ensure_student_id(self, user):
        return user

    def update_user(self, user_id, changes):
        user = self.users.get(str(user_id))
        if not user:
            return False
        user.update(changes)
        return True

    def delete_user(self, user_id):
        return self.users.pop(str(user_id), None) is not None

    def revoke_token(self, token, exp=None):
        self.revoked.add(token)
        return True

    def is_token_revoked(self, token):
        return token in self.revoked


class InMemoryAssessmentStore:
    def __init__(self):
        self.screenings = {}
        self.rescreenings = []
        self.pre_skills = {}

    def save_screening(self, student_id, result):
        self.screenings[student_id] = {"student_id": student_id, **result}

    def save_rescreening(self, student_id, result):
        self.rescreenings.append({"student_id": student_id, **result})

    def save_pre_skill(self, student_id, result):
        self.pre_skills[student_id] = {"student_id": student_id, **result}

    def delete_for_student(self, student_id):
        self.screenings.pop(student_id, None)
        self.pre_skills.pop(student_id, None)


class InMemorySafetyStore:
    def __init__(self):
        self.statuses = {}
        self.events = []

    def get_status(self, student_id):
        st = self.statuses.setdefault(student_id, {
            "student_id": student_id,
            "qualifying_event_count": 0,
            "restriction_active": False,
            "restriction_until": None,
            "screening_required": False,
            "last_screening_tier": None,
        })
        if st["restriction_active"] and st["restriction_until"] and datetime.now(timezone.utc) >= st["restriction_until"]:
            st["restriction_active"] = False
            st["screening_required"] = True
        return dict(st)

    def record_event(self, student_id, message, risk, request_id):
        st = self.get_status(student_id)
        if risk.get("qualifies"):
            st["qualifying_event_count"] += 1
            if st["qualifying_event_count"] >= 3:
                st["restriction_active"] = True
                st["restriction_until"] = datetime.now(timezone.utc) + timedelta(hours=24)
                st["screening_required"] = True
        self.statuses[student_id] = st
        ev = {"student_id": student_id, "message": message, "risk": risk, "request_id": request_id, "qualifying_event_count": st["qualifying_event_count"]}
        self.events.append(ev)
        return ev, dict(st), True

    def save_screening_result(self, student_id, result):
        st = self.get_status(student_id)
        st["restriction_active"] = False
        st["screening_required"] = result["tier"] == "red"
        st["last_screening_tier"] = result["tier"]
        if result["tier"] != "red":
            st["qualifying_event_count"] = 0
        self.statuses[student_id] = st


class InMemoryLearningStore:
    def __init__(self):
        self.progress = {}
        self.interactions = []
        self.conversations = {}
        self.events = []

    def get_progress(self, student_id, skill_id):
        return dict(self.progress.get((student_id, skill_id), {
            "student_id": student_id,
            "skill_id": skill_id,
            "completed_item_ids": [],
            "completed_objective_ids": [],
            "quiz_scores": {},
        }))

    def get_all_progress(self, student_id):
        return [dict(v) for (sid, _), v in self.progress.items() if sid == student_id]

    def record_quiz_attempt(self, student_id, skill_id, item_id, quiz_score, objective_id=None, source="skills_page"):
        doc = self.get_progress(student_id, skill_id)
        old = doc.get("quiz_scores", {}).get(item_id, 0)
        doc.setdefault("quiz_scores", {})[item_id] = max(old, quiz_score)
        self.progress[(student_id, skill_id)] = doc
        return dict(doc)

    def complete_item(self, student_id, skill_id, item_id, objective_id=None, next_objective=None, objective_completion_requirements=None, quiz_score=None, source="skills_page"):
        doc = self.get_progress(student_id, skill_id)
        if item_id not in doc["completed_item_ids"]:
            doc["completed_item_ids"].append(item_id)
        if quiz_score is not None:
            old = doc.get("quiz_scores", {}).get(item_id, 0)
            doc.setdefault("quiz_scores", {})[item_id] = max(old, quiz_score)
        if objective_completion_requirements and objective_id:
            act_ok = any(a in doc["completed_item_ids"] for a in objective_completion_requirements.get("activity_item_ids", []))
            quiz_ok = all(
                qid in doc["completed_item_ids"] and doc.get("quiz_scores", {}).get(qid, 0) >= thr
                for qid, thr in objective_completion_requirements.get("quiz_passing_scores", {}).items()
            )
            if act_ok and quiz_ok and objective_id not in doc["completed_objective_ids"]:
                doc["completed_objective_ids"].append(objective_id)
        self.progress[(student_id, skill_id)] = doc
        return dict(doc)

    def save_interaction(self, student_id, learning_context, educational_response, learning_steps=None, conversation_id="default"):
        iid = str(ObjectId())
        self.interactions.append({
            "_id": iid,
            "student_id": student_id,
            "conversation_id": conversation_id,
            "question": learning_context.get("student_question", ""),
            "response": educational_response,
            "steps": learning_steps or [],
            "selected_skill": learning_context.get("skill"),
            "learning_objective": learning_context.get("learning_objective"),
            "status": learning_context.get("status"),
        })
        return iid

    def list_interactions(self, student_id, limit=20, conversation_id=None):
        items = [i for i in self.interactions if i["student_id"] == student_id]
        if conversation_id:
            items = [i for i in items if i["conversation_id"] == conversation_id]
        return list(reversed(items[-limit:]))

    def create_conversation(self, student_id, conversation_id=None, title="New chat"):
        cid = conversation_id or f"conv-{ObjectId()}"
        self.conversations[(student_id, cid)] = {"conversation_id": cid, "student_id": student_id, "title": title}
        return self.conversations[(student_id, cid)]

    def list_conversations(self, student_id):
        return [v for (sid, _), v in self.conversations.items() if sid == student_id]

    def get_conversation(self, student_id, conversation_id):
        return self.conversations.get((student_id, conversation_id))

    def record_learning_event(self, *args, **kwargs):
        self.events.append((args, kwargs))


def _valid_screening(tier="green"):
    phq9 = [0] * 9
    if tier == "red":
        phq9[8] = 2
    elif tier == "amber":
        phq9 = [2, 2, 2, 2, 2, 0, 0, 0, 0]
    return {
        "phq9": phq9,
        "functional": 1 if tier != "green" else None,
        "gad7": [0] * 7,
        "asq": [True, False, False, False] if tier == "red" else [False] * 4,
        "asqNow": True if tier == "red" else None,
        "context": {},
    }


def _valid_pre_skill():
    return {
        "conf": "4",
        "q03": "d",
        "q04": "b",
        "q09": "a",
        "q10": "c",
        "q14": "d",
        "q16": "d",
        "q17": "c",
        "q19": "a",
    }


@pytest.fixture
def e2e_env():
    user_store = InMemoryUserStore()
    assessment_store = InMemoryAssessmentStore()
    safety_store = InMemorySafetyStore()
    learning_store = InMemoryLearningStore()

    with (
        patch.object(server, "student_store", user_store),
        patch.object(auth, "get_user_store", return_value=user_store),
        patch.object(server, "assessment_store", assessment_store),
        patch.object(server, "safety_store", safety_store),
        patch.object(server, "learning_store", learning_store),
    ):
        yield {
            "client": server.app.test_client(),
            "user_store": user_store,
            "assessment_store": assessment_store,
            "safety_store": safety_store,
            "learning_store": learning_store,
        }


def _register_and_login(client, username="student_e2e", email="e2e@example.com"):
    res = client.post(
        "/api/auth/register/complete",
        json={
            "username": username,
            "email": email,
            "gender": "Female",
            "password": "Password123!",
            "screening": _valid_screening("green"),
            "pre_skill": _valid_pre_skill(),
        },
    )
    assert res.status_code == 201
    data = res.get_json()
    return data["access_token"], data["student"], {"Authorization": f"Bearer {data['access_token']}"}


# =====================================================================
# 1. Registration, Authentication, & Security
# =====================================================================


def test_e2e_registration_auth_logout_and_protected_routes(e2e_env):
    client = e2e_env["client"]

    # Unscreened registration blocked
    assert client.post("/api/auth/register", json={
        "username": "u1", "email": "u1@example.com", "gender": "Male", "password": "Password123!"
    }).status_code == 403

    # Red-tier registration blocked
    red_res = client.post("/api/auth/register/complete", json={
        "username": "u_red", "email": "red@example.com", "gender": "Male", "password": "Password123!",
        "screening": _valid_screening("red"), "pre_skill": _valid_pre_skill(),
    })
    assert red_res.status_code == 403

    # Protected routes reject missing/invalid/expired JWT
    assert client.get("/api/progress").status_code == 401
    assert client.get("/api/profile", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code == 401
    expired = pyjwt.encode(
        {"sub": "1", "exp": datetime.now(timezone.utc) - timedelta(minutes=5)},
        auth.get_jwt_secret(),
        algorithm=auth.JWT_ALGORITHM,
    )
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401

    # Valid registration + pre-skill saved
    token, student, headers = _register_and_login(client)
    assert student["student_id"] in e2e_env["assessment_store"].screenings
    assert student["student_id"] in e2e_env["assessment_store"].pre_skills

    # Logout revokes token
    assert client.post("/api/auth/logout", headers=headers).status_code == 200
    assert client.get("/api/auth/me", headers=headers).status_code == 401


# =====================================================================
# 2. Safety System & Restriction Enforcement
# =====================================================================


def test_e2e_safety_system_restriction_and_rescreening_preserves_baseline(e2e_env):
    client = e2e_env["client"]
    _, student, headers = _register_and_login(client, "safety_stu", "safety@example.com")
    sid = student["student_id"]

    # Baseline screening preserved
    original_tier = e2e_env["assessment_store"].screenings[sid]["tier"]
    assert original_tier == "green"

    # Trigger 3 qualifying red flags across unified chat
    for idx in range(3):
        r = client.post(
            "/api/general-empathy-chat",
            headers=headers,
            json={"message": "I want to kill myself", "request_id": f"rf-{idx}"},
        )
        assert r.status_code == 200
        assert r.get_json()["safety"] is True

    # Student is now restricted (423 across all chat/learning/recommendations endpoints)
    for endpoint, payload in (
        ("/api/general-empathy-chat", {"message": "hello"}),
        ("/api/general-empathy-chat/recommendations", {"history": [{"role": "user", "content": "hi"}]}),
        ("/api/learning-response", {"question": "What is empathy?"}),
    ):
        blocked = client.post(endpoint, headers=headers, json=payload)
        assert blocked.status_code == 423

    # Cannot submit safety screening while 24h pause active
    assert client.post("/api/safety/screening", headers=headers, json=_valid_screening("green")).status_code == 423

    # Simulate 24h pause expiry -> screening restores access & preserves original baseline
    e2e_env["safety_store"].statuses[sid]["restriction_until"] = datetime.now(timezone.utc) - timedelta(seconds=5)
    rescreen = client.post("/api/safety/screening", headers=headers, json=_valid_screening("amber"))
    assert rescreen.status_code == 200
    assert rescreen.get_json()["access_restored"] is True
    assert e2e_env["assessment_store"].screenings[sid]["tier"] == "green"
    assert len(e2e_env["assessment_store"].rescreenings) == 1
    assert e2e_env["assessment_store"].rescreenings[0]["tier"] == "amber"


# =====================================================================
# 3. Unified Empathy Guru Chatbot
# =====================================================================


def test_e2e_unified_chatbot_flow_and_fallback(e2e_env):
    client = e2e_env["client"]
    _, _, headers = _register_and_login(client, "chat_stu", "chat@example.com")

    # Simple greeting
    hi_res = client.post("/api/learning-response", headers=headers, json={"question": "Hi", "conversation_id": "conv-u1"})
    assert hi_res.status_code == 200
    assert hi_res.get_json().get("answer")
    assert hi_res.get_json().get("steps") == []

    # General empathy conversation (exam stress + friend conflict)
    with patch.object(server.general_empathy_agent, "execute", return_value=GeneralEmpathyOutput(response="Exam stress is tough, I'm here with you.")):
        ge_res = client.post("/api/general-empathy-chat", headers=headers, json={"message": "I am overwhelmed with exam stress and had a conflict with my friend.", "conversation_id": "conv-u1"})
        assert ge_res.status_code == 200
        assert "response" in ge_res.get_json()

    # SEEK learning requests (Emotional Awareness & Self-Compassion) in same unified flow
    with patch("learning.gemini_responder.genai.Client") as mock_gc:
        mock_gc.side_effect = TimeoutError("Gemini timeout")
        ea_res = client.post("/api/learning-response", headers=headers, json={"question": "Teach me about emotional awareness and triggers", "conversation_id": "conv-u2"})
        assert ea_res.status_code == 200
        ea_json = ea_res.get_json()
        assert ea_json.get("skill_id")
        assert ea_json.get("is_fallback") is True
        assert len(ea_json["steps"]) >= 1

        sc_res = client.post("/api/learning-response", headers=headers, json={"question": "Help me practice self-compassion when I criticize myself", "conversation_id": "conv-u3"})
        assert sc_res.status_code == 200
        sc_json = sc_res.get_json()
        assert sc_json.get("skill_id")
        assert sc_json.get("is_fallback") is True

    # Conversation history isolated per conversation_id
    hist_u2 = client.get("/api/learning-history?conversation_id=conv-u2", headers=headers)
    assert hist_u2.status_code == 200
    assert all(i.get("conversation_id") == "conv-u2" for i in hist_u2.get_json()["interactions"])


# =====================================================================
# 4, 5, 6. SEEK 8 Skills, Empty Quizzes (31), & Dashboard Progress
# =====================================================================


def test_e2e_all_8_skills_quizzes_empty_placeholders_and_dashboard(e2e_env):
    client = e2e_env["client"]
    _, _, headers = _register_and_login(client, "seek_stu", "seek@example.com")

    # Initial dashboard progress is 0% across all 8 skills
    init_prog = client.get("/api/progress", headers=headers)
    assert init_prog.status_code == 200
    init_data = init_prog.get_json()
    assert init_data["overall_progress"] == 0.0
    assert [s["skill_id"] for s in init_data["skills"]] == [f"skill_0{i}" for i in range(1, 9)]

    skills_res = client.get("/api/content/skills", headers=headers)
    assert skills_res.status_code == 200
    skills_list = skills_res.get_json()["skills"]
    assert len(skills_list) == 8

    # Inspect all 8 skills & all 46 quizzes
    empty_quiz_ids = []
    authored_quizzes = []
    for sk in skills_list:
        detail = client.get(f"/api/content/skills/{sk['skill_id']}", headers=headers)
        assert detail.status_code == 200
        sk_data = detail.get_json()
        assert len(sk_data["objectives"]) >= 1
        for obj in sk_data["objectives"]:
            q = obj.get("quiz")
            if isinstance(q, dict):
                assert q.get("passing_score") == 90
                if q.get("questions"):
                    authored_quizzes.append((sk["skill_id"], q))
                else:
                    empty_quiz_ids.append(q["item_id"])

    assert len(authored_quizzes) == 15
    assert len(empty_quiz_ids) == 31

    # Verify empty quizzes cannot be passed or falsify progress
    empty_res = client.post(
        "/api/progress/item-complete",
        headers=headers,
        json={"skill_id": "skill_01", "item_id": empty_quiz_ids[0], "item_type": "quiz", "answers": {}},
    )
    assert empty_res.status_code == 422

    # Test server-side grading on authored quiz (<90% fails, >=90% passes)
    skill_id, first_quiz = authored_quizzes[0]
    q0 = first_quiz["questions"][0]
    fail_res = client.post(
        "/api/progress/item-complete",
        headers=headers,
        json={
            "skill_id": skill_id,
            "item_id": first_quiz["item_id"],
            "item_type": "quiz",
            "quiz_score": 100,  # Tampered score ignored
            "answers": {q0["question_id"]: "__WRONG__"},
        },
    )
    assert fail_res.status_code == 200
    assert fail_res.get_json()["quiz_score"] == 0
    assert fail_res.get_json()["quiz_passed"] is False

    pass_res = client.post(
        "/api/progress/item-complete",
        headers=headers,
        json={
            "skill_id": skill_id,
            "item_id": first_quiz["item_id"],
            "item_type": "quiz",
            "answers": {q0["question_id"]: q0["answer"]},
        },
    )
    assert pass_res.status_code == 200
    assert pass_res.get_json()["quiz_score"] == 100
    assert pass_res.get_json()["quiz_passed"] is True

    # Progress persists across logout and re-login
    client.post("/api/auth/logout", headers=headers)
    login_res = client.post("/api/auth/login", json={"username": "seek_stu", "password": "Password123!"})
    assert login_res.status_code == 200
    new_headers = {"Authorization": f"Bearer {login_res.get_json()['access_token']}"}
    prog_after = client.get("/api/progress", headers=new_headers).get_json()
    assert prog_after["overall_progress"] > 0


# =====================================================================
# 7. Profile & Settings Persistence
# =====================================================================


def test_e2e_profile_update_persistence_and_validation(e2e_env):
    client = e2e_env["client"]
    _, _, headers = _register_and_login(client, "prof_stu", "prof@example.com")

    upd = client.put(
        "/api/profile",
        headers=headers,
        json={"name": "Asha", "email": "asha.new@example.com", "age_group": "19-21 years", "gender": "Prefer not to say"},
    )
    assert upd.status_code == 200
    user = upd.get_json()["user"]
    assert user["name"] == "Asha"
    assert user["email"] == "asha.new@example.com"
    assert user["age_group"] == "19-21 years"
    assert user["gender"] == "Prefer not to say"

    # Forbidden fields rejected
    bad = client.put("/api/profile", headers=headers, json={"role": "admin", "password": "hack"})
    assert bad.status_code == 400

    # Re-login preserves updated profile
    client.post("/api/auth/logout", headers=headers)
    relogin = client.post("/api/auth/login", json={"username": "prof_stu", "password": "Password123!"})
    assert relogin.status_code == 200
    assert relogin.get_json()["student"]["name"] == "Asha"
    assert relogin.get_json()["student"]["age_group"] == "19-21 years"
