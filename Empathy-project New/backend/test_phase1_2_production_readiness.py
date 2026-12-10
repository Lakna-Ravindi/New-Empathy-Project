"""Phase 1.2 Production Readiness Verification tests.

Verifies:
1. Default conversation_id="default" preference hydration without leaking legacy history.
2. Frontend-style `history` payload does NOT skip preference hydration after backend restart.
3. Realistic MongoDB collection semantics ($set, $setOnInsert, $inc, upsert, field preservation).
4. End-to-End `/api/learning-response` sequence across turns and simulated backend restart.
5. General -> SEEK learning -> General and SEEK skill-to-skill switching.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import server
from agents.definitions import GeneralEmpathyAgent, TutorOutput
from agents.definitions.learning_planner_agent import LearningPlannerOutput
from agents.orchestrator import EmpathyOrchestrator
from agents.state import AgentStateManager, LearningStage
from auth import create_access_token
from learning.interaction_store import LearningStore


class _RealisticMongoCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, key, direction):
        reverse = direction == -1
        self._docs.sort(key=lambda d: d.get(key) or "", reverse=reverse)
        return self

    def limit(self, n):
        self._docs = self._docs[:n]
        return self

    def __iter__(self):
        return iter(self._docs)


class _RealisticMongoCollection:
    """In-memory MongoDB collection simulator supporting $set, $setOnInsert, $inc, upsert."""

    def __init__(self):
        self.docs = []
        self._seq = 0

    @staticmethod
    def _matches(doc, query):
        for k, v in (query or {}).items():
            if doc.get(k) != v:
                return False
        return True

    @staticmethod
    def _project(doc, projection):
        if not projection:
            return copy.deepcopy(doc)
        if projection.get("_id") == 0:
            return {k: copy.deepcopy(v) for k, v in doc.items() if k != "_id"}
        return {k: copy.deepcopy(doc[k]) for k in projection if projection[k] and k in doc}

    def find_one(self, query, projection=None):
        for doc in self.docs:
            if self._matches(doc, query):
                return self._project(doc, projection)
        return None

    def find(self, query, projection=None):
        matched = [self._project(d, projection) for d in self.docs if self._matches(d, query)]
        return _RealisticMongoCursor(matched)

    def insert_one(self, doc):
        self._seq += 1
        stored = copy.deepcopy(doc)
        stored.setdefault("_id", f"oid-{self._seq}")
        self.docs.append(stored)
        return SimpleNamespace(inserted_id=stored["_id"])

    def update_one(self, query, update, upsert=False):
        target = next((d for d in self.docs if self._matches(d, query)), None)
        is_insert = target is None
        if is_insert:
            if not upsert:
                return SimpleNamespace(matched_count=0, modified_count=0)
            self._seq += 1
            target = {"_id": f"oid-{self._seq}"}
            for k, v in query.items():
                target[k] = v
            self.docs.append(target)

        if is_insert and "$setOnInsert" in update:
            for k, v in update["$setOnInsert"].items():
                target[k] = copy.deepcopy(v)
        if "$set" in update:
            for k, v in update["$set"].items():
                target[k] = copy.deepcopy(v)
        if "$inc" in update:
            for k, v in update["$inc"].items():
                target[k] = int(target.get(k, 0)) + int(v)

        return SimpleNamespace(matched_count=1, modified_count=1)


def _make_mongo_backed_store() -> tuple[LearningStore, _RealisticMongoCollection, _RealisticMongoCollection]:
    store = LearningStore.__new__(LearningStore)
    store.uri = "mongodb://mocked"
    store.database_name = "test_db"
    store.client = MagicMock()
    store.db = MagicMock()
    store.interactions = _RealisticMongoCollection()
    store.conversations = _RealisticMongoCollection()
    store.progress = _RealisticMongoCollection()
    store.evaluations = _RealisticMongoCollection()
    store.is_available = True
    store.local_storage = {"interactions": [], "progress": {}, "evaluations": [], "conversations": {}}
    return store, store.conversations, store.interactions


def _mock_gemini_client(reply_text="I'm here to listen."):
    client = MagicMock()
    candidate = MagicMock()
    candidate.finish_reason = "STOP"
    result = MagicMock()
    result.candidates = [candidate]
    result.text = reply_text
    client.models.generate_content.return_value = result
    return client


def test_mongo_upsert_preserves_existing_fields_and_updates_state():
    store, convs_col, _ = _make_mongo_backed_store()
    student_id = "stu-mongo-1"
    conv_id = "conv-mongo-1"

    # Seed existing conversation with custom metadata + title
    convs_col.insert_one({
        "conversation_id": conv_id,
        "student_id": student_id,
        "title": "My Custom Title",
        "mode": "unified",
        "pinned": True,
        "message_count": 1,
    })

    store.save_interaction(
        student_id=student_id,
        learning_context={"student_question": "Just listen please", "status": "emotional_support"},
        educational_response="I am listening.",
        learning_steps=[],
        conversation_id=conv_id,
        conversation_state={
            "no_advice_requested": True,
            "language_preference": "Sinhala",
            "interaction_mode": "general",
            "active_topic": None,
            "current_skill_id": None,
            "current_objective_id": None,
            "current_learning_stage": "emotional_support",
        },
    )

    doc = convs_col.find_one({"student_id": student_id, "conversation_id": conv_id})
    # $setOnInsert did NOT overwrite existing title/mode; unrelated 'pinned' field preserved
    assert doc["title"] == "My Custom Title"
    assert doc["pinned"] is True
    assert doc["message_count"] == 2
    assert doc["no_advice_requested"] is True
    assert doc["language_preference"] == "Sinhala"
    assert doc["interaction_mode"] == "general"

    # Hydrate into fresh AgentStateManager
    fresh_mgr = AgentStateManager()
    state = fresh_mgr.get_or_create_state(student_id, conv_id)
    fresh_mgr.hydrate_from_learning_store(state, store)
    assert state.no_advice_requested is True
    assert state.language_preference == "Sinhala"
    assert state.interaction_mode == "general"
    assert state.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT


def test_e2e_learning_response_endpoint_with_history_and_restart(monkeypatch):
    store, convs_col, _ = _make_mongo_backed_store()
    ge_client = _mock_gemini_client("මම ඔබට සවන් දෙමින් ඉන්නවා.")

    orch1 = EmpathyOrchestrator(
        learning_store=store,
        general_empathy_agent=GeneralEmpathyAgent(client=ge_client, fallback_on_error=True),
    )

    class MockUserStore:
        def find_by_id(self, user_id):
            return {
                "_id": user_id,
                "student_id": "stu-e2e-1",
                "username": "e2e_student",
                "email": "e2e@example.com",
                "role": "student",
            }

        def ensure_student_id(self, user):
            return user

    monkeypatch.setattr(server, "learning_store", store)
    monkeypatch.setattr(server, "orchestrator", orch1)
    monkeypatch.setattr("auth.get_user_store", lambda: MockUserStore())
    monkeypatch.setattr("server.get_user_store", lambda: MockUserStore())
    monkeypatch.setattr(
        server,
        "_safety_gate",
        lambda: MagicMock(check_message=lambda *args, **kwargs: (None, None)),
    )

    token = create_access_token({
        "_id": "stu-e2e-1",
        "student_id": "stu-e2e-1",
        "username": "e2e_student",
        "email": "e2e@example.com",
        "role": "student",
    })
    headers = {"Authorization": f"Bearer {token}"}
    conv_id = "conv-e2e-1"
    client = server.app.test_client()

    # 1. User: "I don't want advice. Just listen."
    r1 = client.post(
        "/api/learning-response",
        json={"question": "I don't want advice. Just listen.", "conversation_id": conv_id, "history": []},
        headers=headers,
    )
    assert r1.status_code == 200
    assert convs_col.find_one({"student_id": "stu-e2e-1", "conversation_id": conv_id})["no_advice_requested"] is True

    # 2. User: "I had another difficult day." (passing history like frontend ChatPage.jsx does)
    history = [
        {"role": "user", "content": "I don't want advice. Just listen."},
        {"role": "assistant", "content": r1.get_json()["response"]},
    ]
    r2 = client.post(
        "/api/learning-response",
        json={"question": "I had another difficult day.", "conversation_id": conv_id, "history": history},
        headers=headers,
    )
    assert r2.status_code == 200
    assert "NO ADVICE" in ge_client.models.generate_content.call_args_list[-1].kwargs["contents"][-1]["parts"][0]["text"]

    # 3. User: "Please reply in Sinhala."
    history.extend([
        {"role": "user", "content": "I had another difficult day."},
        {"role": "assistant", "content": r2.get_json()["response"]},
    ])
    r3 = client.post(
        "/api/learning-response",
        json={"question": "Please reply in Sinhala.", "conversation_id": conv_id, "history": history},
        headers=headers,
    )
    assert r3.status_code == 200
    saved = convs_col.find_one({"student_id": "stu-e2e-1", "conversation_id": conv_id})
    assert saved["no_advice_requested"] is True
    assert saved["language_preference"] == "Sinhala"

    # 4. Another emotional message before restart
    history.extend([
        {"role": "user", "content": "Please reply in Sinhala."},
        {"role": "assistant", "content": r3.get_json()["response"]},
    ])
    r4 = client.post(
        "/api/learning-response",
        json={"question": "I feel really exhausted.", "conversation_id": conv_id, "history": history},
        headers=headers,
    )
    assert r4.status_code == 200

    # 5. Simulate backend restart: brand-new AgentStateManager & EmpathyOrchestrator
    fresh_mgr = AgentStateManager()
    orch2 = EmpathyOrchestrator(
        learning_store=store,
        state_manager=fresh_mgr,
        general_empathy_agent=GeneralEmpathyAgent(client=ge_client, fallback_on_error=True),
    )
    monkeypatch.setattr(server, "orchestrator", orch2)

    # 6. User sends another message WITH frontend history payload
    history.extend([
        {"role": "user", "content": "I feel really exhausted."},
        {"role": "assistant", "content": r4.get_json()["response"]},
    ])
    r5 = client.post(
        "/api/learning-response",
        json={"question": "Everything feels too much today.", "conversation_id": conv_id, "history": history},
        headers=headers,
    )
    assert r5.status_code == 200

    restored_state = fresh_mgr.get_state("stu-e2e-1", conv_id)
    assert restored_state.no_advice_requested is True
    assert restored_state.language_preference == "Sinhala"
    last_user_text = ge_client.models.generate_content.call_args_list[-1].kwargs["contents"][-1]["parts"][0]["text"]
    assert "NO ADVICE" in last_user_text
    assert "[LANGUAGE PREFERENCE: Respond in Sinhala.]" in last_user_text


def test_default_conversation_id_hydrates_preferences_after_restart(monkeypatch):
    store, _, interactions_col = _make_mongo_backed_store()
    # Seed a legacy interaction on "default" without preferences
    interactions_col.insert_one({
        "student_id": "stu-def",
        "conversation_id": "default",
        "question": "Old legacy question",
        "response": "Old legacy response",
        "status": "learning_path_selected",
        "timestamp": store._now(),
    })

    ge_client = _mock_gemini_client("I hear you and I am here to listen.")
    orch1 = EmpathyOrchestrator(
        learning_store=store,
        general_empathy_agent=GeneralEmpathyAgent(client=ge_client, fallback_on_error=True),
    )
    orch1.orchestrate_turn(
        "stu-def", "stu-def",
        "No advice please, just listen.",
        conversation_id="default",
    )

    # Restart with fresh state manager using conversation_id="default"
    fresh_mgr = AgentStateManager()
    orch2 = EmpathyOrchestrator(
        learning_store=store,
        state_manager=fresh_mgr,
        general_empathy_agent=GeneralEmpathyAgent(client=ge_client, fallback_on_error=True),
    )
    orch2.orchestrate_turn(
        "stu-def", "stu-def",
        "I feel stressed today.",
        conversation_id="default",
    )
    restored = fresh_mgr.get_state("stu-def", "default")
    assert restored.no_advice_requested is True
    # Legacy interaction history must NOT be leaked into "default" turn
    assert all("Old legacy question" not in t.get("content", "") for t in restored.conversation_history)


def test_general_to_seek_skill_switch_and_back_to_general():
    store, _, _ = _make_mongo_backed_store()
    ge_client = _mock_gemini_client("I am here with you.")
    orch = EmpathyOrchestrator(
        learning_store=store,
        general_empathy_agent=GeneralEmpathyAgent(client=ge_client, fallback_on_error=True),
    )

    # 1. General
    orch.orchestrate_turn("stu-sw", "stu-sw", "I'm stressed about exams.", conversation_id="conv-sw")
    state = orch.state_manager.get_state("stu-sw", "conv-sw")
    assert state.interaction_mode == "general"

    # 2. SEEK Skill 01
    p1 = LearningPlannerOutput(
        skill={"id": "skill_01", "title": "Calming the Body and Mind"},
        learning_objective={"id": "obj_01_01", "objective_id": "obj_01_01", "title": "Body Literacy"},
        recommended_activity={"id": "act_01_01", "title": "Body Scan", "type": "activity", "interaction_type": "practical"},
        relevant_chunks=[{"id": "c1", "content": "Body literacy."}],
        recommended_next_action="proceed_to_activity",
        detected_emotion="calm",
        pending_objectives_count=5,
    )
    t1 = TutorOutput(
        answer="Body literacy.",
        suggested_questions=[],
        steps=[
            {"step": 1, "type": "direct_answer", "content": "Body literacy."},
            {"step": 2, "type": "learning_objective", "content": "Notice cues."},
            {"step": 3, "type": "activity", "content": "Try Body Scan.", "activity": {"id": "act_01_01", "title": "Body Scan", "type": "activity", "interaction_type": "practical"}},
            {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "Helps?", "options": ["True", "False"], "correct_answer": True},
        ],
        skill_id="skill_01",
        objective_id="obj_01_01",
    )
    with patch.object(orch.planner_agent, "execute", return_value=p1), \
         patch.object(orch.tutor_agent, "execute", side_effect=lambda inp, state=None: (setattr(state, "current_learning_stage", LearningStage.TUTORING) if state else None) or t1):
        orch.orchestrate_turn("stu-sw", "stu-sw", "What is body literacy?", conversation_id="conv-sw")

    state.metadata["recommended_activity"] = {"id": "act_01_01"}
    assert state.current_skill_id == "skill_01"
    assert state.interaction_mode == "seek_learning"

    # 3. Switch to SEEK Skill 03 -> stale skill_01 recommended_activity must be cleared
    p3 = LearningPlannerOutput(
        skill={"id": "skill_03", "title": "Emotional Awareness"},
        learning_objective={"id": "obj_03_01", "objective_id": "obj_03_01", "title": "Understanding Emotions"},
        recommended_activity=None,
        relevant_chunks=[{"id": "c3", "content": "Emotional awareness."}],
        recommended_next_action="introduce_concept_and_check",
        detected_emotion="calm",
        pending_objectives_count=5,
    )
    t3 = TutorOutput(
        answer="Emotional awareness.",
        suggested_questions=[],
        steps=[
            {"step": 1, "type": "direct_answer", "content": "Emotional awareness."},
            {"step": 2, "type": "learning_objective", "content": "Notice emotions."},
            {"step": 3, "type": "activity", "content": "Reflect.", "activity": None},
            {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "Helps?", "options": ["True", "False"], "correct_answer": True},
        ],
        skill_id="skill_03",
        objective_id="obj_03_01",
    )
    with patch.object(orch.planner_agent, "execute", return_value=p3), \
         patch.object(orch.tutor_agent, "execute", side_effect=lambda inp, state=None: (setattr(state, "current_learning_stage", LearningStage.TUTORING) if state else None) or t3):
        orch.orchestrate_turn("stu-sw", "stu-sw", "What is emotional awareness?", conversation_id="conv-sw")

    assert state.current_skill_id == "skill_03"
    assert "recommended_activity" not in state.metadata

    # 4. Back to General
    orch.orchestrate_turn("stu-sw", "stu-sw", "My friend is upset with me.", conversation_id="conv-sw")
    assert state.interaction_mode == "general"
    assert state.current_learning_stage == LearningStage.EMOTIONAL_SUPPORT
    assert state.current_skill_id == "skill_03"
