"""Focused regression tests for Phase 1 (Security & Functionality) and Phase 2 (Integration & Reliability)."""

import os
from unittest.mock import MagicMock, patch

import pytest
from pymongo.errors import PyMongoError

import auth
import init_fresh_database
import mongo_config
import server
from agents.definitions.emotional_support_agent import EmotionalSupportAgent, EmotionalSupportInput
from agents.definitions.tutor_agent import TutorAgent, TutorInput
from agents.state import AgentStateManager
from learning.learning_recommendation_service import LearningRecommendationService
from learning.semantic_search import _get_embedding
from rate_limiter import MultiWorkerRateLimiter


# =====================================================================
# Phase 1 Verification Tests
# =====================================================================


def test_unscreened_register_endpoint_is_blocked():
    client = server.app.test_client()
    res = client.post(
        "/api/auth/register",
        json={
            "username": "bypassuser",
            "email": "bypass@example.com",
            "gender": "Female",
            "password": "Password123!",
        },
    )
    assert res.status_code == 403
    assert "screening" in res.get_json()["error"].lower()


def test_register_complete_blocks_red_tier_screening():
    client = server.app.test_client()
    res = client.post(
        "/api/auth/register/complete",
        json={
            "username": "reduser",
            "email": "red@example.com",
            "gender": "Male",
            "password": "Password123!",
            "screening": {
                "phq9": [0, 0, 0, 0, 0, 0, 0, 0, 2],
                "functional": 1,
                "gad7": [0] * 7,
                "asq": [True, False, False, False],
                "asqNow": True,
                "context": {},
            },
            "pre_skill": {
                "conf": "3",
                "q03": "d",
                "q04": "b",
                "q09": "a",
                "q10": "c",
                "q14": "d",
                "q16": "d",
                "q17": "c",
                "q19": "a",
            },
        },
    )
    assert res.status_code == 403
    assert res.get_json()["tier"] == "red"


def test_register_validate_is_rate_limited():
    client = server.app.test_client()
    with patch.dict(
        os.environ,
        {"RATELIMIT_ENABLED": "true", "RATELIMIT_REGISTER_VALIDATE_LIMIT": "2"},
    ):
        with patch("server._duplicate_error", return_value=None):
            payload = {
                "username": "validuser1",
                "email": "valid1@example.com",
                "gender": "Female",
                "password": "Password123!",
            }
            r1 = client.post("/api/auth/register/validate", json=payload, environ_base={"REMOTE_ADDR": "10.10.10.55"})
            r2 = client.post("/api/auth/register/validate", json=payload, environ_base={"REMOTE_ADDR": "10.10.10.55"})
            r3 = client.post("/api/auth/register/validate", json=payload, environ_base={"REMOTE_ADDR": "10.10.10.55"})
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 429


def test_rate_limiter_trusted_proxy_ip_handling():
    limiter = MultiWorkerRateLimiter.__new__(MultiWorkerRateLimiter)
    # Untrusted remote_addr must ignore spoofed X-Forwarded-For
    with patch.dict(os.environ, {"TRUSTED_PROXIES": "10.0.0.1"}):
        with server.app.test_request_context(
            "/api/test",
            headers={"X-Forwarded-For": "1.2.3.4", "X-Real-IP": "5.6.7.8"},
            environ_base={"REMOTE_ADDR": "203.0.113.9"},
        ):
            assert limiter.get_client_ip() == "203.0.113.9"

        # Trusted proxy uses rightmost untrusted IP in X-Forwarded-For
        with server.app.test_request_context(
            "/api/test",
            headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.42, 10.0.0.1"},
            environ_base={"REMOTE_ADDR": "10.0.0.1"},
        ):
            assert limiter.get_client_ip() == "198.51.100.42"


def test_server_side_quiz_grading_ignores_forged_score():
    structure = {
        "chapters": [{
            "chapter_id": "skill_test",
            "title": "Test Skill",
            "objectives": [{
                "objective_id": "obj_test",
                "title": "Test Objective",
                "required_item_ids": ["quiz_test"],
                "items": [{
                    "item_id": "quiz_test",
                    "type": "quiz",
                    "title": "Quiz",
                    "passing_score": 90,
                    "questions": [
                        {"question_id": f"q_{i}", "question": f"Q{i}", "answer": "A"}
                        for i in range(10)
                    ],
                }],
            }],
        }]
    }
    store = MagicMock()
    store.get_progress.return_value = {
        "student_id": "STU-1",
        "skill_id": "skill_test",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }
    store.record_quiz_attempt.return_value = {
        "student_id": "STU-1",
        "skill_id": "skill_test",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {"quiz_test": 80},
    }

    with patch.object(server, "learning_store", store), patch.object(
        server, "progress_service", server.ProgressService(structure=structure)
    ):
        with server.app.test_request_context(
            "/api/progress/item-complete",
            method="POST",
            json={
                "skill_id": "skill_test",
                "item_id": "quiz_test",
                "item_type": "quiz",
                "quiz_score": 100,  # Forged client score!
                "answers": {f"q_{i}": ("A" if i < 8 else "B") for i in range(10)},  # Actual 80%
            },
        ):
            server.g.student_id = "STU-1"
            res, status = server.complete_learning_item.__wrapped__()
            assert status == 200
            data = res.get_json()
            assert data["quiz_score"] == 80
            assert data["quiz_passed"] is False


def test_token_revocation_db_error_fails_closed():
    store = auth.get_user_store()
    user = {
        "_id": "60c72b2f9b1d8b2bad000099",
        "student_id": "STU-DBERR",
        "username": "dberr",
        "email": "dberr@example.com",
        "role": "student",
    }
    token = auth.create_access_token(user)
    client = server.app.test_client()

    with patch.object(store, "is_token_revoked", side_effect=PyMongoError("db down")):
        res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert res.status_code == 503


# =====================================================================
# Phase 2 Reliability Tests
# =====================================================================


def test_gemini_clients_configure_http_timeout():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = TimeoutError("timed out")

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_TIMEOUT_MS": "12345"}):
        with patch("agents.definitions.emotional_support_agent.genai.Client", return_value=mock_client) as es_client:
            agent = EmotionalSupportAgent()
            out = agent.execute(
                EmotionalSupportInput(
                    student_id="STU-1",
                    authenticated_student_id="STU-1",
                    current_message="I feel stressed",
                )
            )
            assert out.is_fallback is True
            assert es_client.call_args.kwargs["http_options"].timeout == 12345

        with patch("agents.definitions.tutor_agent.genai.Client", return_value=mock_client) as tutor_client:
            t_agent = TutorAgent()
            t_out = t_agent.execute(
                TutorInput(
                    student_id="STU-1",
                    authenticated_student_id="STU-1",
                    student_question="What is tracking?",
                    skill_id="skill_01",
                    objective_id="obj_01_01",
                    relevant_chunks=[],
                )
            )
            assert t_out.is_fallback is True
            assert tutor_client.call_args.kwargs["http_options"].timeout == 12345

        with patch("learning.learning_recommendation_service.genai.Client", return_value=mock_client) as rec_client:
            rec_svc = LearningRecommendationService()
            res = rec_svc._try_gemini_recommend("I feel overwhelmed", "I feel overwhelmed")
            assert res is None
            assert rec_client.call_args.kwargs["http_options"].timeout == 12345

        with patch("learning.semantic_search.genai.Client") as emb_client:
            emb_client.return_value.models.embed_content.side_effect = TimeoutError("timed out")
            vec = _get_embedding("gemini-embedding-001", "unique-timeout-probe-text", {})
            assert isinstance(vec, list)
            assert emb_client.call_args.kwargs["http_options"].timeout == 12345


def test_cors_supports_cors_origins_fallback_and_blocks_disallowed_origin():
    with patch.dict(os.environ, {"FLASK_ENV": "production", "CORS_ALLOWED_ORIGINS": "", "CORS_ORIGINS": "https://app.empathy.test"}):
        assert server.configure_cors_origins() == ["https://app.empathy.test"]

    client = server.app.test_client()
    res = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert res.headers.get("Access-Control-Allow-Origin") != "https://evil.example.com"


def test_mongo_client_is_shared_per_uri():
    mongo_config.reset_mongo_clients()
    with patch("mongo_config.MongoClient") as mock_mc:
        c1 = mongo_config.get_mongo_client("mongodb://localhost:27017")
        c2 = mongo_config.get_mongo_client("mongodb://localhost:27017")
        assert c1 is c2
        assert mock_mc.call_count == 1
    mongo_config.reset_mongo_clients()


def test_init_fresh_database_includes_all_required_collections():
    required = {
        "users",
        "revoked_tokens",
        "rate_limits",
        "screening_results",
        "safety_rescreenings",
        "pre_skill_assessments",
        "learning_interactions",
        "conversations",
        "student_progress",
        "controller_evaluations",
        "safety_events",
        "student_safety_status",
    }
    assert required.issubset(set(init_fresh_database.COLLECTIONS))


def test_agent_state_manager_hydrates_across_workers():
    mock_store = MagicMock()
    mock_store.list_interactions.return_value = [
        {
            "conversation_id": "conv-multi-1",
            "question": "How do I track sensations?",
            "response": "Start by noticing your breath.",
            "selected_skill": {"id": "skill_01"},
            "learning_objective": {"id": "obj_01_01"},
        }
    ]
    mock_store.get_all_progress.return_value = [{"completed_objective_ids": ["obj_01_01"]}]

    worker2_mgr = AgentStateManager()
    state = worker2_mgr.get_or_create_state("STU-W2", "conv-multi-1")
    worker2_mgr.hydrate_from_learning_store(state, mock_store)

    assert len(state.conversation_history) == 2
    assert state.current_skill_id == "skill_01"
    assert state.current_objective_id == "obj_01_01"
    assert "obj_01_01" in state.completed_objectives


def test_wsgi_and_gunicorn_config_load():
    import importlib.util
    import wsgi
    assert wsgi.application is server.app
    spec = importlib.util.spec_from_file_location("gunicorn_conf", "gunicorn.conf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.worker_class == "gthread"
    assert mod.preload_app is False
