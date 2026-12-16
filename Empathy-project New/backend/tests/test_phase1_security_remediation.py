"""Phase 1 Security Remediation tests for F-15 (Quiz Answer Key Exposure)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import auth as auth_module
from auth import create_access_token
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService
from learning.response_sanitizer import SENSITIVE_ANSWER_KEYS, sanitize_student_payload
import server as server_module


def _collect_forbidden_keys(obj, path=""):
    """Recursively find any sensitive answer keys anywhere in a JSON structure."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else k
            if k in SENSITIVE_ANSWER_KEYS:
                found.append(cur)
            found.extend(_collect_forbidden_keys(v, cur))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_collect_forbidden_keys(item, f"{path}[{idx}]"))
    return found


@pytest.fixture
def isolated_client(monkeypatch):
    store = LearningStore(uri="mongodb://127.0.0.1:27017", database_name="test_phase1_sec_db")
    store.is_available = False
    store._check_or_reconnect = lambda: False

    fake_user_store = SimpleNamespace(
        is_available=True,
        is_token_revoked=lambda token: False,
        find_by_id=lambda sid: {"student_id": sid, "role": "student"},
        ensure_student_id=lambda user: user,
    )
    monkeypatch.setattr(auth_module, "get_user_store", lambda: fake_user_store)
    monkeypatch.setattr(server_module, "learning_store", store)
    monkeypatch.setattr(server_module, "progress_service", ProgressService())
    monkeypatch.setattr(
        server_module,
        "_safety_gate",
        lambda: SimpleNamespace(check_message=lambda *a, **kw: (None, 200)),
    )

    token = create_access_token({
        "_id": "STU-PHASE1-TEST",
        "student_id": "STU-PHASE1-TEST",
        "username": "phase1_student",
        "email": "phase1@example.com",
        "role": "student",
    })
    client = server_module.app.test_client()
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers


def test_sanitizer_strips_all_answer_keys_without_mutating_source():
    source = {
        "skill_id": "skill_01",
        "quiz": {
            "item_id": "q1",
            "questions": [
                {"question": "Q1", "options": ["A", "B"], "answer": "A", "correct_answer": "A", "correctAnswer": "A"},
            ],
        },
        "activities": [{"item_id": "a1", "best_answer": "B", "title": "Act"}],
    }
    sanitized = sanitize_student_payload(source)
    assert _collect_forbidden_keys(sanitized) == []
    assert sanitized["quiz"]["questions"][0]["options"] == ["A", "B"]
    assert sanitized["activities"][0]["title"] == "Act"
    # Source must remain intact for server-side grading
    assert source["quiz"]["questions"][0]["answer"] == "A"
    assert source["activities"][0]["best_answer"] == "B"


def test_unauthenticated_content_skills_strip_answer_keys(isolated_client):
    client, _ = isolated_client
    list_res = client.get("/api/content/skills")
    assert list_res.status_code == 200
    skills = list_res.get_json()["skills"]
    assert len(skills) >= 1

    for sk in skills:
        res = client.get(f"/api/content/skills/{sk['skill_id']}")
        assert res.status_code == 200
        data = res.get_json()
        assert _collect_forbidden_keys(data) == []


def test_unauthenticated_progress_structure_rejected(isolated_client):
    client, _ = isolated_client
    res = client.get("/api/progress/structure")
    assert res.status_code == 401


def test_authenticated_content_and_progress_structure_strip_answers(isolated_client):
    client, headers = isolated_client

    # Content skill endpoint
    skill_res = client.get("/api/content/skills/skill_01", headers=headers)
    assert skill_res.status_code == 200
    skill_data = skill_res.get_json()
    assert skill_data["skill_id"] == "skill_01"
    assert len(skill_data.get("objectives", [])) >= 1
    assert _collect_forbidden_keys(skill_data) == []

    # Progress structure endpoint
    struct_res = client.get("/api/progress/structure", headers=headers)
    assert struct_res.status_code == 200
    struct_data = struct_res.get_json()
    assert len(struct_data.get("chapters", [])) >= 1
    assert _collect_forbidden_keys(struct_data) == []


def test_server_side_quiz_grading_still_works_after_sanitization(isolated_client):
    client, headers = isolated_client

    # Fetch structure via API (sanitized) and verify answers are absent
    struct_res = client.get("/api/progress/structure", headers=headers)
    assert struct_res.status_code == 200
    assert _collect_forbidden_keys(struct_res.get_json()) == []

    # Locate a real objective quiz with questions in internal progress_service
    target_skill = None
    target_obj = None
    target_quiz = None
    for ch in server_module.progress_service.structure.get("chapters", []):
        for obj in ch.get("objectives", []):
            for item in obj.get("items", []):
                if item.get("type") == "quiz" and item.get("questions"):
                    target_skill = ch["chapter_id"]
                    target_obj = obj["objective_id"]
                    target_quiz = item
                    break
            if target_quiz:
                break
        if target_quiz:
            break

    assert target_quiz is not None, "Expected at least one quiz with questions in curriculum"

    # Build correct answers from internal server-side structure
    correct_answers = [
        q.get("answer") or q.get("correct_answer") or q.get("correctAnswer")
        for q in target_quiz["questions"]
    ]

    # Submit correct answers
    pass_res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": target_skill,
            "objective_id": target_obj,
            "item_id": target_quiz["item_id"],
            "item_type": "quiz",
            "answers": correct_answers,
            "source": "skills_page",
        },
        headers=headers,
    )
    assert pass_res.status_code == 200
    pass_data = pass_res.get_json()
    assert pass_data["quiz_score"] == 100
    assert pass_data["quiz_attempt_passed"] is True
    assert _collect_forbidden_keys(pass_data) == []

    # Submit wrong answers
    wrong_answers = ["__WRONG_OPTION__"] * len(target_quiz["questions"])
    fail_res = client.post(
        "/api/progress/item-complete",
        json={
            "skill_id": target_skill,
            "objective_id": target_obj,
            "item_id": target_quiz["item_id"],
            "item_type": "quiz",
            "answers": wrong_answers,
            "source": "skills_page",
        },
        headers=headers,
    )
    assert fail_res.status_code == 200
    fail_data = fail_res.get_json()
    assert fail_data["quiz_score"] == 0
    assert fail_data["quiz_attempt_passed"] is False
    assert _collect_forbidden_keys(fail_data) == []
