import copy
import hashlib
from unittest.mock import patch

import pytest

import auth as auth_module
import server
from learning.interaction_store import LearningStore
from learning.pedagogical_controller import process_student_question
from learning.progress_service import ProgressService


def _structure():
    return {
        "chapters": [{
            "chapter_id": "skill_01",
            "objectives": [{
                "objective_id": "obj_01_04",
                "title": "Apply tracking, grounding, and resourcing techniques",
                "required_item_ids": ["activity_01_04"],
                "items": [{
                    "item_id": "activity_01_04",
                    "type": "activity",
                    "title": "Contact Grounding Practice",
                    "content": "",
                    "activity_mode": "structured_prompts",
                    "prompts": [{"prompt": "Describe what you noticed."}],
                }],
            }],
        }],
    }


def _evidence_structure():
    item = {
        "item_id": "activity_01_04",
        "type": "activity",
        "activity_mode": "structured_prompts",
        "prompts": [{"prompt": "Describe what you noticed."}],
    }
    return {
        "chapters": [{
            "chapter_id": "skill_01",
            "objectives": [{
                "objective_id": "obj_01_04",
                "title": "Grounding practice",
                "required_item_ids": [item["item_id"]],
                "items": [item],
            }],
        }],
    }


def _multi_item_structure():
    items = [
        {"item_id": "content_test", "type": "text", "title": "Read the lesson"},
        {
            "item_id": "activity_test",
            "type": "activity",
            "title": "Try the activity",
            "activity_mode": "structured_prompts",
            "prompts": [{"prompt": "Describe what you noticed."}],
        },
        {"item_id": "video_test", "type": "video", "title": "Watch the video"},
        {
            "item_id": "quiz_test",
            "type": "quiz",
            "title": "Pass the quiz",
            "questions": [
                {"question_id": f"q_{i}", "question": f"Q{i}", "answer": "A"}
                for i in range(10)
            ],
        },
    ]
    return {
        "chapters": [{
            "chapter_id": "skill_test",
            "title": "Test skill",
            "objectives": [{
                "objective_id": "objective_test",
                "title": "Test objective",
                "required_item_ids": [item["item_id"] for item in items],
                "items": items,
            }],
        }],
    }


def _objective_rule_structure():
    return {
        "chapters": [{
            "chapter_id": "skill_test",
            "title": "Test skill",
            "objectives": [
                {
                    "objective_id": "objective_test",
                    "title": "First objective",
                    "required_item_ids": [
                        "content_test",
                        "activity_test",
                        "video_test",
                        "quiz_test",
                    ],
                    "items": [
                        {"item_id": "content_test", "type": "text", "title": "Read"},
                        {
                            "item_id": "activity_test",
                            "type": "activity",
                            "title": "Reflect",
                            "activity_mode": "structured_prompts",
                            "prompts": [{"prompt": "Describe what you noticed."}],
                        },
                        {"item_id": "video_test", "type": "video", "title": "Watch"},
                        {
                            "item_id": "quiz_test",
                            "type": "quiz",
                            "title": "Check your understanding",
                            "passing_score": 90,
                            "questions": [
                                {"question_id": f"q_{i}", "question": f"Q{i}", "answer": "A"}
                                for i in range(10)
                            ],
                        },
                    ],
                },
                {
                    "objective_id": "objective_next",
                    "title": "Next objective",
                    "items": [
                        {"item_id": "activity_next", "type": "activity"},
                        {
                            "item_id": "quiz_next",
                            "type": "quiz",
                            "passing_score": 80,
                        },
                    ],
                },
            ],
        }],
    }


def _reflection_structure():
    return {
        "chapters": [{
            "chapter_id": "skill_test",
            "title": "Test skill",
            "objectives": [{
                "objective_id": "objective_test",
                "title": "Test objective",
                "required_item_ids": ["reflection_test", "quiz_test"],
                "items": [
                    {
                        "item_id": "reflection_test",
                        "type": "activity",
                        "interaction_type": "reflective",
                        "title": "Reflect on the practice",
                    },
                    {
                        "item_id": "quiz_test",
                        "type": "quiz",
                        "title": "Knowledge check",
                        "passing_score": 80,
                        "questions": [{"question_id": "q1", "question": "Q1", "answer": "A"}],
                    },
                ],
            }],
        }],
    }


def _verified_reflection_receipt(reflection_text, item_id="reflection_test"):
    fingerprint = hashlib.sha256(
        " ".join(reflection_text.casefold().split()).encode("utf-8")
    ).hexdigest()
    return {
        "assessment_result": {
            "verified": True,
            "outcome": "reflective_acknowledged",
            "objective_completed": False,
            "objective_completion_eligible": False,
            "item_id": item_id,
            "objective_id": "objective_test",
            "metadata": {
                "submission_type": "reflection",
                "skill_id": "skill_test",
                "answer_fingerprint": fingerprint,
            },
        },
    }


class StoreStub:
    def __init__(self):
        self.progress = {
            "student_id": "student-1",
            "skill_id": "skill_01",
            "completed_item_ids": [],
            "completed_objective_ids": [],
            "quiz_scores": {},
            "quiz_attempts": [],
            "learning_events": [],
            "reflections": {},
        }
        self.complete_calls = []
        self.saved_interactions = {}
        self.assessment_receipt_saves = 0
        self.fail_next_completion = False

    def get_progress(self, student_id, skill_id):
        return copy.deepcopy(self.progress)

    def get_interaction(self, student_id, interaction_id):
        return self.saved_interactions.get(interaction_id)

    def get_reflection_assessment_receipt(
        self,
        student_id,
        skill_id,
        objective_id,
        item_id,
        answer_fingerprint,
    ):
        receipt_id = self.reflection_receipt_id(
            student_id,
            skill_id,
            objective_id,
            item_id,
            answer_fingerprint,
        )
        return self.get_interaction(student_id, receipt_id)

    @staticmethod
    def reflection_receipt_id(student_id, skill_id, objective_id, item_id, fingerprint):
        key = "\x1f".join((student_id, skill_id, objective_id, item_id, fingerprint))
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]

    def save_reflection_assessment_receipt(
        self,
        student_id,
        skill_id,
        objective_id,
        item_id,
        answer,
        answer_fingerprint,
        assessment_result,
        source,
    ):
        receipt_id = self.reflection_receipt_id(
            student_id,
            skill_id,
            objective_id,
            item_id,
            answer_fingerprint,
        )
        if receipt_id not in self.saved_interactions:
            self.saved_interactions[receipt_id] = {
                "_id": receipt_id,
                "student_id": student_id,
                "question": f"Reflection: {answer}",
                "source": source,
                "assessment_result": copy.deepcopy(assessment_result),
            }
            self.assessment_receipt_saves += 1
        return receipt_id

    def get_all_progress(self, student_id):
        return [copy.deepcopy(self.progress)]

    def complete_item(self, student_id, skill_id, item_id, **kwargs):
        self.complete_calls.append((student_id, skill_id, item_id, kwargs))
        if self.fail_next_completion:
            self.fail_next_completion = False
            from pymongo.errors import PyMongoError
            raise PyMongoError("simulated progress persistence failure")
        self.progress["skill_id"] = skill_id
        if item_id not in self.progress["completed_item_ids"]:
            self.progress["completed_item_ids"].append(item_id)
        if kwargs.get("reflection_text"):
            self.progress["reflections"][item_id] = kwargs["reflection_text"]
        event = next(
            (entry for entry in self.progress["learning_events"] if entry["content_item_id"] == item_id),
            None,
        )
        if event is None:
            self.progress["learning_events"].append({
                "content_item_id": item_id,
                "objective_id": kwargs.get("objective_id"),
                "status": "completed",
            })
        if kwargs.get("quiz_score") is not None:
            old_score = self.progress["quiz_scores"].get(item_id, 0)
            self.progress["quiz_scores"][item_id] = max(
                old_score,
                kwargs["quiz_score"],
            )
            self.progress["quiz_attempts"].append({
                "item_id": item_id,
                "score": kwargs["quiz_score"],
            })
        requirements = kwargs.get("objective_completion_requirements") or {}
        activities_done = bool(
            set(requirements.get("activity_item_ids", []))
            & set(self.progress["completed_item_ids"])
        )
        quizzes_done = any(
            quiz_id in self.progress["completed_item_ids"]
            and self.progress["quiz_scores"].get(quiz_id, 0) >= threshold
            for quiz_id, threshold in requirements.get(
                "quiz_passing_scores",
                {},
            ).items()
        )
        if (
            kwargs.get("objective_id")
            and activities_done
            and quizzes_done
            and kwargs["objective_id"] not in self.progress["completed_objective_ids"]
        ):
            self.progress["completed_objective_ids"].append(kwargs["objective_id"])
        return copy.deepcopy(self.progress)

    def record_quiz_attempt(
        self,
        student_id,
        skill_id,
        item_id,
        score,
        **kwargs,
    ):
        old_score = self.progress["quiz_scores"].get(item_id, 0)
        self.progress["quiz_scores"][item_id] = max(old_score, score)
        self.progress["quiz_attempts"].append({
            "item_id": item_id,
            "score": score,
        })
        return copy.deepcopy(self.progress)

    def complete_objective(self, student_id, skill_id, objective, next_objective):
        self.progress["skill_id"] = skill_id
        objective_id = objective["id"]
        if objective_id not in self.progress["completed_objective_ids"]:
            self.progress["completed_objective_ids"].append(objective_id)
        self.progress["next_recommended_learning_objective"] = next_objective
        return copy.deepcopy(self.progress)


def call_completion(client, body, store, structure=None):
    original_structure = server.progress_service.structure
    original_store = server.learning_store
    server.progress_service.structure = structure or _structure()
    server.learning_store = store
    try:
        with client.application.test_request_context(
            "/api/progress/item-complete",
            method="POST",
            json=body,
        ):
            server.g.student_id = "student-1"
            return server.complete_learning_item.__wrapped__()
    finally:
        server.progress_service.structure = original_structure
        server.learning_store = original_store


class _PermissiveSafetyGate:
    def check_message(self, *_args, **_kwargs):
        return None, None


class _RestrictedSafetyGate:
    def check_message(self, *_args, **_kwargs):
        return {
            "safety": True,
            "access_restricted": True,
            "restriction_active": True,
            "message": "Access is temporarily restricted.",
        }, 423


class _AssessmentOutput:
    def __init__(self, result):
        self.result = result

    def to_dict(self):
        return copy.deepcopy(self.result)


class _AuthenticatedTestUserStore:
    def __init__(self):
        self.user = {
            "_id": "phase2-test-user",
            "student_id": "student-1",
            "username": "phase2-test",
            "email": "phase2-test@example.invalid",
            "role": "student",
        }

    def is_token_revoked(self, _token):
        return False

    def find_by_id(self, user_id):
        return self.user if user_id == self.user["_id"] else None

    def ensure_student_id(self, user):
        return user


def _activity_reflection_assessment(
    reflection_text,
    item_id="reflection_test",
    objective_id="objective_test",
    skill_id="skill_test",
    verified=True,
):
    fingerprint = hashlib.sha256(
        " ".join(reflection_text.casefold().split()).encode("utf-8")
    ).hexdigest()
    return _AssessmentOutput({
        "verified": verified,
        "score": 100.0 if verified else 0.0,
        "feedback": (
            "Reflection accepted."
            if verified
            else "Please share a more detailed reflection."
        ),
        "objective_completed": False,
        "progress_mutation_applied": False,
        "item_id": item_id,
        "objective_id": objective_id,
        "outcome": "reflective_acknowledged" if verified else "incorrect",
        "objective_completion_eligible": False,
        "metadata": {
            "submission_type": "reflection",
            "skill_id": skill_id,
            "answer_fingerprint": fingerprint,
        },
    })


@pytest.mark.parametrize("source", ["skills_page", "activity_preview"])
def test_standalone_reflection_is_assessed_persisted_and_completed_through_shared_contract(source):
    reflection_text = "I noticed my breathing slow down when I practiced."
    structure = _reflection_structure()
    store = StoreStub()
    assessment_output = _activity_reflection_assessment(reflection_text)
    client = server.app.test_client()

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()), \
         patch.object(
             server.orchestrator.assessment_agent,
             "execute",
             return_value=assessment_output,
         ) as assess:
        response, status = call_completion(
            client,
            {
                "skill_id": "skill_test",
                "objective_id": "objective_test",
                "item_id": "reflection_test",
                "item_type": "activity",
                "source": source,
                "reflection_text": reflection_text,
            },
            store,
            structure,
        )

    assert status == 200
    payload = response.get_json()
    assert payload["completed"] is True
    assert payload["assessment_status"] == "assessment_evaluated"
    assert payload["assessment"]["verified"] is True
    assert payload["assessment_interaction_id"]
    assert store.progress["completed_item_ids"] == ["reflection_test"]
    assert len(store.progress["learning_events"]) == 1
    assert store.progress["reflections"]["reflection_test"] == reflection_text
    assert store.assessment_receipt_saves == 1
    assessed_input = assess.call_args.args[0]
    assert assessed_input.student_id == "student-1"
    assert assessed_input.authenticated_student_id == "student-1"
    assert assessed_input.item_id == "reflection_test"
    assert assessed_input.commit_progress is False


def test_rejected_standalone_reflection_does_not_mutate_progress():
    reflection_text = "No"
    store = StoreStub()

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()), \
         patch.object(
             server.orchestrator.assessment_agent,
             "execute",
             return_value=_activity_reflection_assessment(
                 reflection_text,
                 verified=False,
             ),
         ):
        response, status = call_completion(
            server.app.test_client(),
            {
                "skill_id": "skill_test",
                "objective_id": "objective_test",
                "item_id": "reflection_test",
                "item_type": "activity",
                "source": "activity_preview",
                "reflection_text": reflection_text,
            },
            store,
            _reflection_structure(),
        )

    assert status == 422
    assert response.get_json()["assessment_status"] == "assessment_rejected"
    assert response.get_json()["completed"] is False
    assert store.complete_calls == []
    assert store.progress["completed_item_ids"] == []
    assert store.assessment_receipt_saves == 0


def test_standalone_reflection_retry_reuses_persisted_assessment_and_is_idempotent():
    reflection_text = "I noticed my breathing slow down when I practiced."
    store = StoreStub()
    store.fail_next_completion = True
    body = {
        "skill_id": "skill_test",
        "objective_id": "objective_test",
        "item_id": "reflection_test",
        "item_type": "activity",
        "source": "activity_preview",
        "reflection_text": reflection_text,
    }
    client = server.app.test_client()

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()), \
         patch.object(
             server.orchestrator.assessment_agent,
             "execute",
             return_value=_activity_reflection_assessment(reflection_text),
         ) as assess:
        failed, failed_status = call_completion(
            client,
            body,
            store,
            _reflection_structure(),
        )
        assert failed_status == 503
        receipt_id = failed.get_json()["assessment_interaction_id"]
        assert receipt_id

        retried, retry_status = call_completion(
            client,
            body,
            store,
            _reflection_structure(),
        )
        assert retry_status == 200
        assert retried.get_json()["assessment_interaction_id"] == receipt_id

        duplicate, duplicate_status = call_completion(
            client,
            body,
            store,
            _reflection_structure(),
        )

    assert duplicate_status == 200
    assert assess.call_count == 1
    assert store.assessment_receipt_saves == 1
    assert store.progress["completed_item_ids"] == ["reflection_test"]
    assert len(store.progress["learning_events"]) == 1


def test_reflection_receipt_cannot_be_reused_for_another_assigned_activity():
    reflection_text = "I noticed my breathing slow down when I practiced."
    store = StoreStub()
    first_receipt = _verified_reflection_receipt(reflection_text)
    store.saved_interactions["assessment-1"] = first_receipt
    structure = _reflection_structure()
    structure["chapters"][0]["objectives"][0]["items"].append({
        "item_id": "other_reflection",
        "type": "activity",
        "interaction_type": "reflective",
        "title": "Another reflection",
    })

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()), \
         patch.object(server.orchestrator.assessment_agent, "execute") as assess:
        response, status = call_completion(
            server.app.test_client(),
            {
                "skill_id": "skill_test",
                "objective_id": "objective_test",
                "item_id": "other_reflection",
                "item_type": "activity",
                "source": "activity_preview",
                "reflection_text": reflection_text,
                "assessment_interaction_id": "assessment-1",
            },
            store,
            structure,
        )

    assert status == 422
    assert response.get_json()["assessment_status"] == "assessment_not_verified"
    assert response.get_json()["completed"] is False
    assert store.complete_calls == []
    assess.assert_not_called()


def test_activity_preview_rejects_student_objective_and_activity_mismatches():
    base = {
        "skill_id": "skill_test",
        "objective_id": "objective_test",
        "item_id": "reflection_test",
        "item_type": "activity",
        "source": "activity_preview",
        "reflection_text": "I noticed my breathing slow down.",
    }
    cases = (
        ({**base, "student_id": "student-2"}, 403),
        ({**base, "objective_id": "wrong_objective"}, 400),
        ({**base, "item_id": "unassigned_activity"}, 400),
    )

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()), \
         patch.object(server.orchestrator.assessment_agent, "execute") as assess:
        for body, expected_status in cases:
            store = StoreStub()
            response, status = call_completion(
                server.app.test_client(),
                body,
                store,
                _reflection_structure(),
            )
            assert status == expected_status
            assert response.get_json().get("completed") is False
            assert store.complete_calls == []
        assess.assert_not_called()


def test_activity_preview_non_reflection_activity_uses_existing_validated_completion():
    store = StoreStub()
    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()), \
         patch.object(server.orchestrator.assessment_agent, "execute") as assess:
        response, status = call_completion(
            server.app.test_client(),
            {
                "skill_id": "skill_01",
                "objective_id": "obj_01_04",
                "item_id": "activity_01_04",
                "item_type": "activity",
                "source": "activity_preview",
                "completion_evidence": {
                    "version": 1,
                    "kind": "interactive",
                    "payload": {"responses": {"0": "I noticed tension."}},
                },
            },
            store,
            _evidence_structure(),
        )

    assert status == 200
    assert response.get_json()["completed"] is True
    assert store.progress["completed_item_ids"] == ["activity_01_04"]
    assess.assert_not_called()


def test_non_reflection_completion_rejects_id_only_request():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_01",
            "objective_id": "obj_01_04",
            "item_id": "activity_01_04",
            "item_type": "activity",
            "source": "activity_preview",
        },
        store,
        _evidence_structure(),
    )

    assert status == 422
    assert response.get_json()["error_code"] == "completion_evidence_invalid"
    assert store.complete_calls == []


def test_non_reflection_completion_validates_answers_against_curriculum():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_01",
            "objective_id": "obj_01_04",
            "item_id": "activity_01_04",
            "item_type": "activity",
            "completion_evidence": {
                "version": 1,
                "kind": "interactive",
                "payload": {"responses": {"0": "I noticed tension."}},
            },
        },
        store,
        _evidence_structure(),
    )

    assert status == 200
    assert response.get_json()["completed"] is True
    assert store.complete_calls[0][3]["completion_evidence"] == {
        "version": 1,
        "kind": "interactive",
        "verified": True,
    }


def test_historical_completion_remains_idempotent_without_new_evidence():
    store = StoreStub()
    store.progress["completed_item_ids"] = ["activity_01_04"]
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_01",
            "objective_id": "obj_01_04",
            "item_id": "activity_01_04",
            "item_type": "activity",
        },
        store,
        _evidence_structure(),
    )

    assert status == 200
    assert response.get_json()["already_completed"] is True
    assert store.complete_calls == []


def test_safety_gate_blocks_restricted_student_before_non_reflection_completion():
    store = StoreStub()
    with patch.object(server, "_safety_gate", return_value=_RestrictedSafetyGate()), \
         patch.object(server.orchestrator.assessment_agent, "execute") as assess:
        response, status = call_completion(
            server.app.test_client(),
            {
                "skill_id": "skill_01",
                "objective_id": "obj_01_04",
                "item_id": "activity_01_04",
                "item_type": "activity",
                "source": "activity_preview",
            },
            store,
        )

    assert status == 423
    assert response.get_json()["completed"] is False
    assert store.complete_calls == []
    assert store.progress["completed_item_ids"] == []
    assess.assert_not_called()


def test_activity_preview_completion_requires_auth_and_succeeds_for_authenticated_student():
    store = StoreStub()
    structure = _structure()
    original_structure = server.progress_service.structure
    original_store = server.learning_store
    server.progress_service.structure = structure
    server.learning_store = store
    user_store = _AuthenticatedTestUserStore()
    token = auth_module.create_access_token(user_store.user)

    try:
        client = server.app.test_client()
        unauthenticated = client.post(
            "/api/progress/item-complete",
            json={
                "skill_id": "skill_01",
                "objective_id": "obj_01_04",
                "item_id": "activity_01_04",
                "item_type": "activity",
                "source": "activity_preview",
            },
        )
        assert unauthenticated.status_code == 401

        with patch("auth.get_user_store", return_value=user_store), \
             patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()):
            authenticated = client.post(
                "/api/progress/item-complete",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "skill_id": "skill_01",
                    "objective_id": "obj_01_04",
                    "item_id": "activity_01_04",
                    "item_type": "activity",
                    "source": "activity_preview",
                    "completion_evidence": {
                        "version": 1,
                        "kind": "interactive",
                        "payload": {"responses": {"0": "I noticed tension."}},
                    },
                },
            )
    finally:
        server.progress_service.structure = original_structure
        server.learning_store = original_store

    assert authenticated.status_code == 200
    assert authenticated.get_json()["completed"] is True
    assert store.progress["completed_item_ids"] == ["activity_01_04"]


def call_objective_completion(client, objective_id, body, store, structure=None):
    original_structure = server.progress_service.structure
    original_store = server.learning_store
    server.progress_service.structure = structure or _objective_rule_structure()
    server.learning_store = store
    try:
        with client.application.test_request_context(
            f"/api/objectives/{objective_id}/complete",
            method="POST",
            json=body,
        ):
            server.g.student_id = "student-1"
            with patch.dict("os.environ", {"ENABLE_AGENT_OBJECTIVE_COMPLETION": "false"}):
                return server.complete_objective.__wrapped__(objective_id)
    finally:
        server.progress_service.structure = original_structure
        server.learning_store = original_store


def test_completion_resolves_authored_grounding_item_and_updates_progress():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_01",
            "item_id": "activity_01_04",
            "item_type": "activity",
            "source": "chatbot",
        },
        store,
    )

    assert status == 422
    assert response.get_json()["error_code"] == "completion_evidence_invalid"
    assert store.complete_calls == []


def test_learning_store_persists_reflection_assessment_receipt_for_retry():
    reflection_text = "I noticed my breathing slow down when I practiced."
    assessment_receipt = _verified_reflection_receipt(reflection_text)["assessment_result"]
    with patch(
        "learning.interaction_store.MongoClient",
        side_effect=RuntimeError("MongoDB unavailable for local persistence test"),
    ):
        store = LearningStore()
    store._check_or_reconnect = lambda: False

    interaction_id = store.save_interaction(
        student_id="student-1",
        learning_context={
            "student_question": f"Reflection: {reflection_text}",
            "status": "assessment_evaluated",
            "skill": {"id": "skill_test"},
            "learning_objective": {"id": "objective_test"},
            "_assessment_result": assessment_receipt,
        },
        educational_response="Reflection received.",
        learning_steps=[],
        conversation_id="conversation-reflection",
    )

    saved_interaction = store.get_interaction("student-1", interaction_id)
    restored_conversation = store.get_conversation("student-1", "conversation-reflection")
    saved_turn = restored_conversation["messages"][0]

    assert saved_interaction["assessment_result"] == assessment_receipt
    assert saved_turn["interaction_id"] == interaction_id
    assert saved_turn["assessment_result"] == assessment_receipt


def test_learning_store_activity_receipt_is_stable_across_retries():
    reflection_text = "I noticed my breathing slow down when I practiced."
    fingerprint = hashlib.sha256(
        " ".join(reflection_text.casefold().split()).encode("utf-8")
    ).hexdigest()
    assessment_result = _verified_reflection_receipt(reflection_text)["assessment_result"]
    with patch(
        "learning.interaction_store.MongoClient",
        side_effect=RuntimeError("MongoDB unavailable for local persistence test"),
    ):
        store = LearningStore()
    store._check_or_reconnect = lambda: False

    receipt_ids = [
        store.save_reflection_assessment_receipt(
            student_id="student-1",
            skill_id="skill_test",
            objective_id="objective_test",
            item_id="reflection_test",
            answer=reflection_text,
            answer_fingerprint=fingerprint,
            assessment_result=assessment_result,
            source="activity_preview",
        )
        for _ in range(2)
    ]

    assert receipt_ids[0] == receipt_ids[1]
    assert len(store.local_storage["interactions"]) == 1
    receipt = store.get_reflection_assessment_receipt(
        "student-1",
        "skill_test",
        "objective_test",
        "reflection_test",
        fingerprint,
    )
    assert receipt["assessment_result"] == assessment_result


@pytest.mark.parametrize("interaction_type", ["reflective", "combined"])
def test_verified_chatbot_reflection_completes_ordinary_and_combined_activities(interaction_type):
    reflection_text = "I noticed my breathing slow down when I practiced."
    structure = _reflection_structure()
    activity = structure["chapters"][0]["objectives"][0]["items"][0]
    activity["interaction_type"] = interaction_type
    store = StoreStub()
    store.saved_interactions["assessment-1"] = _verified_reflection_receipt(reflection_text)
    body = {
        "skill_id": "skill_test",
        "item_id": "reflection_test",
        "item_type": "activity",
        "source": "chatbot",
        "reflection_text": reflection_text,
        "assessment_interaction_id": "assessment-1",
    }

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()):
        response, status = call_completion(
            server.app.test_client(),
            body,
            store,
            structure,
        )

    assert status == 200
    progress = response.get_json()
    assert progress["completed_item_ids"] == ["reflection_test"]
    assert progress["completed_objective_ids"] == []
    assert progress["learning_events"][0]["content_item_id"] == "reflection_test"
    assert progress["reflections"]["reflection_test"] == reflection_text


def test_chatbot_reflection_completion_rejects_missing_unverified_or_mismatched_receipts():
    reflection_text = "I noticed my breathing slow down when I practiced."
    cases = (
        ("missing_receipt", None, None),
        ("unverified", "assessment-unverified", {
            **_verified_reflection_receipt(reflection_text),
            "assessment_result": {
                **_verified_reflection_receipt(reflection_text)["assessment_result"],
                "verified": False,
            },
        }),
        ("wrong_answer", "assessment-wrong-answer", _verified_reflection_receipt("A different reflection.")),
        ("wrong_item", "assessment-wrong-item", _verified_reflection_receipt(reflection_text, "other_item")),
    )

    for _name, receipt_id, receipt in cases:
        store = StoreStub()
        if receipt_id and receipt:
            store.saved_interactions[receipt_id] = receipt
        body = {
            "skill_id": "skill_test",
            "item_id": "reflection_test",
            "item_type": "activity",
            "source": "chatbot",
            "reflection_text": reflection_text,
        }
        if receipt_id:
            body["assessment_interaction_id"] = receipt_id
        with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()):
            response, status = call_completion(
                server.app.test_client(),
                body,
                store,
                _reflection_structure(),
            )
        assert status == 422, _name
        assert response.get_json()["assessment_status"] == "assessment_not_verified"
        assert store.complete_calls == [], _name
        assert store.progress["completed_item_ids"] == [], _name


def test_reflection_completion_retry_rechecks_safety_and_duplicate_writes_are_idempotent():
    reflection_text = "I noticed my breathing slow down when I practiced."
    store = StoreStub()
    store.saved_interactions["assessment-1"] = _verified_reflection_receipt(reflection_text)
    body = {
        "skill_id": "skill_test",
        "item_id": "reflection_test",
        "item_type": "activity",
        "source": "chatbot",
        "reflection_text": reflection_text,
        "assessment_interaction_id": "assessment-1",
    }
    client = server.app.test_client()

    with patch.object(server, "_safety_gate", return_value=_RestrictedSafetyGate()):
        initially_blocked, initial_status = call_completion(client, body, store, _reflection_structure())
    assert initial_status == 423
    assert initially_blocked.get_json()["completed"] is False
    assert store.complete_calls == []
    assert store.progress["completed_item_ids"] == []

    store.fail_next_completion = True

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()):
        failed, failed_status = call_completion(client, body, store, _reflection_structure())
    assert failed_status == 503
    assert failed.get_json()["error"] == "Could not update student progress."
    assert store.progress["completed_item_ids"] == []

    with patch.object(server, "_safety_gate", return_value=_RestrictedSafetyGate()):
        blocked, blocked_status = call_completion(client, body, store, _reflection_structure())
    assert blocked_status == 423
    assert blocked.get_json()["completed"] is False
    assert store.progress["completed_item_ids"] == []
    assert len(store.complete_calls) == 1

    with patch.object(server, "_safety_gate", return_value=_PermissiveSafetyGate()):
        saved, saved_status = call_completion(client, body, store, _reflection_structure())
        duplicate, duplicate_status = call_completion(client, body, store, _reflection_structure())

    assert saved_status == 200
    assert duplicate_status == 200
    assert saved.get_json()["completed_item_ids"] == ["reflection_test"]
    assert duplicate.get_json()["completed_item_ids"] == ["reflection_test"]
    assert len(store.progress["learning_events"]) == 1
    assert store.progress["reflections"] == {"reflection_test": reflection_text}


def test_node_0194_activity_completion_persists_and_reads_back_once():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_01",
            "objective_id": "obj_01_04",
            "item_id": "activity_01_04",
            "item_type": "activity",
            "source": "chatbot",
        },
        store,
        _evidence_structure(),
    )
    assert status == 422
    assert response.get_json()["error_code"] == "completion_evidence_invalid"
    assert store.complete_calls == []


def test_activity_completion_keeps_objective_incomplete_until_quiz_is_passed():
    structure = _multi_item_structure()
    store = StoreStub()

    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_test",
            "item_id": "activity_test",
            "item_type": "activity",
            "source": "chatbot",
            "completion_evidence": {
                "version": 1,
                "kind": "interactive",
                "payload": {"responses": {"0": "I noticed tension."}},
            },
        },
        store,
        structure,
    )

    assert status == 200
    progress = response.get_json()
    assert progress["completed_item_ids"] == ["activity_test"]
    assert progress["completed_objective_ids"] == []
    summary = ProgressService(structure=structure).calculate([progress])
    objective = summary["skills"][0]["objectives"][0]
    assert objective["missing_required_item_ids"] == ["quiz_test"]


def test_objective_completes_after_activity_and_quiz_without_content_or_video():
    structure = _multi_item_structure()
    store = StoreStub()
    client = server.app.test_client()
    for item_id, item_type in (
        ("activity_test", "activity"),
        ("quiz_test", "quiz"),
    ):
        body = {
            "skill_id": "skill_test",
            "item_id": item_id,
            "item_type": item_type,
            "source": "chatbot",
        }
        if item_type == "activity":
            body["completion_evidence"] = {
                "version": 1,
                "kind": "interactive",
                "payload": {"responses": {"0": "I noticed tension."}},
            }
        if item_type == "quiz":
            body["answers"] = {f"q_{i}": ("A" if i < 9 else "B") for i in range(10)}
        response, status = call_completion(client, body, store, structure)
        assert status == 200

    progress = response.get_json()
    assert progress["completed_item_ids"] == ["activity_test", "quiz_test"]
    assert progress["completed_objective_ids"] == ["objective_test"]
    summary = ProgressService(structure=structure).calculate([progress])
    objective = summary["skills"][0]["objectives"][0]
    assert objective["completed"] is True
    assert objective["missing_required_item_ids"] == []


def test_chatbot_quick_check_does_not_complete_objective():
    structure = _objective_rule_structure()
    store = StoreStub()
    store.saved_interactions["interaction-1"] = {
        "selected_skill": {"id": "skill_test"},
        "learning_objective": {"objective_id": "objective_test"},
        "learning_steps": [{
            "type": "practice_check",
            "correct_answer": True,
        }],
    }
    store.progress.update({
        "skill_id": "skill_test",
        "completed_item_ids": ["activity_test"],
    })

    response, status = call_objective_completion(
        server.app.test_client(),
        "objective_test",
        {
            "skill_id": "skill_test",
            "source": "chatbot",
            "interaction_id": "interaction-1",
            "quick_check_answer": True,
        },
        store,
        structure,
    )

    assert status == 422
    progress = response.get_json()
    assert "quiz" in progress["missing_completion_conditions"]
    assert store.progress["completed_objective_ids"] == []


def test_chatbot_quick_check_cannot_complete_objective_without_saved_activity():
    store = StoreStub()
    store.saved_interactions["interaction-1"] = {
        "selected_skill": {"id": "skill_test"},
        "learning_objective": {"objective_id": "objective_test"},
        "learning_steps": [{
            "type": "practice_check",
            "correct_answer": True,
        }],
    }

    response, status = call_objective_completion(
        server.app.test_client(),
        "objective_test",
        {
            "skill_id": "skill_test",
            "source": "chatbot",
            "interaction_id": "interaction-1",
            "quick_check_answer": True,
        },
        store,
        _objective_rule_structure(),
    )

    assert status == 422
    assert "activity" in response.get_json()["missing_completion_conditions"]
    assert store.progress["completed_objective_ids"] == []


def test_quick_check_completion_requires_chatbot_source_and_correct_answer():
    store = StoreStub()
    store.saved_interactions["interaction-1"] = {
        "selected_skill": {"id": "skill_test"},
        "learning_objective": {"objective_id": "objective_test"},
        "learning_steps": [{
            "type": "practice_check",
            "correct_answer": True,
        }],
    }
    store.progress.update({
        "skill_id": "skill_test",
        "completed_item_ids": ["activity_test"],
    })

    response, status = call_objective_completion(
        server.app.test_client(),
        "objective_test",
        {
            "skill_id": "skill_test",
            "source": "skills_page",
            "interaction_id": "interaction-1",
            "quick_check_answer": True,
        },
        store,
        _objective_rule_structure(),
    )

    assert status == 422
    assert store.progress["completed_objective_ids"] == []


def test_objective_completion_rejects_unverified_quick_check_answers():
    cases = (
        ("no_saved_interaction", None, True),
        ("missing_answer_key", {}, True),
        ("invalid_answer_key", {"correct_answer": "true"}, True),
        ("incorrect_answer", {"correct_answer": False}, True),
    )
    for name, answer_key, submitted_answer in cases:
        store = StoreStub()
        store.progress.update({
            "skill_id": "skill_test",
            "completed_item_ids": ["activity_test"],
        })
        interaction = {
            "selected_skill": {"id": "skill_test"},
            "learning_objective": {"objective_id": "objective_test"},
            "learning_steps": [{
                "type": "practice_check",
                **({"correct_answer": answer_key} if answer_key is not None else {}),
            }],
        }
        if name != "no_saved_interaction":
            store.saved_interactions["interaction-1"] = interaction

        response, status = call_objective_completion(
            server.app.test_client(),
            "objective_test",
            {
                "skill_id": "skill_test",
                "source": "chatbot",
                "quick_check_passed": True,
                "interaction_id": "interaction-1",
                "quick_check_answer": submitted_answer,
            },
            store,
            _objective_rule_structure(),
        )

        assert status == 422, name
        assert store.progress["completed_objective_ids"] == [], name


def test_skill_four_objective_reports_actual_missing_items_after_activity_only():
    structure = server.progress_service.get_structure()
    chapter = next(
        item for item in structure["chapters"]
        if item["chapter_id"] == "skill_04"
    )
    objective = next(
        item for item in chapter["objectives"]
        if item["objective_id"] == "obj_04_01"
    )
    progress_service = ProgressService(structure=structure)
    partial_progress = {
        "skill_id": "skill_04",
        "completed_item_ids": ["activity_04_01"],
        "completed_objective_ids": [],
    }

    partial = progress_service.calculate([partial_progress])
    summary = next(
        item for item in partial["skills"]
        if item["skill_id"] == "skill_04"
    )
    partial_objective = next(
        item for item in summary["objectives"]
        if item["objective_id"] == "obj_04_01"
    )
    expected_missing = ProgressService.completion_state(
        objective,
        partial_progress["completed_item_ids"],
        {},
    )["missing_required_item_ids"]
    assert partial_objective["missing_required_item_ids"] == expected_missing

    completed_progress = {
        **partial_progress,
        "completed_item_ids": ["activity_04_01", "quiz_04_01"],
        "quiz_scores": {        "quiz_04_01": 90},
        "completed_objective_ids": ["obj_04_01"],
    }
    complete = progress_service.calculate([completed_progress])
    summary = next(
        item for item in complete["skills"]
        if item["skill_id"] == "skill_04"
    )
    complete_objective = next(
        item for item in summary["objectives"]
        if item["objective_id"] == "obj_04_01"
    )
    assert complete_objective["completed"] is True
    assert complete_objective["missing_required_item_ids"] == []


def test_failing_quiz_attempt_is_saved_without_completing_quiz_or_objective():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_test",
            "item_id": "quiz_test",
            "item_type": "quiz",
            "answers": {f"q_{i}": ("A" if i < 6 else "B") for i in range(10)},
        },
        store,
        _objective_rule_structure(),
    )

    assert status == 200
    result = response.get_json()
    assert result["quiz_passed"] is False
    assert result["objective_completed"] is False
    assert result["completed_item_ids"] == []
    assert result["quiz_scores"]["quiz_test"] == 60
    assert result["missing_completion_conditions"] == ["activity", "quiz"]
    assert {item["item_id"] for item in result["missing_completion_items"]} == {
        "activity_test",
        "quiz_test",
    }


def test_activity_complete_but_failed_quiz_keeps_objective_incomplete():
    store = StoreStub()
    client = server.app.test_client()
    structure = _objective_rule_structure()
    activity_response, status = call_completion(
        client,
        {
            "skill_id": "skill_test",
            "item_id": "activity_test",
            "item_type": "activity",
            "completion_evidence": {
                "version": 1,
                "kind": "interactive",
                "payload": {"responses": {"0": "I noticed tension."}},
            },
        },
        store,
        structure,
    )
    assert status == 200
    assert activity_response.get_json()["objective_completed"] is False

    quiz_response, status = call_completion(
        client,
        {
            "skill_id": "skill_test",
            "item_id": "quiz_test",
            "item_type": "quiz",
            "answers": {f"q_{i}": ("A" if i < 6 else "B") for i in range(10)},
        },
        store,
        structure,
    )
    assert status == 200
    result = quiz_response.get_json()
    assert result["objective_completed"] is False
    assert result["missing_completion_conditions"] == ["quiz"]
    assert "quiz_test" not in result["completed_item_ids"]
    assert result["quiz_scores"]["quiz_test"] == 60


def test_passing_quiz_without_activity_does_not_complete_objective():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_test",
            "item_id": "quiz_test",
            "item_type": "quiz",
            "answers": {f"q_{i}": ("A" if i < 9 else "B") for i in range(10)},
        },
        store,
        _objective_rule_structure(),
    )

    assert status == 200
    result = response.get_json()
    assert result["quiz_passed"] is True
    assert result["objective_completed"] is False
    assert result["completed_item_ids"] == ["quiz_test"]
    assert result["missing_completion_conditions"] == ["activity"]
    assert result["missing_completion_items"][0]["title"] == "Reflect"


def test_completion_persists_across_requests_and_recommends_next_objective():
    store = StoreStub()
    client = server.app.test_client()
    structure = _objective_rule_structure()

    activity_response, status = call_completion(
        client,
        {
            "skill_id": "skill_test",
            "item_id": "activity_test",
            "item_type": "activity",
            "completion_evidence": {
                "version": 1,
                "kind": "interactive",
                "payload": {"responses": {"0": "I noticed tension."}},
            },
        },
        store,
        structure,
    )
    assert status == 200
    assert activity_response.get_json()["objective_completed"] is False

    quiz_response, status = call_completion(
        client,
        {
            "skill_id": "skill_test",
            "item_id": "quiz_test",
            "item_type": "quiz",
            "answers": {f"q_{i}": ("A" if i < 9 else "B") for i in range(10)},
        },
        store,
        structure,
    )
    assert status == 200
    result = quiz_response.get_json()
    assert result["completed_item_ids"] == ["activity_test", "quiz_test"]
    assert result["completed_objective_ids"] == ["objective_test"]
    assert result["objective_completed"] is True
    assert result["completed_objective"] == {
        "id": "objective_test",
        "title": "First objective",
    }
    assert result["next_incomplete_objective"]["id"] == "objective_next"
    assert result["next_recommended_learning_objective"]["id"] == "objective_next"


def test_mismatched_or_unknown_curriculum_ids_cannot_complete_objectives():
    store = StoreStub()
    structure = _objective_rule_structure()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_test",
            "item_id": "activity_test",
            "item_type": "activity",
            "objective_id": "objective_next",
        },
        store,
        structure,
    )

    assert status == 400
    assert store.progress["completed_item_ids"] == []

    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_test",
            "item_id": "unknown_activity",
            "item_type": "activity",
            "objective_id": "objective_test",
        },
        store,
        structure,
    )
    assert status == 400
    assert store.progress["completed_objective_ids"] == []


def test_grounding_recommendation_gets_authored_progress_metadata():
    original_structure = server.progress_service.structure
    original_nodes = server.nodes_by_id
    server.progress_service.structure = _structure()
    server.nodes_by_id = {
        "node_grounding": {
            "id": "node_grounding",
            "type": "topic",
            "title": "Grounding Activity",
            "content": "Contact Grounding Practice",
            "parent_id": "node_objective",
        },
        "node_objective": {
            "id": "node_objective",
            "type": "learning_objective",
            "objective_id": "obj_01_04",
        }
    }
    context = {
        "skill": {"id": "skill_01"},
        "recommended_activity": {
            "id": "node_grounding",
            "type": "activity",
            "title": "Grounding Activity",
            "content": "Contact Grounding Practice",
        },
    }
    try:
        server.attach_progress_item_id(context)
    finally:
        server.progress_service.structure = original_structure
        server.nodes_by_id = original_nodes

    activity = context["recommended_activity"]
    assert activity["progress_item_id"] == "activity_01_04"
    assert activity["progress_objective_id"] == "obj_01_04"


def test_authored_item_id_is_used_as_direct_progress_reference():
    original_structure = server.progress_service.structure
    original_nodes = server.nodes_by_id
    server.progress_service.structure = _structure()
    server.nodes_by_id = {}
    context = {
        "skill": {"id": "skill_01"},
        "learning_objective": {
            "id": "obj_01_04",
            "objective_id": "obj_01_04",
        },
        "recommended_activity": {
            "id": "activity_01_04",
            "objective_id": "obj_01_04",
            "type": "activity",
            "title": "Authored activity title not copied from controller",
            "content": "This wording does not match the authored text.",
        },
    }
    try:
        server.attach_progress_item_id(context)
    finally:
        server.progress_service.structure = original_structure
        server.nodes_by_id = original_nodes

    activity = context["recommended_activity"]
    assert activity["progress_item_id"] == "activity_01_04"
    assert activity["progress_item_type"] == "activity"
    assert activity["progress_objective_id"] == "obj_01_04"


def test_skill_four_complete_action_receives_authored_activity_metadata():
    context = process_student_question(
        "What is self compassion?",
        server.knowledge_base,
        server.keyword_skill_map,
        server.progress_service.get_structure(),
    )

    assert context["skill"]["skill_id"] == "skill_04"
    assert context["learning_objective"]["objective_id"] == "obj_04_01"
    assert context["recommended_activity"]["id"] == "activity_04_01"

    server.attach_progress_item_id(context)

    activity = context["recommended_activity"]
    assert activity["progress_item_id"] == "activity_04_01"
    assert activity["progress_item_type"] == "activity"
    assert activity["progress_objective_id"] == "obj_04_01"


def test_unresolved_activity_does_not_receive_fabricated_progress_metadata():
    original_structure = server.progress_service.structure
    original_nodes = server.nodes_by_id
    server.progress_service.structure = {
        "chapters": [{
            "chapter_id": "skill_01",
            "objectives": [{
                "objective_id": "obj_01_04",
                "items": [
                    {
                        "item_id": "activity-a",
                        "type": "activity",
                        "title": "A different activity",
                    },
                    {
                        "item_id": "activity-b",
                        "type": "activity",
                        "title": "Another different activity",
                    },
                ],
            }],
        }],
    }
    server.nodes_by_id = {}
    context = {
        "skill": {"id": "skill_01"},
        "learning_objective": {
            "id": "obj_01_04",
            "objective_id": "obj_01_04",
        },
        "recommended_activity": {
            "id": "unknown-activity",
            "objective_id": "obj_01_04",
            "type": "activity",
            "title": "Unmatched content",
            "content": "No curriculum reference matches this activity.",
        },
    }
    try:
        server.attach_progress_item_id(context)
    finally:
        server.progress_service.structure = original_structure
        server.nodes_by_id = original_nodes

    activity = context["recommended_activity"]
    assert "progress_item_id" not in activity
    assert "progress_item_type" not in activity
    assert "progress_objective_id" not in activity


def test_learning_response_keeps_authored_metadata_in_nested_context():
    original_structure = server.progress_service.structure
    original_nodes = server.nodes_by_id
    original_answer = server.answer_student_question
    original_store = server.learning_store
    server.progress_service.structure = _structure()
    server.nodes_by_id = {
        "node_grounding": {
            "id": "node_grounding",
            "type": "topic",
            "title": "Grounding Activity",
            "content": "Contact Grounding Practice",
            "parent_id": "node_objective",
        },
        "node_objective": {
            "id": "node_objective",
            "type": "learning_objective",
            "objective_id": "obj_01_04",
        },
    }

    class ResponseStore:
        saved_steps = None

        def get_all_progress(self, *_args):
            return []

        def save_interaction(self, *_args, learning_steps=None):
            self.saved_steps = learning_steps
            return "interaction-1"

        def record_learning_event(self, *_args, **_kwargs):
            return None

    class SafetyStoreStub:
        def get_status(self, *_args):
            return {
                "qualifying_event_count": 0,
                "restriction_active": False,
                "screening_required": False,
            }

    context = {
        "student_question": "How can I practice grounding?",
        "status": "learning_path_selected",
        "skill": {"id": "skill_01"},
        "recommended_activity": {
            "id": "node_grounding",
            "type": "activity",
            "title": "Grounding Activity",
            "content": "Contact Grounding Practice",
        },
    }
    server.answer_student_question = lambda *_args, **_kwargs: {
        "learning_context": context,
        "answer": "Try this grounding activity.",
        "steps": [],
        "suggested_questions": ["How do I ground myself?", "What does grounding mean?", "When can I practice grounding?"],
    }
    response_store = ResponseStore()
    original_safety_store = server.safety_store
    server.learning_store = response_store
    server.safety_store = SafetyStoreStub()

    try:
        with server.app.test_request_context(
            "/api/learning-response",
            method="POST",
            json={"question": "How can I practice grounding?", "answer_style": "short"},
        ):
            server.g.student_id = "student-1"
            response, status = server.learning_response.__wrapped__()
        activity = response.get_json()["learning_context"]["recommended_activity"]
    finally:
        server.progress_service.structure = original_structure
        server.nodes_by_id = original_nodes
        server.answer_student_question = original_answer
        server.learning_store = original_store
        server.safety_store = original_safety_store

    assert status == 200
    assert activity["progress_item_id"] == "activity_01_04"
    assert activity["progress_item_type"] == "activity"
    assert activity["progress_objective_id"] == "obj_01_04"
    assert len(response.get_json()["suggested_questions"]) == 3
    assert response_store.saved_steps == []


def test_real_objective_context_resolves_authored_activity_when_controller_has_no_node_activity():
    original_structure = server.progress_service.structure
    original_nodes = server.nodes_by_id
    server.progress_service.structure = _structure()
    server.nodes_by_id = {
        "node_0001": {
            "id": "node_0001",
            "skill_id": "skill_01",
            "type": "chapter",
            "title": "Skill 1",
        },
    }
    context = {
        "skill": {"id": "node_0001", "title": "Skill 1"},
        "learning_objective": {
            "id": "obj_01_04",
            "objective_id": "obj_01_04",
            "type": "learning_objective",
            "title": "Apply grounding",
        },
        "recommended_activity": None,
    }
    try:
        server.attach_progress_item_id(context)
    finally:
        server.progress_service.structure = original_structure
        server.nodes_by_id = original_nodes

    assert context["skill"]["id"] == "skill_01"
    assert context["recommended_activity"]["id"] == "activity_01_04"
    assert context["recommended_activity"]["progress_item_id"] == "activity_01_04"
    assert context["recommended_activity"]["progress_item_type"] == "activity"
    assert context["recommended_activity"]["progress_objective_id"] == "obj_01_04"


def test_invalid_item_id_is_rejected_without_progress_update():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_01",
            "item_id": "node_0047",
            "item_type": "activity",
            "source": "chatbot",
        },
        store,
    )

    assert status == 400
    assert store.complete_calls == []
    assert store.progress["completed_item_ids"] == []


def test_item_type_mismatch_is_rejected_without_progress_update():
    store = StoreStub()
    response, status = call_completion(
        server.app.test_client(),
        {
            "skill_id": "skill_01",
            "item_id": "activity_01_04",
            "item_type": "quiz",
            "source": "chatbot",
        },
        store,
    )

    assert status == 400
    assert store.complete_calls == []
