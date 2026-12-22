import pytest
from unittest.mock import MagicMock

from agents.orchestrator import EmpathyOrchestrator
from agents.state import UnauthorizedProgressMutationError
from agents.tools.evaluation_tools import evaluate_student_response
from agents.tools.progress_tools import (
    get_default_learning_store,
    get_default_progress_service,
    set_default_learning_store,
    set_default_progress_service,
    update_student_progress,
)
from agents.tools.registry import ToolValidationError
from learning.interaction_store import LearningStore
from learning.progress_service import CompletionEvidenceError, ProgressService


@pytest.fixture
def mock_store():
    store = MagicMock(spec=LearningStore)
    store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": ["activity_01_01"],
        "completed_objective_ids": [],
        "quiz_scores": {"quiz_01_01": 95.0},
    }
    store.get_interaction.return_value = {
        "student_id": "STU-001",
        "learning_context": {
            "skill": {"id": "skill_01"},
            "learning_objective": {"objective_id": "obj_01_01"},
        },
        "learning_steps": [
            {
                "type": "practice_check",
                "question": "Is somatic tracking mindful?",
                "correct_answer": True,
            }
        ],
    }
    return store


@pytest.fixture
def mock_service():
    service = MagicMock(spec=ProgressService)
    service.structure = {
        "chapters": [
            {
                "chapter_id": "skill_01",
                "objectives": [
                    {
                        "objective_id": "obj_01_01",
                        "required_item_ids": ["activity_01_01", "quiz_01_01"],
                        "items": [
                            {"item_id": "activity_01_01", "type": "activity"},
                            {"item_id": "quiz_01_01", "type": "quiz"},
                        ],
                    },
                    {
                        "objective_id": "obj_01_02",
                        "required_item_ids": ["activity_01_02"],
                        "items": [
                            {"item_id": "activity_01_02", "type": "activity"},
                        ],
                    },
                ],
            }
        ]
    }
    return service


def _add_quiz_objective(service):
    objective = {
        "objective_id": "obj_03_01",
        "required_item_ids": ["activity_03_01", "quiz_03_01"],
        "items": [
            {"item_id": "activity_03_01", "type": "activity"},
            {
                "item_id": "quiz_03_01",
                "type": "quiz",
                "questions": [{"question_id": "q1", "answer": "A"}],
            },
        ],
    }
    service.structure["chapters"].append(
        {"chapter_id": "skill_03", "objectives": [objective]}
    )


# =====================================================================
# Phase 1: Shared Store and Service Instances
# =====================================================================


def test_shared_store_instances_are_bound_and_used(mock_store, mock_service):
    """Orchestrator binds its stores so tools do not create unshared default instances."""
    custom_store = MagicMock(spec=LearningStore)
    custom_service = MagicMock(spec=ProgressService)
    custom_service.structure = mock_service.structure

    try:
        # Initialize orchestrator with custom store/service
        EmpathyOrchestrator(
            learning_store=custom_store,
            progress_service=custom_service,
        )

        # Agent tools should resolve to the orchestrator's stores
        assert get_default_learning_store() is custom_store
        assert get_default_progress_service() is custom_service
    finally:
        set_default_learning_store(None)
        set_default_progress_service(None)


# =====================================================================
# Phase 2: Strict Evaluation Validation
# =====================================================================


def test_true_false_text_answers_are_normalized_and_unrelated_answers_rejected(mock_store):
    """True/False choices may arrive as text, but unrelated text must not verify."""
    result_str_bool = evaluate_student_response(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        objective_id="obj_01_01",
        skill_id="skill_01",
        submission_type="quick_check",
        student_answer="True",
        interaction_id="interaction-1",
        learning_store=mock_store,
    )
    assert result_str_bool["verified"] is True
    assert result_str_bool["score"] == 100.0

    result_unrelated = evaluate_student_response(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        objective_id="obj_01_01",
        skill_id="skill_01",
        submission_type="quick_check",
        student_answer="maybe",
        interaction_id="interaction-1",
        learning_store=mock_store,
    )
    assert result_unrelated["verified"] is False
    assert result_unrelated["score"] == 0.0


def test_interaction_mismatched_skill_id_rejected(mock_store):
    """Referenced interaction from skill_01 cannot verify an objective under skill_02."""
    result = evaluate_student_response(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        objective_id="obj_01_01",
        skill_id="skill_02",  # Mismatch! Interaction is under skill_01
        submission_type="quick_check",
        student_answer=True,
        interaction_id="interaction-1",
        learning_store=mock_store,
    )
    assert result["verified"] is False
    assert "does not match requested skill" in result["feedback"]


def test_interaction_mismatched_objective_id_rejected(mock_store):
    """Referenced interaction from obj_01_01 cannot verify obj_01_02."""
    result = evaluate_student_response(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        objective_id="obj_01_02",  # Mismatch! Interaction is under obj_01_01
        skill_id="skill_01",
        submission_type="quick_check",
        student_answer=True,
        interaction_id="interaction-1",
        learning_store=mock_store,
    )
    assert result["verified"] is False
    assert "does not match requested objective" in result["feedback"]


def test_quiz_evaluation_enforces_configured_threshold(mock_store, mock_service):
    """Quiz evaluation uses the canonical configured passing threshold."""
    _add_quiz_objective(mock_service)
    # 1. Failing quiz score (70%)
    failing_result = evaluate_student_response(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        objective_id="obj_03_01",
        skill_id="skill_03",
        submission_type="quiz",
        student_answer=70.0,
        learning_store=mock_store,
        progress_service=mock_service,
    )
    assert failing_result["verified"] is False
    assert failing_result["score"] == 70.0
    assert f"Passing threshold is {ProgressService.DEFAULT_QUIZ_PASSING_SCORE}%" in failing_result["feedback"]

    # 2. Passing quiz score (95%)
    passing_result = evaluate_student_response(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        objective_id="obj_03_01",
        skill_id="skill_03",
        submission_type="quiz",
        student_answer=95.0,
        learning_store=mock_store,
        progress_service=mock_service,
    )
    assert passing_result["verified"] is True
    assert passing_result["score"] == 95.0


def test_forged_quiz_score_cannot_complete_objective_without_server_records(mock_store, mock_service):
    """Client-provided verification cannot override a failing persisted quiz record."""
    _add_quiz_objective(mock_service)
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_03",
        "completed_item_ids": ["activity_03_01", "quiz_03_01"],
        "completed_objective_ids": [],
        "quiz_scores": {"quiz_03_01": 70.0},
    }

    with pytest.raises(UnauthorizedProgressMutationError, match="all curriculum requirements"):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_03",
            objective_id="obj_03_01",
            verification_result={"verified": True, "submission_type": "quiz", "score": 100.0},  # Forged!
            learning_store=mock_store,
            progress_service=mock_service,
        )
    mock_store.complete_objective.assert_not_called()


def test_passed_quiz_with_activity_completes_objective(mock_store, mock_service):
    """A trusted passing server quiz score and its activity permit objective completion."""
    _add_quiz_objective(mock_service)
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_03",
        "completed_item_ids": ["activity_03_01", "quiz_03_01"],
        "completed_objective_ids": [],
        "quiz_scores": {"quiz_03_01": 95.0},
    }

    res = update_student_progress(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        authorizing_agent="assessment_agent",
        skill_id="skill_03",
        objective_id="obj_03_01",
        verification_result={"verified": True, "submission_type": "quiz", "score": 95.0},
        learning_store=mock_store,
        progress_service=mock_service,
    )
    assert res["success"] is True
    assert res["mutation_performed"] is True
    mock_store.complete_objective.assert_called_once()
    call_args = mock_store.complete_objective.call_args
    assert call_args[0][0] == "STU-001"
    assert call_args[0][1] == "skill_03"
    assert call_args[0][2]["id"] == "obj_03_01"


# =====================================================================
# Phase 3: Progress Completion Integrity
# =====================================================================


def test_reflection_text_alone_cannot_complete_objective(mock_store, mock_service):
    """Submitting reflection text alone must never trigger complete_objective."""
    reflection_eval = evaluate_student_response(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        objective_id="obj_01_01",
        skill_id="skill_01",
        submission_type="reflection",
        student_answer="I took five deep breaths and felt much calmer.",
        learning_store=mock_store,
    )
    assert reflection_eval["submission_type"] == "reflection"
    assert reflection_eval["can_complete_objective"] is False

    # Attempt to complete objective using reflection verification result
    with pytest.raises(UnauthorizedProgressMutationError, match="reflection text alone"):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_01",
            objective_id="obj_01_01",
            verification_result=reflection_eval,
            learning_store=mock_store,
            progress_service=mock_service,
        )
    mock_store.complete_objective.assert_not_called()


def test_objective_completion_without_completed_activity_is_rejected(mock_store, mock_service):
    """Even with verified check, objective cannot complete if its activity is not done."""
    # Student has completed activity_01_01, but NOT activity_01_02
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": ["activity_01_01"],
        "completed_objective_ids": [],
    }

    with pytest.raises(UnauthorizedProgressMutationError, match="all curriculum requirements"):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_01",
            objective_id="obj_01_02",  # Requires activity_01_02
            verification_result={"verified": True, "score": 100.0},
            learning_store=mock_store,
            progress_service=mock_service,
        )
    mock_store.complete_objective.assert_not_called()


def test_objective_with_all_required_activities_rejects_partial_completion(mock_store, mock_service):
    """Objectives requiring all activities cannot complete after only one required activity."""
    objective = mock_service.structure["chapters"][0]["objectives"][0]
    objective["required_item_ids"] = ["activity_01_01", "activity_01_02"]
    objective["items"] = [
        {"item_id": "activity_01_01", "type": "activity"},
        {"item_id": "activity_01_02", "type": "activity"},
    ]
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": ["activity_01_01"],
        "completed_objective_ids": [],
    }

    with pytest.raises(UnauthorizedProgressMutationError, match="all curriculum requirements"):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_01",
            objective_id="obj_01_01",
            verification_result={"verified": True, "score": 100.0},
            learning_store=mock_store,
            progress_service=mock_service,
        )

    mock_store.complete_objective.assert_not_called()


def test_verified_quick_check_cannot_bypass_required_quiz(mock_store, mock_service):
    """A correct Quick Check cannot replace a required quiz without trusted passing records."""
    _add_quiz_objective(mock_service)
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_03",
        "completed_item_ids": ["activity_03_01"],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }

    with pytest.raises(
        UnauthorizedProgressMutationError,
        match="all curriculum requirements",
    ):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_03",
            objective_id="obj_03_01",
            verification_result={
                "verified": True,
                "submission_type": "quick_check",
                "score": 100.0,
            },
            learning_store=mock_store,
            progress_service=mock_service,
        )

    mock_store.complete_objective.assert_not_called()


def test_generic_success_true_bypass_is_rejected(mock_store, mock_service):
    """Generic success=True in verification_result must not verify objective completion."""
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }

    with pytest.raises(UnauthorizedProgressMutationError, match="all curriculum requirements"):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_01",
            objective_id="obj_01_01",
            verification_result={"success": True},  # Bypass attempt without verified=True
            learning_store=mock_store,
            progress_service=mock_service,
        )
    mock_store.complete_objective.assert_not_called()


def test_raw_score_without_verified_flag_is_rejected(mock_store, mock_service):
    """A raw score >= 90 without verified=True must not complete an objective."""
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }

    with pytest.raises(UnauthorizedProgressMutationError, match="all curriculum requirements"):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_01",
            objective_id="obj_01_01",
            verification_result={"score": 100.0},  # Raw score without verified=True
            learning_store=mock_store,
            progress_service=mock_service,
        )
    mock_store.complete_objective.assert_not_called()


def test_internal_item_mutation_rejects_missing_completion_evidence():
    item = {
        "item_id": "activity_01_04",
        "type": "activity",
        "activity_mode": "structured_prompts",
        "prompts": [{"prompt": "Describe what you noticed."}],
    }
    service = ProgressService(structure={
        "chapters": [{
            "chapter_id": "skill_01",
            "objectives": [{
                "objective_id": "obj_01_04",
                "required_item_ids": [item["item_id"]],
                "items": [item],
            }],
        }],
    })
    store = MagicMock(spec=LearningStore)
    store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }

    with pytest.raises(ToolValidationError, match="Completion evidence is required"):
        update_student_progress(
            student_id="STU-001",
            authenticated_student_id="STU-001",
            authorizing_agent="assessment_agent",
            skill_id="skill_01",
            item_id="activity_01_04",
            item_type="activity",
            learning_store=store,
            progress_service=service,
        )

    store.complete_item.assert_not_called()


def test_internal_item_mutation_validates_canonical_completion_evidence():
    item = {
        "item_id": "activity_01_04",
        "type": "activity",
        "activity_mode": "structured_prompts",
        "prompts": [{"prompt": "Describe what you noticed."}],
    }
    service = ProgressService(structure={
        "chapters": [{
            "chapter_id": "skill_01",
            "objectives": [{
                "objective_id": "obj_01_04",
                "required_item_ids": [item["item_id"]],
                "items": [item],
            }],
        }],
    })
    store = MagicMock(spec=LearningStore)
    store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": [],
        "completed_objective_ids": [],
        "quiz_scores": {},
    }

    result = update_student_progress(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        authorizing_agent="assessment_agent",
        skill_id="skill_01",
        item_id="activity_01_04",
        item_type="activity",
        completion_evidence={
            "version": 1,
            "kind": "interactive",
            "payload": {"responses": {"0": "I noticed tension."}},
        },
        learning_store=store,
        progress_service=service,
    )

    assert result["mutation_performed"] is True
    store.complete_item.assert_called_once()
    assert store.complete_item.call_args.kwargs["completion_evidence"] == {
        "version": 1,
        "kind": "interactive",
        "verified": True,
    }


@pytest.mark.parametrize(
    ("submitted_answer", "should_pass"),
    [("A", True), ("B", False)],
)
def test_multiple_choice_evidence_is_graded_against_curriculum_key(
    submitted_answer,
    should_pass,
):
    item = {
        "type": "activity",
        "activity_mode": "multiple_choice",
        "scenarios": [{
            "question_id": "scenario_1",
            "options": ["A", "B"],
            "answer": "A",
        }],
    }
    evidence = {
        "version": 1,
        "kind": "multiple_choice",
        "payload": {"answers": {"scenario_1": submitted_answer}},
    }

    if should_pass:
        result = ProgressService.validate_completion_evidence(item, evidence)
        assert result["verified"] is True
        assert result["score"] == 100
    else:
        with pytest.raises(CompletionEvidenceError, match="do not meet"):
            ProgressService.validate_completion_evidence(item, evidence)


def test_drag_drop_evidence_must_match_canonical_answer_key():
    item = {
        "type": "activity",
        "activity_mode": "multi_bucket_drag_drop",
        "items": [{"id": "signal_1", "correct_bucket": "body"}],
        "buckets": ["body", "thought"],
    }

    with pytest.raises(CompletionEvidenceError, match="answer key"):
        ProgressService.validate_completion_evidence(
            item,
            {
                "version": 1,
                "kind": "drag_drop",
                "payload": {"placements": {"signal_1": "thought"}},
            },
        )

    result = ProgressService.validate_completion_evidence(
        item,
        {
            "version": 1,
            "kind": "drag_drop",
            "payload": {"placements": {"signal_1": "body"}},
        },
    )
    assert result["verified"] is True


@pytest.mark.parametrize(
    ("item_type", "policy"),
    [("video", "video_check"), ("text", "content_check")],
)
def test_video_and_content_checks_require_server_authored_answers(item_type, policy):
    item = {
        "type": item_type,
        "completion_check": {
            "questions": [{
                "question_id": "check_1",
                "options": ["yes", "no"],
                "correct_answer": "yes",
            }],
        },
    }
    valid_evidence = {
        "version": 1,
        "kind": policy,
        "payload": {"answers": {"check_1": "yes"}},
    }
    invalid_evidence = {
        **valid_evidence,
        "payload": {"answers": {"check_1": "no"}},
    }

    result = ProgressService.validate_completion_evidence(item, valid_evidence)
    assert result["verified"] is True

    with pytest.raises(CompletionEvidenceError, match="do not meet"):
        ProgressService.validate_completion_evidence(item, invalid_evidence)


def test_unknown_evidence_policy_fails_closed():
    with pytest.raises(CompletionEvidenceError, match="no supported"):
        ProgressService.validate_completion_evidence(
            {"type": "activity"},
            {
                "version": 1,
                "kind": "interactive",
                "payload": {"responses": {"0": "Done."}},
            },
        )


def test_valid_activity_and_verified_check_completes_objective(mock_store, mock_service):
    """When both activity completion and verification proof are present, objective completes."""
    # Student has completed activity_01_01
    mock_store.get_progress.return_value = {
        "student_id": "STU-001",
        "skill_id": "skill_01",
        "completed_item_ids": ["activity_01_01"],
        "completed_objective_ids": [],
    }

    res = update_student_progress(
        student_id="STU-001",
        authenticated_student_id="STU-001",
        authorizing_agent="assessment_agent",
        skill_id="skill_01",
        objective_id="obj_01_01",
        verification_result={"verified": True, "score": 100.0},
        learning_store=mock_store,
        progress_service=mock_service,
    )
    assert res["success"] is True
    assert res["mutation_performed"] is True
    mock_store.complete_objective.assert_called_once()
    call_args = mock_store.complete_objective.call_args
    assert call_args[0][0] == "STU-001"
    assert call_args[0][1] == "skill_01"
    assert call_args[0][2]["id"] == "obj_01_01"
    assert call_args[0][3]["id"] == "obj_01_02"


def _find_curriculum_item(service, item_id):
    for chapter in service.structure.get("chapters", []):
        for objective in chapter.get("objectives", []):
            for item in objective.get("items", []):
                if item.get("item_id") == item_id:
                    return item
    raise AssertionError(f"Missing canonical curriculum item: {item_id}")


def test_authored_correct_option_questions_are_server_validated():
    service = ProgressService()
    item = _find_curriculum_item(service, "Video-Based_Activity_02_01")
    assert service.completion_evidence_policy(item) == "multiple_choice"
    answers = {
        question["id"]: question["correct_option"]
        for question in item["questions"]
    }

    result = service.validate_completion_evidence(
        item,
        {"version": 1, "kind": "multiple_choice", "payload": {"answers": answers}},
    )
    assert result["verified"] is True
    answers[item["questions"][0]["id"]] = "not-a-canonical-option"
    with pytest.raises(CompletionEvidenceError):
        service.validate_completion_evidence(
            item,
            {"version": 1, "kind": "multiple_choice", "payload": {"answers": answers}},
        )


@pytest.mark.parametrize(
    ("item_id", "answer_field"),
    [
        ("activity_06_03", "correct_meaning"),
    ],
)
def test_authored_statement_matching_schemas_are_server_validated(item_id, answer_field):
    service = ProgressService()
    item = _find_curriculum_item(service, item_id)
    assert service.completion_evidence_policy(item) == "drag_drop"
    matches = {
        statement["id"]: statement[answer_field]
        for statement in item["statements"]
    }
    result = service.validate_completion_evidence(
        item,
        {"version": 1, "kind": "drag_drop", "payload": {"matches": matches}},
    )
    assert result["verified"] is True


@pytest.mark.parametrize(
    ("item_id", "bucket_field"),
    [
        ("activity_06_04", "correct_type"),
        ("Activity_08_02", "correct_component"),
    ],
)
def test_authored_statement_bucket_schemas_are_server_validated(
    item_id, bucket_field
):
    service = ProgressService()
    item = _find_curriculum_item(service, item_id)
    assert service.completion_evidence_policy(item) == "drag_drop"
    placements = {
        statement["id"]: statement[bucket_field]
        for statement in item["statements"]
    }
    result = service.validate_completion_evidence(
        item,
        {"version": 1, "kind": "drag_drop", "payload": {"placements": placements}},
    )
    assert result["verified"] is True
    placements[next(iter(placements))] = "not-a-canonical-bucket"
    with pytest.raises(CompletionEvidenceError):
        service.validate_completion_evidence(
            item,
            {"version": 1, "kind": "drag_drop", "payload": {"placements": placements}},
        )


def test_authored_strategy_and_dialogue_answers_are_server_validated():
    service = ProgressService()
    strategy_item = _find_curriculum_item(service, "activity_06_02")
    assert service.completion_evidence_policy(strategy_item) == "interactive"
    strategy_result = service.validate_completion_evidence(
        strategy_item,
        {
            "version": 1,
            "kind": "interactive",
            "payload": {"selected_strategies": [strategy_item["strategies"][0]["id"]]},
        },
    )
    assert strategy_result["verified"] is True

    dialogue_item = {
        "type": "activity",
        "activity_mode": "interactive_dialogue",
        "breakdown_rows": [
            {"id": "moment-0", "component": "Awareness"},
            {"id": "moment-1", "component": "Mindfulness"},
        ],
    }
    dialogue_result = service.validate_completion_evidence(
        dialogue_item,
        {
            "version": 1,
            "kind": "interactive",
            "payload": {
                "selections": {
                    "moment-0": "Awareness",
                    "moment-1": "Mindfulness",
                }
            },
        },
    )
    assert dialogue_result["verified"] is True
    with pytest.raises(CompletionEvidenceError, match="answer key"):
        service.validate_completion_evidence(
            dialogue_item,
            {
                "version": 1,
                "kind": "interactive",
                "payload": {"selections": {"moment-0": "Mindfulness", "moment-1": "Awareness"}},
            },
        )


def test_text_item_without_questions_uses_content_read_policy():
    item = {"item_id": "content_01_01", "type": "text", "title": "Body Literacy"}
    assert ProgressService.completion_evidence_policy(item) == "content_read"

    result = ProgressService.validate_completion_evidence(
        item,
        {"version": 1, "kind": "content_read", "payload": {"acknowledged": True}},
    )
    assert result == {"version": 1, "kind": "content_read", "verified": True}

    with pytest.raises(CompletionEvidenceError, match="acknowledgement"):
        ProgressService.validate_completion_evidence(
            item,
            {"version": 1, "kind": "content_read", "payload": {"acknowledged": False}},
        )


def test_video_item_without_questions_uses_video_watch_policy():
    item = {"item_id": "video_01_01", "type": "video", "title": "Calming the Body and Mind"}
    assert ProgressService.completion_evidence_policy(item) == "video_watch"

    result = ProgressService.validate_completion_evidence(
        item,
        {"version": 1, "kind": "video_watch", "payload": {"watched": True}},
    )
    assert result == {"version": 1, "kind": "video_watch", "verified": True}

    with pytest.raises(CompletionEvidenceError, match="playback completion"):
        ProgressService.validate_completion_evidence(
            item,
            {"version": 1, "kind": "video_watch", "payload": {"watched": False}},
        )
