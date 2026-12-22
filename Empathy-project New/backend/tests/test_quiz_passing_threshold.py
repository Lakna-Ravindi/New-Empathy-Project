"""The project requires 90% to pass a quiz.

Curriculum files store passing_score 80 for every quiz; they are approved content and
are not edited. ProgressService enforces 90% as a minimum everywhere a quiz pass is
decided or reported, while a higher authored score (or the 100% multiple-choice
policy) still applies.
"""
import copy
import json
from pathlib import Path

import pytest

from agents.tools.curriculum_tools import get_progress_structure
from learning.progress_service import CompletionEvidenceError, ProgressService

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"


def _quiz(passing_score=80, total=10):
    return {
        "item_id": "quiz_test",
        "type": "quiz",
        "passing_score": passing_score,
        "questions": [
            {"question_id": f"q{i}", "question": f"Q{i}", "options": ["right", "wrong"], "answer": "right"}
            for i in range(total)
        ],
    }


def _evidence(correct, total=10):
    answers = {f"q{i}": ("right" if i < correct else "wrong") for i in range(total)}
    return {"version": ProgressService.COMPLETION_EVIDENCE_VERSION, "kind": "quiz_answers", "payload": {"answers": answers}}


def _service():
    return ProgressService(structure=copy.deepcopy(get_progress_structure()))


def test_required_pass_mark_is_90():
    assert ProgressService.REQUIRED_QUIZ_PASSING_SCORE == 90
    assert ProgressService.DEFAULT_QUIZ_PASSING_SCORE == 90


@pytest.mark.parametrize("authored,expected", [(80, 90), (None, 90), (90, 90), (95, 95), (100, 100), ("80", 90), (True, 90), (150, 90)])
def test_effective_pass_mark_never_drops_below_90(authored, expected):
    assert ProgressService.effective_quiz_passing_score(authored) == expected


@pytest.mark.parametrize("correct,passed", [(8, False), (9, True), (10, True)])
def test_quiz_answers_are_graded_against_90_even_when_authored_80(correct, passed):
    result = ProgressService.validate_completion_evidence(_quiz(80), _evidence(correct))
    assert result["score"] == correct * 10
    assert result["passed"] is passed


def test_invalid_authored_threshold_is_still_rejected():
    with pytest.raises(CompletionEvidenceError):
        ProgressService.validate_completion_evidence(_quiz(150), _evidence(10))


def test_objective_completion_requirements_use_90_for_quizzes():
    objective = {"objective_id": "obj_02_01", "items": [{"item_id": "activity_x", "type": "activity"}, _quiz(80)]}
    assert ProgressService.completion_requirements(objective)["quiz_passing_scores"] == {"quiz_test": 90}


@pytest.mark.parametrize("score,passed", [(85, False), (89, False), (90, True)])
def test_skill_final_quiz_passes_only_at_90(score, passed):
    service = _service()
    chapter = next(c for c in service.structure["chapters"] if c["chapter_id"] == "skill_03")
    final_quiz_id = (chapter.get("quiz") or chapter.get("final_quiz"))["item_id"]
    summary = service.calculate([{
        "skill_id": "skill_03",
        "completed_item_ids": [final_quiz_id],
        "completed_objective_ids": [],
        "quiz_scores": {final_quiz_id: score},
    }])
    skill = next(s for s in summary["skills"] if s.get("skill_id") == "skill_03" or s.get("id") == "skill_03")
    assert skill["final_quiz"]["passing_score"] == 90
    assert skill["final_quiz"]["passed"] is passed


def test_api_payload_reports_90_without_changing_curriculum_files():
    structure = get_progress_structure()
    decorated = ProgressService.decorate_completion_policies(structure)
    for chapter in decorated["chapters"]:
        for key in ("quiz", "final_quiz"):
            if isinstance(chapter.get(key), dict):
                assert chapter[key]["passing_score"] == 90
    # Source data (approved curriculum) still stores 80, in memory and on disk.
    assert all(c["quiz"]["passing_score"] == 80 for c in structure["chapters"] if isinstance(c.get("quiz"), dict))
    on_disk = json.loads((OUTPUT_DIR / "progress_structure.json").read_text(encoding="utf-8"))
    assert {c["quiz"]["passing_score"] for c in on_disk["chapters"] if isinstance(c.get("quiz"), dict)} == {80}


def test_video_and_content_checks_keep_their_existing_fallback():
    video = {"item_id": "video_x", "type": "video", "completion_check": {"questions": _quiz()["questions"]}}
    evidence = {"version": ProgressService.COMPLETION_EVIDENCE_VERSION, "kind": "video_check", "payload": {"answers": _evidence(8)["payload"]["answers"]}}
    assert ProgressService.validate_completion_evidence(video, evidence)["passed"] is True
