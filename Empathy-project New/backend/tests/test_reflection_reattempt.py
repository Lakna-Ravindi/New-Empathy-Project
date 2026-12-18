import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from learning.interaction_store import LearningStore


def _make_local_store():
    store = LearningStore.__new__(LearningStore)
    store.is_available = False
    store._check_or_reconnect = lambda: False
    store.local_storage = {
        "progress": {},
        "interactions": {},
        "sessions": {},
    }
    store._now = lambda: "2026-12-18T00:00:00+00:00"
    return store


def test_reflection_reattempt_preserves_uncompleted_status_and_progress():
    store = _make_local_store()
    key = "stu-1:skill_01"
    store.local_storage["progress"][key] = {
        "student_id": "stu-1",
        "skill_id": "skill_01",
        "completed_item_ids": ["video_01_01"],
        "completed_objective_ids": [],
        "next_recommended_learning_objective": "obj_01_01",
        "quiz_scores": {},
        "quiz_attempts": [],
        "learning_events": [
            {"item_id": "video_01_01", "status": "completed"}
        ],
        "reflections": {
            "reflection_01_01": "My previous reflection response."
        },
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
    }

    updated = store.record_reflection_reattempt(
        student_id="stu-1",
        skill_id="skill_01",
        item_id="reflection_01_01",
        reflection_text="My updated reflection response.",
        objective_id="obj_01_01",
        source="skills_page",
    )

    assert updated["reflections"]["reflection_01_01"] == "My updated reflection response."
    assert updated["completed_item_ids"] == ["video_01_01"]
    assert updated["completed_objective_ids"] == []
    assert updated["next_recommended_learning_objective"] == "obj_01_01"
    assert len(updated["learning_events"]) == 1


def test_reflection_reattempt_preserves_existing_completed_status():
    store = _make_local_store()
    key = "stu-2:skill_01"
    store.local_storage["progress"][key] = {
        "student_id": "stu-2",
        "skill_id": "skill_01",
        "completed_item_ids": ["video_01_01", "reflection_01_01"],
        "completed_objective_ids": ["obj_01_01"],
        "next_recommended_learning_objective": "obj_01_02",
        "quiz_scores": {"quiz_01_01": 100},
        "quiz_attempts": [{"item_id": "quiz_01_01", "score": 100}],
        "learning_events": [
            {"item_id": "reflection_01_01", "status": "completed"}
        ],
        "reflections": {
            "reflection_01_01": "Initial reflection."
        },
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
    }

    updated = store.record_reflection_reattempt(
        student_id="stu-2",
        skill_id="skill_01",
        item_id="reflection_01_01",
        reflection_text="Revised reflection.",
        objective_id="obj_01_01",
        source="skills_page",
    )

    assert updated["reflections"]["reflection_01_01"] == "Revised reflection."
    assert updated["completed_item_ids"] == ["video_01_01", "reflection_01_01"]
    assert updated["completed_objective_ids"] == ["obj_01_01"]
    assert updated["next_recommended_learning_objective"] == "obj_01_02"
    assert updated["quiz_scores"] == {"quiz_01_01": 100}
    assert len(updated["learning_events"]) == 1


def test_personal_practice_repeat_preserves_uncompleted_status_and_progress():
    store = _make_local_store()
    key = "stu-3:skill_04"
    store.local_storage["progress"][key] = {
        "student_id": "stu-3",
        "skill_id": "skill_04",
        "completed_item_ids": ["content_04_01"],
        "completed_objective_ids": [],
        "next_recommended_learning_objective": "obj_04_01",
        "quiz_scores": {},
        "quiz_attempts": [],
        "learning_events": [
            {"item_id": "content_04_01", "status": "completed"}
        ],
        "reflections": {},
        "practice_responses": {
            "grounding_04_01": {"responses": {"0": "Initial kind sentence."}}
        },
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
    }

    updated = store.record_practice_reattempt(
        student_id="stu-3",
        skill_id="skill_04",
        item_id="grounding_04_01",
        practice_response={"responses": {"0": "New kind sentence."}},
        objective_id="obj_04_01",
        source="skills_page",
    )

    assert updated["practice_responses"]["grounding_04_01"] == {
        "responses": {"0": "New kind sentence."}
    }
    assert updated["completed_item_ids"] == ["content_04_01"]
    assert updated["completed_objective_ids"] == []
    assert updated["next_recommended_learning_objective"] == "obj_04_01"
    assert len(updated["learning_events"]) == 1


def test_personal_practice_repeat_preserves_existing_completed_status():
    store = _make_local_store()
    key = "stu-4:skill_04"
    store.local_storage["progress"][key] = {
        "student_id": "stu-4",
        "skill_id": "skill_04",
        "completed_item_ids": ["content_04_01", "grounding_04_01"],
        "completed_objective_ids": ["obj_04_01"],
        "next_recommended_learning_objective": "obj_04_02",
        "quiz_scores": {"quiz_04_01": 90},
        "quiz_attempts": [{"item_id": "quiz_04_01", "score": 90}],
        "learning_events": [
            {"item_id": "grounding_04_01", "status": "completed"}
        ],
        "reflections": {},
        "practice_responses": {},
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
    }

    updated = store.record_practice_reattempt(
        student_id="stu-4",
        skill_id="skill_04",
        item_id="grounding_04_01",
        practice_response={"completed_steps": [0, 1, 2, 3]},
        objective_id="obj_04_01",
        source="skills_page",
    )

    assert updated["practice_responses"]["grounding_04_01"] == {
        "completed_steps": [0, 1, 2, 3]
    }
    assert updated["completed_item_ids"] == ["content_04_01", "grounding_04_01"]
    assert updated["completed_objective_ids"] == ["obj_04_01"]
    assert updated["next_recommended_learning_objective"] == "obj_04_02"
    assert updated["quiz_scores"] == {"quiz_04_01": 90}
    assert len(updated["learning_events"]) == 1

