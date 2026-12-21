"""Regression tests: a request naming an approved objective title routes to that objective.

The chatbot's "Explore next objective" button sends "I'd like to learn about <title>."
using the title from progress_structure.json, and the frontend rejects any reply whose
learning_objective id differs from the chosen objective. content_skills.json numbers
some objectives differently (e.g. Skill 3), so semantic ranking alone used to route
22 of 46 objective titles to the wrong objective (obj_03_05 -> obj_03_02).
"""
from unittest.mock import MagicMock, patch

import pytest

from agents.definitions.learning_planner_agent import LearningPlannerAgent, LearningPlannerInput
from agents.tools.curriculum_tools import get_knowledge_base, get_progress_structure
from agents.tools import get_default_tool_registry
from learning.learning_recommendation_service import select_objective_recommendations
from learning.pedagogical_controller import match_explicit_objective_title, process_student_question


def _start_prompt(title: str) -> str:
    """Same wording the frontend's buildObjectiveStartPrompt produces."""
    return f"I'd like to learn about {title.strip().rstrip('.!?:;')}."


def _all_objectives():
    return [
        (chapter["chapter_id"], objective["objective_id"], objective["title"])
        for chapter in get_progress_structure()["chapters"]
        for objective in chapter.get("objectives", [])
        if objective.get("title")
    ]


def _store_with_completed(skill_id, completed_objective_ids):
    store = MagicMock()
    store.get_all_progress.return_value = [{
        "skill_id": skill_id,
        "completed_item_ids": [],
        "completed_objective_ids": list(completed_objective_ids),
    }]
    store.list_interactions.return_value = []
    store.save_interaction.return_value = "interaction-objective-routing"
    return store


# --- match_explicit_objective_title (synthetic structure) -------------------

SYNTHETIC_STRUCTURE = {
    "chapters": [
        {
            "chapter_id": "skill_03",
            "objectives": [
                {"objective_id": "obj_03_01", "title": "Define emotional awareness."},
                {"objective_id": "obj_03_05", "title": "Explain the importance of emotional awareness."},
                {"objective_id": "obj_03_06", "title": "Short title"},
                {"objective_id": "obj_99_01", "title": "A non canonical objective title"},
            ],
        }
    ]
}


def test_explicit_title_match_ignores_case_and_punctuation():
    question = "i'd like to learn about EXPLAIN the importance of emotional-awareness!"
    assert match_explicit_objective_title(question, SYNTHETIC_STRUCTURE) == ("skill_03", "obj_03_05")


def test_explicit_title_match_prefers_the_longest_contained_title():
    question = "Explain the importance of emotional awareness and define emotional awareness"
    assert match_explicit_objective_title(question, SYNTHETIC_STRUCTURE) == ("skill_03", "obj_03_05")


def test_explicit_title_match_ignores_short_partial_and_non_canonical_titles():
    assert match_explicit_objective_title("Tell me about the short title", SYNTHETIC_STRUCTURE) is None
    assert match_explicit_objective_title("What is emotional awareness?", SYNTHETIC_STRUCTURE) is None
    assert match_explicit_objective_title("A non canonical objective title", SYNTHETIC_STRUCTURE) is None
    assert match_explicit_objective_title("Define emotional awareness", None) is None


def test_explicit_title_match_treats_equal_length_ties_as_ambiguous():
    structure = {"chapters": [
        {"chapter_id": "skill_01", "objectives": [{"objective_id": "obj_01_01", "title": "Same words here"}]},
        {"chapter_id": "skill_02", "objectives": [{"objective_id": "obj_02_01", "title": "Same words here"}]},
    ]}
    assert match_explicit_objective_title("Same words here", structure) is None


# --- Real approved curriculum ----------------------------------------------

@pytest.mark.parametrize("skill_id,objective_id,title", _all_objectives())
def test_every_approved_objective_title_routes_to_its_own_objective(skill_id, objective_id, title):
    decision = process_student_question(
        _start_prompt(title),
        get_knowledge_base(),
        progress_structure=get_progress_structure(),
        use_semantic_intent=True,
    )
    assert decision["status"] == "learning_path_selected"
    assert decision["skill"]["skill_id"] == skill_id
    assert decision["learning_objective"]["objective_id"] == objective_id


def test_completing_obj_03_01_recommends_and_routes_to_obj_03_05():
    """Full backend path: next incomplete objective selection, then the planner."""
    recommendation = select_objective_recommendations(
        student_id="STU-OBJ-ROUTING",
        current_skill_id="skill_03",
        current_objective_id="obj_03_01",
        progress_documents=[{"skill_id": "skill_03", "completed_objective_ids": ["obj_03_01"]}],
    )
    next_objective = recommendation["next_objective"]
    assert next_objective["objective_id"] == "obj_03_05"

    store = _store_with_completed("skill_03", ["obj_03_01"])
    planner = LearningPlannerAgent(tool_registry=get_default_tool_registry())
    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=store):
        out = planner.execute(LearningPlannerInput(
            student_id="STU-OBJ-ROUTING",
            authenticated_student_id="STU-OBJ-ROUTING",
            student_question=_start_prompt(next_objective["title"]),
        ))
    assert out.status == "learning_path_selected"
    assert out.skill["id"] == "skill_03"
    assert out.learning_objective["id"] == "obj_03_05"
    assert all(chunk.get("objective_id") == "obj_03_05" for chunk in out.relevant_chunks)


def test_skill_3_transitions_follow_approved_order_and_route_correctly():
    """Walk Skill 3 objective by objective: each next objective is the next in
    progress_structure order, and requesting it routes to that same objective."""
    chapter = next(c for c in get_progress_structure()["chapters"] if c["chapter_id"] == "skill_03")
    ordered_ids = [o["objective_id"] for o in chapter["objectives"]]
    completed = []
    for index, current_id in enumerate(ordered_ids[:-1]):
        completed.append(current_id)
        recommendation = select_objective_recommendations(
            student_id="STU-SKILL3-WALK",
            current_skill_id="skill_03",
            current_objective_id=current_id,
            progress_documents=[{"skill_id": "skill_03", "completed_objective_ids": list(completed)}],
        )
        next_objective = recommendation["next_objective"]
        assert next_objective["objective_id"] == ordered_ids[index + 1]
        decision = process_student_question(
            _start_prompt(next_objective["title"]),
            get_knowledge_base(),
            progress_structure=get_progress_structure(),
            use_semantic_intent=True,
        )
        assert decision["learning_objective"]["objective_id"] == ordered_ids[index + 1]


def test_general_skill_question_still_uses_semantic_ranking():
    """No objective title named -> unchanged semantic intent path."""
    with patch("learning.semantic_intent.identify_seek_intent", wraps=__import__(
        "learning.semantic_intent", fromlist=["identify_seek_intent"]
    ).identify_seek_intent) as spy:
        process_student_question(
            "What is emotional awareness?",
            get_knowledge_base(),
            progress_structure=get_progress_structure(),
            use_semantic_intent=True,
        )
    assert spy.called
