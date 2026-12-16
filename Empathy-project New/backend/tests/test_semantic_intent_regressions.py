"""Regression tests for hybrid semantic SEEK intent identification and objective-level retrieval."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agents.definitions import (
    EmotionalSupportOutput,
    GeneralEmpathyOutput,
    LearningPlannerAgent,
    LearningPlannerInput,
    TutorOutput,
)
from agents.orchestrator import EmpathyOrchestrator
from agents.router import AgentRouter
from agents.state import ALL_CANONICAL_OBJECTIVE_IDS, ALL_CANONICAL_SKILL_IDS, AgentState
from agents.tools import get_default_tool_registry
from agents.tools.curriculum_tools import (
    get_content_skills,
    get_knowledge_base,
    retrieve_approved_seek_content,
)
from learning.semantic_intent import identify_seek_intent
from learning.semantic_search import _pair_similarity


@pytest.fixture
def mock_learning_store():
    store = MagicMock()
    store.get_all_progress.return_value = [
        {
            "skill_id": "skill_01",
            "completed_item_ids": [],
            "completed_objective_ids": [],
        }
    ]
    store.list_interactions.return_value = []
    store.save_interaction.return_value = "interaction-sem-001"
    return store


@pytest.mark.parametrize(
    "query,expected_skill_id",
    [
        ("What is emotional awareness?", "skill_03"),
        ("How can I develop emotional awareness?", "skill_03"),
        ("What is ethical mindfulness?", "skill_02"),
        ("Tell me about mindfulness.", "skill_02"),
        ("How can I practise compassion?", "skill_08"),
        ("What is compassion?", "skill_08"),
        ("What is self-compassion?", "skill_04"),
        ("What is impartiality?", "skill_05"),
        ("How can I treat people equally?", "skill_05"),
        ("What is forgiveness and gratitude?", "skill_06"),
        ("How can I show empathic concern?", "skill_07"),
        ("Tell me about in-group bias.", "skill_05"),
    ],
)
def test_seek_learning_queries_select_canonical_skill_and_strict_chunks(
    query,
    expected_skill_id,
    mock_learning_store,
):
    """Every SEEK scenario must select the exact canonical skill, valid objective, and strictly scoped chunks."""
    route = AgentRouter.classify_intent(query)
    assert route["route_target"] == "tutor_agent"

    planner = LearningPlannerAgent(tool_registry=get_default_tool_registry())
    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store):
        out = planner.execute(
            LearningPlannerInput(
                student_id="STU-SEM-1",
                authenticated_student_id="STU-SEM-1",
                student_question=query,
            )
        )

    assert out.status == "learning_path_selected"
    assert out.skill is not None
    assert out.skill["id"] == expected_skill_id
    assert out.learning_objective is not None
    obj_id = out.learning_objective["id"]
    assert obj_id in ALL_CANONICAL_OBJECTIVE_IDS
    assert obj_id.startswith(f"obj_{expected_skill_id.split('_')[1]}_")

    # Verify all retrieved chunks belong strictly to the selected skill (no cross-skill leakage)
    assert len(out.relevant_chunks) > 0
    for chunk in out.relevant_chunks:
        assert chunk.get("skill_id") == expected_skill_id
        assert chunk.get("id") != "node_0014"  # Road Trip analogy (skill_01) must never leak into other skills


def test_general_empathy_queries_do_not_route_to_seek_lessons(mock_learning_store):
    """General emotional-support queries must route to GeneralEmpathyAgent, not SEEK lessons."""
    for query in ("I am stressed about my exams.", "I just want someone to listen."):
        route = AgentRouter.classify_intent(query)
        assert route["route_target"] == "emotional_support_agent"

        mock_general = MagicMock()
        mock_general.execute.return_value = GeneralEmpathyOutput(
            response="I hear you, and I'm right here to listen.",
            role="general_empathy_agent",
        )
        orchestrator = EmpathyOrchestrator(
            learning_store=mock_learning_store,
            general_empathy_agent=mock_general,
        )
        with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
             patch.object(orchestrator.tutor_agent, "execute", side_effect=AssertionError("TutorAgent must not run")):
            payload, status_code = orchestrator.orchestrate_turn(
                student_id="STU-EMP-1",
                authenticated_student_id="STU-EMP-1",
                message=query,
                conversation_id="conv-emp-1",
            )
        assert status_code == 200
        assert payload["active_agent"] == "general_empathy_agent"


def test_mixed_distress_and_self_compassion_routes_support_then_skill_04(mock_learning_store):
    """Mixed emotional support + SEEK learning must acknowledge distress and teach Skill 4."""
    query = "I am stressed about exams. Can you teach me self-compassion?"
    route = AgentRouter.classify_intent(query)
    assert route["route_target"] == "support_then_tutor"

    planner = LearningPlannerAgent(tool_registry=get_default_tool_registry())
    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store):
        out = planner.execute(
            LearningPlannerInput(
                student_id="STU-MIX-1",
                authenticated_student_id="STU-MIX-1",
                student_question=query,
            )
        )
    assert out.status == "learning_path_selected"
    assert out.skill["id"] == "skill_04"
    assert all(c.get("skill_id") == "skill_04" for c in out.relevant_chunks)


def test_consecutive_questions_in_same_conversation_do_not_retain_previous_skill(mock_learning_store):
    """Consecutive different-topic queries in one conversation must switch skills cleanly."""
    orchestrator = EmpathyOrchestrator(learning_store=mock_learning_store)
    sequence = [
        ("What is emotional awareness?", "skill_03"),
        ("What is compassion?", "skill_08"),
        ("Tell me about in-group bias.", "skill_05"),
    ]

    def fake_tutor_execute(tutor_input, state=None):
        return TutorOutput(
            answer=f"Explaining {tutor_input.skill_id} ({tutor_input.objective_id}).",
            suggested_questions=["What would you like to explore next?"],
            steps=[{"step": 1, "type": "direct_answer", "content": "Explanation."}],
            skill_id=tutor_input.skill_id,
            objective_id=tutor_input.objective_id,
        )

    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch.object(orchestrator.tutor_agent, "execute", side_effect=fake_tutor_execute):
        for query, expected_skill in sequence:
            payload, status_code = orchestrator.orchestrate_turn(
                student_id="STU-SEQ-1",
                authenticated_student_id="STU-SEQ-1",
                message=query,
                conversation_id="conv-seq-1",
            )
            assert status_code == 200
            assert payload["active_agent"] == "tutor_agent"
            assert payload["skill_id"] == expected_skill


def test_gemini_classifier_rejects_arbitrary_ids_and_validates_canonical_ids():
    """Arbitrary skill/objective IDs returned by Gemini must never be accepted unvalidated."""
    kb = get_knowledge_base()
    cs = get_content_skills()

    fake_gemini_bad_obj = {
        "intent_type": "seek_learning",
        "selected_skill_id": "skill_03",
        "selected_objective_id": "obj_99_99",  # invalid/hallucinated objective ID
        "confidence": 0.92,
        "reasoning": "Emotional awareness.",
        "alternative_skill_ids": ["skill_99", "skill_02"],
        "clarification_needed": False,
        "clarification_question": None,
    }
    with patch("learning.semantic_intent._classify_with_gemini", return_value=fake_gemini_bad_obj):
        res = identify_seek_intent("What is emotional awareness?", knowledge_base=kb, content_skills=cs, use_gemini=True)

    assert res["status"] == "learning_path_selected"
    assert res["selected_skill_id"] == "skill_03"
    assert res["selected_objective_id"] in ALL_CANONICAL_OBJECTIVE_IDS
    assert res["selected_objective_id"].startswith("obj_03_")
    assert "skill_99" not in res["alternative_skill_ids"]


def test_gemini_clarification_needed_flows_through_orchestrator(mock_learning_store):
    """When Gemini reports low-confidence ambiguity across skills, orchestrator asks for clarification."""
    fake_clarify = {
        "intent_type": "seek_learning",
        "selected_skill_id": "skill_04",
        "selected_objective_id": "obj_04_01",
        "confidence": 0.45,
        "reasoning": "Could be self-compassion or compassion.",
        "alternative_skill_ids": ["skill_08"],
        "clarification_needed": True,
        "clarification_question": "Would you like to explore Self-Compassion or Compassion for others?",
    }
    orchestrator = EmpathyOrchestrator(learning_store=mock_learning_store)
    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store), \
         patch("learning.semantic_intent._classify_with_gemini", return_value=fake_clarify), \
         patch.object(orchestrator.tutor_agent, "execute", side_effect=AssertionError("TutorAgent must wait for clarification")):
        payload, status_code = orchestrator.orchestrate_turn(
            student_id="STU-CLR-1",
            authenticated_student_id="STU-CLR-1",
            message="Tell me about caring.",
            conversation_id="conv-clr-1",
        )
    assert status_code == 200
    assert payload["learning_context"]["status"] == "clarification_needed"
    assert "Self-Compassion" in payload["response"]


def test_semantic_search_uses_dense_embeddings_when_present():
    """Dense embedding vectors must be compared directly via cosine similarity rather than discarded."""
    v1 = [1.0] * 64
    v2 = [1.0] * 64
    v3 = [-1.0] * 64
    assert _pair_similarity("query", v1, "candidate", v2) == pytest.approx(1.0)
    assert _pair_similarity("query", v1, "opposite", v3) == pytest.approx(-1.0)


def test_retrieve_approved_seek_content_enforces_skill_and_objective_scope():
    """Objective-level retrieval must only return chunks belonging to the requested skill and objective."""
    chunks = retrieve_approved_seek_content(
        query="What is emotional awareness?",
        skill_id="skill_03",
        objective_id="obj_03_01",
        limit=5,
    )
    assert len(chunks) > 0
    assert all(c["skill_id"] == "skill_03" for c in chunks)
    assert all(c["objective_id"] == "obj_03_01" for c in chunks)


def test_planner_preserves_canonical_supplementary_objective_for_next_objective_guidance(mock_learning_store):
    """LearningPlannerAgent must preserve obj_03_05 instead of remapping it back to obj_03_01."""
    planner = LearningPlannerAgent(tool_registry=get_default_tool_registry())
    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store):
        out = planner.execute(
            LearningPlannerInput(
                student_id="STU-NEXT-OBJ",
                authenticated_student_id="STU-NEXT-OBJ",
                student_question="I'd like to learn about Explain the importance of emotional awareness.",
            )
        )
    assert out.status == "learning_path_selected"
    assert out.skill["id"] == "skill_03"
    assert out.learning_objective["id"] == "obj_03_05"


def test_pause_before_you_post_routes_to_skill_02_and_retrieves_reel(mock_learning_store):
    """Pause Before You Post must route to skill_02 and retrieve the Skill 2 reel."""
    query = "What happens in the Pause Before You Post activity?"
    route = AgentRouter.classify_intent(query)
    assert route["route_target"] == "tutor_agent"

    planner = LearningPlannerAgent(tool_registry=get_default_tool_registry())
    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store):
        out = planner.execute(
            LearningPlannerInput(
                student_id="STU-PAUSE-1",
                authenticated_student_id="STU-PAUSE-1",
                student_question=query,
            )
        )
    assert out.status == "learning_path_selected"
    assert out.skill["id"] == "skill_02"
    assert any("pause before you post" in f"{c.get('title','')} {c.get('content','')}".lower() for c in out.relevant_chunks)


def test_kind_and_firm_routes_to_skill_08_without_clarification(mock_learning_store):
    """Kind and Firm dialogue must resolve directly to skill_08 without clarification."""
    query = "Explain the Kind and Firm dialogue."
    route = AgentRouter.classify_intent(query)
    assert route["route_target"] == "tutor_agent"

    planner = LearningPlannerAgent(tool_registry=get_default_tool_registry())
    with patch("agents.tools.progress_tools.get_default_learning_store", return_value=mock_learning_store):
        out = planner.execute(
            LearningPlannerInput(
                student_id="STU-KIND-1",
                authenticated_student_id="STU-KIND-1",
                student_question=query,
            )
        )
    assert out.status == "learning_path_selected"
    assert out.skill["id"] == "skill_08"
    assert any("kind and firm" in f"{c.get('title','')} {c.get('content','')}".lower() for c in out.relevant_chunks)


def test_5_4_3_2_1_grounding_retrieval_surfaces_sensory_steps():
    """5-4-3-2-1 grounding query under skill_01/obj_01_04 must surface the 5-4-3-2-1 sensory check."""
    chunks = retrieve_approved_seek_content(
        query="Explain the 5-4-3-2-1 grounding practice.",
        skill_id="skill_01",
        objective_id="obj_01_04",
        limit=5,
    )
    assert len(chunks) > 0
    assert all(c["skill_id"] == "skill_01" for c in chunks)
    assert any("5-4-3-2-1" in c.get("content", "") and "taste" in c.get("content", "").lower() for c in chunks)


def test_two_voices_retrieval_surfaces_inner_critic_and_compassionate_voice():
    """Two Voices query under skill_04 must surface both inner critic and self-compassionate voice."""
    chunks = retrieve_approved_seek_content(
        query="Explain the Two Voices activity.",
        skill_id="skill_04",
        objective_id="obj_04_04",
        limit=5,
    )
    assert len(chunks) > 0
    assert len(chunks) <= 5
    assert all(c["skill_id"] == "skill_04" for c in chunks)
    joined = " ".join(f"{c.get('title','')} {c.get('content','')}" for c in chunks).lower()
    assert "two voices" in joined
    assert "inner critic" in joined
    assert "self-compassionate voice" in joined
    # Adjacent unrelated node_0293 before Two Voices must NOT be pulled in
    assert "perceptual distortion" not in joined


def test_retrieval_continuation_bridge_respects_skill_and_objective_boundaries():
    """Adjacent bridging must never pull in nodes from a different skill, objective, or unapproved status."""
    from agents.tools.curriculum_tools import _bridge_skipped_list_continuations

    synthetic_kb = [
        {"id": "n1", "type": "content", "skill_id": "skill_04", "objective_id": "obj_04_02", "parent_id": "p1", "section_order": 10, "validation_status": "approved", "content": "Intro:"},
        {"id": "n2_diff_obj", "type": "content", "skill_id": "skill_04", "objective_id": "obj_04_03", "parent_id": "p1", "section_order": 11, "validation_status": "approved", "content": "1. wrong objective"},
        {"id": "n3", "type": "content", "skill_id": "skill_04", "objective_id": "obj_04_02", "parent_id": "p1", "section_order": 12, "validation_status": "approved", "content": "2. right objective"},
    ]
    selected = [
        {"id": "n1", "skill_id": "skill_04", "objective_id": "obj_04_02", "content": "Intro:"},
        {"id": "n3", "skill_id": "skill_04", "objective_id": "obj_04_02", "content": "2. right objective"},
    ]
    bridged = _bridge_skipped_list_continuations(selected, synthetic_kb)
    assert len(bridged) == 2
    assert "wrong objective" not in bridged[0]["content"]
