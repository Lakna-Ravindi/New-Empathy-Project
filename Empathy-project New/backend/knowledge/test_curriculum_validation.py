import copy
import json
from pathlib import Path

from agents.tools.curriculum_tools import (
    _CACHED_KNOWLEDGE_BASE,
    retrieve_approved_seek_content,
)
import agents.tools.curriculum_tools as curriculum_tools
from knowledge.curriculum_validation import (
    validate_curriculum,
    validate_knowledge_base_nodes,
)
from knowledge.objective_mapper import map_nodes_to_objectives


ROOT = Path(__file__).resolve().parents[2]


def test_curriculum_uses_canonical_seek_ids():
    report = validate_curriculum(ROOT / "output")

    assert report["status"] == "valid"
    assert report["knowledge_base"]["invalid_node_ids"] == []
    assert report["progress_structure"]["invalid_objectives"] == []


def test_validation_reports_missing_actionable_content_without_inventing_it():
    report = validate_curriculum(ROOT / "output")

    assert len(report["progress_structure"]["objectives_without_actionable_items"]) == 30
    assert report["content_skills"]["out_of_scope_skill_ids"] == []


def test_validation_rejects_missing_skill_id():
    nodes = [
        {"id": "n1", "type": "content", "skill_id": None, "objective_id": "obj_01_01", "title": "Test"}
    ]
    res = validate_knowledge_base_nodes(nodes, strict=True)
    assert not res["is_valid"]
    assert "n1" in res["invalid_node_ids"]
    assert any("n1" in err and "skill_id" in err for err in res["errors"])


def test_validation_strict_rejects_missing_objective_id_on_instructional_nodes():
    nodes = [
        {"id": "n2", "type": "content", "skill_id": "skill_01", "objective_id": None, "title": "Unmapped"}
    ]
    res_lenient = validate_knowledge_base_nodes(nodes, strict=False)
    assert res_lenient["is_valid"]
    assert res_lenient["unresolved_instructional_count"] == 1

    res_strict = validate_knowledge_base_nodes(nodes, strict=True)
    assert not res_strict["is_valid"]
    assert any("n2" in err and "objective_id" in err for err in res_strict["errors"])


def test_validation_rejects_invalid_objective_id():
    nodes = [
        {"id": "n3", "type": "content", "skill_id": "skill_01", "objective_id": "obj_99_99", "title": "Bad obj"}
    ]
    res = validate_knowledge_base_nodes(nodes, strict=True)
    assert not res["is_valid"]
    assert "n3" in res["invalid_node_ids"]
    assert any("n3" in err and "obj_99_99" in err for err in res["errors"])


def test_validation_rejects_skill_objective_mismatch():
    nodes = [
        {"id": "n4", "type": "content", "skill_id": "skill_01", "objective_id": "obj_02_01", "title": "Mismatch"}
    ]
    res = validate_knowledge_base_nodes(nodes, strict=True)
    assert not res["is_valid"]
    assert "n4" in res["invalid_node_ids"]
    assert any("n4" in err and "mismatch" in err.lower() for err in res["errors"])


def test_validation_rejects_duplicate_node_ids():
    nodes = [
        {"id": "dup_1", "type": "content", "skill_id": "skill_01", "objective_id": "obj_01_01", "title": "A"},
        {"id": "dup_1", "type": "content", "skill_id": "skill_01", "objective_id": "obj_01_01", "title": "B"},
    ]
    res = validate_knowledge_base_nodes(nodes, strict=True)
    assert not res["is_valid"]
    assert res["duplicate_node_ids"] is True
    assert "dup_1" in res["duplicate_node_id_list"]


def test_validation_allows_structural_nodes_without_objective_id():
    nodes = [
        {"id": "ch1", "type": "chapter", "skill_id": "skill_01", "objective_id": None, "title": "Skill 1"},
        {"id": "oh1", "type": "objective_heading", "skill_id": "skill_01", "objective_id": None, "title": "Objectives"},
        {"id": "tp1", "type": "topic", "skill_id": "skill_01", "objective_id": None, "title": "Topic"},
    ]
    res = validate_knowledge_base_nodes(nodes, strict=True)
    assert res["is_valid"]
    assert res["structural_node_count"] == 3
    assert res["unresolved_instructional_count"] == 0


def test_repaired_activities_and_reflections_are_correctly_mapped():
    kb = json.loads((ROOT / "output" / "knowledge_base.json").read_text(encoding="utf-8"))
    by_id = {n["id"]: n for n in kb}

    # Repaired activities (Naikan meal activity -> obj_06_04)
    for aid in ("node_0485", "node_0492", "node_0493"):
        assert by_id[aid]["skill_id"] == "skill_06"
        assert by_id[aid]["objective_id"] == "obj_06_04"

    # Repaired reflections
    assert by_id["node_0167"]["skill_id"] == "skill_02"
    assert by_id["node_0167"]["objective_id"] == "obj_02_02"
    assert by_id["node_0330"]["skill_id"] == "skill_04"
    assert by_id["node_0330"]["objective_id"] == "obj_04_02"

    # Repaired examples
    assert by_id["node_0222"]["objective_id"] == "obj_03_02"
    assert by_id["node_0358"]["objective_id"] == "obj_04_02"
    assert by_id["node_0481"]["objective_id"] == "obj_06_06"
    assert by_id["node_0491"]["objective_id"] == "obj_06_04"


def test_knowledge_base_regeneration_preserves_mappings():
    kb = json.loads((ROOT / "output" / "knowledge_base.json").read_text(encoding="utf-8"))
    cs = json.loads((ROOT / "output" / "content_skills.json").read_text(encoding="utf-8"))
    regenerated, _ = map_nodes_to_objectives(copy.deepcopy(kb), cs)

    assert len(regenerated) == len(kb)
    for orig, regen in zip(kb, regenerated):
        assert orig["id"] == regen["id"]
        assert orig["content"] == regen["content"]
        assert orig.get("skill_id") == regen.get("skill_id")
        assert orig.get("objective_id") == regen.get("objective_id")


def test_objective_scoped_rag_retrieval_finds_repaired_nodes():
    curriculum_tools._CACHED_KNOWLEDGE_BASE = None

    # Instructional content & example under obj_03_02 (Precondition / Event / Perception Database)
    chunks_03_02 = retrieve_approved_seek_content(
        query="precondition tired stressed perception database",
        skill_id="skill_03",
        objective_id="obj_03_02",
        limit=10,
    )
    ids_03_02 = {c["id"] for c in chunks_03_02}
    assert ids_03_02 & {"node_0221", "node_0222", "node_0224", "node_0228"}
    assert all(c.get("validation_status", "approved") == "approved" for c in chunks_03_02)

    # Activity under obj_06_04 (Naikan meal interdependence)
    chunks_06_04 = retrieve_approved_seek_content(
        query="rice and dhal canteen meal roles",
        skill_id="skill_06",
        objective_id="obj_06_04",
        limit=10,
    )
    ids_06_04 = {c["id"] for c in chunks_06_04}
    assert ids_06_04 & {"node_0486", "node_0492", "node_0493", "node_0494"}

    # Reflection under obj_02_02
    chunks_02_02 = retrieve_approved_seek_content(
        query="reflect on this team activity heedfulness",
        skill_id="skill_02",
        objective_id="obj_02_02",
        limit=10,
    )
    assert any(c.get("objective_id") == "obj_02_02" for c in chunks_02_02)
