"""Validate and reconcile generated curriculum identifiers without inventing content."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from knowledge.objective_mapper import CANONICAL_OBJECTIVE_IDS, NON_CONTENT_TYPES

STRUCTURAL_NODE_TYPES = set(NON_CONTENT_TYPES)


def validate_knowledge_base_nodes(
    knowledge_base: list[dict[str, Any]],
    strict: bool = False,
) -> dict[str, Any]:
    """Validate structural classification, uniqueness, skill/objective ownership, and instructional completeness."""
    canonical_skills = set(CANONICAL_OBJECTIVE_IDS)
    canonical_objectives = {
        objective_id
        for objectives in CANONICAL_OBJECTIVE_IDS.values()
        for objective_id in objectives.values()
    }
    objectives_by_skill = {
        skill_id: set(objectives.values())
        for skill_id, objectives in CANONICAL_OBJECTIVE_IDS.items()
    }

    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    invalid_node_ids: list[str] = []
    unresolved_instructional_nodes: list[dict[str, Any]] = []
    structural_nodes: list[str] = []
    errors: list[str] = []

    for idx, node in enumerate(knowledge_base):
        node_id = node.get("id")
        node_type = node.get("type")
        skill_id = node.get("skill_id")
        objective_id = node.get("objective_id")

        if not node_id or not isinstance(node_id, str):
            errors.append(f"Node at index {idx} is missing a valid string node_id.")
        elif node_id in seen_ids:
            duplicate_ids.append(node_id)
            errors.append(f"Duplicate node_id '{node_id}' found at index {idx}.")
        else:
            seen_ids.add(node_id)

        is_structural = node_type in STRUCTURAL_NODE_TYPES
        if is_structural:
            if node_id:
                structural_nodes.append(node_id)
            if skill_id is not None and skill_id not in canonical_skills:
                if node_id:
                    invalid_node_ids.append(node_id)
                errors.append(f"Structural node '{node_id}' has invalid skill_id '{skill_id}'.")
            if objective_id is not None and objective_id not in canonical_objectives:
                if node_id:
                    invalid_node_ids.append(node_id)
                errors.append(f"Structural node '{node_id}' has invalid objective_id '{objective_id}'.")
            continue

        # Instructional node checks
        if not skill_id or skill_id not in canonical_skills:
            if node_id:
                invalid_node_ids.append(node_id)
            errors.append(f"Instructional node '{node_id}' ({node_type}) has missing or invalid skill_id '{skill_id}'.")
            continue

        if objective_id is None:
            unresolved_instructional_nodes.append({
                "node_id": node_id,
                "type": node_type,
                "skill_id": skill_id,
                "title": node.get("title", ""),
                "reason": "missing_objective_id",
            })
            if strict:
                errors.append(
                    f"Instructional node '{node_id}' ({node_type}, skill={skill_id}) is missing objective_id."
                )
            continue

        if objective_id not in canonical_objectives:
            if node_id:
                invalid_node_ids.append(node_id)
            errors.append(
                f"Instructional node '{node_id}' ({node_type}) has unknown objective_id '{objective_id}'."
            )
        elif objective_id not in objectives_by_skill.get(skill_id, set()):
            if node_id:
                invalid_node_ids.append(node_id)
            errors.append(
                f"Instructional node '{node_id}' ({node_type}) has skill/objective mismatch: "
                f"objective_id '{objective_id}' does not belong to '{skill_id}'."
            )

    return {
        "node_count": len(knowledge_base),
        "duplicate_node_ids": bool(duplicate_ids),
        "duplicate_node_id_list": sorted(set(duplicate_ids)),
        "invalid_node_ids": sorted(set(invalid_node_ids)),
        "structural_node_count": len(structural_nodes),
        "unresolved_instructional_nodes": unresolved_instructional_nodes,
        "unresolved_instructional_count": len(unresolved_instructional_nodes),
        "errors": errors,
        "is_valid": len(errors) == 0,
    }


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_curriculum(output_dir: Path, strict: bool = False) -> dict[str, Any]:
    knowledge_base = _load(output_dir / "knowledge_base.json")
    progress = _load(output_dir / "progress_structure.json")
    content_skills = _load(output_dir / "content_skills.json")
    keyword_map = _load(output_dir / "keyword_skill_map.json")

    canonical_skills = set(CANONICAL_OBJECTIVE_IDS)
    canonical_objectives = {
        objective_id
        for objectives in CANONICAL_OBJECTIVE_IDS.values()
        for objective_id in objectives.values()
    }
    kb_validation = validate_knowledge_base_nodes(knowledge_base, strict=strict)
    invalid_nodes = kb_validation["invalid_node_ids"]
    progress_pairs = {
        (chapter.get("chapter_id"), objective.get("objective_id"))
        for chapter in progress.get("chapters", [])
        for objective in chapter.get("objectives", [])
    }
    invalid_progress = sorted(
        [
            [skill_id, objective_id]
            for skill_id, objective_id in progress_pairs
            if skill_id not in canonical_skills
            or objective_id not in canonical_objectives
        ]
    )
    extra_authored_skills = sorted(
        skill.get("skill_id")
        for skill in content_skills
        if skill.get("skill_id") not in canonical_skills
    )
    legacy_keyword_ids = sorted({
        entry.get("skill_id")
        for entry in keyword_map
        if entry.get("skill_id") not in canonical_skills
    })
    actionable = {
        objective.get("objective_id"): len(objective.get("items", []))
        for chapter in progress.get("chapters", [])
        for objective in chapter.get("objectives", [])
    }
    objective_validation = build_objective_validation(
        knowledge_base,
        progress,
        canonical_skills,
    )
    progress_item_ids = [
        item.get("item_id")
        for chapter in progress.get("chapters", [])
        for objective in chapter.get("objectives", [])
        for item in objective.get("items", [])
    ]
    referenced_pairs = [
        (chapter.get("chapter_id"), objective.get("objective_id"))
        for chapter in progress.get("chapters", [])
        for objective in chapter.get("objectives", [])
        for item in objective.get("items", [])
    ]
    duplicate_objective_ids = len(progress_pairs) != sum(
        len(chapter.get("objectives", []))
        for chapter in progress.get("chapters", [])
    )
    duplicate_item_ids = len(progress_item_ids) != len(set(progress_item_ids))
    invalid_item_references = sorted({
        f"{skill_id}:{objective_id}"
        for skill_id, objective_id in referenced_pairs
        if (skill_id, objective_id) not in progress_pairs
    })

    return {
        "canonical_skill_ids": sorted(canonical_skills),
        "canonical_objective_ids": sorted(canonical_objectives),
        "knowledge_base": {
            "node_count": kb_validation["node_count"],
            "duplicate_node_ids": kb_validation["duplicate_node_ids"],
            "duplicate_node_id_list": kb_validation["duplicate_node_id_list"],
            "invalid_node_ids": invalid_nodes,
            "structural_node_count": kb_validation["structural_node_count"],
            "unresolved_instructional_count": kb_validation["unresolved_instructional_count"],
            "unresolved_instructional_nodes": kb_validation["unresolved_instructional_nodes"],
            "errors": kb_validation["errors"],
        },
        "progress_structure": {
            "objective_count": len(progress_pairs),
            "invalid_objectives": invalid_progress,
            "actionable_item_counts": actionable,
            "objectives_without_actionable_items": sorted(
                objective_id for objective_id, count in actionable.items() if count == 0
            ),
            "duplicate_objective_ids": duplicate_objective_ids,
            "duplicate_item_ids": duplicate_item_ids,
            "invalid_item_references": invalid_item_references,
        },
        "content_skills": {
            "skill_count": len(content_skills),
            "out_of_scope_skill_ids": extra_authored_skills,
        },
        "keyword_skill_map": {
            "entry_count": len(keyword_map),
            "legacy_skill_ids": legacy_keyword_ids,
        },
        "objective_validation": objective_validation,
        "status": "valid"
        if (
            kb_validation["is_valid"]
            and not invalid_progress
            and not duplicate_objective_ids
            and not duplicate_item_ids
            and not invalid_item_references
        )
        else "requires_review",
        "notes": [
            "Out-of-scope authored skills were not merged into the canonical SEEK progress structure.",
            "Objectives without actionable items remain unresolved pending approved SEEK source content.",
        ],
    }


def build_objective_validation(
    knowledge_base: list[dict[str, Any]],
    progress: dict[str, Any],
    canonical_skills: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return one source-to-progress diagnostic for every canonical objective."""
    canonical_skills = canonical_skills or set(CANONICAL_OBJECTIVE_IDS)
    report = []
    for chapter in progress.get("chapters", []):
        skill_id = chapter.get("chapter_id")
        if skill_id not in canonical_skills:
            continue
        for objective in chapter.get("objectives", []):
            objective_id = objective.get("objective_id")
            nodes = [
                node for node in knowledge_base
                if node.get("skill_id") == skill_id
                and node.get("objective_id") == objective_id
            ]
            item_count = len(objective.get("items", []))
            if item_count:
                missing_status = "supported"
                correction = "No correction required."
            elif nodes:
                missing_status = "approved_content_without_actionable_item"
                correction = (
                    "Review SEEK extraction and item classification; do not "
                    "invent an item."
                )
            else:
                missing_status = "no_linked_approved_content"
                correction = (
                    "Confirm the approved SEEK mapping; do not create content "
                    "without source evidence."
                )
            report.append({
                "skill_id": skill_id,
                "objective_id": objective_id,
                "objective_title": objective.get("title", ""),
                "related_knowledge_base_nodes": len(nodes),
                "actionable_progress_items": item_count,
                "mapping_status": (
                    "matched" if nodes else "unmapped"
                ),
                "missing_content_status": missing_status,
                "recommended_correction": correction,
            })
    return report


def reconcile_keyword_skill_ids(output_dir: Path) -> int:
    """Rewrite only legacy keyword IDs when their source node has an approved mapping."""
    kb = _load(output_dir / "knowledge_base.json")
    keyword_path = output_dir / "keyword_skill_map.json"
    keyword_map = _load(keyword_path)
    changed = 0
    for entry in keyword_map:
        source = next(
            (node for node in kb if node.get("id") == entry.get("source_node_id")),
            None,
        )
        if not source or source.get("skill_id") not in CANONICAL_OBJECTIVE_IDS:
            continue
        if entry.get("skill_id") != source["skill_id"]:
            entry["skill_id"] = source["skill_id"]
            changed += 1
        if source.get("objective_id") and entry.get("objective_id") != source["objective_id"]:
            entry["objective_id"] = source["objective_id"]
            changed += 1
    keyword_path.write_text(json.dumps(keyword_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    changed = reconcile_keyword_skill_ids(root / "output")
    report = validate_curriculum(root / "output")
    report["keyword_skill_map"]["reconciled_fields"] = changed
    (root / "output" / "validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
