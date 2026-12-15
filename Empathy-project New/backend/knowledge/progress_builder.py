"""Build a skill-wise progress blueprint from the generated knowledge base."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable


ACTIONABLE_TYPES = {"activity", "practice", "assessment", "reflection"}
DEFAULT_KB_PATH = Path(__file__).resolve().parents[2] / "output" / "knowledge_base.json"
DEFAULT_CONTENT_PATH = Path(__file__).resolve().parents[2] / "output" / "content_skills.json"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[2] / "output" / "progress_structure.json"

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "the", "their", "this",
    "to", "we", "what", "when", "with", "you", "your",
}


def _text(node: dict[str, Any]) -> str:
    return " ".join(
        str(node.get(field, ""))
        for field in ("title", "content")
        if node.get(field)
    )


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if token not in STOP_WORDS and len(token) > 2
    }


def _ancestor_ids(node: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]]) -> list[str]:
    ancestors: list[str] = []
    current_id = node.get("parent_id")
    visited: set[str] = set()

    while current_id and current_id not in visited:
        visited.add(current_id)
        parent = nodes_by_id.get(current_id)
        if parent is None:
            break
        ancestors.append(current_id)
        current_id = parent.get("parent_id")

    return ancestors


def _chapter_for(node: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if node.get("type") == "chapter":
        return node

    for ancestor_id in _ancestor_ids(node, nodes_by_id):
        ancestor = nodes_by_id[ancestor_id]
        if ancestor.get("type") == "chapter":
            return ancestor

    return None


def _topic_ids(node: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]]) -> list[str]:
    return [
        ancestor_id
        for ancestor_id in _ancestor_ids(node, nodes_by_id)
        if nodes_by_id[ancestor_id].get("type") == "topic"
    ]


def _best_objective(
    item: dict[str, Any],
    objectives: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, int]:
    if not objectives:
        return None, 0

    item_tokens = _tokens(_text(item))
    if not item_tokens:
         return objectives[-1], 0

    scored = []
    for objective in objectives:
        overlap = len(item_tokens & _tokens(_text(objective)))
        scored.append((
            overlap,
            objective.get("page", 0),
            objective.get("id", ""),
            objective,
        ))

    best_overlap, _, _, best = max(
        scored,
        key=lambda entry: (entry[0], -entry[1], entry[2]),
    )
    if best_overlap == 0:
        return objectives[-1], 0
    return best, best_overlap


def build_progress_structure(nodes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Build progress data from the source-numbered SEEK objectives."""
    node_list = list(nodes)
    nodes_by_id = {node["id"]: node for node in node_list if node.get("id")}
    chapters = sorted(
        (node for node in node_list if node.get("type") == "chapter"),
        key=lambda node: (node.get("page") or 0, node.get("id") or ""),
    )
    actionable = [node for node in node_list if node.get("type") in ACTIONABLE_TYPES]

    structure: list[dict[str, Any]] = []
    for chapter in chapters:
        chapter_entry = {
            "chapter_id": chapter.get("skill_id") or chapter["id"],
            "title": chapter.get("title", ""),
            "page": chapter.get("page"),
            "objectives": [],
            "unassigned_items": [],
        }
        structure.append(chapter_entry)

        objectives = [
            node
            for node in node_list
            if node.get("type") == "learning_objective"
            and _chapter_for(node, nodes_by_id)
            and _chapter_for(node, nodes_by_id).get("id") == chapter["id"]
        ]
        objectives.sort(key=lambda node: (node.get("page") or 0, node.get("id") or ""))
        seen_objectives: set[str] = set()
        seen_item_ids: set[str] = set()
        for objective in objectives:
            objective_id = objective.get("objective_id")
            if not objective_id or objective_id in seen_objectives:
                continue
            seen_objectives.add(objective_id)
            items = []
            for item in actionable:
                if item.get("objective_id") != objective_id:
                    continue
                if item["id"] in seen_item_ids:
                    continue
                seen_item_ids.add(item["id"])
                items.append({
                    "item_id": item["id"],
                    "skill_id": chapter_entry["chapter_id"],
                    "objective_id": objective_id,
                    "type": item.get("type"),
                    "interaction_type": item.get("interaction_type"),
                    "title": item.get("title", ""),
                    "content": item.get("content", ""),
                    "page": item.get("page"),
                    "source": item.get("source"),
                })
            source_context = [
                f"{item.get('title', '')} {item.get('content', '')}"
                for item in node_list
                if item.get("objective_id") == objective_id
            ]
            chapter_entry["objectives"].append(
                {
                    "objective_id": objective_id,
                    "title": objective.get("title", ""),
                    "content": " ".join(
                        [
                            objective.get("content", ""),
                            *(item.get("content", "") for item in items),
                            *source_context,
                        ]
                    ).strip(),
                    "page": objective.get("page"),
                    "items": items,
                    "required_item_ids": [item["item_id"] for item in items],
                    "validation": {
                        "actionable_item_count": len(items),
                        "missing_actionable_content": not bool(items),
                    },
                }
            )

    item_types = sorted({
        item.get("type")
        for chapter in structure
        for objective in chapter["objectives"]
        for item in objective["items"]
        if item.get("type")
    })
    return {
        "version": 3,
        "source": "output/knowledge_base.json",
        "item_types": item_types,
        "chapters": structure,
        "summary": {
            "chapter_count": len(structure),
            "objective_count": sum(
                len(chapter["objectives"]) for chapter in structure
            ),
            "actionable_item_count": sum(
                len(objective["items"])
                for chapter in structure
                for objective in chapter["objectives"]
            ),
        },
    }


def _content_item(item: dict[str, Any], item_type: str) -> dict[str, Any] | None:
    item_id = item.get("item_id")
    if not item_id:
        return None

    title = item.get("title") or item.get("question") or item_type.title()
    content = (
        item.get("content")
        or item.get("description")
        or item.get("question")
        or ""
    )
    return {
        **item,
        "item_id": item_id,
        "type": item_type,
        "title": title,
        "content": content,
    }


def build_content_progress_structure(skills: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Build progress directly from the authored content-skills hierarchy."""
    chapters: list[dict[str, Any]] = []
    item_types: set[str] = set()

    for skill in skills:
        objectives = []
        for objective in skill.get("objectives", []):
            items: list[dict[str, Any]] = []
            sources = [
                ("text", objective.get("learning_content", [])),
                ("activity", objective.get("activities", [])),
                ("video", objective.get("videos", [])),
            ]
            quiz = objective.get("quiz")
            if isinstance(quiz, dict):
                sources.append(("quiz", [quiz]))
            reflection = objective.get("reflection")
            if isinstance(reflection, dict):
                sources.append(("reflection", [reflection]))

            for item_type, source_items in sources:
                for source_item in source_items or []:
                    if not isinstance(source_item, dict):
                        continue
                    item = _content_item(source_item, item_type)
                    if item is not None:
                        items.append(item)
                        item_types.add(item_type)

            item_ids = {item["item_id"] for item in items}
            required_item_ids = [
                item_id
                for item_id in objective.get("required_items", [])
                if item_id in item_ids
            ]
            objectives.append({
                "objective_id": objective.get("objective_id"),
                "title": objective.get("objective_title", ""),
                "content": objective.get("objective_title", ""),
                "items": items,
                "required_item_ids": required_item_ids,
            })

        chapter_entry: dict[str, Any] = {
            "chapter_id": skill.get("skill_id"),
            "title": skill.get("skill_title", ""),
            "description": skill.get("description", ""),
            "objectives": objectives,
            "unassigned_items": [],
        }
        skill_quiz = skill.get("quiz") or skill.get("final_quiz")
        if isinstance(skill_quiz, dict) and skill_quiz.get("item_id"):
            quiz_item = _content_item(skill_quiz, "quiz")
            if quiz_item is not None:
                quiz_item["skill_id"] = skill.get("skill_id")
                chapter_entry["quiz"] = quiz_item
                chapter_entry["final_quiz"] = quiz_item
                item_types.add("quiz")
        chapters.append(chapter_entry)

    actionable_item_count = sum(
        len(objective["items"])
        for chapter in chapters
        for objective in chapter["objectives"]
    )
    return {
        "version": 2,
        "source": "output/content_skills.json",
        "item_types": sorted(item_types),
        "chapters": chapters,
        "summary": {
            "chapter_count": len(chapters),
            "objective_count": sum(
                len(chapter["objectives"]) for chapter in chapters
            ),
            "actionable_item_count": actionable_item_count,
            "assigned_item_count": actionable_item_count,
            "unassigned_item_count": 0,
        },
    }

    for item in actionable:
        chapter = _chapter_for(item, nodes_by_id)
        if chapter is None or chapter["id"] not in chapter_by_id:
            continue

        item_entry = {
            "item_id": item["id"],
            "type": item.get("type"),
            "title": item.get("title", ""),
            "page": item.get("page"),
            "topic_ids": _topic_ids(item, nodes_by_id),
            "source_parent_id": item.get("parent_id"),
        }
        chapter_entry = chapter_by_id[chapter["id"]]
        objective_nodes = [
            node
            for node in node_list
            if node.get("type") == "learning_objective"
            and _chapter_for(node, nodes_by_id)
            and _chapter_for(node, nodes_by_id).get("id") == chapter["id"]
        ]
        if not objective_nodes:
            raise ValueError(
                f"Actionable item {item['id']} belongs to chapter "
                f"{chapter['id']} without learning objectives"
            )
        objective, overlap = _best_objective(item, objective_nodes)
        objective_entries[objective["id"]]["items"].append(
            {**item_entry, "objective_match_tokens": overlap}
        )

    return {
        "version": 1,
        "source": "output/knowledge_base.json",
        "item_types": sorted(ACTIONABLE_TYPES),
        "chapters": structure,
        "summary": {
            "chapter_count": len(structure),
            "objective_count": sum(len(chapter["objectives"]) for chapter in structure),
            "actionable_item_count": len(actionable),
            "assigned_item_count": sum(
                len(objective["items"])
                for chapter in structure
                for objective in chapter["objectives"]
            ),
            "unassigned_item_count": sum(
                len(chapter["unassigned_items"]) for chapter in structure
            ),
        },
    }


def load_nodes(path: Path = DEFAULT_KB_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Knowledge base must contain a JSON list: {path}")
    return data


def write_progress_structure(
    input_path: Path = DEFAULT_CONTENT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    data = load_nodes(input_path)
    if data and all(
        isinstance(item, dict)
        and item.get("skill_id")
        and "objectives" in item
        for item in data
    ):
        structure = build_content_progress_structure(data)
    else:
        structure = build_progress_structure(data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(structure, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return structure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_CONTENT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    structure = write_progress_structure(args.input, args.output)
    print(json.dumps(structure["summary"], indent=2))
    print(f"Wrote progress structure to {args.output}")


if __name__ == "__main__":
    main()
