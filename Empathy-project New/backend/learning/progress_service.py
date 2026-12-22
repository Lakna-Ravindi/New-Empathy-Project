"""Calculate learning progress from the assigned curriculum structure."""

import copy
import hashlib
import json
from pathlib import Path

from learning.chatbot_practice import CHATBOT_PRACTICES
from knowledge.objective_mapper import CANONICAL_OBJECTIVE_IDS


class CompletionEvidenceError(ValueError):
    """Raised when a curriculum item has no valid server-verifiable evidence."""


def activity_metadata(activity):
    """Return normalized metadata for a trackable activity."""
    interaction_type = activity.get("interaction_type")
    if interaction_type not in {"practical", "reflective", "combined"}:
        interaction_type = (
            "reflective" if activity.get("type") == "reflection" else "practical"
        )
    return {"interaction_type": interaction_type}


class ProgressService:
    """Build objective, skill, and overall progress summaries."""

    # Project requirement: a quiz is passed at 90% or above. An authored
    # passing_score may raise a quiz's threshold but never lower it below this.
    REQUIRED_QUIZ_PASSING_SCORE = 90
    DEFAULT_QUIZ_PASSING_SCORE = REQUIRED_QUIZ_PASSING_SCORE
    # Video/content completion checks are not quizzes; unchanged fallback.
    COMPLETION_CHECK_PASSING_SCORE = 80
    SKILL_QUIZ_PROGRESS_WEIGHT = 10.0
    ACTIVITY_ELIGIBILITY_PERCENT = 50
    COMPLETION_EVIDENCE_VERSION = 1

    @classmethod
    def effective_quiz_passing_score(cls, authored_score=None):
        """Quiz pass mark: the authored score if higher, never below the 90% requirement."""
        if (
            isinstance(authored_score, (int, float))
            and not isinstance(authored_score, bool)
            and 0 <= authored_score <= 100
        ):
            return max(authored_score, cls.REQUIRED_QUIZ_PASSING_SCORE)
        return cls.REQUIRED_QUIZ_PASSING_SCORE

    @classmethod
    def completion_evidence_policy(cls, item):
        """Resolve the evidence policy from canonical curriculum metadata."""
        if not isinstance(item, dict):
            return "unsupported"
        item_type = str(item.get("type") or item.get("item_type") or "").strip().lower()
        interaction_type = str(item.get("interaction_type") or "").strip().lower()
        renderer_type = str(item.get("renderer_type") or "").strip().lower()
        mode = str(item.get("activity_mode") or "").strip().lower()

        is_html = (
            mode == "interactive_html"
            or str(item.get("rendering_method") or "").strip().lower() == "html"
            or str(item.get("content_path") or "").strip().lower().endswith(".html")
        )
        if is_html:
            return "interactive"
        if mode in {"guided_practice_steps", "structured_prompts"} or str(item.get("category") or "").strip().lower() == "grounding_practice":
            return "interactive"
        category = str(item.get("category") or "").strip().lower()
        item_id = str(item.get("item_id") or item.get("id") or "").strip().lower()
        if (
            item_type == "reflection"
            or category == "reflection"
            or item_id.startswith("reflection_")
            or interaction_type in {"reflective", "combined"}
            or renderer_type == "reflection_text"
        ):
            return "reflection_receipt"
        if item_type in {"quiz", "assessment"}:
            return "quiz_answers"
        if item_type == "video":
            check = item.get("completion_check")
            questions = check.get("questions") if isinstance(check, dict) else None
            if questions is None:
                questions = item.get("questions")
            if isinstance(questions, list) and questions:
                return "video_check"
            return "video_watch"
        if item_type in {"text", "content", "learning_content"}:
            check = item.get("completion_check")
            questions = check.get("questions") if isinstance(check, dict) else None
            if questions is None:
                questions = item.get("questions")
            if isinstance(questions, list) and questions:
                return "content_check"
            return "content_read"
        if item_type not in {"activity", "practice"}:
            return "unsupported"

        if mode in {"scenario_choice", "multiple_choice"}:
            return "multiple_choice"
        if mode in {
            "multi_bucket_drag_drop",
            "matching",
            "sequence_ordering",
            "sensation_drag_drop",
        }:
            return "drag_drop"
        if mode in {
            "body_map_sensation",
            "guided_practice_steps",
            "structured_prompts",
            "interactive_dialogue",
            "strategy_selection",
            "interdependence_meal",
            "naikan_practice",
        }:
            return "interactive"

        if isinstance(item.get("scenarios"), list) or (
            isinstance(item.get("options"), list) and item.get("best_answer") is not None
        ):
            return "multiple_choice"
        questions = item.get("questions")
        if (
            isinstance(questions, list)
            and questions
            and all(
                isinstance(question, dict)
                and isinstance(question.get("options"), list)
                and any(
                    question.get(key) is not None
                    for key in (
                        "answer",
                        "correct_answer",
                        "correctAnswer",
                        "correct_option",
                        "best_answer",
                        "bestAnswer",
                    )
                )
                for question in questions
            )
        ):
            return "multiple_choice"
        if (
            isinstance(item.get("buckets"), list)
            or isinstance(item.get("pairs"), list)
            or isinstance(item.get("correct_order"), list)
            or any(
                isinstance(statement, dict)
                and any(
                    statement.get(key) is not None
                    for key in (
                        "correct_meaning",
                        "correct_purpose",
                        "correct_type",
                        "correct_component",
                    )
                )
                for statement in item.get("statements", [])
            )
        ):
            return "drag_drop"
        if (
            isinstance(item.get("steps"), list)
            or isinstance(item.get("prompts"), list)
            or isinstance(item.get("strategies"), list)
        ):
            return "interactive"
        return "unsupported"

    @classmethod
    def decorate_completion_policies(cls, document):
        """Return curriculum data with the server-derived evidence policy per item."""
        result = copy.deepcopy(document)

        def apply_quiz_passing_score(item):
            # Report the enforced pass mark (copy only; curriculum files unchanged).
            item["passing_score"] = cls.effective_quiz_passing_score(item.get("passing_score"))

        def decorate_items(items):
            for item in (items if isinstance(items, list) else []):
                if isinstance(item, dict):
                    item["completion_policy"] = cls.completion_evidence_policy(item)
                    item["completion_evidence_version"] = cls.COMPLETION_EVIDENCE_VERSION
                    if item["completion_policy"] == "quiz_answers":
                        apply_quiz_passing_score(item)

        if not isinstance(result, dict):
            return result
        for quiz in result.get("quizzes") or []:
            if isinstance(quiz, dict) and cls.completion_evidence_policy(quiz) == "quiz_answers":
                apply_quiz_passing_score(quiz)
        chapters = result.get("chapters")
        if isinstance(chapters, list):
            for chapter in chapters:
                if not isinstance(chapter, dict):
                    continue
                decorate_items([chapter.get("quiz"), chapter.get("final_quiz")])
                for objective in chapter.get("objectives", []):
                    if isinstance(objective, dict):
                        decorate_items(objective.get("items"))
            return result

        for objective in result.get("objectives", []):
            if not isinstance(objective, dict):
                continue
            items = objective.get("items")
            if isinstance(items, list) and items:
                decorate_items(items)
            else:
                for key in ("learning_content", "activities", "videos", "grounding_practices"):
                    decorate_items(objective.get(key))
                decorate_items([objective.get("quiz"), objective.get("reflection")])
        decorate_items([result.get("quiz"), result.get("final_quiz")])
        return result

    @classmethod
    def validate_completion_evidence(
        cls,
        item,
        evidence,
        *,
        student_id=None,
        skill_id=None,
        objective_id=None,
        item_id=None,
        learning_store=None,
    ):
        """Validate a versioned evidence envelope against one assigned item."""
        policy = cls.completion_evidence_policy(item)
        if policy == "unsupported":
            raise CompletionEvidenceError(
                "This curriculum item has no supported completion evidence policy."
            )
        if not isinstance(evidence, dict):
            raise CompletionEvidenceError("Completion evidence is required.")
        version = evidence.get("version")
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != cls.COMPLETION_EVIDENCE_VERSION
        ):
            raise CompletionEvidenceError("Unsupported completion evidence version.")
        if evidence.get("kind") != policy:
            raise CompletionEvidenceError(
                f"Expected completion evidence kind '{policy}'."
            )
        payload = evidence.get("payload")
        if not isinstance(payload, dict):
            raise CompletionEvidenceError("Completion evidence payload must be an object.")

        if policy == "reflection_receipt":
            reflection_text = payload.get("reflection_text")
            receipt_id = payload.get("assessment_interaction_id")
            if (
                not isinstance(reflection_text, str)
                or not reflection_text.strip()
                or not isinstance(receipt_id, str)
                or not receipt_id.strip()
                or learning_store is None
            ):
                raise CompletionEvidenceError(
                    "Reflection completion requires a verified assessment receipt."
                )
            receipt = learning_store.get_interaction(student_id, receipt_id.strip())
            result = receipt.get("assessment_result") if isinstance(receipt, dict) else None
            metadata = result.get("metadata") if isinstance(result, dict) else None
            fingerprint = hashlib.sha256(
                " ".join(reflection_text.casefold().split()).encode("utf-8")
            ).hexdigest()
            if not (
                isinstance(result, dict)
                and result.get("verified") is True
                and result.get("outcome") == "reflective_acknowledged"
                and result.get("objective_completed") is False
                and result.get("objective_completion_eligible") is False
                and result.get("item_id") == item_id
                and result.get("objective_id") == objective_id
                and isinstance(metadata, dict)
                and metadata.get("submission_type") == "reflection"
                and metadata.get("skill_id") == skill_id
                and metadata.get("answer_fingerprint") == fingerprint
            ):
                raise CompletionEvidenceError(
                    "The reflection receipt does not match this student response and curriculum item."
                )
            return {
                "version": cls.COMPLETION_EVIDENCE_VERSION,
                "kind": policy,
                "verified": True,
            }

        if policy == "content_read":
            if payload.get("acknowledged") is not True:
                raise CompletionEvidenceError(
                    "Reading acknowledgement is required to complete this item."
                )
            return {
                "version": cls.COMPLETION_EVIDENCE_VERSION,
                "kind": policy,
                "verified": True,
            }

        if policy == "video_watch":
            if payload.get("watched") is not True:
                raise CompletionEvidenceError(
                    "Video playback completion is required to complete this item."
                )
            return {
                "version": cls.COMPLETION_EVIDENCE_VERSION,
                "kind": policy,
                "verified": True,
            }

        if policy in {"quiz_answers", "multiple_choice", "video_check", "content_check"}:
            questions = cls._completion_questions(item, policy)
            correct, total, score = cls._grade_completion_answers(
                questions,
                payload.get("answers"),
            )
            if policy == "multiple_choice":
                default_threshold = 100
            elif policy == "quiz_answers":
                default_threshold = cls.REQUIRED_QUIZ_PASSING_SCORE
            else:
                default_threshold = cls.COMPLETION_CHECK_PASSING_SCORE
            threshold = item.get("passing_score", default_threshold)
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not 0 <= threshold <= 100
            ):
                raise CompletionEvidenceError(
                    "The curriculum item has an invalid completion threshold."
                )
            if policy == "quiz_answers":
                threshold = cls.effective_quiz_passing_score(threshold)
            passed = score >= threshold
            if policy != "quiz_answers" and not passed:
                raise CompletionEvidenceError(
                    "Submitted answers do not meet the curriculum completion threshold."
                )
            return {
                "version": cls.COMPLETION_EVIDENCE_VERSION,
                "kind": policy,
                "verified": True,
                "correct": correct,
                "total": total,
                "score": score,
                "passed": passed,
            }

        if policy == "drag_drop":
            return cls._validate_drag_drop_evidence(item, payload)
        if policy == "interactive":
            return cls._validate_interactive_evidence(item, payload)
        raise CompletionEvidenceError("Unsupported completion evidence policy.")

    @staticmethod
    def _completion_questions(item, policy):
        if policy in {"video_check", "content_check"}:
            check = item.get("completion_check")
            questions = check.get("questions") if isinstance(check, dict) else None
            if questions is None:
                questions = item.get("questions")
        elif policy == "multiple_choice":
            questions = item.get("scenarios")
            if not isinstance(questions, list):
                questions = item.get("questions")
            if not isinstance(questions, list):
                questions = [item]
        else:
            questions = item.get("questions")

        if not isinstance(questions, list) or not questions:
            raise CompletionEvidenceError(
                "This item has no server-authored completion questions."
            )
        return questions

    @classmethod
    def _grade_completion_answers(cls, questions, answers):
        if not isinstance(answers, (dict, list)):
            raise CompletionEvidenceError("Answers are required for server-side validation.")

        correct_count = 0
        for index, question in enumerate(questions):
            if not isinstance(question, dict):
                raise CompletionEvidenceError("Curriculum question data is invalid.")
            expected = next(
                (
                    question.get(key)
                    for key in (
                        "answer",
                        "correct_answer",
                        "correctAnswer",
                        "correct_option",
                        "best_answer",
                        "bestAnswer",
                    )
                    if question.get(key) is not None
                ),
                None,
            )
            if expected is None:
                raise CompletionEvidenceError(
                    "A curriculum question is missing its server-side answer key."
                )

            question_id = (
                question.get("question_id")
                or question.get("id")
                or str(index)
            )
            if isinstance(answers, dict):
                if question_id in answers:
                    submitted = answers[question_id]
                elif str(index) in answers:
                    submitted = answers[str(index)]
                elif index in answers:
                    submitted = answers[index]
                else:
                    raise CompletionEvidenceError(
                        "An answer is required for every curriculum question."
                    )
            elif index < len(answers):
                submitted = answers[index]
            else:
                raise CompletionEvidenceError(
                    "An answer is required for every curriculum question."
                )

            options = question.get("options")
            expected_option_values = []
            if isinstance(options, list) and options:
                option_attributes = []
                option_values = set()
                for option in options:
                    values = (
                        [
                            option.get(key)
                            for key in ("id", "key", "label", "text", "value")
                            if option.get(key) is not None
                        ]
                        if isinstance(option, dict)
                        else [option]
                    )
                    normalized_values = {str(value).strip() for value in values}
                    option_attributes.append(normalized_values)
                    option_values.update(normalized_values)
                expected_matches = [
                    values
                    for values in option_attributes
                    if str(expected).strip() in values
                ]
                if len(expected_matches) == 1:
                    expected_option_values = expected_matches[0]
                if str(submitted) not in option_values:
                    raise CompletionEvidenceError(
                        "An answer is not one of the curriculum options."
                    )

            if isinstance(submitted, str) and isinstance(expected, str):
                matches = submitted.strip() == expected.strip()
            else:
                matches = submitted == expected
            if expected_option_values and str(submitted).strip() in expected_option_values:
                correct_count += 1
            elif matches:
                correct_count += 1

        total = len(questions)
        return correct_count, total, round(correct_count * 100 / total) if total else 0

    @classmethod
    def _validate_drag_drop_evidence(cls, item, payload):
        mode = str(item.get("activity_mode") or "").strip().lower()
        if mode == "sequence_ordering" or isinstance(item.get("correct_order"), list):
            expected_order = item.get("correct_order")
            submitted_order = payload.get("order")
            if (
                not isinstance(expected_order, list)
                or not expected_order
                or not isinstance(submitted_order, list)
                or submitted_order != expected_order
            ):
                raise CompletionEvidenceError(
                    "The submitted sequence does not match the curriculum order."
                )
            return {"version": 1, "kind": "drag_drop", "verified": True}

        pairs = item.get("pairs")
        if not isinstance(pairs, list) or not pairs:
            statements = item.get("statements")
            if isinstance(statements, list) and statements and all(
                isinstance(statement, dict)
                and (
                    statement.get("correct_meaning") is not None
                    or statement.get("correct_purpose") is not None
                )
                for statement in statements
            ):
                pairs = [
                    {
                        "pair_id": statement.get("id") or str(index),
                        "correct_meaning": (
                            statement.get("correct_meaning")
                            or statement.get("correct_purpose")
                        ),
                    }
                    for index, statement in enumerate(statements)
                ]
        if isinstance(pairs, list) and pairs:
            matches = payload.get("matches")
            if not isinstance(matches, dict) or len(matches) != len(pairs):
                raise CompletionEvidenceError("Every matching pair must be submitted.")
            for index, pair in enumerate(pairs):
                pair_id = str(pair.get("pair_id") or index)
                submitted = matches.get(pair_id)
                if submitted != pair.get("correct_meaning"):
                    raise CompletionEvidenceError(
                        "The submitted matches do not match the curriculum answer key."
                    )
            return {"version": 1, "kind": "drag_drop", "verified": True}

        items = item.get("items")
        buckets = item.get("buckets")
        if not isinstance(items, list) or not items:
            statements = item.get("statements")
            if isinstance(statements, list) and statements:
                category_field = next(
                    (
                        field
                        for field in ("correct_type", "correct_component")
                        if all(
                            isinstance(statement, dict)
                            and statement.get(field) is not None
                            for statement in statements
                        )
                    ),
                    None,
                )
                if category_field:
                    items = [
                        {
                            "id": statement.get("id") or f"stmt-{index}",
                            "correct_bucket": statement[category_field],
                        }
                        for index, statement in enumerate(statements)
                    ]
                    buckets = item.get("options") or item.get("components")
        if isinstance(items, list) and items and isinstance(buckets, list) and buckets:
            placements = payload.get("placements")
            expected_ids = {
                str(entry.get("id"))
                for entry in items
                if isinstance(entry, dict) and entry.get("id") is not None
            }
            if (
                not isinstance(placements, dict)
                or set(map(str, placements.keys())) != expected_ids
                or not expected_ids
            ):
                raise CompletionEvidenceError(
                    "A placement is required for every curriculum item."
                )
            allowed_buckets = set(map(str, buckets))
            for entry in items:
                item_id = str(entry["id"])
                bucket = placements.get(item_id)
                if bucket not in allowed_buckets:
                    raise CompletionEvidenceError(
                        "A placement target is not one of the curriculum buckets."
                    )
                if not item.get("self_categorize"):
                    accepted = entry.get("accepted_buckets")
                    if accepted is None:
                        accepted = [entry.get("correct_bucket")]
                    accepted = {value for value in accepted if value is not None}
                    if not accepted:
                        raise CompletionEvidenceError(
                            "A drag-and-drop item is missing its server-side answer key."
                        )
                    if bucket not in accepted:
                        raise CompletionEvidenceError(
                            "The submitted placement does not match the curriculum answer key."
                        )
            return {"version": 1, "kind": "drag_drop", "verified": True}

        if mode == "sensation_drag_drop":
            sensations = item.get("sensations")
            categories = item.get("categories") or [
                "Pleasant", "Neutral", "Unpleasant"
            ]
            placements = payload.get("placements")
            if (
                not isinstance(sensations, list)
                or not sensations
                or not isinstance(placements, dict)
                or set(map(str, placements.keys())) != set(map(str, sensations))
                or any(value not in categories for value in placements.values())
            ):
                raise CompletionEvidenceError(
                    "Every sensation must be assigned to an allowed category."
                )
            return {"version": 1, "kind": "drag_drop", "verified": True}

        raise CompletionEvidenceError(
            "This drag-and-drop item has no supported canonical response schema."
        )

    @classmethod
    def _validate_interactive_evidence(cls, item, payload):
        mode = str(item.get("activity_mode") or "").strip().lower()
        is_html = (
            mode == "interactive_html"
            or str(item.get("rendering_method") or "").strip().lower() == "html"
            or str(item.get("content_path") or "").strip().lower().endswith(".html")
        )
        if is_html:
            if payload.get("completed") is not True:
                raise CompletionEvidenceError(
                    "Interactive HTML activity completion confirmation is required."
                )
            return {"version": 1, "kind": "interactive", "verified": True}

        if mode == "body_map_sensation":
            body_parts = payload.get("body_parts")
            sensations = payload.get("sensations")
            if (
                not isinstance(body_parts, list)
                or not body_parts
                or not set(body_parts).issubset(set(item.get("body_parts") or []))
                or not isinstance(sensations, list)
                or not sensations
                or not set(sensations).issubset(set(item.get("sensations") or []))
            ):
                raise CompletionEvidenceError(
                    "Body-map evidence must contain allowed body areas and sensations."
                )
            return {"version": 1, "kind": "interactive", "verified": True}

        if mode in {"strategy_selection", "interdependence_meal"} or (
            mode != "interdependence_meal"
            and isinstance(item.get("strategies"), list)
            and item.get("strategies")
        ):
            is_strategy_selection = mode == "strategy_selection" or (
                mode != "interdependence_meal"
                and isinstance(item.get("strategies"), list)
                and bool(item.get("strategies"))
            )
            field = "selected_strategies" if is_strategy_selection else "roles"
            submitted = payload.get(field)
            if not isinstance(submitted, list) or not submitted:
                raise CompletionEvidenceError(
                    "A completed interactive response is required."
                )
            if is_strategy_selection:
                allowed = {
                    str(entry.get("id"))
                    for entry in item.get("strategies", [])
                    if isinstance(entry, dict) and entry.get("id") is not None
                }
                if not allowed or not set(map(str, submitted)).issubset(allowed):
                    raise CompletionEvidenceError(
                        "A selected strategy is not assigned to this activity."
                    )
            elif any(
                not isinstance(entry, dict)
                or not isinstance(entry.get("role"), str)
                or not entry["role"].strip()
                for entry in submitted
            ):
                raise CompletionEvidenceError("Each submitted role must contain text.")
            return {"version": 1, "kind": "interactive", "verified": True}

        if mode == "interactive_dialogue":
            rows = item.get("breakdown_rows")
            selections = payload.get("selections")
            if not isinstance(rows, list) or not rows or not isinstance(selections, dict):
                raise CompletionEvidenceError(
                    "A response is required for every dialogue moment."
                )
            expected = {
                str(row.get("id") or f"moment-{index}"): row.get("component")
                for index, row in enumerate(rows)
                if isinstance(row, dict) and row.get("component") is not None
            }
            if (
                not expected
                or set(map(str, selections.keys())) != set(expected)
                or any(selections.get(key) != value for key, value in expected.items())
            ):
                raise CompletionEvidenceError(
                    "The submitted dialogue identifications do not match the curriculum answer key."
                )
            return {"version": 1, "kind": "interactive", "verified": True}

        steps = item.get("steps") or []
        prompts = item.get("prompts") or []
        responses = payload.get("responses")
        if prompts:
            if not isinstance(responses, (dict, list)):
                raise CompletionEvidenceError("Responses are required for this activity.")
            required_prompt_indexes = [
                index
                for index, prompt in enumerate(prompts)
                if not (
                    isinstance(prompt, dict)
                    and (prompt.get("optional") is True or prompt.get("required") is False)
                )
            ]
            for index in required_prompt_indexes:
                response = (
                    responses.get(str(index), responses.get(index))
                    if isinstance(responses, dict)
                    else responses[index] if index < len(responses) else None
                )
                if not isinstance(response, str) or not response.strip():
                    raise CompletionEvidenceError(
                        "A response is required for every required activity prompt."
                    )
        elif mode == "naikan_practice":
            answers = payload.get("answers")
            if not isinstance(answers, dict) or not any(
                isinstance(value, str) and value.strip()
                for value in answers.values()
            ):
                raise CompletionEvidenceError(
                    "At least one Naikan response is required."
                )
        elif steps:
            raise CompletionEvidenceError(
                "This activity needs a submitted response, not only checked steps."
            )
        else:
            raise CompletionEvidenceError(
                "This interactive activity has no supported canonical response schema."
            )

        return {"version": 1, "kind": "interactive", "verified": True}

    def __init__(self, structure_path=None, structure=None):
        if structure is not None:
            self.structure = structure
        else:
            path = Path(
                structure_path
                or Path(__file__).resolve().parents[2]
                / "output"
                / "progress_structure.json"
            )
            with path.open("r", encoding="utf-8") as file:
                self.structure = json.load(file)
        self._add_authored_curriculum_items()
        self._add_chatbot_practice_items()

    def _add_authored_curriculum_items(self):
        """Repair older progress blueprints from the authored content export."""
        path = Path(__file__).resolve().parents[2] / "output" / "content_skills.json"
        if not path.exists():
            return
        try:
            with path.open("r", encoding="utf-8") as file:
                skills = json.load(file)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(skills, list):
            return

        chapters = {
            chapter.get("chapter_id"): chapter
            for chapter in self.structure.get("chapters", [])
            if chapter.get("chapter_id")
        }
        for skill in skills:
            skill_id = skill.get("skill_id")
            if skill_id not in CANONICAL_OBJECTIVE_IDS:
                continue
            chapter = chapters.get(skill_id)
            if not chapter:
                continue
            skill_quiz = skill.get("quiz") or skill.get("final_quiz")
            if isinstance(skill_quiz, dict) and skill_quiz.get("item_id"):
                chapter["quiz"] = {**skill_quiz, "skill_id": skill_id}
                chapter["final_quiz"] = chapter["quiz"]
            objectives = {
                objective.get("objective_id"): objective
                for objective in chapter.get("objectives", [])
                if objective.get("objective_id")
            }
            for authored in skill.get("objectives", []) or []:
                objective_id = authored.get("objective_id")
                if objective_id not in set(
                    CANONICAL_OBJECTIVE_IDS[skill_id].values()
                ):
                    continue
                objective = objectives.get(objective_id)
                if not objective:
                    continue
                existing_ids = {
                    item.get("item_id")
                    for item in objective.setdefault("items", [])
                }
                sources = [
                    ("text", authored.get("learning_content", [])),
                    ("activity", authored.get("activities", [])),
                    ("video", authored.get("videos", [])),
                    (
                        "activity",
                        [
                            {
                                **g,
                                "category": "grounding_practice",
                                "optional": g.get("optional", True),
                            }
                            for g in (authored.get("grounding_practices", []) or [])
                            if isinstance(g, dict)
                        ],
                    ),
                ]
                if isinstance(authored.get("quiz"), dict):
                    sources.append(("quiz", [authored["quiz"]]))
                if isinstance(authored.get("reflection"), dict):
                    sources.append(("reflection", [authored["reflection"]]))
                for item_type, entries in sources:
                    for entry in entries or []:
                        if not isinstance(entry, dict) or not entry.get("item_id"):
                            continue
                        if entry["item_id"] in existing_ids:
                            existing = next(
                                item
                                for item in objective["items"]
                                if item.get("item_id") == entry["item_id"]
                            )
                            authored_content = (
                                entry.get("content")
                                or entry.get("instructions")
                                or entry.get("description")
                                or entry.get("question")
                                or " ".join(entry.get("steps") or [])
                            )
                            if len(authored_content) > len(
                                str(existing.get("content") or "")
                            ):
                                existing["content"] = authored_content
                            if entry.get("title") and (
                                not existing.get("title")
                                or len(entry["title"]) > len(
                                    str(existing.get("title") or "")
                                )
                            ):
                                existing["title"] = entry["title"]
                            if item_type == "quiz" and isinstance(entry.get("questions"), list):
                                existing["questions"] = entry["questions"]
                                if "passing_score" in entry:
                                    existing["passing_score"] = entry["passing_score"]
                            continue
                        objective["items"].append({
                            **entry,
                            "item_id": entry["item_id"],
                            "type": item_type,
                            "title": entry.get("title") or entry["item_id"],
                            "content": (
                                entry.get("content")
                                or entry.get("description")
                                or entry.get("question")
                                or ""
                            ),
                            "objective_id": objective["objective_id"],
                            "skill_id": chapter["chapter_id"],
                        })
                        existing_ids.add(entry["item_id"])
                for entry in authored.get("activities", []) or []:
                    if not isinstance(entry, dict):
                        continue
                    existing = next(
                        (
                            item
                            for item in objective["items"]
                            if item.get("item_id") == entry.get("item_id")
                        ),
                        None,
                    )
                    if existing is None:
                        continue
                    authored_content = (
                        entry.get("content")
                        or entry.get("instructions")
                        or entry.get("description")
                        or entry.get("question")
                        or " ".join(entry.get("steps") or [])
                    )
                    if authored_content:
                        existing["content"] = authored_content
                    if entry.get("title"):
                        existing["title"] = entry["title"]
                required = [
                    item_id
                    for item_id in authored.get("required_items", [])
                    if item_id in existing_ids
                ]
                if required:
                    objective["required_item_ids"] = required

    def _add_chatbot_practice_items(self):
        """Register chatbot-created practices as trackable objective items."""
        for chapter in self.structure.get("chapters", []):
            for objective in chapter.get("objectives", []):
                practice = CHATBOT_PRACTICES.get(objective.get("objective_id"))
                if not practice:
                    continue
                items = objective.setdefault("items", [])
                if any(item.get("item_id") == practice["item_id"] for item in items):
                    continue
                metadata = activity_metadata(practice)
                items.append({
                    **practice,
                    "item_id": practice["item_id"],
                    "skill_id": chapter.get("chapter_id"),
                    "objective_id": objective.get("objective_id"),
                    **metadata,
                })
                if not practice.get("optional"):
                    required_ids = objective.setdefault("required_item_ids", [])
                    if practice["item_id"] not in required_ids:
                        required_ids.append(practice["item_id"])

    def get_structure(self):
        return self.structure

    @staticmethod
    def _percentage(completed, total):
        if not total:
            return 0.0
        return round(completed / total * 100, 1)

    @staticmethod
    def _average(values):
        if not values:
            return 0.0
        return round(sum(values) / len(values), 1)

    @staticmethod
    def _progress_item_ids(objective):
        item_ids = {
            item["item_id"]
            for item in objective.get("items", [])
            if item.get("item_id") and not item.get("optional")
        }
        required_item_ids = set(objective.get("required_item_ids", []))
        return required_item_ids & item_ids if required_item_ids else item_ids

    @staticmethod
    def completion_requirements(objective):
        """Return activity conditions and the single canonical quiz threshold."""
        activity_item_ids = []
        quiz_passing_scores = {}
        objective_id = str(objective.get("objective_id") or "")
        is_skill_01_or_04 = objective_id.startswith("obj_01_") or objective_id.startswith("obj_04_")
        if is_skill_01_or_04:
            required_ids = set(objective.get("required_item_ids") or [])
            for item in objective.get("items", []):
                item_id = item.get("item_id")
                if not item_id or item.get("optional") is True:
                    continue
                if required_ids and item_id not in required_ids:
                    continue
                item_type = str(item.get("type") or "").lower()
                if item_type in {"activity", "practice", "video", "text", "reflection"}:
                    activity_item_ids.append(item_id)
            return {
                "activity_item_ids": activity_item_ids,
                "quiz_passing_scores": quiz_passing_scores,
                "require_all_activities": True,
            }
        is_skill_03 = objective_id.startswith("obj_03_")
        is_skill_06 = objective_id.startswith("obj_06_")
        is_skill_07 = objective_id.startswith("obj_07_")
        is_skill_08 = objective_id.startswith("obj_08_")
        required_ids = set(objective.get("required_item_ids") or []) if (is_skill_03 or is_skill_06 or is_skill_07) else set()
        allowed_types = (
            {"activity", "practice", "video", "text"}
            if (is_skill_08 or is_skill_03 or is_skill_06 or is_skill_07)
            else {"activity", "practice", "reflection"}
        )
        for item in objective.get("items", []):
            item_id = item.get("item_id")
            if not item_id or item.get("optional") is True:
                continue
            if required_ids and item_id not in required_ids:
                continue
            item_type = str(item.get("type") or "").lower()
            if item_type in allowed_types:
                activity_item_ids.append(item_id)
            elif item_type in {"quiz", "assessment"} and (
                item.get("questions") is None or len(item.get("questions")) > 0
            ):
                quiz_passing_scores[item_id] = (
                    ProgressService.effective_quiz_passing_score(item.get("passing_score"))
                )
        return {
            "activity_item_ids": activity_item_ids,
            "quiz_passing_scores": quiz_passing_scores,
            "require_all_activities": is_skill_08 or is_skill_03 or is_skill_06 or is_skill_07,
        }

    @classmethod
    def completion_state(cls, objective, completed_item_ids, quiz_scores):
        """Evaluate activity and quiz completion from saved item results."""
        requirements = cls.completion_requirements(objective)
        completed_item_ids = set(completed_item_ids or [])
        quiz_scores = quiz_scores or {}
        has_activities = bool(requirements["activity_item_ids"])
        has_quizzes = bool(requirements["quiz_passing_scores"])
        require_all = bool(requirements.get("require_all_activities"))
        activity_completed = (
            (
                all(
                    item_id in completed_item_ids
                    for item_id in requirements["activity_item_ids"]
                )
                if require_all
                else any(
                    item_id in completed_item_ids
                    for item_id in requirements["activity_item_ids"]
                )
            )
            if has_activities
            else has_quizzes
        )
        passed_quiz_ids = {
            item_id
            for item_id, passing_score in requirements["quiz_passing_scores"].items()
            if item_id in completed_item_ids
            and isinstance(quiz_scores.get(item_id), (int, float))
            and not isinstance(quiz_scores.get(item_id), bool)
            and quiz_scores[item_id] >= passing_score
        }
        quiz_passed = bool(passed_quiz_ids) if has_quizzes else has_activities
        progress_item_ids = {
            item.get("item_id")
            for item in objective.get("items", [])
            if item.get("item_id")
        }
        coverage_percent = cls._percentage(
            len(progress_item_ids & completed_item_ids),
            len(progress_item_ids),
        )
        activity_eligible = (
            coverage_percent >= cls.ACTIVITY_ELIGIBILITY_PERCENT
            and not activity_completed
        )
        missing_item_ids = []
        if not activity_completed:
            missing_item_ids.extend(
                item_id
                for item_id in requirements["activity_item_ids"]
                if item_id not in completed_item_ids
            )
        if not quiz_passed:
            missing_item_ids.extend(requirements["quiz_passing_scores"])
        return {
            **requirements,
            "activity_completed": activity_completed,
            "quiz_passed": quiz_passed,
            "coverage_percent": coverage_percent,
            "activity_eligible": activity_eligible,
            "completed": activity_completed and quiz_passed,
            "required_item_ids": sorted(
                set(requirements["activity_item_ids"])
                | set(requirements["quiz_passing_scores"])
            ),
            "missing_required_item_ids": sorted(set(missing_item_ids)),
        }

    def calculate(self, progress_documents):
        """Return objective-based progress for the curriculum."""

        progress_documents = list(progress_documents)
        skills = [] 
        skill_percentages = []

        for chapter in self.structure.get("chapters", []):
            skill_id = chapter["chapter_id"]
            progress = next(
                (
                    document
                    for document in progress_documents
                    if document.get("skill_id") == skill_id
                ),
                {},
            )
            completed_ids = set(progress.get("completed_item_ids", []))
            completed_objective_ids = set(
                progress.get("completed_objective_ids", [])
            )
            quiz_scores = progress.get("quiz_scores", {})
            objectives = []
            objective_percentages = []

            for objective in chapter.get("objectives", []):
                progress_item_ids = self._progress_item_ids(objective)
                state = self.completion_state(
                    objective,
                    completed_ids,
                    quiz_scores,
                )
                is_completed = (
                    state["completed"]
                    or objective["objective_id"] in completed_objective_ids
                )
                if objective["objective_id"] in completed_objective_ids:
                    state = {
                        **state,
                        "completed": True,
                        "missing_required_item_ids": [],
                    }
                completed_count = len(progress_item_ids & completed_ids)
                total_count = len(progress_item_ids)
                if is_completed:
                    objective_progress = 100.0
                else:
                    objective_progress = self._percentage(
                        completed_count,
                        total_count,
                    )

                objective_percentages.append(objective_progress)

                objectives.append({
                    "objective_id": objective["objective_id"],
                    "title": objective["title"],
                    "progress": objective_progress,
                    "completed_items": completed_count,
                    "total_items": total_count,
                    "completed": is_completed,
                    "activity_completed": state["activity_completed"],
                    "quiz_passed": state["quiz_passed"],
                    "required_item_ids": state["required_item_ids"],
                    "missing_required_item_ids": state[
                        "missing_required_item_ids"
                    ],
                })

            objectives_progress = self._average(objective_percentages)
            skill_progress = objectives_progress
            skill_quiz = chapter.get("quiz") or chapter.get("final_quiz")
            final_quiz_summary = None
            skill_completed = (
                all(o["completed"] for o in objectives) if objectives else False
            )
            if isinstance(skill_quiz, dict) and skill_quiz.get("item_id"):
                fq_id = skill_quiz["item_id"]
                fq_passing = self.effective_quiz_passing_score(
                    skill_quiz.get("passing_score")
                )
                fq_score = quiz_scores.get(fq_id)
                fq_passed = (
                    fq_id in completed_ids
                    and isinstance(fq_score, (int, float))
                    and not isinstance(fq_score, bool)
                    and fq_score >= fq_passing
                )
                completable_objectives = [
                    o for o in objectives if o.get("required_item_ids")
                ]
                all_obj_done = (
                    all(o["completed"] for o in completable_objectives)
                    if completable_objectives
                    else (all(o["completed"] for o in objectives) if objectives else False)
                )
                skill_completed = all_obj_done and fq_passed
                quiz_weight = self.SKILL_QUIZ_PROGRESS_WEIGHT
                objectives_weight = (100.0 - quiz_weight) / 100.0
                skill_progress = round(
                    objectives_progress * objectives_weight
                    + (quiz_weight if fq_passed else 0.0),
                    1,
                )
                final_quiz_summary = {
                    "item_id": fq_id,
                    "title": skill_quiz.get("title", "Final Quiz"),
                    "passing_score": fq_passing,
                    "progress_weight": quiz_weight,
                    "unlocked": all_obj_done,
                    "passed": fq_passed,
                    "score": fq_score,
                }

            skill_percentages.append(skill_progress)
            skill_entry = {
                "skill_id": skill_id,
                "title": chapter.get("title", ""),
                "progress": skill_progress,
                "completed": skill_completed,
                "completed_item_ids": sorted(completed_ids),
                "completed_items": sum(
                    objective_progress == 100.0
                    for objective_progress in objective_percentages
                ),
                "total_items": len(objective_percentages),
                "objectives": objectives,
            }
            if final_quiz_summary is not None:
                skill_entry["final_quiz"] = final_quiz_summary
            skills.append(skill_entry)

        return {
            "overall_progress": self._average(skill_percentages),
            "completed_items": sum(
                skill_progress == 100.0
                for skill_progress in skill_percentages
            ),
            "total_learning_items": len(skill_percentages),
            "skills": skills,
        }
