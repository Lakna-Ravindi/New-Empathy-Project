"""AgentRouter: Fast, deterministic intent classification and routing heuristics.

Classifies incoming student messages into actionable intent categories:
- GREETING: Common greeting phrases
- EMOTIONAL_DISTRESS: Expressions of emotional distress, venting, overwhelm
- CURRICULUM_INQUIRY: Inquiries about SEEK empathy skills, concepts, or practices
- PRACTICE_CHECK: Answers to practice checks or quizzes
- REFLECTION: Submissions of personal reflections on activities
- GENERAL_CHAT: Conversational questions or general dialogue
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _preview_message(text: str, limit: int = 80) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:limit]}..."

from agents.prompts.general_empathy_prompts import (
    is_advice_resumed_requested,
    is_clearly_off_topic,
    is_no_advice_requested,
)
from agents.tools.curriculum_tools import get_progress_structure
from learning.pedagogical_controller import (
    EMOTION_KEYWORDS,
    MEANINGFUL_CONCEPTS,
    detect_emotion,
    get_terms,
    match_explicit_objective_title,
    normalize_text,
)

GREETINGS = {
    "hi", "hii", "hiii", "hello", "helloo", "hey", "heyy",
    "hiya", "good morning", "good afternoon", "good evening",
    "hello there", "hi there", "hey there",
}

DISTRESS_INDICATORS = {
    "overwhelmed", "stressed", "stress", "anxious", "anxiety",
    "exhausted", "hopeless", "sad", "upset", "crying", "angry",
    "mad", "frustrated", "lonely", "struggling", "scared",
    "nervous", "worried", "worry", "panic", "burnout", "burnt out",
    "isolated", "alone", "ignored", "drained", "depressed", "hurting",
    "pain", "tired", "down", "terrible", "awful",
}

# Emotion words present in MEANINGFUL_CONCEPTS that describe distress/state rather than SEEK curriculum topics
EMOTION_CONCEPT_WORDS = set().union(*EMOTION_KEYWORDS.values()) | {
    "feeling", "feelings", "calm", "anger", "anxiety", "stress",
}
SEEK_CONCEPTS = MEANINGFUL_CONCEPTS - EMOTION_CONCEPT_WORDS


class StudentIntent(str, Enum):
    GREETING = "greeting"
    EMOTIONAL_DISTRESS = "emotional_distress"
    CURRICULUM_INQUIRY = "curriculum_inquiry"
    PRACTICE_CHECK = "practice_check"
    REFLECTION = "reflection"
    GENERAL_CHAT = "general_chat"


_EIGHT_SKILLS_PATTERNS = (
    r"\b(?:what|which)\s+are\s+(?:the\s+)?(?:8|eight)(?:\s+seek)?\s+skills?\b",
    r"\b(?:list|show|tell\s+me|name|give\s+me)\s+(?:the\s+)?(?:all\s+)?(?:8|eight)(?:\s+seek)?\s+skills?\b",
    r"\b(?:what|which)\s+(?:are\s+)?(?:all\s+)?(?:the\s+)?seek\s+skills?\b",
    r"\b(?:list|show|name)\s+(?:all\s+)?(?:the\s+)?seek\s+skills?\b",
    r"\b(?:8|eight)\s+skills?\s+(?:of|in)\s+seek\b",
)

_LEARNING_FOLLOWUP_PATTERNS = (
    r"\bexplain\s+(?:this|that|it)\s+(?:in\s+)?simple(?:r)?\s+words\b",
    r"\bexplain\s+(?:this|that|it)\s+simply\b",
    r"\bcan\s+you\s+simplify\s+(?:this|that|it)\b",
    r"\bsimplify\s+(?:this|that|it)\b",
    r"\bin\s+simple(?:r)?\s+words\b",
    r"\bmake\s+(?:this|that|it)\s+simpler\b",
    r"\bgive\s+(?:me\s+)?(?:an|another)\s+example\b",
    r"\bcan\s+you\s+give\s+(?:me\s+)?(?:an|another)\s+example\b",
    r"\btell\s+me\s+more(?:\s+about\s+(?:this|that|it))?\b",
    r"\bmore\s+details?\b",
    r"\belaborate(?:\s+on\s+(?:this|that|it))?\b",
    r"\bbreak\s+(?:this|that|it)\s+down\b",
    r"\bwhat\s+does\s+(?:this|that)\s+mean\b",
    r"\bwhat\s+do\s+you\s+mean\b",
    r"\bexplain\s+(?:this|that|it)\s+again\b",
    r"\b(?:i\s+)?(?:do\s+not|don\s*'?t|dont)\s+(?:understand|get\s+(?:it|this|that))\b",
    r"\b(?:i\s*'?m|i\s+am|feeling)\s+confused\b",
    r"\bnot\s+clear\b",
    r"\b(?:doesn\s*'?t|doesnt|does\s+not)\s+make\s+sense\b",
    r"\bexplain\s+(?:this|that|it)?\s*differently\b",
    r"\b(?:can\s+you\s+)?clarify\b",
    r"\bnot\s+sure\s+(?:what|how|why)\b",
)

_NEXT_OBJECTIVE_PATTERNS = (
    r"\b(?:move|go|proceed|advance|continue)\s+(?:on\s+)?to\s+(?:the\s+)?next\s+objective\b",
    r"\bnext\s+objective\b",
    r"\bwhat\s+(?:should|can)\s+i\s+learn\s+next\b",
    r"\bwhat\s+is\s+(?:the\s+)?next\s+objective\b",
    r"\bwhats\s+(?:the\s+)?next\s+objective\b",
)

_RESUME_LEARNING_PATTERNS = (
    r"\b(?:ready\s+to\s+)?continue\s+learning\b",
    r"\bback\s+to\s+(?:learning|what\s+we\s+were\s+learning|the\s+lesson)\b",
    r"\bresume\s+(?:learning|our\s+lesson|the\s+objective)\b",
    r"\blet\s*'?s\s+continue\b",
)


def is_eight_skills_query(text: str) -> bool:
    """Return True when the user explicitly asks for the list of 8 SEEK skills."""
    cleaned = normalize_text(text or "")
    return any(re.search(pattern, cleaned) for pattern in _EIGHT_SKILLS_PATTERNS)


def is_next_objective_query(text: str) -> bool:
    """Return True when the user explicitly asks to move to the next learning objective."""
    cleaned = normalize_text(text or "")
    return any(re.search(pattern, cleaned) for pattern in _NEXT_OBJECTIVE_PATTERNS)


def is_resume_learning_query(text: str) -> bool:
    """Return True when the user asks to resume or continue their previous learning."""
    cleaned = normalize_text(text or "")
    return any(re.search(pattern, cleaned) for pattern in _RESUME_LEARNING_PATTERNS)


def is_learning_followup_query(text: str, state: Optional[Any] = None) -> bool:
    """Return True for follow-up requests when an active learning context exists."""
    if state is None:
        return False
    has_active_learning = bool(
        getattr(state, "current_skill_id", None)
        and getattr(state, "current_objective_id", None)
    )
    if not has_active_learning:
        return False
    stage = getattr(state, "current_learning_stage", None)
    stage_val = stage.value if hasattr(stage, "value") else str(stage)
    mode = getattr(state, "interaction_mode", None)
    if mode not in {"seek_learning", "mixed"} and stage_val not in {"tutoring", "learning_planning", "assessment"}:
        return False
    cleaned = normalize_text(text or "")
    return any(re.search(pattern, cleaned) for pattern in _LEARNING_FOLLOWUP_PATTERNS)


class AgentRouter:
    """Classifies student utterances to guide multi-agent orchestration."""

    @staticmethod
    def is_greeting(text: str) -> bool:
        """Determines if the text is a standalone greeting or conversational introduction."""
        normalized = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
        normalized = " ".join(normalized.split())
        if normalized in GREETINGS:
            return True
        greeting_prefixes = ("hi", "hello", "hey", "good morning", "good afternoon", "good evening")
        if any(normalized.startswith(f"{prefix} ") for prefix in greeting_prefixes):
            if any(phrase in normalized for phrase in ("how can you help", "what can you do", "who are you", "what do you do", "help me")):
                return True
        return False

    @staticmethod
    def classify_intent(
        message: str,
        state: Optional[Any] = None,
        trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Classifies student utterance into intent, emotion, and target agent route."""
        text = (message or "").strip()
        cleaned = normalize_text(text)

        def _finalize(result: Dict[str, Any]) -> Dict[str, Any]:
            route = result.get("route_target")
            if route == "greeting":
                category = "greeting"
            elif route == "emotional_support_agent":
                category = "general_empathy"
            else:
                category = "seek_learning"
            logger.debug(
                "[CHATBOT_TRACE] ROUTER_RESULT trace_id=%s message=%r intent=%s route_target=%s category=%s detected_emotion=%s confidence=%s has_seek_concept=%s",
                trace_id or "-",
                _preview_message(text),
                result.get("intent"),
                route,
                category,
                result.get("detected_emotion"),
                result.get("confidence"),
                result.get("has_seek_concept"),
            )
            return result

        # 1. Check for greeting
        if AgentRouter.is_greeting(text):
            return _finalize({
                "intent": StudentIntent.GREETING.value,
                "detected_emotion": "calm",
                "route_target": "greeting",
                "confidence": 1.0,
            })

        # 1.5 Check for explicit eight-skills curriculum overview query
        if is_eight_skills_query(text):
            return _finalize({
                "intent": StudentIntent.CURRICULUM_INQUIRY.value,
                "detected_emotion": "calm",
                "route_target": "tutor_agent",
                "has_seek_concept": True,
                "is_eight_skills_query": True,
                "confidence": 0.99,
            })

        # 2. Extract emotion and meaningful terms
        detected_emotion = detect_emotion(text)
        terms = get_terms(text)
        has_seek_concept = any(term in SEEK_CONCEPTS for term in terms)
        is_learning_followup = is_learning_followup_query(text, state)
        is_next_objective = is_next_objective_query(text)
        is_resume_learning = is_resume_learning_query(text) and bool(
            state is not None and getattr(state, "current_skill_id", None)
        )

        # Check for emotional distress and personal venting indicators
        words = set(cleaned.split())
        explicit_no_advice = is_no_advice_requested(text) or any(
            phrase in cleaned
            for phrase in (
                "no advice", "don't give me advice", "dont give me advice",
                "don't give me any advice", "dont give me any advice",
                "just listen", "someone to listen", "need to vent", "just want to vent",
            )
        )
        advice_resumed = is_advice_resumed_requested(text)
        persisted_no_advice = bool(getattr(state, "no_advice_requested", False)) and not advice_resumed
        has_no_advice = explicit_no_advice or persisted_no_advice
        has_distress = (
            has_no_advice
            or any(word in DISTRESS_INDICATORS for word in words)
            or detected_emotion in {"anxious", "sad", "angry"}
            or any(
                phrase in cleaned
                for phrase in (
                    "feel like", "struggling with", "crying", "upset with",
                    "hurt by", "argument with", "conflict with", "ignored me",
                    "don't know what to do", "dont know what to do",
                    "nobody understands", "no one understands",
                    "hate myself", "not good enough", "exhausted from",
                    "don't listen", "dont listen", "doesn't listen", "doesnt listen",
                    "not listening", "nobody listens", "no one listens",
                    "feel lonely", "feeling lonely", "so lonely",
                    "difficult day", "hard day", "bad day", "rough day", "tough day", "awful day",
                    "feeling stressed", "feel stressed", "stressed out",
                    "feeling down", "feel down", "feeling low", "feel low",
                    "nobody cares", "no one cares", "having a hard time",
                )
            )
        )

        # Check for explicit curriculum asking phrases ("what is", "how do I practice", "tell me about")
        off_topic_query = is_clearly_off_topic(
            text,
            history=getattr(state, "conversation_history", None) if state is not None else None,
        )
        curriculum_query = (
            not off_topic_query
            and (
                has_seek_concept
                or is_learning_followup
                or is_next_objective
                or is_resume_learning
                or any(
                    cleaned.startswith(verb_prefix)
                    for verb_prefix in (
                        "identify ", "define ", "describe ", "distinguish ",
                        "recognize ", "apply ", "demonstrate ", "compare ",
                    )
                )
                or any(
                    phrase in cleaned
                    for phrase in (
                        "what is", "what does", "how do i", "how can i", "how to",
                        "explain", "teach me", "tell me about", "learn about",
                        "resilient zone", "body literacy", "somatic", "grounding",
                        "tracking", "mindfulness", "compassion", "empathy",
                        "activity", "video", "lesson", "objective", "curriculum",
                    )
                )
            )
        )

        # Explicit approved objective title match (e.g. "Identify the different thinking traps...")
        pending_pc_meta = (getattr(state, "metadata", None) or {}).get("pending_practice_check") if state is not None else None
        pending_pc_options = pending_pc_meta.get("options") if isinstance(pending_pc_meta, dict) else None
        matches_pending_option = isinstance(pending_pc_options, list) and any(
            isinstance(opt, str) and opt.strip().lower() == cleaned
            for opt in pending_pc_options
        )
        if not has_no_advice and not has_distress and not matches_pending_option:
            try:
                if match_explicit_objective_title(text, get_progress_structure()) is not None:
                    return _finalize({
                        "intent": StudentIntent.CURRICULUM_INQUIRY.value,
                        "detected_emotion": detected_emotion,
                        "route_target": "tutor_agent",
                        "has_seek_concept": True,
                        "confidence": 0.99,
                    })
            except Exception as obj_match_err:
                logger.debug("Router explicit objective match skipped: %s", obj_match_err)

        # Semantic curriculum check (covers SEEK topics not in legacy keyword lists, e.g. in-group bias, sympathetic joy)
        if not has_no_advice and curriculum_query and not has_seek_concept:
            try:
                from learning.semantic_intent import identify_seek_intent
                sem_intent = identify_seek_intent(text, use_gemini=False)
                if sem_intent.get("status") == "learning_path_selected":
                    if sem_intent.get("intent_type") in {"seek_learning", "mixed_support_and_learning"} and float(sem_intent.get("confidence") or 0.0) >= 0.58:
                        has_seek_concept = True
                        curriculum_query = True
            except Exception as sem_err:
                logger.debug("Router semantic intent check skipped: %s", sem_err)

        # Explicit reflection submission check
        is_explicit_reflection = any(
            cleaned.startswith(prefix)
            for prefix in ("reflection ", "my reflection ", "reflecting on ")
        ) or text.lower().startswith(("reflection:", "my reflection:"))

        is_explicit_answer = any(
            cleaned.startswith(prefix)
            for prefix in ("answer ", "my answer is ", "my answer ")
        ) or text.lower().startswith(("answer:", "my answer:"))

        # Context-aware state evaluation
        if state is not None:
            stage = getattr(state, "current_learning_stage", None)
            stage_val = stage.value if hasattr(stage, "value") else str(stage)
            state_meta = getattr(state, "metadata", None) or {}
            has_pending_practice = bool(state_meta.get("pending_practice_check"))
            has_pending_reflection = bool(state_meta.get("pending_reflection"))

            # If student is in emotional support and asks to learn or manage
            if stage_val == "emotional_support" and any(
                cue in cleaned
                for cue in (
                    "ready to learn", "can you teach me", "teach me", "what should i do",
                    "how can i manage", "how to practice", "can we learn", "i want to learn",
                    "tell me about",
                )
            ):
                curriculum_query = True
                if not any(w in words for w in {"crying", "hopeless", "panic"}):
                    has_distress = False

            elif is_explicit_reflection or (
                has_pending_reflection
                and not has_distress
                and not curriculum_query
                and not is_explicit_answer
                and not text.strip().endswith("?")
                and cleaned not in {"true", "false", "yes", "no", "a", "b", "c", "d"}
            ):
                return _finalize({
                    "intent": StudentIntent.REFLECTION.value,
                    "detected_emotion": detected_emotion,
                    "route_target": "assessment_agent",
                    "has_seek_concept": True,
                    "confidence": 0.94,
                })

            # If student is in tutoring/assessment and answers a quick check (short choice or semantic answer)
            elif (
                stage_val in {"tutoring", "assessment"}
                or (
                    has_pending_practice
                    and (
                        cleaned in {"true", "false", "yes", "no", "a", "b", "c", "d"}
                        or matches_pending_option
                    )
                )
            ) and not is_learning_followup and not is_next_objective and not is_resume_learning and (
                cleaned in {"true", "false", "yes", "no", "a", "b", "c", "d"}
                or matches_pending_option
                or is_explicit_answer
                or (
                    has_pending_practice
                    and not curriculum_query
                    and not has_distress
                    and not text.strip().endswith("?")
                    and not any(
                        cleaned.startswith(q_prefix)
                        for q_prefix in (
                            "what is", "what are", "what does", "how do", "how can",
                            "how to", "explain", "teach me", "tell me about", "learn about",
                            "can you", "could you", "why ", "which ",
                            "identify ", "define ", "describe ", "distinguish ",
                            "recognize ", "apply ", "demonstrate ", "compare ",
                        )
                    )
                )
            ):
                return _finalize({
                    "intent": StudentIntent.PRACTICE_CHECK.value,
                    "detected_emotion": detected_emotion,
                    "route_target": "assessment_agent",
                    "has_seek_concept": True,
                    "confidence": 0.98 if cleaned in {"true", "false", "yes", "no", "a", "b", "c", "d"} else 0.9,
                })

        if is_explicit_reflection:
            return _finalize({
                "intent": StudentIntent.REFLECTION.value,
                "detected_emotion": detected_emotion,
                "route_target": "assessment_agent",
                "has_seek_concept": True,
                "confidence": 0.9,
            })

        if is_explicit_answer:
            return _finalize({
                "intent": StudentIntent.PRACTICE_CHECK.value,
                "detected_emotion": detected_emotion,
                "route_target": "assessment_agent",
                "has_seek_concept": True,
                "confidence": 0.9,
            })

        # 3. Routing heuristic
        if explicit_no_advice:
            return _finalize({
                "intent": StudentIntent.EMOTIONAL_DISTRESS.value,
                "detected_emotion": detected_emotion,
                "route_target": "emotional_support_agent",
                "has_seek_concept": has_seek_concept,
                "confidence": 0.95,
            })
        elif has_distress and curriculum_query:
            # Dual intent: distress + learning readiness -> support intro with tutorial
            return _finalize({
                "intent": StudentIntent.EMOTIONAL_DISTRESS.value,
                "detected_emotion": detected_emotion,
                "route_target": "support_then_tutor",
                "has_seek_concept": has_seek_concept,
                "confidence": 0.85,
            })
        elif has_distress or (persisted_no_advice and not curriculum_query):
            return _finalize({
                "intent": StudentIntent.EMOTIONAL_DISTRESS.value,
                "detected_emotion": detected_emotion,
                "route_target": "emotional_support_agent",
                "has_seek_concept": has_seek_concept,
                "confidence": 0.9,
            })
        elif curriculum_query:
            return _finalize({
                "intent": StudentIntent.CURRICULUM_INQUIRY.value,
                "detected_emotion": detected_emotion,
                "route_target": "tutor_agent",
                "has_seek_concept": has_seek_concept or is_learning_followup,
                "is_learning_followup": is_learning_followup,
                "confidence": 0.95,
            })
        else:
            return _finalize({
                "intent": StudentIntent.GENERAL_CHAT.value,
                "detected_emotion": detected_emotion,
                "route_target": "emotional_support_agent",
                "has_seek_concept": False,
                "confidence": 0.75,
            })
