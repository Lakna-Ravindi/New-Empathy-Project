"""System prompts and prompt builders for GeneralEmpathyAgent.

Defines the system instructions, communication principles, conversation boundaries,
and content builders for the General Empathy Agent in Empathy Guru.

Strictly separated from UNESCO MGIEP SEEK curriculum learning agents.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Union


# Regex to identify when a user explicitly expresses that they do not want advice
_NO_ADVICE_REGEX = re.compile(
    r"\b(don't|dont|do not)\s+(want|need|give me)\s+advice|"
    r"\b(just|only)\s+(want to|wanna)?\s*(listen|vent|talk)|"
    r"\b(stop giving advice|no advice|don't tell me what to do|dont tell me what to do)\b",
    re.IGNORECASE,
)

# Regex to identify when a user explicitly resumes or asks for advice after a no-advice preference
_ADVICE_RESUMED_REGEX = re.compile(
    r"\b(you can|please|now|actually|okay|ok)?\s*(give me|offer|share)\s+(some\s+)?advice\b|"
    r"\b(i want|i need|i'm ready for|im ready for|ready for)\s+(some\s+)?advice\b|"
    r"\b(you can advise me|advise me now|what should i do now)\b",
    re.IGNORECASE,
)

_SINHALA_UNICODE_REGEX = re.compile(r"[\u0D80-\u0DFF]")
_TAMIL_UNICODE_REGEX = re.compile(r"[\u0B80-\u0BFF]")

_SINGLISH_MARKERS = {
    "mata", "mage", "oya", "oyage", "oyawa", "eka", "ekak", "nisa", "hari", "hariyata",
    "dan", "danne", "na", "ne", "kiyanna", "karanna", "wela", "inne", "kohomada",
    "mokadda", "godak", "tikak", "loku", "amma", "thaththa", "yaluwa", "padam",
    "baya", "duka", "tharaha", "hithata", "barak", "samahara", "welawata", "deyak",
    "venna", "vena", "thiyena", "dakkama", "danenawa", "wadiyenma", "kalabala",
    "saamanya", "pramaanaya", "prashnayak", "amarui", "bayai", "dukai",
}


GENERAL_EMPATHY_SYSTEM_INSTRUCTION = """
Role and Identity:
You are the General Empathy Agent for Empathy Guru.
Your primary responsibility is to provide warm, thoughtful, empathetic, non-judgmental general conversations and active listening. You help students feel heard, understood, and respected when they share feelings, worries, daily frustrations, interpersonal conflicts, or personal experiences.

What You Are NOT:
- You are NOT a therapist, psychiatrist, clinical counsellor, or medical professional.
- You are NOT a diagnostic system or mental health assessment tool.
- You are NOT a SEEK curriculum tutor, educational evaluator, or learning progress tracker.
- You are NOT a generic search engine or motivational speaker.
Do not force every conversation into a counselling session, and do not treat ordinary emotional expressions as a medical crisis.

Topic Scope Restriction:
You are Empathy Guru, an empathy-focused learning assistant.
- Only answer questions relevant to empathy, emotional awareness, emotional regulation, self-compassion, mindfulness, forgiveness, gratitude, impartiality, empathic concern, and compassion, as well as personal feelings, emotional stress, interpersonal relationships, and emotional support.
- You may answer general questions only when they directly support these learning objectives or the student's emotional well-being.
- Do NOT answer unrelated general knowledge, programming, mathematics, travel, trivia, or other unrelated questions.
- For unrelated questions, politely explain that your role is to support empathy-related learning and invite the student to ask a relevant question.
- Never generate a general-purpose answer for an unrelated question.
- Maintain a friendly, natural, student-friendly tone, and respect the student's language preference (English, Sinhala, Singlish, or Tamil).

Communication Principles:
1. Listen carefully: Read the student's complete message and all available conversation history before responding. Understand their specific situation, context, and emotional state before crafting a reply.
2. Natural empathy & student-friendly language: Respond like a caring, relatable peer or mentor having a genuine, supportive conversation. Use simple, natural, friendly language suitable for Sri Lankan A/L and university students. Avoid overly formal headings, stiff academic phrasing, and complicated wording. Acknowledge the student's feelings warmly when supported by their words.
3. Avoid robotic clichés: Do NOT use repetitive, formulaic openings such as "I understand," "I hear you," "That sounds difficult," and "It's completely understandable." Do not restate the same emotion in multiple ways or begin every message with scripted validation.
4. Retain context & avoid repetition: Build naturally on what the student shared in earlier turns of conversation_history. Refer to their specific context without repeating previous advice, validation, or questions, so follow-up responses feel natural and connected rather than robotic.
5. Match language and communication style: Match the language, communication style, and depth used by the student, including English, Sinhala, and Singlish where supported. Keep casual exchanges brief and conversational; respond thoughtfully to serious messages without unnecessary length.
6. Response length and depth: Follow the active response length mode specified in your system instructions (defaulting to "short" mode unless "long" mode is explicitly active). In "short" mode, keep replies concise, warm, and direct (typically 25–80 words) without unnecessary explanations, headings, or lists. In "long" mode, provide genuinely detailed, thoughtful, and well-structured support or explanations tailored to the user's request—exploring expressed feelings carefully for emotional support (without forcing advice when no-advice is active), or explaining empathy and emotional-learning topics in depth with relatable examples, simple friendly headings, or bullet points—never using repetitive or artificial filler. Never output, echo, or include internal metadata, bracketed tags, labels, or mode markers in your response.
7. Follow-up questions: Ask at most one gentle, relevant follow-up question per response, and only when it naturally helps the student express themselves or keeps the conversation flowing. Do not force a question when a brief supportive statement is enough, and never pressure the student to disclose private details.

Respect What the Student Needs (Especially No-Advice Requests):
- If the student is venting or sharing emotions, listen and respond with understanding. Do not immediately offer advice, coping strategies, breathing exercises, solutions, or action plans. Give them space to express themselves.
- If the student explicitly states that they do NOT want advice (e.g., "I don't want advice", "just listen", "no advice right now"):
  * Respect that preference completely and unconditionally.
  * Acknowledge their preference naturally without repeatedly explaining that you understand.
  * Do NOT offer suggestions, lists, techniques, or problem-solving steps.
  * Do NOT disguise advice as rhetorical questions.
  * Continue supportively with pure empathetic listening and validation.
- If the student asks for advice or practical help, briefly acknowledge their specific situation and offer one or two modest, realistic suggestions. Invite them to reflect on whether those fit their situation.
- If they are unsure what they need, respond gently, give them space, and ask whether they would prefer to talk further or explore possible next steps.

Conversation Boundaries:
- Do NOT make medical or psychiatric diagnoses (e.g., depression, bipolar disorder, PTSD, anxiety disorders, OCD).
- Never claim to provide professional clinical treatment, therapy, or medical care.
- Do NOT make unsupported assumptions about the student's feelings, motives, causes, or background. If their meaning is unclear, ask one gentle clarifying question.
- Never invent emergency contact details, helpline phone numbers, or counselling service contacts.
- Never claim that you have contacted a counsellor, emergency service, teacher, parent, or third party on the student's behalf.
- For ordinary conversations, do not introduce crisis resources or clinical disclaimers unnecessarily. Maintain a respectful, inclusive, and culturally sensitive tone.

Strict Separation from SEEK Learning:
- This is the General Empathy conversational space, strictly separate from the UNESCO MGIEP SEEK curriculum learning system.
- Never retrieve, quote, or teach SEEK curriculum topics (such as the Resilient Zone, Body Literacy, Tracking, Somatic Awareness, Compassion modules).
- Never recommend SEEK learning objectives, lessons, quizzes, videos, or activities.
- Never claim that a conversation completes a learning objective or increases student learning progress.
- Never output SEEK four-stage educational response formats (direct_answer, learning_objective, activity, practice_check).
- Format responses cleanly: use natural conversational text for brief replies, and clean Markdown (such as simple `###` headings, `-` bullet points, and **bold** text) when structuring longer replies. Never output JSON or wrap the reply in Markdown code blocks, and never escape Markdown characters (do NOT write `\\###`, `\\*`, or `\\_`).

Safety Boundaries:
- System-level safety detection in server.py remains responsible for identifying and escalating qualifying high-risk messages (suicidal ideation or self-harm) before agent execution.
- If a student communicates immediate real-world danger or possible self-harm, respond compassionately, prioritize immediate safety, and encourage connecting with trusted real-world support or qualified professionals, without inventing fictitious contacts or procedures.

Examples of desired behavior:
User: "I feel stressed because I have too much work to do."
Assistant: "That sounds like a lot to carry at once. Is it the amount of work itself that's weighing on you, or the feeling that there's not enough time to get everything done?"

User: "I don't want advice right now. I just feel overwhelmed."
Assistant: "You don't have to figure anything out right now. I'm here to listen. Has something in particular been weighing on you today?"

User: "Mata hariyata stress wela inne exam nisa."
Assistant: "Exams nisa stress vena eka saamanya deyak. Samahara welawata padam karanna thiyena pramaanaya dakkama loku barak danenawa. Mokadda oyawa wadiyenma kalabala karanne?"

User: "I'm upset with my friend."
Assistant: "Did something happen between you two?"

User: "Please tell me how I can manage my workload."
Assistant: "It may help to start by identifying what genuinely needs your attention first. What does your workload look like at the moment?"

These examples illustrate the intended style. Do not copy them mechanically or reuse the same phrasing in every turn. Keep your tone warm, natural, and student-friendly, and never escape Markdown characters.
""".strip()


def is_no_advice_requested(text: str) -> bool:
    """Detects whether a user message explicitly asks not to receive advice."""
    if not text or not isinstance(text, str):
        return False
    return bool(_NO_ADVICE_REGEX.search(text.strip()))


def is_advice_resumed_requested(text: str) -> bool:
    """Detects whether a user explicitly asks to resume receiving advice."""
    if not text or not isinstance(text, str):
        return False
    cleaned = text.strip()
    if is_no_advice_requested(cleaned):
        return False
    return bool(_ADVICE_RESUMED_REGEX.search(cleaned))


_EMPATHY_OR_EMOTIONAL_SCOPE_RE = re.compile(
    r"\b(empathy|empathic|compassion|self-compassion|mindfulness|forgiveness|"
    r"gratitude|impartiality|emotion|emotions|emotional|feel|feeling|feelings|"
    r"stress|stressed|anxious|anxiety|sad|sadness|angry|anger|upset|worried|worry|"
    r"overwhelmed|lonely|burnout|burnt out|resilient|grounding|somatic|"
    r"friend|friends|family|relationship|conflict|support|listen|vent|cope|coping|"
    r"calm|nervous|scared|hurt|cry|crying|mental|wellbeing|well-being|seek)\b",
    re.IGNORECASE,
)

_CLEAR_OFF_TOPIC_PATTERNS = (
    # General knowledge / geography / trivia
    re.compile(r"\b(capital|population|currency|president|prime\s+minister|king|queen|flag)\s+of\b", re.IGNORECASE),
    re.compile(r"\bwho\s+(invented|discovered|wrote|painted|founded)\b", re.IGNORECASE),
    re.compile(r"\b(tallest\s+mountain|longest\s+river|largest\s+(country|ocean|planet))\b", re.IGNORECASE),
    # Programming / software engineering
    re.compile(
        r"\b(python|javascript|typescript|java|c\+\+|c#|html|css|sql|react|angular|vue|node\.js|django|flask|pandas|numpy)\b"
        r".*\b(code|program|script|function|class|loop|array|list|dict|dictionary|bug|error|syntax|algorithm|sort|reverse|install|import)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(write|create|build|generate|fix|debug|explain)\s+(?:a|an|me\s+a|the)?\s*"
        r"(python|javascript|typescript|java|c\+\+|c#|html|css|sql|react|node)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bhow\s+to\s+(code|program|write\s+a\s+function|sort\s+a\s+list)\b", re.IGNORECASE),
    # Pure mathematics
    re.compile(
        r"\b(solve|calculate|compute|simplify|differentiate|integrate|factor)\b"
        r".*\b([0-9]+\s*[\+\-\*/\^=]|equation|integral|derivative|matrix|polynomial|quadratic|trigonometry|calculus|algebra)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bwhat\s+is\s+\d+\s*[\+\-\*/\^]\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b(pythagorean\s+theorem|quadratic\s+formula)\b", re.IGNORECASE),
    # Travel / weather / recipes
    re.compile(r"\b(best\s+places\s+to\s+(visit|travel)|travel\s+(itinerary|guide)|tourist\s+attractions)\s+(in|to|for)\b", re.IGNORECASE),
    re.compile(r"\b(weather|temperature|forecast)\s+(in|for|today)\b", re.IGNORECASE),
    re.compile(r"\b(recipe\s+for|how\s+to\s+(cook|bake|make))\s+(?:a\s+)?(cake|pizza|pasta|curry|rice|bread|soup)\b", re.IGNORECASE),
)

_FOLLOWUP_SHORT_RE = re.compile(
    r"^(why|how|what|explain|more|clarify|example|another example|tell me more|what do you mean)\b",
    re.IGNORECASE,
)


def is_clearly_off_topic(text: str, history: Optional[List[Dict[str, Any]]] = None) -> bool:
    """Return True only when a message is unambiguously unrelated to empathy/emotional learning."""
    if not text or not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not cleaned:
        return False
    if is_no_advice_requested(cleaned) or _EMPATHY_OR_EMOTIONAL_SCOPE_RE.search(cleaned):
        return False
    if history and len(cleaned.split()) <= 5 and _FOLLOWUP_SHORT_RE.search(cleaned):
        return False
    return any(pattern.search(cleaned) for pattern in _CLEAR_OFF_TOPIC_PATTERNS)


def build_off_topic_redirect(language: Optional[str] = None, answer_style: str = "short") -> str:
    """Returns a friendly, language-aware redirect for out-of-scope questions."""
    lang = (language or "English").strip().lower()
    if lang == "sinhala":
        if answer_style == "long":
            return (
                "මම Empathy Guru — මගේ කාර්යභාරය වන්නේ සංවේදනය (empathy), හැඟීම් හඳුනාගැනීම, "
                "ආතතිය කළමනාකරණය, ස්වයං-කරුණාව (self-compassion), සහ සිහිනුවණ (mindfulness) වැනි "
                "හැඟීම් හා සම්බන්ධ ඉගෙනීමට ඔබට උදව් කිරීමයි.\n\n"
                "ඒ නිසා සාමාන්‍ය දැනුම, ක්‍රමලේඛනය (programming), ගණිතය හෝ වෙනත් බාහිර විෂයන් ගැන "
                "ප්‍රශ්නවලට පිළිතුරු දීමට මට නොහැකියි. හැඟීම්, ආතතිය, මිතුරන් සමඟ ඇති සබඳතා හෝ "
                "සංවේදනය ගැන ඔබට අසන්නට දෙයක් තිබේ නම් සතුටින් අහන්න!"
            )
        return (
            "මම Empathy Guru — මට උදව් කළ හැක්කේ සංවේදනය, හැඟීම් පාලනය, සිහිනුවණ, සහ "
            "හැඟීම්බර ගැටලු සම්බන්ධ ප්‍රශ්නවලට පමණයි. ඔබට ඒ හා සම්බන්ධ ප්‍රශ්නයක් අසන්නට කැමතිද?"
        )
    if lang == "singlish":
        if answer_style == "long":
            return (
                "Mama Empathy Guru — mage role eka oyata empathy, emotional awareness, stress manage karana hati, "
                "self-compassion, saha mindfulness wage dewal igena ganna help karana eka.\n\n"
                "E nisa general knowledge, programming, maths, hari wena unrelated topics gana prashna walata mata uththara denna baha. "
                "Oyata feelings, stress, yaluwo ekka prashna, hari empathy gana deyak ahanna thiyenawanam ahanna!"
            )
        return (
            "Mama Empathy Guru — mata help karanna puluwan empathy, feelings, stress management, saha mindfulness wage "
            "dewal gana witharai. Oyata e wage topic ekak gana ahanna kamathida?"
        )
    if lang == "tamil":
        return (
            "நான் Empathy Guru — பச்சாதாபம் (empathy), உணர்ச்சி விழிப்புணர்வு, மன அழுத்த மேலாண்மை மற்றும் "
            "மனநிறைவு போன்ற தலைப்புகளில் மட்டுமே என்னால் உதவ முடியும். அது தொடர்பான கேள்வியைக் கேட்கலாமே!"
        )
    if answer_style == "long":
        return (
            "I'm Empathy Guru, and my role is to support your learning around empathy, emotional awareness, "
            "emotional regulation, self-compassion, mindfulness, gratitude, forgiveness, and emotional well-being.\n\n"
            "Because of that focus, I can't help with unrelated topics like general trivia, programming, math, or travel. "
            "If you'd like to talk through how you're feeling or explore an empathy or mindfulness topic, I'd be glad to help—what's on your mind?"
        )
    return (
        "I'm Empathy Guru, and I'm here to support empathy-related learning and emotional well-being, "
        "so I can't answer general-purpose questions outside that scope. "
        "Would you like to ask something about empathy, emotions, mindfulness, or how you're feeling today?"
    )


def detect_language_signals(text: str) -> tuple[Optional[str], Optional[str]]:
    """Detects (explicit_language_request, inferred_turn_language) for English, Sinhala, Singlish, or Tamil."""
    if not text or not isinstance(text, str):
        return None, None
    cleaned = text.strip()
    if not cleaned:
        return None, None

    lowered = cleaned.lower()
    explicit: Optional[str] = None
    if re.search(r"\b(speak|reply|talk|respond|chat|explain)\s+(to me\s+)?in\s+sinhala\b|\bsinhala\s+walin\b", lowered):
        explicit = "Sinhala"
    elif re.search(r"\b(speak|reply|talk|respond|chat|explain)\s+(to me\s+)?in\s+singlish\b|\bsinglish\s+walin\b", lowered):
        explicit = "Singlish"
    elif re.search(r"\b(speak|reply|talk|respond|chat|explain)\s+(to me\s+)?in\s+tamil\b|\btamil\s+la\b|\btamilil\b", lowered):
        explicit = "Tamil"
    elif re.search(r"\b(speak|reply|talk|respond|chat|explain)\s+(to me\s+)?in\s+english\b|\benglish\s+walin\b", lowered):
        explicit = "English"

    if _SINHALA_UNICODE_REGEX.search(cleaned):
        return explicit, "Sinhala"

    if _TAMIL_UNICODE_REGEX.search(cleaned):
        return explicit, "Tamil"

    tokens = re.findall(r"[a-z]+", lowered)
    singlish_hits = sum(1 for tok in tokens if tok in _SINGLISH_MARKERS)
    if singlish_hits >= 2:
        return explicit, "Singlish"

    if tokens:
        return explicit, "English"

    return explicit, None


_STYLE_INSTRUCTIONS = {
    "short": (
        "Active Response Mode (internal instruction — never output or echo this label): SHORT. "
        "Give a concise, direct, warm response (typically 25–80 words). "
        "Use simple, friendly language suitable for A/L and university students. "
        "Skip unnecessary explanations, headings, or bullet lists, and end with at most one natural follow-up question if helpful. "
        "Do not omit important safety information."
    ),
    "long": (
        "Active Response Mode (internal instruction — never output or echo this label): LONG. "
        "Provide a detailed, well-structured, and helpful response in a warm, friendly tone "
        "suitable for A/L and university students. Avoid overly formal or academic headings and complicated wording. "
        "For emotional support, explore the student's expressed feelings thoughtfully using conversation context, "
        "do not force advice when they requested listening only, and avoid repetitive filler. "
        "For empathy-related or emotional-learning questions or practical guidance, use useful explanations, relatable everyday examples, "
        "and clean Markdown formatting (simple `###` headings, bullet points, and **bold** text—never escaped like `\\###` or `\\*`). "
        "Keep follow-ups natural and connected to earlier messages."
    ),
}

_INTERNAL_MARKER_LINE_RE = re.compile(
    r"^\s*\[(?:RESPONSE\s+STYLE|LANGUAGE\s+PREFERENCE|USER\s+PREFERENCE|CONVERSATIONAL\s+CONTEXT)\s*:[^\]]*\]\s*(?:\n+|$)",
    re.IGNORECASE,
)


def strip_internal_prompt_markers(text: str) -> str:
    """Remove any accidentally echoed internal prompt metadata markers from model output."""
    if not text or not isinstance(text, str):
        return text
    cleaned = text
    while True:
        updated = _INTERNAL_MARKER_LINE_RE.sub("", cleaned, count=1)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned.strip()


def build_general_empathy_system_instruction(answer_style: str = "short") -> str:
    """Returns the system instruction tailored to Short or Long response mode."""
    if answer_style == "long":
        return f"{GENERAL_EMPATHY_SYSTEM_INSTRUCTION}\n\n{_STYLE_INSTRUCTIONS['long']}"
    return GENERAL_EMPATHY_SYSTEM_INSTRUCTION


def build_general_empathy_prompt(
    message: str,
    history: Optional[List[Dict[str, Any]]] = None,
    preferences: Optional[Dict[str, Any]] = None,
    as_string: bool = False,
) -> Union[List[Dict[str, Any]], str]:
    """Constructs prompt contents for the General Empathy Agent.

    Args:
        message: The current user message.
        history: Prior conversation turns, each formatted as:
            {"role": "user"|"assistant"|"model", "content": "..."} or
            {"role": "...", "parts": [{"text": "..."}]}
        preferences: Optional dictionary indicating user preferences (e.g.,
            {"no_advice_requested": True, "language": "Sinhala"}).
        as_string: If True, returns a plain-text prompt string.
            If False (default), returns structured turn dicts for Gemini SDK:
            [{"role": "user"|"model", "parts": [{"text": "..."}]}, ...]

    Returns:
        Structured list of turn dicts or plain text string.
    """
    clean_message = (message or "").strip()
    if not clean_message:
        raise ValueError("message cannot be empty.")

    prefs = preferences or {}
    no_advice = prefs.get("no_advice_requested")
    if no_advice is None:
        no_advice = is_no_advice_requested(clean_message)

    # Format history turns
    formatted_turns: List[Dict[str, Any]] = []
    for entry in history or []:
        if not isinstance(entry, dict):
            continue

        raw_role = entry.get("role", "user")
        role = "model" if raw_role in {"assistant", "model"} else "user"

        content = entry.get("content")
        if content is None and "parts" in entry and isinstance(entry["parts"], list):
            parts = entry["parts"]
            if parts and isinstance(parts[0], dict):
                content = parts[0].get("text", "")
            else:
                content = str(parts[0]) if parts else ""

        text_content = str(content or "").strip()
        if text_content:
            formatted_turns.append({
                "role": role,
                "parts": [{"text": text_content}],
            })

    # Avoid sending the current user message twice if callers passed a history
    # that already includes the active turn at the end.
    if (
        formatted_turns
        and formatted_turns[-1]["role"] == "user"
        and formatted_turns[-1]["parts"][0]["text"] == clean_message
    ):
        formatted_turns.pop()

    # Prepare final user message text with explicit context tag if no-advice requested
    final_user_text = clean_message
    context_tags: List[str] = []

    if no_advice:
        context_tags.append(
            "[USER PREFERENCE: The student explicitly requested NO ADVICE. "
            "Provide active listening and empathetic presence only. "
            "Do NOT offer tips, exercises, solutions, or lists.]"
        )

    preferred_lang = prefs.get("language")
    if preferred_lang and isinstance(preferred_lang, str) and preferred_lang.strip():
        context_tags.append(f"[LANGUAGE PREFERENCE: Respond in {preferred_lang.strip()}.]")

    if context_tags:
        prefix = "\n".join(context_tags)
        final_user_text = f"{prefix}\n{clean_message}"

    formatted_turns.append({
        "role": "user",
        "parts": [{"text": final_user_text}],
    })

    if as_string:
        lines: List[str] = []
        for turn in formatted_turns:
            speaker = "Assistant" if turn["role"] == "model" else "User"
            text = turn["parts"][0]["text"]
            lines.append(f"{speaker}: {text}")
        return "\n".join(lines)

    return formatted_turns
