"""Regression tests for functional Short and Long response modes across Empathy Guru."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("FLASK_ENV", "development")

from agents.definitions.emotional_support_agent import EmotionalSupportAgent, EmotionalSupportInput
from agents.definitions.general_empathy_agent import GeneralEmpathyAgent, GeneralEmpathyInput
from agents.definitions.tutor_agent import TutorAgent, TutorInput
from agents.orchestrator import EmpathyOrchestrator
from agents.prompts.general_empathy_prompts import build_general_empathy_prompt
from agents.prompts.tutor_prompts import build_tutor_prompt
from agents.state import AgentStateManager
from agents.tools.registry import ToolRegistry
from learning.gemini_responder import _fallback_response
from learning.interaction_store import LearningStore
import server


class FakeGeminiResponse:
    def __init__(self, text: str, finish_reason: str = "STOP"):
        self.text = text
        self.candidates = [SimpleNamespace(finish_reason=finish_reason)]


def _make_mock_gemini_client(reply_text: str):
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return FakeGeminiResponse(reply_text)

    client = MagicMock()
    client.models.generate_content.side_effect = generate_content
    return client, calls


def test_1_and_2_short_vs_long_general_empathy_response():
    short_reply = "That sounds like a lot to carry. What feels most urgent right now?"
    long_reply = (
        "Carrying multiple deadlines at once can feel genuinely overwhelming, especially when every task seems "
        "urgent.\n\n"
        "Here are two practical ways to regain clarity:\n"
        "- **Separate urgency from volume**: Write down the top two deliverables due first.\n"
        "- **Protect recovery blocks**: Short 10-minute breaks keep fatigue from compounding.\n\n"
        "Which part of your workload is weighing on you most today?"
    )

    short_client, short_calls = _make_mock_gemini_client(short_reply)
    long_client, long_calls = _make_mock_gemini_client(long_reply)

    agent_short = GeneralEmpathyAgent(client=short_client)
    out_short = agent_short.execute(
        GeneralEmpathyInput(
            student_id="stu-1",
            authenticated_student_id="stu-1",
            current_message="I feel stressed about my workload.",
            answer_style="short",
        )
    )

    agent_long = GeneralEmpathyAgent(client=long_client)
    out_long = agent_long.execute(
        GeneralEmpathyInput(
            student_id="stu-1",
            authenticated_student_id="stu-1",
            current_message="I feel stressed about my workload.",
            answer_style="long",
        )
    )

    assert out_short.response == short_reply
    assert out_long.response == long_reply
    assert len(out_long.response) > len(out_short.response) * 2
    assert short_calls[0]["config"].max_output_tokens == 512
    assert long_calls[0]["config"].max_output_tokens == 2048
    assert "short" in short_calls[0]["config"].system_instruction.lower()
    assert "[RESPONSE STYLE:" not in short_calls[0]["contents"][-1]["parts"][0]["text"]
    assert "Active Response Mode" in long_calls[0]["config"].system_instruction
    assert "LONG" in long_calls[0]["config"].system_instruction
    assert "[RESPONSE STYLE:" not in long_calls[0]["config"].system_instruction
    assert "[RESPONSE STYLE:" not in long_calls[0]["contents"][-1]["parts"][0]["text"]


def test_3_and_4_short_vs_long_seek_explanation_prompt_and_output():
    short_prompt = json.loads(
        build_tutor_prompt(
            student_question="What is the Resilient Zone?",
            selected_skill={"id": "skill_01", "title": "Body Literacy"},
            selected_objective={"id": "obj_01_01", "title": "Understanding the Resilient Zone"},
            selected_activity={"id": "act_01_01", "title": "Zone Check", "type": "reflection", "interaction_type": "reflection"},
            relevant_chunks=[{"content": "The Resilient Zone is a state of balance where we can handle stress."}],
            answer_style="short",
        )
    )
    long_prompt = json.loads(
        build_tutor_prompt(
            student_question="What is the Resilient Zone?",
            selected_skill={"id": "skill_01", "title": "Body Literacy"},
            selected_objective={"id": "obj_01_01", "title": "Understanding the Resilient Zone"},
            selected_activity={"id": "act_01_01", "title": "Zone Check", "type": "reflection", "interaction_type": "reflection"},
            relevant_chunks=[{"content": "The Resilient Zone is a state of balance where we can handle stress."}],
            answer_style="long",
        )
    )

    assert short_prompt["answer_style"] == "short"
    assert "concise" in short_prompt["response_style_instructions"].lower()
    assert long_prompt["answer_style"] == "long"
    assert "step-by-step" in long_prompt["response_style_instructions"].lower()
    assert "sri lankan a/l" in long_prompt["response_style_instructions"].lower()


def test_5_short_and_long_dual_intent_responses():
    orch = EmpathyOrchestrator(learning_store=LearningStore(uri="mongodb://invalid:27017"))
    captured: list[TutorInput] = []

    def fake_tutor_execute(inp: TutorInput, state=None):
        captured.append(inp)
        if inp.answer_style == "long":
            answer = (
                "It makes sense that exam stress feels heavy right now. "
                "Step by step, cognitive empathy helps you understand another person's perspective—for example, "
                "noticing why a fellow A/L classmate is quiet before assuming they are upset."
            )
        else:
            answer = "It makes sense to feel stressed. Cognitive empathy is understanding another person's perspective."
        return TutorAgent(tool_registry=ToolRegistry()).execute.__annotations__ and SimpleNamespace(
            answer=answer,
            suggested_questions=["How can I practice this?"],
            steps=[
                {"step": 1, "type": "direct_answer", "content": answer},
                {"step": 2, "type": "learning_objective", "content": "Approved SEEK concept."},
                {"step": 3, "type": "activity", "content": "Try this.", "activity": {"id": "act_1", "title": "A", "type": "reflection", "interaction_type": "reflection"}},
                {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "True or false?", "options": ["True", "False"], "correct_answer": True},
            ],
            skill_id=inp.skill_id,
            objective_id=inp.objective_id,
            is_fallback=False,
            to_dict=lambda: {
                "answer": answer,
                "suggested_questions": ["How can I practice this?"],
                "steps": [
                    {"step": 1, "type": "direct_answer", "content": answer},
                    {"step": 2, "type": "learning_objective", "content": "Approved SEEK concept."},
                    {"step": 3, "type": "activity", "content": "Try this.", "activity": {"id": "act_1", "title": "A", "type": "reflection", "interaction_type": "reflection"}},
                    {"step": 4, "type": "practice_check", "content": "Check.", "question_type": "true_false", "question": "True or false?", "options": ["True", "False"], "correct_answer": True},
                ],
                "skill_id": inp.skill_id,
                "objective_id": inp.objective_id,
                "is_fallback": False,
            },
        )

    orch.tutor_agent.execute = fake_tutor_execute

    res_short, code_short = orch.orchestrate_turn(
        student_id="stu-dual",
        authenticated_student_id="stu-dual",
        message="I feel stressed about exams, can you teach me cognitive empathy?",
        answer_style="short",
        conversation_id="conv-dual-short",
    )
    res_long, code_long = orch.orchestrate_turn(
        student_id="stu-dual",
        authenticated_student_id="stu-dual",
        message="I feel stressed about exams, can you teach me cognitive empathy?",
        answer_style="long",
        conversation_id="conv-dual-long",
    )

    assert code_short == 200 and code_long == 200
    assert captured[0].answer_style == "short"
    assert captured[1].answer_style == "long"
    assert res_short["learning_context"]["answer_style"] == "short"
    assert res_long["learning_context"]["answer_style"] == "long"
    assert len(res_long["answer"]) > len(res_short["answer"])


def test_6_no_advice_in_long_mode():
    prompt_turns = build_general_empathy_prompt(
        message="I don't want advice, just listen to me.",
        preferences={"no_advice_requested": True, "answer_style": "long"},
    )
    last_text = prompt_turns[-1]["parts"][0]["text"]
    assert "NO ADVICE" in last_text
    assert "[RESPONSE STYLE:" not in last_text

    agent = GeneralEmpathyAgent(client=None)
    # Force offline fallback
    old_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        out = agent.execute(
            GeneralEmpathyInput(
                student_id="stu-noadv",
                authenticated_student_id="stu-noadv",
                current_message="I don't want advice, just listen to me.",
                answer_style="long",
                preferences={"no_advice_requested": True},
            )
        )
    finally:
        if old_key is not None:
            os.environ["GEMINI_API_KEY"] = old_key

    assert out.is_fallback is True
    assert out.no_advice_acknowledged is True
    assert "won't push any advice" in out.response.lower() or "listen" in out.response.lower()
    assert len(out.response.split()) > 35


def test_7_followup_question_in_long_mode():
    history = [
        {"role": "user", "content": "What is body literacy?"},
        {"role": "assistant", "content": "Body literacy is noticing physical sensations linked to emotions."},
    ]
    prompt_json = json.loads(
        build_tutor_prompt(
            student_question="Can you explain more about how that helps during exams?",
            selected_skill={"id": "skill_01", "title": "Body Literacy"},
            selected_objective={"id": "obj_01_01", "title": "Body Literacy"},
            selected_activity=None,
            relevant_chunks=[{"content": "Noticing tight shoulders or fast heartbeat helps you pause."}],
            answer_style="long",
            conversation_history=history,
        )
    )
    assert len(prompt_json["conversation_history"]) == 2
    assert prompt_json["answer_style"] == "long"
    assert "follow-up" in prompt_json["response_style_instructions"].lower()


def test_8_9_and_10_switching_and_persistence_after_refresh():
    store = LearningStore(uri="mongodb://invalid:27017")
    orch = EmpathyOrchestrator(learning_store=store)
    captured_styles: list[str] = []

    def fake_ge_execute(inp: GeneralEmpathyInput, state=None):
        captured_styles.append(inp.answer_style)
        text = (
            "Detailed empathetic reflection for long mode with thoughtful context."
            if inp.answer_style == "long"
            else "Brief empathetic reply."
        )
        return SimpleNamespace(
            response=text,
            role="general_empathy_agent",
            no_advice_requested=False,
            is_fallback=False,
        )

    orch.general_empathy_agent.execute = fake_ge_execute

    # Turn 1: Short
    r1, c1 = orch.orchestrate_turn(
        student_id="stu-switch",
        authenticated_student_id="stu-switch",
        message="I feel tired today.",
        answer_style="short",
        conversation_id="conv-switch-1",
    )
    assert c1 == 200
    assert r1["learning_context"]["answer_style"] == "short"

    # Turn 2: Switch Short -> Long
    r2, c2 = orch.orchestrate_turn(
        student_id="stu-switch",
        authenticated_student_id="stu-switch",
        message="It's been a really heavy week.",
        answer_style="long",
        conversation_id="conv-switch-1",
    )
    assert c2 == 200
    assert r2["learning_context"]["answer_style"] == "long"

    # Turn 3: Switch Long -> Short
    r3, c3 = orch.orchestrate_turn(
        student_id="stu-switch",
        authenticated_student_id="stu-switch",
        message="Thanks, that helps.",
        answer_style="short",
        conversation_id="conv-switch-1",
    )
    assert c3 == 200
    assert r3["learning_context"]["answer_style"] == "short"
    assert captured_styles == ["short", "long", "short"]

    # Turn 4: Switch back to Long and verify persistence after simulated refresh (cold state)
    r4, c4 = orch.orchestrate_turn(
        student_id="stu-switch",
        authenticated_student_id="stu-switch",
        message="Can we talk more about why I feel drained?",
        answer_style="long",
        conversation_id="conv-switch-1",
    )
    assert c4 == 200
    assert r4["learning_context"]["answer_style"] == "long"

    conv_data = store.get_conversation("stu-switch", "conv-switch-1")
    assert conv_data is not None
    assert conv_data["conversation"]["answer_style"] == "long"

    fresh_state_mgr = AgentStateManager()
    cold_state = fresh_state_mgr.get_or_create_state("stu-switch", "conv-switch-1")
    fresh_state_mgr.hydrate_conversation_preferences(cold_state, store)
    assert cold_state.answer_style == "long"


def test_11_fallback_responses_respect_selected_mode():
    # SEEK fallback
    learning_ctx = {
        "student_question": "What is empathy?",
        "learning_objective": {"id": "obj_01_01", "title": "Understanding Empathy"},
        "question_relevant_content": [
            {"content": "Empathy is the ability to understand and share another person's feelings in daily life."},
            {"content": "In university settings, practicing empathy helps students listen without judgment."},
        ],
    }
    short_fb = _fallback_response(learning_ctx, answer_style="short")
    long_fb = _fallback_response(learning_ctx, answer_style="long")
    assert len(long_fb["answer"]) > len(short_fb["answer"])
    assert len(short_fb["steps"]) == 1
    assert len(long_fb["steps"]) == 1
    assert long_fb["steps"][0]["type"] == "direct_answer"

    # EmotionalSupportAgent fallback
    old_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        esa = EmotionalSupportAgent()
        es_short = esa.execute(
            EmotionalSupportInput(
                student_id="stu-fb",
                authenticated_student_id="stu-fb",
                current_message="I'm stressed about exams.",
                answer_style="short",
            )
        )
        es_long = esa.execute(
            EmotionalSupportInput(
                student_id="stu-fb",
                authenticated_student_id="stu-fb",
                current_message="I'm stressed about exams.",
                answer_style="long",
            )
        )
    finally:
        if old_key is not None:
            os.environ["GEMINI_API_KEY"] = old_key

    assert es_short.is_fallback and es_long.is_fallback
    assert len(es_long.support_message) > len(es_short.support_message)


def test_12_safety_responses_remain_complete_in_both_modes(monkeypatch):
    import jwt
    import auth
    from safety import SafetyStore
    from test_safety_gate_e2e import ThreadSafeDatabaseStub, UserStoreStub

    monkeypatch.setattr(auth, "JWT_SECRET_KEY", "test-secret-modes-key-with-32-chars!!")
    monkeypatch.setattr(auth, "get_user_store", lambda: UserStoreStub())
    monkeypatch.setattr(server, "safety_store", SafetyStore(ThreadSafeDatabaseStub()))
    token = jwt.encode(
        {"sub": "stu-safety-modes", "role": "student", "exp": 4_102_444_800},
        "test-secret-modes-key-with-32-chars!!",
        algorithm="HS256",
    )
    client = server.app.test_client()

    # Ensure safety gate runs cleanly in both modes and preserves complete safety guidance
    responses = []
    for mode in ("short", "long"):
        resp = client.post(
            "/api/learning-response",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "I don't want to live.",
                "answer_style": mode,
                "conversation_id": f"conv-safety-{mode}",
            },
        )
        assert resp.status_code in (200, 423)
        data = resp.get_json()
        assert data.get("safety") is True
        assert data.get("urgent_guidance") or data.get("response")
        responses.append(data)

    assert responses[0].get("message")
    assert responses[0].get("message") == responses[1].get("message")
    assert responses[0].get("urgent_guidance") == responses[1].get("urgent_guidance")
