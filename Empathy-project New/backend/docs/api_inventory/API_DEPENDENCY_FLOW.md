# API Dependency Flow (as actually implemented)

Source of truth: `backend/server.py` (+ `auth.py`, `safety.py`, `registration_assessment.py`, `agents/orchestrator.py`, `agents/completion_adapter.py`, `learning/interaction_store.py`, `learning/progress_service.py`) and the frontend callers in `Empathy_Project_frontend/frontend/src`. IDs refer to `COMPLETE_API_INVENTORY.md`.

> The assumed workflow "Registration → Login → Token → Screening → Dashboard → Chatbot → Objective → Activity → Quiz → Skill Completion → Next Skill Unlocking" is **only partly real**. Differences are called out in section 3.

## 1. Master flow (implemented)

```mermaid
flowchart TD
    A["API-005 POST /api/auth/register/validate<br/>(public, no DB write)"] --> B["API-006 POST /api/auth/register/complete<br/>creates user + screening_results + pre_skill_assessments"]
    B -->|"red tier => 403, nothing saved"| X["STOP: counsellor message shown"]
    B -->|"201 returns access_token"| T["Bearer token"]
    B -.->|"frontend ignores the token and sends user to login"| L["API-007 POST /api/auth/login"]
    L --> T
    T --> D1["API-024 GET /api/progress (dashboard)"]
    T --> D2["API-013 GET /api/content/skills (public)"]
    T --> D3["API-015 GET /api/progress/structure (valid skill/objective/item IDs)"]
    T --> S["API-027 GET /api/safety/status"]
    S -->|"restriction_active or screening_required => 423 on chat APIs"| R["API-012 POST /api/safety/screening (only when screening_required)"]
    T --> C1["API-020 POST /api/conversations (optional)"]
    C1 --> CH["API-018 POST /api/learning-response (SEEK tutor chatbot)"]
    T --> GE["API-016 POST /api/general-empathy-chat"] --> GR["API-017 POST /api/general-empathy-chat/recommendations"]
    CH --> H1["API-019 GET /api/learning-history"]
    CH --> H2["API-021 GET /api/conversations -> API-022 GET /api/conversations/{id}"]
    D2 --> SK["API-014 GET /api/content/skills/{skill_id}"]
    SK --> IC["API-026 POST /api/progress/item-complete<br/>(activity / video / text / reflection / quiz)"]
    CH -->|"progress_item_id from learning_context"| IC
    IC --> OC["API-025 POST /api/objectives/{objective_id}/complete"]
    IC -->|"auto-completes objective when activity + quiz>=90"| P["API-023 GET /api/progress/{skill_id}"]
    OC --> P
    P --> D1
```

## 2. Dependency table

| API | Hard prerequisites (enforced by code) | Soft/data prerequisites | Produces data used by |
|---|---|---|---|
| 005 validate | none | – | 006 (same fields) |
| 006 complete | valid body; not red tier; unique username/email | 005 (UX only, not enforced) | 007/all auth (`access_token`), `users`, `screening_results`, `pre_skill_assessments` |
| 007 login | existing user, bcrypt password, `account_status != on_hold` | 006 | Bearer token for all auth APIs |
| 001 logout | – | token | `revoked_tokens` → makes token invalid for every later `require_auth` |
| 002/003/008–011/028–032 | valid Bearer (+admin for 028–032) | 007 | – |
| 012 screening | auth; `screening_required == true` (409 otherwise; 423 while restricted) | 3 flagged messages via 016/017/018 then 24 h | `student_safety_status`, `safety_rescreenings` |
| 013/014 content | none (public) | – | IDs for 026 |
| 015 structure | auth | – | authoritative skill/objective/item IDs for 025/026 |
| 016/017/018 chat | auth; safety status not restricted (else 423) | 020 optional | `learning_interactions`, `conversations`, `safety_events`; 018 also `student_progress.learning_events` |
| 019–022 history | auth | chat calls produce data | – |
| 020 create conv | auth | – | `conversation_id` for 016/017/018/022 |
| 023/024 progress | auth | 026/025 produce data | dashboard |
| 026 item-complete | auth; skill_id+item_id must exist in curriculum; `objective_id`/`item_type` must match if sent; quizzes need `answers` and a quiz with questions | 015 for IDs | `student_progress` (+ auto objective completion) |
| 025 objective-complete | auth; (default mode) activity item AND quiz item ≥ 90 already completed, OR chatbot quick-check + activity | 026; `interaction_id` from 018 | `student_progress.completed_objective_ids` |
| 031 evaluation | admin; ObjectId-shaped interaction id | `interaction_id` returned by 018 | `controller_evaluations` → 032 |
| 033/034 health | none | – | – |

## 3. Workflow reality check

| Assumed step | What the code actually does |
|---|---|
| Student Registration | Two public calls: `register/validate` (no write) then `register/complete` (writes account + two assessment collections). Legacy `POST /api/auth/register` always returns 403 unless it also receives `screening` and `pre_skill`. |
| Login → Token | `login` issues the JWT. `register/complete` **also** issues a JWT (frontend discards it and redirects to `/login`). |
| Student Screening | Done **inside registration** (PHQ-9, GAD-7, ASQ). Red tier blocks account creation. `POST /api/safety/screening` is a *re-screening* only after a chatbot safety restriction. There is no screening-eligibility GET other than `GET /api/safety/status`. |
| Pre-course assessment | Only the 9-answer `pre_skill` block of `register/complete`. Scores are stored (`pre_skill_assessments.skill_scores`) but **no API reads or returns them** and nothing in learning logic uses them (no personalised unlocking). No post-assessment API. |
| Learning Dashboard | `GET /api/progress` (+ `GET /api/content/skills`). |
| Learning Chatbot | `POST /api/learning-response` → safety gate → `AgentRouter` → greeting / emotional support (Gemini) / planner+tutor (Gemini) / fallback pedagogical controller. Persists interaction and an `introduced` learning event. |
| Objective Completion | Two real paths: `item-complete` auto-completes an objective when an activity-type item and a quiz ≥ 90 are done; `objectives/<id>/complete` explicit call (legacy rules, or AssessmentAgent when `ENABLE_AGENT_OBJECTIVE_COMPLETION` is true). |
| Activity / Video / Quiz | No separate endpoints. All three are `item-complete` with different `item_id`/`item_type`. Quizzes are graded server-side at 90%. 31 of 46 quiz items have no questions, so they can never be completed. |
| Skill Completion | No endpoint; only derived percentages (`skills[].progress`, 100 % when every objective is 100 %). |
| Next Skill Unlocking | **Does not exist** (no endpoint, no field, no frontend lock logic). Only `next_recommended_learning_objective` (next incomplete objective inside the same skill) is returned. All 8 skills are always reachable. |

## 4. Safety gate sequence (shared by 016, 017, 018)

```mermaid
sequenceDiagram
    participant C as Client
    participant S as server.py
    participant SS as SafetyStore (student_safety_status / safety_events)
    participant LLM as Gemini agents
    C->>S: POST chat (Bearer)
    S->>S: validate body
    S->>SS: get_status(student_id)
    alt restriction_active or screening_required
        S-->>C: 423 + status payload
    else
        S->>S: detect_safety_risk(message)
        alt qualifies
            S->>SS: record_event (3rd event => 24h restriction)
            S-->>C: 200 safety payload (counsellor_contacts, urgent_guidance)
        else
            S->>LLM: generate response
            S-->>C: 200 normal payload
        end
    end
```

Timeline to reach `POST /api/safety/screening`: 3 qualifying messages → `restriction_active` (24 h, chat APIs return 423) → expiry flips `screening_required=true` on the next `get_status` call (any of 016/017/018/027/012) → 012 succeeds (200) → tier green/amber (or red: access not restored, `screening_required` stays true).

## 5. Data ownership keys

| Key | Where it comes from | Used for |
|---|---|---|
| `g.user_id` (Mongo `_id`) | JWT `sub` | `/api/users/<id>` owner checks, profile updates |
| `g.student_id` (`STU-XXXXXXXX`) | `users.student_id` (lazily generated) | every learning/safety/progress/conversation query |
| `conversation_id` | client-supplied or `conv-<uuid>`; default `"default"` | scoped together with `student_id` |
| `interaction_id` | returned by 018 (Mongo ObjectId string) | 025 (chatbot quick-check) and 031 (evaluation) |
