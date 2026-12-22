# API Gaps and Issues

Read-only findings from source inspection. Nothing was changed or exploited; no destructive operation was executed. Severity is my assessment. Items I could not prove are marked **NOT VERIFIED**.

## 1. Summary

| Metric | Count |
|---|---|
| Registered endpoints | 34 |
| Endpoints with a potential security issue | **18** (3 High, 7 Medium, 8 Low) |
| Endpoints with no noted issue | 16 |
| Unused-by-frontend endpoints | 13 |
| Deprecated endpoints | 1 (`POST /api/auth/register`) |
| Endpoints with a partially NOT VERIFIED aspect | 4 (API-007, 018, 025, 030) – none are wholly unverifiable |

## 2. Security findings

### High
| # | Endpoint(s) | Finding | Evidence |
|---|---|---|---|
| S1 | API-014 `GET /api/content/skills/<skill_id>` (public) | **Quiz answer keys are exposed to anonymous users.** The endpoint returns the whole normalized skill, including `objectives[].quiz.questions[].answer` (15 of 15 authored questions carry `answer`). | `server.py` L470-478; `output/content_skills.json` |
| S2 | API-015 `GET /api/progress/structure` | Every authenticated student receives the same quiz questions **with `answer` and `explanation`** (structure items are returned verbatim). | `server.py` L1815-1823, `ProgressService.get_structure` |
| S3 | API-026 `POST /api/progress/item-complete` | Server-side grading is undermined by S1/S2. Also, non-quiz items (activity, video, text, reflection) are **self-attested**: any student can POST completion for any item with no proof of work, and the activity requirement for objective completion is satisfied by that call. Objective completion = one activity-type item + one quiz ≥ 90. | `server.py` L1520-1800; `progress_service.completion_requirements` |

### Medium
| # | Endpoint(s) | Finding |
|---|---|---|
| S4 | API-001 `POST /api/auth/logout` | No `@require_auth`. Any string in `Authorization: Bearer` is hashed and written to `revoked_tokens` (upsert). Unthrottled → storage growth. Also always returns 200 even if revocation failed (return value ignored). |
| S5 | API-005 `register/validate` | Account enumeration: distinct 409 messages for existing username vs email. Only protection is 10 req/min/IP. |
| S6 | API-007 `login` | Rate limit is per IP only, no per-account lockout/backoff; shared NAT users share buckets, distributed attackers are not limited. |
| S7 | API-017 recommendations | Re-scans supplied history each call; a flagged user turn records a **new** safety event (new UUID) unless a stable `request_id` is sent → repeated calls can push a student to the 3-event, 24 h lockout. Replaying client-supplied history can also be used to frame/lock the caller's own account only (student-scoped), so impact is availability for that student. |
| S8 | API-018 `learning-response` | No maximum length on `question` (general chat caps at 4000); `history` list of arbitrary objects not validated at HTTP layer; LLM-cost/abuse limited only by 30 req/min/IP. Prompt-injection mitigations beyond keyword safety check: **NOT VERIFIED**. |
| S9 | API-025 `objectives/<id>/complete` | Chatbot quick-check path trusts `practice_check.correct_answer` saved in the interaction; if that value reaches the client inside `steps` the check can be forged (**NOT VERIFIED** – response contents not exhaustively inspected). Mode depends on env `ENABLE_AGENT_OBJECTIVE_COMPLETION` (deployed value **NOT VERIFIED**). In agent mode `quiz_score` is taken from the client body (adapter L124-130) – confirm `AssessmentAgent` re-validates against stored server-graded scores (**NOT VERIFIED**). |
| S10 | API-029 `DELETE /api/users/<id>` | No self-delete/last-admin guard, no cascade: `student_progress`, `learning_interactions`, `conversations`, `safety_events`, `screening_results`, `pre_skill_assessments` stay orphaned (privacy/retention gap). Existing tokens die only because `require_auth` re-reads the user. |

### Low
| # | Endpoint(s) | Finding |
|---|---|---|
| S11 | API-004 | Both `register_student` and delegated `register_with_assessments` apply the `register` limiter → double counting. |
| S12 | API-006 | Returns `access_token` although the frontend contract says "no token" (frontend discards it). Multi-collection create is non-atomic (best-effort rollback). Raw PHQ-9/GAD-7/ASQ answers stored in plain collections (sensitive health-like data; encryption at rest **NOT VERIFIED**). |
| S13 | API-012 | Re-screening is self-reported and unthrottled; a red result keeps `screening_required=true` but never re-locks, so a student can resubmit repeatedly until green. |
| S14 | API-016 | Per-IP not per-user limiting; raw flagged messages kept in `safety_events`; in-process conversation state (2 gunicorn workers) with DB hydration fallback. |
| S15 | API-028 | Returns every user's email, unpaginated. |
| S16 | API-031 | Does not verify the interaction exists; `notes` accepts any JSON type/size. |
| S17 | API-033/034 | Anonymous callers can read database health. |

### Cross-student access (IDOR) review
* `/api/users/<user_id>` GET/PUT: owner-or-admin enforced (403). ✔
* All progress, history, conversation, safety, chat endpoints use `g.student_id` from the verified token; none accept a `student_id` path/query parameter. ✔
* `/api/objectives/<id>/complete` default mode ignores `body.student_id`; agent mode enforces `student_id == authenticated student_id` (403). ✔
* Unregistered `server_backup.py` contains true IDORs (`/api/students/<student_id>/...`, unauthenticated) – dead code, but should be deleted.
* No endpoint found that returns another student's data.

### Other security observations
* **Rate limiting**: only 6 handlers (see inventory §0); none on profile, progress, conversations, safety screening, logout, admin routes.
* **Unsafe DB operations**: no string-concatenated queries; PyMongo parameterized filters throughout. `$set` of `changes` is allow-listed. `item-complete` logs the full request body (including quiz answers and `student_id`) at INFO.
* **Sensitive data in responses**: `student_id`, email, role in login/me; quiz answers (S1, S2); `register/complete` returns JWT.
* **JWT**: HS256, secret validated (≥32 chars, non-default) only when `FLASK_ENV|APP_ENV|ENVIRONMENT` is `production|prod`; in dev falls back to a hard-coded dev secret if `JWT_SECRET_KEY` unset. Role is re-read from DB (good). No refresh token.
* **Errors**: no global handler → HTML 500 for uncaught exceptions (e.g. malformed user doc → `KeyError` in login).

## 3. Missing implementations (relative to the requested feature list)

| Category | Gap |
|---|---|
| Skill Completion & Unlocking (18) | No endpoint, no stored flag, no unlock/lock logic in backend or frontend. |
| Interactive Video / Video Progress (14, 15) | No endpoints; no watch time, position or event tracking. Video = self-attested item completion via API-026. |
| Quiz and Quiz Results (17) | No `GET quiz` or results endpoint; attempts only visible inside `GET /api/progress/<skill_id>` (`quiz_attempts`, `quiz_scores`). |
| Assessment / Pre-course (16) | Pre-skill scores stored but never exposed or used; no post-assessment. |
| Counsellor & Emergency Support (20) | No endpoint to list contacts or notify counsellors; contacts only appear inside safety payloads, and `COUNSELLOR_CONTACTS_JSON` defaults to `[]`. |
| Admin (21/22) | No admin API to read learning interactions, safety events, screening results, student progress or pre-skill scores; no admin bootstrap (first admin creation **NOT VERIFIED**; probably manual DB insert); `account_status='on_hold'` is read at login but nothing in the code ever sets it. |
| Agent/Orchestrator (9) | No direct HTTP surface (internal only). |
| Pagination | `GET /api/users`, `GET /api/learning-history` (hard limit 100) have no paging params. |
| Interaction IDs | `GET /api/learning-history` and conversation messages strip `_id`, so interaction ids needed by API-031 / quick-check are only obtainable from chat responses. |

## 4. Content/data gaps affecting API behaviour

* Runtime-loaded `ProgressService`: **46 quiz items, only 15 contain questions**. For the other **31**, `POST /api/progress/item-complete` returns `422 "This quiz does not contain any questions and cannot be graded."`, so those objectives can never complete through quiz grading (verified by loading `ProgressService`; item types: text 38, activity 14, video 39, quiz 46, reflection 46, practice 1).
* `output/progress_structure.json` on disk has empty `items`; items are injected at server start from `output/content_skills.json` (+ `CHATBOT_PRACTICES`, only `obj_01_01`). Changing `content_skills.json` changes API behaviour without a schema change.
* Pre-skill answer key hard-codes `skill_01..skill_08` ids (`PRE_SKILL_KEY`).

## 5. Unused / deprecated / dead code

| Item | Type | Detail |
|---|---|---|
| `POST /api/auth/register` | Deprecated (registered) | Replaced by validate+complete; returns 403 for plain bodies. Frontend `registerUser`/`useAuth.register` are legacy and not invoked by the active page. |
| `GET /api/auth/me`, `GET /api/users/me`, `GET /api/profile` | Unused duplicates | Same handler (`get_current_student`); frontend defines `getCurrentUser` but never calls it. |
| `GET/PUT /api/users/<id>`, `GET /api/users`, `DELETE /api/users/<id>`, `POST /api/users/admin`, `POST /api/interactions/<id>/evaluation`, `GET /api/evaluations/summary` | Backend-only (admin/utility) | `AdminDashboard.jsx` contains only a TODO comment for users/evaluation-summary. |
| `GET /api/health`, `GET /health` | Infra | Same function, two URLs; not called by frontend. |
| `backend/server_backup.py` | Dead file | Separate Flask app, 10 unregistered routes (some unauthenticated). |
| `backend/app/dependencies.py`, `app/core/security.py` | Dead code | FastAPI/argon2 leftovers. |
| `backend/app.py` | Misleading name | Offline KB build script, not a server. |
| `frontend/src/utils/constants.js` | Dead constants | `PRE_ASSESSMENT`, `POST_ASSESSMENT`, `CHAT_SEND`, `CHAT_HISTORY`, `QUIZ_GET`, `QUIZ_SUBMIT`, `PROGRESS_REPORT` – no backend routes and never called. |
| `authApi.js` / `useAuth.js` | Duplicated commented code | Large `/* ... */` blocks contain old copies. |

## 6. Frontend ↔ backend mismatches

| # | Mismatch |
|---|---|
| M1 | `register/complete` returns `access_token`; `authApi.js` comment says "no scores, no token" and the UI discards it. |
| M2 | `PUT /api/profile` returns `{user}`; `GET /api/profile` and `/api/auth/me` return `{student}`. |
| M3 | `progressApi.js` redirects to `/login` on 401, `axiosInstance.js` redirects to `/` – inconsistent session-expiry behaviour (and `progressApi` only checks `auth-storage`, then `token`/`access_token`). |
| M4 | `axiosInstance` 401 interceptor skips redirect only for URLs containing `/auth/login`, `/auth/register`, `/auth/logout`; any other 401 (e.g. revoked token on `/api/auth/me`) clears all auth storage and hard-redirects. |
| M5 | `conversationId` handling: backend defaults to `"default"` when omitted, so un-scoped chats share one thread per student. |
| M6 | CORS `Access-Control-Allow-Methods` omits `PATCH` (none exist) – no impact. |
| M7 | `constants.js` advertises endpoints that do not exist (see §5). |

## 7. Error-handling observations
* Consistent `{"error": "..."}` JSON bodies for handled errors; MongoDB failures → 503.
* `safety` outcomes on chat endpoints are **HTTP 200**, not 4xx (`"safety": true`); clients must inspect the body.
* `item-complete` failed quiz attempt = HTTP 200 with `quiz_attempt_passed:false`.
* Unhandled: malformed JSON body is treated as `{}` (`get_json(silent=True)`), producing field-specific 400s rather than "invalid JSON".
