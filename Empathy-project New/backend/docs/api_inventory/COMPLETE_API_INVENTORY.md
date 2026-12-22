# Complete API Inventory - Empathy Guru / UNESCO Empathy Learning Platform

> Generated from direct source inspection (read-only). No application code, routes, data or auth were modified. Anything not provable from code is marked **NOT VERIFIED**.


## 0. Scope, method and global facts

* **Backend root**: `New-Empathy-Project/Empathy-project New/backend/` (Flask). **Frontend**: `Empathy_Project_frontend/frontend/` (React + Vite, axios + fetch).
* **Entry point**: `backend/wsgi.py` -> `from server import app` (Gunicorn, `gunicorn.conf.py`: 2 workers x 4 threads, port `PORT` default 5000). `python server.py` also works.
* **Registration mechanism**: every route is a decorator on the single Flask app in `server.py` using Flask 2.x shortcuts `@app.get/@app.post/@app.put/@app.delete`. Searched the whole backend for `@app.route`, `Blueprint(`, `register_blueprint`, `add_url_rule`, `add_resource`/Flask-RESTful, `APIRouter`/FastAPI, `@api.route`: **none exist**. There are **no Blueprints** and **no dynamically registered routes**. Framework-added `HEAD`/`OPTIONS` for each rule and Flask's built-in `/static/<path:filename>` are not counted as application APIs.
* **Total registered REST endpoints: 34** (30 unique function-level handlers; `health_check` serves 2 URLs and 3 handlers are thin delegates).
* **Base URL**: `http://localhost:5000` (`VITE_API_BASE_URL`). Frontend `progressApi.js` appends `/api` itself; `axiosInstance.js` uses full `/api/...` paths.
* **Auth scheme**: JWT HS256 (`auth.py`), header `Authorization: Bearer <access_token>`, expiry `JWT_EXPIRY_HOURS` (default 24). Token carries `sub` (Mongo `_id`), `student_id`, `username`, `email`, `role`, `jti`. `require_auth` also (1) checks the SHA-256 token hash in `revoked_tokens`, (2) re-loads the user from `users` and takes `role` from the DB, (3) may lazily add `student_id` for legacy users. `require_role('admin')` = `require_auth` + role check. Learning data is keyed by `g.student_id` (e.g. `STU-1A2B3C4D`), never by a client-supplied id.
* **Rate limiting** (`rate_limiter.py`, MongoDB `rate_limits` counter keyed per **client IP**, memory fallback): `register` 5/60s (`/register`, `/register/complete`), `register_validate` 10/60s, `login` 10/60s, `general_chat` + `learning_chat` 30/60s (shared env `RATELIMIT_CHAT_LIMIT`), `general_chat_recommendations` 30/60s. Disabled when `RATELIMIT_ENABLED=false` or under pytest. No other endpoint is rate limited.
* **CORS**: `flask_cors` for `/api/*` + `after_request` header injection; allowed origins from `CORS_ALLOWED_ORIGINS|CORS_ORIGINS|FRONTEND_URL` (default `http://localhost:5173`, `http://127.0.0.1:5173`); methods header `GET, POST, OPTIONS, PUT, DELETE` (no PATCH). Irrelevant to Postman.
* **No global error handlers** (`@app.errorhandler` absent): uncaught exceptions return Flask's default HTML 500.
* **MongoDB** (db `MONGODB_DATABASE`, default `empathy_learning`) collections touched by APIs: `users`, `revoked_tokens`, `rate_limits`, `screening_results`, `pre_skill_assessments`, `safety_rescreenings`, `safety_events`, `student_safety_status`, `learning_interactions`, `student_progress`, `conversations`, `controller_evaluations`.
* **External service**: Google Gemini (`google.genai`, `GEMINI_API_KEY`) used by `GeneralEmpathyAgent`, `EmotionalSupportAgent`, `TutorAgent`, `gemini_responder`, `LearningRecommendationService` (optional). Hit by API-016, 017, 018 only.
* **Common error blocks** (not repeated verbatim in every table, but listed per endpoint as 401/403 rows): see `require_auth` / `require_role` in `auth.py`.
* **Side effect to remember**: `require_auth` can perform a one-time `users.update_one` (adds `student_id` to legacy users) on any authenticated call.

### Status legend used in each endpoint's verification table
Registered = decorator executes at import of `server.py`. Active = reachable now. **Public** = no auth decorator.


## 1. Feature-wise endpoint count

| # | Category | Endpoints | Notes |
|---|---|---|---|
| 1 | Authentication and Authorization | 3 |  |
| 2 | User Registration and Login | 4 |  |
| 3 | User Profile and Management | 4 |  |
| 4 | Student Screening and Eligibility | 1 | Registration-time screening is part of API-006; this category lists the post-restriction re-screening. |
| 5 | Skills and Curriculum Content | 2 |  |
| 6 | Learning Objectives | 1 |  |
| 7 | General Empathy Chatbot | 2 |  |
| 8 | SEEK Learning Chatbot | 1 |  |
| 9 | Agent and Orchestrator APIs | 0 | No dedicated route. Orchestrator is invoked internally by API-018 (`orchestrate_turn`) and API-025 (agent mode `complete_objective_http`). |
| 10 | Conversation and Chat History | 4 |  |
| 11 | Learning Progress | 2 |  |
| 12 | Objective Completion | 1 |  |
| 13 | Learning Activities | 1 | Also the write path for video (14/15) and quiz (17) items. |
| 14 | Interactive Video Activities | 0 | No dedicated route. Video items are curriculum items completed through API-026. |
| 15 | Video Progress and Tracking | 0 | No dedicated route (no watch-time/position tracking). Only item completion via API-026. |
| 16 | Assessment and Pre-course Evaluation | 0 | No dedicated route. Pre-course screening + pre-skill test are submitted inside API-006 only. `/api/assessment/pre|post` in frontend constants.js do NOT exist in backend. |
| 17 | Quiz and Quiz Results | 0 | No dedicated route. Quizzes are graded in API-026; results live in `student_progress.quiz_scores/quiz_attempts`. `/api/quiz`, `/api/quiz/submit` in constants.js do NOT exist. |
| 18 | Skill Completion and Unlocking | 0 | No endpoint and no unlock logic anywhere in backend or frontend (verified by search). Skill completion is only derived percentages in API-023/024. |
| 19 | Safety Detection and Risk Management | 1 |  |
| 20 | Counsellor and Emergency Support | 0 | No dedicated route. Contacts (`COUNSELLOR_CONTACTS_JSON`) + urgent guidance are embedded in safety payloads of API-016/017/018/012/027. |
| 21 | Admin and Management | 4 |  |
| 22 | Dashboard and Analytics | 1 | Student dashboard data = API-024 (listed under 11). This category = admin evaluation analytics. |
| 23 | Health Checks and System Monitoring | 2 |  |
| 24 | Other APIs discovered in the codebase | 0 | None registered. Unregistered/legacy code is listed in API_GAPS_AND_ISSUES.md (server_backup.py, app/dependencies.py). |
| | **Total** | **34** | |

## 2. Endpoint index

| ID | Method | Endpoint | Auth | Function (server.py line) | Frontend |
|---|---|---|---|---|---|
| API-001 | POST | `/api/auth/logout` | None enforced | `logout` (L850) | Yes |
| API-002 | GET | `/api/auth/me` | Required | `get_current_student` (L825) | No |
| API-003 | GET | `/api/users/me` | Required | `get_my_user` (L844) | No |
| API-004 | POST | `/api/auth/register` | None | `register_student` (L613) | No |
| API-005 | POST | `/api/auth/register/validate` | None | `validate_registration` (L661) | Yes |
| API-006 | POST | `/api/auth/register/complete` | None | `register_with_assessments` (L681) | Yes |
| API-007 | POST | `/api/auth/login` | None | `login_student` (L763) | Yes |
| API-008 | GET | `/api/users/<user_id>` | Required | `get_user` (L882) | No |
| API-009 | PUT | `/api/users/<user_id>` | Required | `update_user` (L951) | No |
| API-010 | PUT | `/api/profile` | Required | `update_profile` (L959) | Yes |
| API-011 | GET | `/api/profile` | Required | `get_profile` (L965) | No |
| API-012 | POST | `/api/safety/screening` | Required | `submit_safety_screening` (L1271) | Yes |
| API-013 | GET | `/api/content/skills` | None | `list_content_skills` (L465) | Yes |
| API-014 | GET | `/api/content/skills/<skill_id>` | None | `get_content_skill` (L470) | Yes |
| API-015 | GET | `/api/progress/structure` | Required | `progress_structure` (L1815) | Yes |
| API-016 | POST | `/api/general-empathy-chat` | Required | `general_empathy_chat` (L1017) | Yes |
| API-017 | POST | `/api/general-empathy-chat/recommendations` | Required | `general_empathy_recommendations` (L1159) | Yes |
| API-018 | POST | `/api/learning-response` | Required | `learning_response` (L1309) | Yes |
| API-019 | GET | `/api/learning-history` | Required | `learning_history` (L1379) | Yes |
| API-020 | POST | `/api/conversations` | Required | `create_conversation` (L1398) | Yes |
| API-021 | GET | `/api/conversations` | Required | `list_conversations` (L1425) | Yes |
| API-022 | GET | `/api/conversations/<conversation_id>` | Required | `get_conversation` (L1436) | Yes |
| API-023 | GET | `/api/progress/<skill_id>` | Required | `student_progress` (L1450) | Yes |
| API-024 | GET | `/api/progress` | Required | `all_student_progress` (L1803) | Yes |
| API-025 | POST | `/api/objectives/<objective_id>/complete` | Required | `complete_objective` (L1979) | Yes |
| API-026 | POST | `/api/progress/item-complete` | Required | `complete_learning_item` (L1520) | Yes |
| API-027 | GET | `/api/safety/status` | Required | `safety_status` (L1259) | Yes |
| API-028 | GET | `/api/users` | Required | `list_users` (L873) | No |
| API-029 | DELETE | `/api/users/<user_id>` | Required | `delete_user` (L971) | No |
| API-030 | POST | `/api/users/admin` | Required | `create_admin` (L984) | No |
| API-031 | POST | `/api/interactions/<interaction_id>/evaluation` | Required | `evaluate_interaction` (L2004) | No |
| API-032 | GET | `/api/evaluations/summary` | Required | `evaluation_summary` (L2042) | No |
| API-033 | GET | `/api/health` | None | `health_check` (L515) | No |
| API-034 | GET | `/health` | None | `health_check` (L516) | No |

## 3. Endpoint details (grouped by feature)

### 1. Authentication and Authorization

#### API-001 - Logout (revoke token)

**`POST /api/auth/logout`**

| Field | Value |
|---|---|
| API number | API-001 |
| Feature category | 1. Authentication and Authorization |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/auth/logout` |
| Python file / function | `backend/server.py` - `logout` - route decorator at **line 850** |
| Authentication | None enforced (no decorator). Reads optional Bearer token and revokes it. |
| Required headers | Authorization: Bearer <token> (optional but needed for revocation) |
| Required parameters | None |
| Success status | **200** |
| DB collections | revoked_tokens (upsert) |
| Data operation | CREATE (token hash upsert; also per-process in-memory set) |
| Frontend usage | frontend/src/api/authApi.js `logoutUser` -> hooks/useAuth.js `logout` |
| Depends on | Needs a token from Login (API-007) or Register-complete (API-006). |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"message": "Logged out successfully."}
```

**Error responses**

_(none defined)_


_Notes:_ No error branch: always 200, even without/with invalid token. Revocation failure (`revoke_current_token()` returning False) is ignored.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No (public) |
| Role-based authorization | No |
| Validates request data | No |
| Connects to MongoDB | Yes (revoked_tokens) |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Partial (PyMongoError swallowed in auth.revoke_current_token) |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Unauthenticated write: any string sent as Bearer is SHA-256 hashed and stored (TTL = JWT_EXPIRY_HOURS when token cannot be decoded). Not rate limited. Always returns 200 even if revocation failed. Per-process in-memory revocation set exists in addition to DB.

---

#### API-002 - Get current user

**`GET /api/auth/me`**

| Field | Value |
|---|---|
| API number | API-002 |
| Feature category | 1. Authentication and Authorization |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/auth/me` |
| Python file / function | `backend/server.py` - `get_current_student` - route decorator at **line 825** |
| Authentication | Required (Bearer JWT) via `@require_auth` |
| Required headers | Authorization: Bearer <token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | users (read), revoked_tokens (read) |
| Data operation | READ (decorator may UPDATE users.student_id once for legacy users via ensure_student_id) |
| Frontend usage | authApi.js `getCurrentUser` is DEFINED but never called by any component. |
| Depends on | Login (API-007) -> token. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"student": {"id": "665f...", "name": null, "username": "alice01", "email": "alice@example.com", "role": "student", "gender": "Female", "age_group": "16-18 years"}}  // gender/age_group only for role=student; age_group only if set
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Could not load student details."}` |


_Notes:_ 404 'Student account was not found.' branch exists but is unreachable (g.current_user is always set by the decorator).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No (any role) |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Low. Token role is re-read from DB (not trusted from JWT).

---

#### API-003 - Get current user (alias)

**`GET /api/users/me`**

| Field | Value |
|---|---|
| API number | API-003 |
| Feature category | 1. Authentication and Authorization |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/users/me` |
| Python file / function | `backend/server.py` - `get_my_user` - route decorator at **line 844** |
| Authentication | Required (Bearer JWT) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | users, revoked_tokens (read) |
| Data operation | READ |
| Frontend usage | Not used. |
| Depends on | Login (API-007). |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
Same as GET /api/auth/me
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Could not load student details."}` |


_Notes:_ Delegates to `get_current_student()`.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Route precedence: static `/api/users/me` wins over `/api/users/<user_id>` in Werkzeug, so no shadowing problem.

---

### 2. User Registration and Login

#### API-004 - Legacy direct registration

**`POST /api/auth/register`**

| Field | Value |
|---|---|
| API number | API-004 |
| Feature category | 2. User Registration and Login |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/auth/register` |
| Python file / function | `backend/server.py` - `register_student` - route decorator at **line 613** |
| Authentication | None (public) |
| Required headers | Content-Type: application/json |
| Required parameters | None |
| Success status | **201** |
| DB collections | none on direct path; delegated path = users, screening_results, pre_skill_assessments |
| Data operation | None (direct) / CREATE (delegated) |
| Frontend usage | authApi.js `registerUser` / useAuth.js `register` exist but are marked 'legacy ... no longer used'; the active RegistrationPage uses validate + complete. |
| Depends on | Superseded by API-005 + API-006. |

**Request body**

```jsonc
{
  "username": "alice01", "email": "alice@example.com", "gender": "Female", "password": "Passw0rd!",
  "screening": {...}, "pre_skill": {...}
}   // only when BOTH screening and pre_skill are non-null does it delegate to /register/complete
```

**Success response**

```jsonc
Only via delegation: same body as API-006 (message, tier, access_token, student).
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 403 | `{"error": "Direct registration without screening and pre-skill assessment is not permitted. Please use /api/auth/register/complete."}` |
| 429 | `{"error": "Too many requests. Please try again later.", "retry_after": 37}  + `Retry-After` header` |


_Notes:_ Delegated path can additionally return every error of API-006. NOTE: both this function and `register_with_assessments` carry `@rate_limit('register', 5/60s)` so a delegated call increments the same bucket twice.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes (but effectively deprecated) |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | Partial (delegates) |
| Connects to MongoDB | Delegated |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No (legacy code only) |
| Unused / deprecated | DEPRECATED |

**Security notes:** Public. Double rate-limit increment on delegated path.

---

#### API-005 - Registration step 1 - validate details

**`POST /api/auth/register/validate`**

| Field | Value |
|---|---|
| API number | API-005 |
| Feature category | 2. User Registration and Login |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/auth/register/validate` |
| Python file / function | `backend/server.py` - `validate_registration` - route decorator at **line 661** |
| Authentication | None (public) |
| Required headers | Content-Type: application/json |
| Required parameters | None |
| Success status | **200** |
| DB collections | users (read) |
| Data operation | READ |
| Frontend usage | authApi.js `validateRegistration` -> useAuth.js `checkRegistration` -> RegistrationPage.jsx |
| Depends on | First call of sign-up; precedes API-006. |

**Request body**

```jsonc
{
  "username": "alice01",
  "email": "alice@example.com",
  "gender": "Female",
  "password": "Passw0rd!"
}
// username lower-cased, regex [a-z0-9_]{3,30}; email regex; password >= 8 chars; gender in {"Male","Female","Prefer not to say"}
```

**Success response**

```jsonc
{"valid": true}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 400 | `{"error": "Email is required"} | "Gender is required" | "Username is required" | "Password is required"` |
| 400 | `{"error": "Username must be 3-30 characters and use only letters, numbers, or underscores."}` |
| 400 | `{"error": "Please provide a valid email address."}` |
| 400 | `{"error": "Password must contain at least 8 characters."}` |
| 400 | `{"error": "Invalid gender"}` |
| 409 | `{"error": "Username already exists"} | {"error": "Email already exists"}` |
| 503 | `{"error": "Could not check the registration details."}` |
| 429 | `{"error": "Too many requests. Please try again later.", "retry_after": 37}  + `Retry-After` header` |


_Notes:_ Rate limit 10/60 s per IP (env RATELIMIT_REGISTER_VALIDATE_LIMIT).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Account enumeration via 409 (username / email existence disclosed) - mitigated only by 10/min/IP limit.

---

#### API-006 - Registration step 2 - complete (account + screening + pre-skill)

**`POST /api/auth/register/complete`**

| Field | Value |
|---|---|
| API number | API-006 |
| Feature category | 2. User Registration and Login |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/auth/register/complete` |
| Python file / function | `backend/server.py` - `register_with_assessments` - route decorator at **line 681** |
| Authentication | None (public) |
| Required headers | Content-Type: application/json |
| Required parameters | None |
| Success status | **201** |
| DB collections | users (insert), screening_results (insert), pre_skill_assessments (insert); rollback deletes from screening_results, pre_skill_assessments, users |
| Data operation | CREATE (with compensating DELETE on failure) |
| Frontend usage | authApi.js `completeRegistration` -> useAuth.js `registerWithAssessments` -> RegistrationPage.jsx popups |
| Depends on | After API-005. Returns access_token, so API-007 is NOT required before authenticated calls. |

**Request body**

```jsonc
{
  "username": "alice01", "email": "alice@example.com", "gender": "Female", "password": "Passw0rd!",
  "screening": {
    "phq9": [0,0,0,0,0,0,0,0,0],          // 9 ints, each 0-3
    "gad7": [0,0,0,0,0,0,0],              // 7 ints, each 0-3
    "functional": 0,                       // int 0-3, REQUIRED only if sum(phq9) > 0
    "asq": [false,false,false,false],      // 4 booleans
    "asqNow": false,                       // bool, REQUIRED only if any asq is true
    "context": {"in_care":"no","recent_crisis":"no","substance_coping":"never","feels_safe":"yes"}   // optional; unknown keys/values ignored
  },
  "pre_skill": {                           // ALL 9 keys required; conf in "1".."5"; q* in "a".."d"
    "conf": "3", "q03": "a", "q04": "a", "q09": "a", "q10": "a", "q14": "a", "q16": "a", "q17": "a", "q19": "a"
  }
}
```

**Success response**

```jsonc
{
  "message": "Registration successful.",
  "tier": "green",
  "access_token": "<JWT>",
  "student": {"id": "665f...", "student_id": "STU-1A2B3C4D", "username": "alice01", "email": "alice@example.com", "role": "student", "gender": "Female"}
}   // tier is "green" or "amber" only; scores are never returned
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 400 | `Any API-005 field error, or {"error": "Screening answers are required."} | "Invalid PHQ-9 answers." | "Invalid GAD-7 answers." | "Invalid functional-difficulty answer." | "Invalid safety-question answers." | "Pre-skill assessment answers are required." | "Please answer all 9 questions." | "Invalid confidence rating." | "Invalid pre-skill assessment answers."` |
| 403 | `{"error": "Based on your answers, please speak with a counselor before registering. Nothing was saved.", "tier": "red"}  // red = any ASQ yes OR PHQ-9>=20 OR GAD-7>=15` |
| 409 | `{"error": "Username already exists"} | "Email already exists" | "Username or email already exists"` |
| 503 | `{"error": "Could not create the student account."} | {"error": "Could not complete registration. Please try again."}  (rollback of assessments+user attempted)` |
| 429 | `{"error": "Too many requests. Please try again later.", "retry_after": 37}  + `Retry-After` header` |


_Notes:_ Rate limit 5/60 s per IP (shared 'register' bucket). Amber: PHQ-9>=10 or GAD-7>=10 or PHQ-9 item 9 > 0.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | Yes (extensive) |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Mismatch: frontend comment says 'no token' but backend returns `access_token` (frontend ignores it). Public endpoint creates accounts + issues JWT. Pre-skill answer key is server-side (good). Non-atomic multi-collection write (best-effort rollback).

---

#### API-007 - Login

**`POST /api/auth/login`**

| Field | Value |
|---|---|
| API number | API-007 |
| Feature category | 2. User Registration and Login |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/auth/login` |
| Python file / function | `backend/server.py` - `login_student` - route decorator at **line 763** |
| Authentication | None (public) |
| Required headers | Content-Type: application/json |
| Required parameters | None |
| Success status | **200** |
| DB collections | users (read; may update student_id for legacy users) |
| Data operation | READ |
| Frontend usage | authApi.js `loginUser` -> useAuth.js `login` -> LoginPage.jsx |
| Depends on | Source of the Bearer token for all authenticated APIs. |

**Request body**

```jsonc
{
  "username": "alice01",
  "password": "Passw0rd!"
}   // username is trimmed + lower-cased
```

**Success response**

```jsonc
{
  "message": "Login successful.",
  "access_token": "<JWT HS256, 24h default>",
  "student": {"id": "665f...", "student_id": "STU-1A2B3C4D", "name": null, "username": "alice01", "email": "alice@example.com", "role": "student", "gender": "Female", "age_group": "16-18 years"}
}   // gender only for role=student; age_group only if set; admin accounts have no gender
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 400 | `{"error": "Username and password are required."}` |
| 401 | `{"error": "Invalid username or password."}` |
| 403 | `{"error": "Your account is on hold until you have spoken with a counselor."}  // account_status == "on_hold"` |
| 503 | `{"error": "Could not complete login."}` |
| 429 | `{"error": "Too many requests. Please try again later.", "retry_after": 37}  + `Retry-After` header` |


_Notes:_ Rate limit 10/60 s per IP (RATELIMIT_LOGIN_LIMIT). JWT payload: jti, sub (Mongo _id), student_id, username, email, role, iat, exp. Nothing in the inspected code sets `account_status='on_hold'` (read-only check) - how it is set is NOT VERIFIED.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | Yes (presence only) |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Identical 401 for unknown user and bad password (good). Rate limiting is per IP only (no per-account lockout). `student["password_hash"]` KeyError would 500 for malformed user docs.

---

### 3. User Profile and Management

#### API-008 - Get user by ID

**`GET /api/users/<user_id>`**

| Field | Value |
|---|---|
| API number | API-008 |
| Feature category | 3. User Profile and Management |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/users/<user_id>` |
| Python file / function | `backend/server.py` - `get_user` - route decorator at **line 882** |
| Authentication | Required (Bearer). Owner or admin. |
| Required headers | Authorization: Bearer <token> |
| Required parameters | Path: user_id = Mongo ObjectId string (users._id) |
| Success status | **200** |
| DB collections | users, revoked_tokens (read) |
| Data operation | READ |
| Frontend usage | Not used. |
| Depends on | Login (API-007). |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"user": {"id": "665f...", "name": null, "username": "alice01", "email": "alice@example.com", "role": "student", "gender": "Female"}}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 403 | `{"error": "You do not have permission to view this user."}` |
| 404 | `{"error": "User was not found."}` |
| 400 | `{"error": "Invalid user ID."}` |
| 503 | `{"error": "Could not load user details."}` |


_Notes:_ Ownership compares `user_id` with `g.user_id` (Mongo _id), NOT the public `student_id`. Non-owner non-admin always gets 403 before ID validation.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | Yes (owner-or-admin) |
| Validates request data | ObjectId only |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** IDOR protected. Admin can read any user (email exposed).

---

#### API-009 - Update user by ID

**`PUT /api/users/<user_id>`**

| Field | Value |
|---|---|
| API number | API-009 |
| Feature category | 3. User Profile and Management |
| HTTP method | PUT |
| Complete URL | `http://localhost:5000/api/users/<user_id>` |
| Python file / function | `backend/server.py` - `update_user -> update_user_profile` - route decorator at **line 951** |
| Authentication | Required (Bearer). Owner or admin. |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | Path: user_id (Mongo ObjectId) |
| Success status | **200** |
| DB collections | users (read + update) |
| Data operation | UPDATE |
| Frontend usage | Not used directly (frontend uses PUT /api/profile). |
| Depends on | Login (API-007). |

**Request body**

```jsonc
{
  "name": "Alice A.",
  "email": "new@example.com",
  "gender": "Female",
  "age_group": "16-18 years"
}
// At least one of the four. Allowed age_group: "Below 16 years","16-18 years","19-21 years","22-25 years","26+ years". gender/age_group only for role=student. Body keys role,password,password_hash,created_at,_id => 400. Other unknown keys (e.g. username) are silently ignored.
```

**Success response**

```jsonc
{"user": {"id": "665f...", "name": "Alice A.", "username": "alice01", "email": "new@example.com", "role": "student", "gender": "Female", "age_group": "16-18 years"}}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 403 | `{"error": "You do not have permission to update this user."}` |
| 400 | `{"error": "Invalid user ID."} | "Name cannot be empty." | "Please provide a valid email address." | "Invalid gender" | "Invalid age group" | "Protected user fields cannot be changed." | "At least one profile field is required."` |
| 404 | `{"error": "User was not found."}` |
| 409 | `{"error": "That email address is already registered."}` |
| 503 | `{"error": "Could not update user profile."}` |


_Notes:_ Email duplicate relies on unique index uq_users_email (DuplicateKeyError -> 409).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | Yes (owner-or-admin) |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Mass-assignment guarded by allow-list. Email change does not require re-authentication or verification. Existing JWT keeps old email claim.

---

#### API-010 - Update own profile

**`PUT /api/profile`**

| Field | Value |
|---|---|
| API number | API-010 |
| Feature category | 3. User Profile and Management |
| HTTP method | PUT |
| Complete URL | `http://localhost:5000/api/profile` |
| Python file / function | `backend/server.py` - `update_profile -> update_user_profile` - route decorator at **line 959** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | None |
| Success status | **200** |
| DB collections | users (read + update) |
| Data operation | UPDATE |
| Frontend usage | authApi.js `updateProfile` -> components/common/EditProfileModal.jsx |
| Depends on | Login (API-007). |

**Request body**

```jsonc
{
  "name": "Alice A.",
  "age_group": "16-18 years"
}   // same field rules as API-009
```

**Success response**

```jsonc
{"user": {...public user...}}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `Same messages as API-009` |
| 409 | `{"error": "That email address is already registered."}` |
| 503 | `{"error": "Could not update user profile."}` |


_Notes:_ Always targets the authenticated user's own _id (no IDOR surface).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Low.

---

#### API-011 - Get own profile

**`GET /api/profile`**

| Field | Value |
|---|---|
| API number | API-011 |
| Feature category | 3. User Profile and Management |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/profile` |
| Python file / function | `backend/server.py` - `get_profile` - route decorator at **line 965** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | users (read) |
| Data operation | READ |
| Frontend usage | Not used. |
| Depends on | Login (API-007). |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
Same as GET /api/auth/me ({"student": {...}})
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Could not load student details."}` |


_Notes:_ Delegates to `get_current_student()`.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Response key is `student` here but `user` for PUT /api/profile (inconsistent contract).

---

### 4. Student Screening and Eligibility

#### API-012 - Submit re-screening (after 24h safety pause)

**`POST /api/safety/screening`**

| Field | Value |
|---|---|
| API number | API-012 |
| Feature category | 4. Student Screening and Eligibility |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/safety/screening` |
| Python file / function | `backend/server.py` - `submit_safety_screening` - route decorator at **line 1271** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | None |
| Success status | **200** |
| DB collections | student_safety_status (read/update), safety_events (count read), safety_rescreenings (insert) |
| Data operation | CREATE (rescreening record) + UPDATE (status) |
| Frontend usage | chatApi.js `submitSafetyScreening` -> ChatPage.jsx, GeneralEmpathyChatPage.jsx |
| Depends on | Requires prior restriction: API-016/API-018 x3 flagged messages -> 24 h -> GET API-027 shows screening_required. |

**Request body**

```jsonc
{
  "phq9": [0,0,0,0,0,0,0,0,0],
  "gad7": [0,0,0,0,0,0,0],
  "functional": 0,
  "asq": [false,false,false,false],
  "asqNow": false,
  "context": {"in_care":"no"}
}   // Top-level object (NOT nested under "screening"). Same scoring/validation as registration screening.
```

**Success response**

```jsonc
{
  "safety": true,
  "restriction_active": false,
  "screening_required": false,
  "qualifying_event_count": 0,
  "restriction_started_at": null,
  "restriction_expires_at": null,
  "counsellor_contacts": [],
  "urgent_guidance": "If you may act on these thoughts or are in immediate danger, call local emergency services ...",
  "message": "Chat access is available.",
  "screening_tier": "green",
  "access_restored": true
}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 423 | `{... status payload ..., "error": "The screening becomes available after the 24-hour safety pause expires."}` |
| 409 | `{... status payload ..., "error": "A screening assessment is not currently required."}` |
| 400 | `{"error": "Invalid PHQ-9 answers."} etc. (see API-006)` |
| 503 | `{"error": "Safety service is currently unavailable."} | "Could not verify screening eligibility." | "Could not save the screening result."` |


_Notes:_ Only usable when `screening_required` is true (i.e. restriction expired). Red tier => screening_required stays true, access_restored=false (student may resubmit immediately). Practically testable only after seeding a restriction (3 flagged chat messages + 24 h, or editing student_safety_status.restriction_expires_at in a TEST DB).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No (controls chatbot access only) |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Client self-reported scores unlock chat access (by design). Not rate limited. Raw screening answers stored in safety_rescreenings (sensitive).

---

### 5. Skills and Curriculum Content

#### API-013 - List skills

**`GET /api/content/skills`**

| Field | Value |
|---|---|
| API number | API-013 |
| Feature category | 5. Skills and Curriculum Content |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/content/skills` |
| Python file / function | `backend/server.py` - `list_content_skills` - route decorator at **line 465** |
| Authentication | None (public) |
| Required headers | none |
| Required parameters | None |
| Success status | **200** |
| DB collections | none (JSON file in memory) |
| Data operation | READ |
| Frontend usage | contentApi.js `getSkills` -> Topbar.jsx, ChatPage.jsx, ContentPage.jsx |
| Depends on | None. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"skills": [{"skill_id": "skill_01", "title": "Calming the Body and Mind", "description": "..."}, ... 8 skills]}
```

**Error responses**

_(none defined)_


_Notes:_ No error branches. Data from output/content_skills.json (or CONTENT_KB_PATH) loaded at import; no MongoDB.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | No |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | No (static) |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Public by design (curriculum).

---

#### API-014 - Get skill detail

**`GET /api/content/skills/<skill_id>`**

| Field | Value |
|---|---|
| API number | API-014 |
| Feature category | 5. Skills and Curriculum Content |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/content/skills/<skill_id>` |
| Python file / function | `backend/server.py` - `get_content_skill` - route decorator at **line 470** |
| Authentication | None (public) |
| Required headers | none |
| Required parameters | Path: skill_id e.g. skill_01 .. skill_08 |
| Success status | **200** |
| DB collections | none (JSON file) |
| Data operation | READ |
| Frontend usage | contentApi.js `getSkill` -> ChatPage.jsx, ContentPage.jsx, QuizPage.jsx |
| Depends on | None (skill ids from API-013). |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"skill_id": "skill_01", "title": "...", "description": "...", "objectives": [{"objective_id": "obj_01_01", "id": "obj_01_01", "objective_title": "...", "learning_content": [...], "activities": [...], "videos": [...], "quiz": {"item_id": "quiz_01_01", "type": "quiz", "passing_score": 90, "questions": [{"question_id": "q_01_01_01", "question": "...", "options": [...], "answer": "...", "explanation": "..."}]}, "reflection": {...}, "required_items": [...]}], "learning_objectives": [...], "activities": [...], "videos": [...], "quizzes": [...], "definitions": ..., "examples": ..., "instructions": ..., "key_concepts": ..., "resources": ..., "summary": ...}   // shape abbreviated; whole normalized skill document
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 404 | `{"error": "Skill was not found."}` |

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | Lookup only |
| Connects to MongoDB | No |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** HIGH: public response contains quiz `answer` keys (verified: 15/15 authored quiz questions in content_skills.json have `answer`). Anyone (no login) can read all correct answers.

---

### 6. Learning Objectives

#### API-015 - Get progress/curriculum structure

**`GET /api/progress/structure`**

| Field | Value |
|---|---|
| API number | API-015 |
| Feature category | 6. Learning Objectives |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/progress/structure` |
| Python file / function | `backend/server.py` - `progress_structure` - route decorator at **line 1815** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | none (output/progress_structure.json + content_skills.json merged at startup) |
| Data operation | READ |
| Frontend usage | progressApi.js `getProgressStructure` -> ProgressPage.jsx |
| Depends on | Login (API-007). Use first to discover valid IDs. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"version": "...", "source": "...", "item_types": {...}, "chapters": [{"chapter_id": "skill_01", "title": "Skill 1: Calming the Body and Mind", "objectives": [{"objective_id": "obj_01_01", "title": "...", "page": 1, "required_item_ids": ["content_01_01","activity_01_01","video_01_01","quiz_01_01","chat_practice_obj_01_01"], "items": [{"item_id": "quiz_01_01", "type": "quiz", "passing_score": 90, "questions": [{"question_id": "...", "question": "...", "options": [...], "answer": "...", "explanation": "..."}]}]}]}], "summary": {...}}   // abbreviated
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 500 | `{"error": "Could not load progress structure."}` |


_Notes:_ Defines the canonical skill -> objective -> item hierarchy (8 skills, 46 objectives, items text/activity/video/quiz/reflection/practice). Authoritative source for valid skill_id/objective_id/item_id used by API-025/026.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | No |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes (bare except -> 500) |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** HIGH: every authenticated student receives quiz answer keys for server-graded quizzes.

---

### 7. General Empathy Chatbot

#### API-016 - General empathy chat

**`POST /api/general-empathy-chat`**

| Field | Value |
|---|---|
| API number | API-016 |
| Feature category | 7. General Empathy Chatbot |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/general-empathy-chat` |
| Python file / function | `backend/server.py` - `general_empathy_chat` - route decorator at **line 1017** |
| Authentication | Required (Bearer) + rate limit 30/60 s (RATELIMIT_CHAT_LIMIT) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json<br>Idempotency-Key: <optional> |
| Required parameters | None |
| Success status | **200** |
| DB collections | student_safety_status (r/w), safety_events (insert if flagged), learning_interactions (insert; read for history hydrate), conversations (upsert) |
| Data operation | CREATE (interaction, conversation turn, safety event) / READ |
| Frontend usage | generalEmpathyApi.js `sendGeneralEmpathyMessage` -> pages/GeneralEmpathyChatPage.jsx |
| Depends on | Login; creating a conversation first (API-020) is optional. Safety state from API-027. |

**Request body**

```jsonc
{
  "message": "I felt left out at lunch today.",     // required string, trimmed, <= 4000 chars
  "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}],   // optional list <= 20; role in {user,assistant}; content non-empty <= 4000
  "conversation_id": "conv-abc123",                  // optional; default "default"
  "request_id": "uuid-1"                              // optional idempotency key for safety events
}
```

**Success response**

```jsonc
{"response": "That sounds painful ...", "conversation_id": "conv-abc123"}
// OR the safety-flag payload (HTTP 200):
{
  "safety": true,
  "risk_level": "high",
  "qualifying_event_count": 1,
  "restriction_active": false,
  "screening_required": false,
  "message": "Thank you for telling me. You deserve immediate, real-world support. ...",
  "counsellor_contacts": [],
  "urgent_guidance": "..."
}   // HTTP 200 (NOT an error code). risk_level "immediate" changes the message; after the 3rd qualifying event restriction_active=true and restriction_expires_at is added.
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `{"error": "A JSON object is required."} | "Please enter a message." | "Messages must be 4000 characters or fewer." | "Conversation history must contain at most 20 messages." | "Each history message must have a user or assistant role and non-empty content of 4000 characters or fewer."` |
| 423 | `{   "safety": true,   "restriction_active": false,   "screening_required": false,   "qualifying_event_count": 0,   "restriction_started_at": null,   "restriction_expires_at": null,   "counsellor_contacts": [],   "urgent_guidance": "If you may act on these thoughts or are in immediate danger, call local emergency services ...",   "message": "Chatbot access is temporarily paused for your safety. ...",   "error": "Chatbot access is temporarily restricted." } // or error "A screening assessment is required before chatbot access can be restored." when screening_required=true` |
| 429 | `{"error": "Too many requests. Please try again later.", "retry_after": 37}  + `Retry-After` header` |
| 503 | `{"error": "Safety service is currently unavailable."} | "Could not verify chatbot safety status." | "Could not save the safety event." | "The empathy-support service is currently unavailable."  (Gemini failure; fallback_on_error=False)` |


_Notes:_ Order: auth -> rate limit(inner) -> validation -> safety status (423) -> keyword risk detection (200 safety payload, event stored) -> Gemini. Needs GEMINI_API_KEY.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Yes (strong) |
| Connects to MongoDB | Yes |
| Calls Gemini / external | YES - Gemini (GeneralEmpathyAgent) |
| Modifies student progress | No (does not touch student_progress) |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Per-IP (not per-user) limit. Raw flagged messages stored in safety_events. Conversation state held in per-process memory (gunicorn workers=2) with DB hydration fallback.

---

#### API-017 - SEEK skill recommendations from empathy chat

**`POST /api/general-empathy-chat/recommendations`**

| Field | Value |
|---|---|
| API number | API-017 |
| Feature category | 7. General Empathy Chatbot |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/general-empathy-chat/recommendations` |
| Python file / function | `backend/server.py` - `general_empathy_recommendations` - route decorator at **line 1159** |
| Authentication | Required (Bearer) + rate limit 30/60 s (RATELIMIT_RECOMMENDATIONS_LIMIT) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | None |
| Success status | **200** |
| DB collections | student_safety_status, safety_events (insert if a user turn is flagged), learning_interactions (read) |
| Data operation | READ (+ CREATE safety event when flagged) |
| Frontend usage | generalEmpathyApi.js `getLearningRecommendations` -> GeneralEmpathyChatPage.jsx |
| Depends on | After API-016 produced conversation history. |

**Request body**

```jsonc
{
  "history": [{"role": "user", "content": "I get anxious before exams"}, {"role": "assistant", "content": "..."}],   // optional list <= 20, same rules as chat
  "conversation_id": "conv-abc123",     // optional; used to load stored history when history is empty
  "request_id": "uuid-2"                 // optional
}
```

**Success response**

```jsonc
{"status": "success", "recommendations": [{"skill_id": "skill_01", "skill_title": "...", "objective_id": "obj_01_01", "objective_title": "...", "relevance_explanation": "...", "learning_opportunity": "...", "confidence_score": 0.82}]}
// or {"status": "no_recommendations", "recommendations": []}
// or safety-flag payload (HTTP 200, see API-016)
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `{"error": "A JSON object is required."} | "Conversation history must be a list." | "Conversation history must contain at most 20 messages." | "Each history message must have ..."` |
| 423 | `{   "safety": true,   "restriction_active": false,   "screening_required": false,   "qualifying_event_count": 0,   "restriction_started_at": null,   "restriction_expires_at": null,   "counsellor_contacts": [],   "urgent_guidance": "If you may act on these thoughts or are in immediate danger, call local emergency services ...",   "message": "Chatbot access is temporarily paused for your safety. ...",   "error": "Chatbot access is temporarily restricted." } // or error "A screening assessment is required before chatbot access can be restored." when screening_required=true` |
| 429 | `{"error": "Too many requests. Please try again later.", "retry_after": 37}  + `Retry-After` header` |
| 503 | `{"error": "Safety service is currently unavailable."} | "Could not verify chatbot safety status." | "Could not save the safety event." | "The learning recommendation service is currently unavailable."` |


_Notes:_ Max 2 recommendations (service default). Gemini is optional; deterministic engine used when Gemini unavailable.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | Optional Gemini (LearningRecommendationService) |
| Modifies student progress | No |
| Error handling | Yes (generic Exception -> 503) |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Each call re-scans history; a flagged user turn creates a NEW safety event unless a stable request_id/Idempotency-Key is sent, so repeated calls can push a student toward the 3-event restriction.

---

### 8. SEEK Learning Chatbot

#### API-018 - SEEK learning chat (agent orchestrated)

**`POST /api/learning-response`**

| Field | Value |
|---|---|
| API number | API-018 |
| Feature category | 8. SEEK Learning Chatbot |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/learning-response` |
| Python file / function | `backend/server.py` - `learning_response` - route decorator at **line 1309** |
| Authentication | Required (Bearer) + rate limit 30/60 s (RATELIMIT_CHAT_LIMIT) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | None |
| Success status | **200** |
| DB collections | student_safety_status, safety_events (if flagged), learning_interactions (insert), conversations (upsert), student_progress (learning_events: status 'introduced' when an activity is recommended) |
| Data operation | CREATE (interaction) + UPDATE (student_progress.learning_events 'introduced', no completion) |
| Frontend usage | chatApi.js `sendMessage` -> hooks/useChat.js, pages/ChatPage.jsx |
| Depends on | Login; optional API-020 (conversation); progress items later completed via API-026/025. |

**Request body**

```jsonc
{
  "question": "How do I calm down before an exam?",   // required, non-empty (NO max length)
  "answer_style": "short",                              // optional "short"|"long" (default "short")
  "conversation_id": "conv-abc123",                     // optional, default "default"
  "request_id": "uuid-3",                               // optional
  "history": [{"role": "user", "content": "..."}]       // optional, any list; not validated at HTTP layer
}
```

**Success response**

```jsonc
// Tutor path (learning_path_selected)
{
  "answer": "...", "educational_response": "...", "response": "...",
  "steps": [{...}], "suggested_questions": ["..."],
  "skill_id": "skill_01", "objective_id": "obj_01_01", "is_fallback": false, "metadata": {},
  "active_agent": "tutor_agent", "role": "tutor_agent", "conversation_id": "conv-abc123",
  "interaction_id": "6660...",
  "learning_context": {"student_question": "...", "detected_emotion": "...", "detected_terms": [], "status": "learning_path_selected",
                       "skill": {...}, "learning_objective": {...}, "recommended_activity": {"id": "...", "progress_item_id": "...", "progress_objective_id": "...", "progress_item_type": "..."}, "answer_style": "short"}
}
// Greeting path: active_agent "system", learning_context.status "greeting", steps [], NO interaction_id.
// Emotional path: active_agent "general_empathy_agent", status "emotional_support", interaction_id present.
// Safety-flag path: payload of API-016 (HTTP 200).
// Exact step/skill/objective sub-shapes depend on agents + Gemini: NOT VERIFIED beyond top-level keys.
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `{"error": "Invalid answer style."} | {"error": "Please enter a question."}` |
| 423 | `{   "safety": true,   "restriction_active": false,   "screening_required": false,   "qualifying_event_count": 0,   "restriction_started_at": null,   "restriction_expires_at": null,   "counsellor_contacts": [],   "urgent_guidance": "If you may act on these thoughts or are in immediate danger, call local emergency services ...",   "message": "Chatbot access is temporarily paused for your safety. ...",   "error": "Chatbot access is temporarily restricted." } // or error "A screening assessment is required before chatbot access can be restored." when screening_required=true` |
| 429 | `{"error": "Too many requests. Please try again later.", "retry_after": 37}  + `Retry-After` header` |
| 503 | `{"error": "Safety service is currently unavailable."} | "Could not verify chatbot safety status." | "Could not save the safety event." | "Could not save the learning interaction."` |
| 403 | `{"error": "Security violation: Authenticated student ID does not match request ID."}  (orchestrator guard; unreachable via HTTP because both IDs come from the token)` |


_Notes:_ Orchestrator pipeline: AgentRouter -> (Greeting | EmotionalSupport/GeneralEmpathy | LearningPlanner -> Tutor) with fallback to legacy `answer_student_question`. Tutor/Planner/Empathy agents call Gemini (GEMINI_API_KEY).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Partial (no length cap, history unchecked) |
| Connects to MongoDB | Yes |
| Calls Gemini / external | YES - Gemini |
| Modifies student progress | Partially (records 'introduced' learning event; never marks complete) |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** No max question length (cost/abuse; only 30 req/min/IP). `history` unvalidated list of arbitrary dicts. Prompt-injection surface (LLM) - NOT VERIFIED mitigations beyond safety keyword check.

---

### 9. Agent and Orchestrator APIs

_No endpoint exists for this category._ No dedicated route. Orchestrator is invoked internally by API-018 (`orchestrate_turn`) and API-025 (agent mode `complete_objective_http`).

### 10. Conversation and Chat History

#### API-019 - List learning interactions (chat history)

**`GET /api/learning-history`**

| Field | Value |
|---|---|
| API number | API-019 |
| Feature category | 10. Conversation and Chat History |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/learning-history` |
| Python file / function | `backend/server.py` - `learning_history` - route decorator at **line 1379** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | Query: conversation_id (optional) |
| Success status | **200** |
| DB collections | learning_interactions (read) |
| Data operation | READ |
| Frontend usage | chatApi.js `getLearningHistory` -> ChatHistoryPage.jsx |
| Depends on | Populated by API-016/018. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"interactions": [{"student_id": "STU-1A2B3C4D", "conversation_id": "conv-abc123", "question": "...", "detected_emotion": "...", "detected_terms": [], "status": "learning_path_selected", "selected_skill": {...}, "learning_objective": {...}, "recommended_activity": {...}, "response": "...", "learning_steps": [...], "timestamp": "Mon, 01 Dec 2025 05:12:00 GMT"}]}   // newest first, limit 100, `_id` excluded
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Could not load learning history."}` |


_Notes:_ Always scoped to authenticated student_id.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | No |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Safe (scoped). Response omits `_id`, so admins cannot get interaction IDs from here for API-031 (they come from chat responses).

---

#### API-020 - Create conversation

**`POST /api/conversations`**

| Field | Value |
|---|---|
| API number | API-020 |
| Feature category | 10. Conversation and Chat History |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/conversations` |
| Python file / function | `backend/server.py` - `create_conversation` - route decorator at **line 1398** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | None |
| Success status | **201** |
| DB collections | conversations (read + insert) |
| Data operation | CREATE |
| Frontend usage | chatApi.js `createConversation` -> ChatPage.jsx, GeneralEmpathyChatPage.jsx |
| Depends on | Login. conversation_id is later passed to API-016/018/022. |

**Request body**

```jsonc
{
  "conversation_id": "conv-abc123",   // optional string, stripped length <= 128; omitted/empty => "conv-<uuid hex>"
  "title": "New Chat",                 // optional, truncated to 120
  "mode": "unified"                    // optional, truncated to 40 (e.g. "unified","general_empathy")
}
```

**Success response**

```jsonc
{"conversation": {"conversation_id": "conv-9f...", "student_id": "STU-1A2B3C4D", "title": "New Chat", "mode": "unified", "message_count": 0, "last_message": "", "created_at": "...", "updated_at": "..."}, "conversation_id": "conv-9f..."}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `{"error": "A JSON object is required."} | {"error": "Invalid conversation_id."}` |
| 503 | `{"error": "Could not create conversation."}` |


_Notes:_ Idempotent: if (student_id, conversation_id) already exists the existing document is returned with 201 and nothing is inserted.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** No cap on number of conversations per student; no rate limit.

---

#### API-021 - List conversations

**`GET /api/conversations`**

| Field | Value |
|---|---|
| API number | API-021 |
| Feature category | 10. Conversation and Chat History |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/conversations` |
| Python file / function | `backend/server.py` - `list_conversations` - route decorator at **line 1425** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | conversations (read) |
| Data operation | READ |
| Frontend usage | chatApi.js `listConversations` -> ChatHistoryPage.jsx |
| Depends on | API-020 / chats. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"conversations": [{"conversation_id": "conv-9f...", "student_id": "STU-...", "title": "...", "mode": "unified", "message_count": 4, "last_message": "...", "created_at": "...", "updated_at": "..."}]}   // newest first, max 50
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Could not load conversations."}` |

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Scoped to student.

---

#### API-022 - Get conversation with messages

**`GET /api/conversations/<conversation_id>`**

| Field | Value |
|---|---|
| API number | API-022 |
| Feature category | 10. Conversation and Chat History |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/conversations/<conversation_id>` |
| Python file / function | `backend/server.py` - `get_conversation` - route decorator at **line 1436** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | Path: conversation_id |
| Success status | **200** |
| DB collections | conversations, learning_interactions (read) |
| Data operation | READ |
| Frontend usage | chatApi.js `getConversation` -> ChatPage.jsx |
| Depends on | API-020 or any chat call that created a conversation. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"conversation": {...}, "messages": [ {learning_interactions documents, `_id` excluded, oldest first, max 200} ]}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `{"error": "Conversation ID is required."}  (blank/whitespace id)` |
| 404 | `{"error": "Conversation not found."}` |
| 503 | `{"error": "Could not load conversation."}` |


_Notes:_ Filter is {student_id, conversation_id} so other students' conversations return 404.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Minimal |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** IDOR-safe (student-scoped query).

---

### 11. Learning Progress

#### API-023 - Get progress for one skill

**`GET /api/progress/<skill_id>`**

| Field | Value |
|---|---|
| API number | API-023 |
| Feature category | 11. Learning Progress |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/progress/<skill_id>` |
| Python file / function | `backend/server.py` - `student_progress` - route decorator at **line 1450** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | Path: skill_id (skill_01..skill_08). Any string accepted. |
| Success status | **200** |
| DB collections | student_progress (read) |
| Data operation | READ |
| Frontend usage | progressApi.js `getProgress` / `getAllSkillProgress` -> ChatPage, ContentPage, ProgressPage, SkillCard |
| Depends on | Login; IDs from API-015/013. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{
  "student_id": "STU-1A2B3C4D", "skill_id": "skill_01",
  "completed_item_ids": ["activity_01_01"], "completed_objective_ids": [],
  "learning_events": [{...}], "quiz_scores": {"quiz_01_01": 100}, "quiz_attempts": [{"item_id": "quiz_01_01", "score": 100, "timestamp": "..."}],
  "next_recommended_learning_objective": {"id": "obj_01_01", "title": "...", "content": "..."},
  "skill": {"skill_id": "skill_01", "title": "...", "progress": 12.5, "completed_items": 0, "total_items": 6, "objectives": [{"objective_id": "obj_01_01", "title": "...", "progress": 40.0, "completed_items": 2, "total_items": 5, "completed": false, "activity_completed": true, "quiz_passed": false, "required_item_ids": [...], "missing_required_item_ids": [...]}]},
  "objectives": [ ...same list as skill.objectives... ]
}   // unknown skill_id => default empty progress, "skill": null, "objectives": []
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Could not load student progress."}` |


_Notes:_ Read-only (does not upsert).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | No (skill_id unchecked) |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No (read) |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Student-scoped. Route `/api/progress/structure` is static so it is not captured by this dynamic rule. A skill_id of 'report' (see constants.js PROGRESS_REPORT) would be treated as an unknown skill.

---

#### API-024 - Get overall progress

**`GET /api/progress`**

| Field | Value |
|---|---|
| API number | API-024 |
| Feature category | 11. Learning Progress |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/progress` |
| Python file / function | `backend/server.py` - `all_student_progress` - route decorator at **line 1803** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | student_progress (read) |
| Data operation | READ |
| Frontend usage | progressApi.js `getOverallProgress` -> StudentDashboard.jsx, ProgressPage.jsx |
| Depends on | Login. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"overall_progress": 3.1, "completed_items": 0, "total_learning_items": 8, "skills": [{"skill_id": "skill_01", "title": "...", "progress": 12.5, "completed_items": 0, "total_items": 6, "objectives": [{...}]}]}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Could not load student progress."}` |


_Notes:_ Dashboard data source (percentages are objective-based).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No (read) |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Scoped. Also serves as the student dashboard analytics endpoint.

---

### 12. Objective Completion

#### API-025 - Complete learning objective

**`POST /api/objectives/<objective_id>/complete`**

| Field | Value |
|---|---|
| API number | API-025 |
| Feature category | 12. Objective Completion |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/objectives/<objective_id>/complete` |
| Python file / function | `backend/server.py` - `complete_objective -> _legacy_complete_objective | orchestrator.complete_objective_http` - route decorator at **line 1979** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | Path: objective_id e.g. obj_01_01 |
| Success status | **200** |
| DB collections | student_progress (read + update/upsert), learning_interactions (read for quick-check) |
| Data operation | UPDATE (completed_objective_ids) |
| Frontend usage | progressApi.js `completeObjective` -> ChatPage.jsx |
| Depends on | Requires API-026 completions (activity + quiz) first; interaction_id from API-018 for chatbot path. |

**Request body**

```jsonc
// DEFAULT mode (ENABLE_AGENT_OBJECTIVE_COMPLETION false/unset)
{
  "skill_id": "skill_01",                     // required, must contain objective_id
  "source": "chatbot",                         // optional; "chatbot" enables quick-check path
  "quick_check_answer": true,                  // bool|str; chatbot path only
  "interaction_id": "6660..."                  // chatbot path: interaction that produced the practice_check
}
// AGENT mode (env ENABLE_AGENT_OBJECTIVE_COMPLETION=true|1|yes)
{
  "skill_id": "skill_01", "student_id": "STU-1A2B3C4D",   // student_id optional; must equal token's student_id
  "source": "skills_page", "submission_type": "quiz|quick_check|reflection",
  "quiz_score": 95, "quick_check_answer": "...", "student_answer": "...", "reflection_text": "...",
  "interaction_id": "...", "item_id": "...", "item_type": "..."
}
```

**Success response**

```jsonc
{"student_id": "STU-...", "skill_id": "skill_01", "completed_item_ids": [...], "completed_objective_ids": ["obj_01_01"], "learning_events": [...], "quiz_scores": {...}, "quiz_attempts": [...], "next_recommended_learning_objective": {"id": "obj_01_02", "title": "...", "content": "..."} | null, "updated_at": "..."}   // full student_progress document (without _id). In agent mode an already-completed objective returns the existing document (idempotent).
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `{"error": "A valid skill_id and learning objective are required."}  (agent mode may also return {"error": "Evaluation error: ..."})` |
| 422 | `{"error": "Complete the objective activity and pass its quiz before completing this objective.", "completed": false, "objective_id": "obj_01_01", "required_item_ids": [...], "completed_item_ids": [...], "missing_item_ids": [...], "missing_completion_conditions": ["activity","quiz"]} // other error texts: "A correct, verified understanding check is required to complete this objective." | "Complete the objective activity before completing this objective." | "Objective cannot be marked complete from reflection text alone." (agent)` |
| 403 | `{"error": "Security violation: Target student_id does not match authenticated identity."}  (agent mode only)` |
| 503 | `{"error": "Could not update student progress."}` |


_Notes:_ Default mode requires activity item completed AND a quiz item completed with score>=90 (via API-026), OR (source=chatbot AND verified quick-check AND activity completed). Which mode is active in the deployed environment is NOT VERIFIED (.env not read; default false).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No (identity check only) |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No (AssessmentAgent in agent mode - Gemini use NOT VERIFIED) |
| Modifies student progress | YES (completed_objective_ids, next objective) |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Quick-check correctness is judged against `practice_check.correct_answer` stored in the interaction - if that field is sent to the client in `steps`, completion can be forged (NOT VERIFIED). Default mode ignores body.student_id (safe); agent mode enforces equality (safe). Combined with public quiz answer keys (API-014/015) the gating can be bypassed.

---

### 13. Learning Activities

#### API-026 - Complete learning item (activity / video / quiz / text / reflection)

**`POST /api/progress/item-complete`**

| Field | Value |
|---|---|
| API number | API-026 |
| Feature category | 13. Learning Activities |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/progress/item-complete` |
| Python file / function | `backend/server.py` - `complete_learning_item` - route decorator at **line 1520** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token><br>Content-Type: application/json |
| Required parameters | None |
| Success status | **200** |
| DB collections | student_progress (read + upsert: completed_item_ids, quiz_scores, quiz_attempts, learning_events, completed_objective_ids, next_recommended_learning_objective) |
| Data operation | UPDATE/UPSERT |
| Frontend usage | progressApi.js `completeItem` -> ContentPage.jsx, QuizPage.jsx, SkillCard.jsx, ProgressPage.jsx, ChatPage.jsx |
| Depends on | Needs valid skill/item IDs (API-015); prerequisite for API-025. |

**Request body**

```jsonc
{
  "skill_id": "skill_01",              // aliases: skillId, chapter_id, chapterId
  "item_id": "quiz_01_01",             // aliases: itemId, activity_id, activityId, video_id, videoId, quiz_id, quizId
  "item_type": "quiz",                  // optional; must match curriculum type (practice==activity, assessment==quiz)
  "objective_id": "obj_01_01",          // optional; must match the item's objective
  "source": "skills_page",              // optional "skills_page"(default) | "chatbot"
  "answers": {"q_01_01_01": "Observe and label bodily sensations"},   // QUIZ ONLY: dict (by question_id or index) or list; alias quiz_answers
  "quiz_score": 95                      // non-quiz items only: number 0-100 (ignored/overridden for quizzes - server grades)
}
```

**Success response**

```jsonc
{
  "student_id": "STU-...", "skill_id": "skill_01",
  "completed_item_ids": ["quiz_01_01"], "completed_objective_ids": [], "learning_events": [...], "quiz_scores": {"quiz_01_01": 100}, "quiz_attempts": [...],
  "next_recommended_learning_objective": {"id": "...", "title": "...", "content": "..."},
  "quiz_passed": true, "quiz_attempt_passed": true, "passing_score": 90,
  "quiz_score": 100, "score": 100, "quiz_correct": 1, "quiz_total": 1,        // quiz items only
  "objective_completed": false, "completed_objective": null,                  // {"id","title"} once the objective completes
  "next_incomplete_objective": {...}, "missing_completion_conditions": ["activity"], "missing_completion_items": [{"item_id": "activity_01_01", "type": "activity", "title": "..."}]
}   // For non-quiz items quiz_attempt_passed=null and passing_score=null. A FAILED quiz (<90) still returns HTTP 200 with quiz_attempt_passed=false and the item NOT added to completed_item_ids.
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 400 | `{"error": "source must be skills_page or chatbot."}` |
| 400 | `{"error": "A valid assigned skill_id and item_id are required.", "received_skill_id": "...", "received_item_id": "..."}` |
| 400 | `{"error": "objective_id does not match the assigned curriculum item."}` |
| 400 | `{"error": "item_type does not match the assigned curriculum item.", "received_item_type": "...", "assigned_item_type": "..."}` |
| 400 | `{"error": "quiz_score must be a number."} | {"error": "quiz_score must be between 0 and 100."}` |
| 422 | `{"error": "This quiz does not contain any questions and cannot be graded.", "completed": false}` |
| 422 | `{"error": "Quiz answers are required for server-side grading.", "completed": false}` |
| 503 | `{"error": "Could not update student progress."}` |


_Notes:_ Quiz questions come from progress_structure/content_skills. Verified at runtime: 46 quiz items, only 15 have questions -> 31 quiz items always return 422 'no questions'. Objective auto-completes when >=1 activity-type item AND a quiz >= 90 are completed. No ordering/prerequisite enforcement between items.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | Yes (strong) |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | YES (primary progress writer) |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** Activities/videos/text/reflections are self-attested (any authenticated student can mark any item complete). Quizzes are graded server-side but answer keys are publicly readable (API-014) / readable by students (API-015). Full request body (incl. answers) logged at INFO. Covers categories 13 (activities), 14/15 (video items - no dedicated video endpoint), 17 (quiz grading).

---

### 14. Interactive Video Activities

_No endpoint exists for this category._ No dedicated route. Video items are curriculum items completed through API-026.

### 15. Video Progress and Tracking

_No endpoint exists for this category._ No dedicated route (no watch-time/position tracking). Only item completion via API-026.

### 16. Assessment and Pre-course Evaluation

_No endpoint exists for this category._ No dedicated route. Pre-course screening + pre-skill test are submitted inside API-006 only. `/api/assessment/pre|post` in frontend constants.js do NOT exist in backend.

### 17. Quiz and Quiz Results

_No endpoint exists for this category._ No dedicated route. Quizzes are graded in API-026; results live in `student_progress.quiz_scores/quiz_attempts`. `/api/quiz`, `/api/quiz/submit` in constants.js do NOT exist.

### 18. Skill Completion and Unlocking

_No endpoint exists for this category._ No endpoint and no unlock logic anywhere in backend or frontend (verified by search). Skill completion is only derived percentages in API-023/024.

### 19. Safety Detection and Risk Management

#### API-027 - Get chatbot safety status

**`GET /api/safety/status`**

| Field | Value |
|---|---|
| API number | API-027 |
| Feature category | 19. Safety Detection and Risk Management |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/safety/status` |
| Python file / function | `backend/server.py` - `safety_status` - route decorator at **line 1259** |
| Authentication | Required (Bearer) |
| Required headers | Authorization: Bearer <token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | student_safety_status (read, conditional update/upsert), safety_events (count) |
| Data operation | READ (+ internal state transitions) |
| Frontend usage | chatApi.js `getSafetyStatus` -> ChatPage.jsx, GeneralEmpathyChatPage.jsx |
| Depends on | Login. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{
  "safety": true,
  "restriction_active": false,
  "screening_required": false,
  "qualifying_event_count": 0,
  "restriction_started_at": null,
  "restriction_expires_at": null,
  "counsellor_contacts": [],
  "urgent_guidance": "If you may act on these thoughts or are in immediate danger, call local emergency services ...",
  "message": "Chat access is available."
}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 503 | `{"error": "Safety service is currently unavailable."} | {"error": "Could not load safety status."}` |


_Notes:_ Side effect inside SafetyStore.get_status: restriction expiry flips restriction_active->false, screening_required->true; event counter reconciliation (upsert).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | Yes |
| Unused / deprecated | No |

**Security notes:** 'Counsellor and Emergency Support' has no dedicated endpoint; contacts (env COUNSELLOR_CONTACTS_JSON) and urgent_guidance are embedded in this and chatbot responses.

---

### 20. Counsellor and Emergency Support

_No endpoint exists for this category._ No dedicated route. Contacts (`COUNSELLOR_CONTACTS_JSON`) + urgent guidance are embedded in safety payloads of API-016/017/018/012/027.

### 21. Admin and Management

#### API-028 - List all users (admin)

**`GET /api/users`**

| Field | Value |
|---|---|
| API number | API-028 |
| Feature category | 21. Admin and Management |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/users` |
| Python file / function | `backend/server.py` - `list_users` - route decorator at **line 873** |
| Authentication | Required (Bearer) + role=admin |
| Required headers | Authorization: Bearer <admin token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | users (read all) |
| Data operation | READ |
| Frontend usage | Not used (AdminDashboard.jsx has a TODO comment only). |
| Depends on | Admin login (admin accounts have no creation endpoint except API-030). |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"users": [{"id": "...", "name": null, "username": "...", "email": "...", "role": "student", "gender": "..."}]}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 403 | `{"error": "Admin access required"}` |
| 503 | `{"error": "Could not load users."}` |


_Notes:_ No pagination.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | Yes (admin) |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Returns all emails; unpaginated. Role enforced correctly.

---

#### API-029 - Delete user (admin)

**`DELETE /api/users/<user_id>`**

| Field | Value |
|---|---|
| API number | API-029 |
| Feature category | 21. Admin and Management |
| HTTP method | DELETE |
| Complete URL | `http://localhost:5000/api/users/<user_id>` |
| Python file / function | `backend/server.py` - `delete_user` - route decorator at **line 971** |
| Authentication | Required (Bearer) + role=admin |
| Required headers | Authorization: Bearer <admin token> |
| Required parameters | Path: user_id (Mongo ObjectId) |
| Success status | **200** |
| DB collections | users (delete) |
| Data operation | DELETE |
| Frontend usage | Not used. |
| Depends on | Admin token; target created via API-006/030. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"message": "User deleted successfully."}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 403 | `{"error": "Admin access required"}` |
| 400 | `{"error": "Invalid user ID."}` |
| 404 | `{"error": "User was not found."}` |
| 503 | `{"error": "Could not delete user."}` |


_Notes:_ DESTRUCTIVE. Deletes only the users document; progress, interactions, safety, screening and conversation data remain orphaned. Test only with a throw-away account.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | Yes (admin) |
| Validates request data | ObjectId |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No (but orphans it) |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** No self-delete or last-admin protection; no cascading deletion (privacy/retention gap); no audit log.

---

#### API-030 - Create admin account (admin)

**`POST /api/users/admin`**

| Field | Value |
|---|---|
| API number | API-030 |
| Feature category | 21. Admin and Management |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/users/admin` |
| Python file / function | `backend/server.py` - `create_admin` - route decorator at **line 984** |
| Authentication | Required (Bearer) + role=admin |
| Required headers | Authorization: Bearer <admin token><br>Content-Type: application/json |
| Required parameters | None |
| Success status | **201** |
| DB collections | users (insert) |
| Data operation | CREATE |
| Frontend usage | Not used. |
| Depends on | Requires an existing admin token. |

**Request body**

```jsonc
{
  "name": "Reviewer One",
  "username": "reviewer_1",
  "email": "reviewer@example.com",
  "password": "Passw0rd!"
}   // gender / age_group are rejected
```

**Success response**

```jsonc
{"message": "Admin created successfully.", "user": {"id": "665f...", "username": "reviewer_1", "email": "reviewer@example.com", "role": "admin"}}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 403 | `{"error": "Admin access required"}` |
| 400 | `{"error": "Name is required"} | "Email is required" | "Username is required" | "Password is required" | "Invalid username" | "Please provide a valid email address." | "Password must contain at least 8 characters." | "Admin accounts do not accept student fields."` |
| 409 | `{"error": "Email already exists"} | {"error": "Username already exists"}` |
| 503 | `{"error": "Could not create the admin account."}` |


_Notes:_ No public endpoint creates the FIRST admin; bootstrap path is NOT VERIFIED (init_fresh_database.py only creates collections/indexes; admins presumably seeded manually in MongoDB).

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | Yes (admin) |
| Validates request data | Yes |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Admin-only; fine. No rate limit.

---

#### API-031 - Save human evaluation of an interaction (admin)

**`POST /api/interactions/<interaction_id>/evaluation`**

| Field | Value |
|---|---|
| API number | API-031 |
| Feature category | 21. Admin and Management |
| HTTP method | POST |
| Complete URL | `http://localhost:5000/api/interactions/<interaction_id>/evaluation` |
| Python file / function | `backend/server.py` - `evaluate_interaction` - route decorator at **line 2004** |
| Authentication | Required (Bearer) + role=admin |
| Required headers | Authorization: Bearer <admin token><br>Content-Type: application/json |
| Required parameters | Path: interaction_id (24-hex ObjectId, or 'local-...' in non-Mongo mode) |
| Success status | **201** |
| DB collections | controller_evaluations (insert) |
| Data operation | CREATE |
| Frontend usage | Not used. |
| Depends on | interaction_id from API-018 response. |

**Request body**

```jsonc
{
  "correct_skill_selected": true,
  "activity_matches_emotion": true,
  "response_educationally_aligned": false,
  "notes": "optional free text"
}   // three booleans required; notes stored as-is (no type check)
```

**Success response**

```jsonc
{"evaluation_id": "6661..."}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 403 | `{"error": "Admin access required"}` |
| 400 | `{"error": "Each evaluation criterion must be true or false."} | {"error": "Invalid interaction ID."}` |
| 503 | `{"error": "Could not save the evaluation."}` |


_Notes:_ Does not check that the interaction exists.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | Yes (admin) |
| Validates request data | Partial |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Orphan/duplicate evaluations possible; `notes` unvalidated type/size.

---

### 22. Dashboard and Analytics

#### API-032 - Evaluation summary (admin analytics)

**`GET /api/evaluations/summary`**

| Field | Value |
|---|---|
| API number | API-032 |
| Feature category | 22. Dashboard and Analytics |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/evaluations/summary` |
| Python file / function | `backend/server.py` - `evaluation_summary` - route decorator at **line 2042** |
| Authentication | Required (Bearer) + role=admin |
| Required headers | Authorization: Bearer <admin token> |
| Required parameters | None |
| Success status | **200** |
| DB collections | controller_evaluations (aggregate) |
| Data operation | READ |
| Frontend usage | Not used (TODO comment in AdminDashboard.jsx). |
| Depends on | Data produced by API-031. Student dashboard analytics = API-024. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"reviewed_interactions": 12, "correct_skill_selection_rate": 83.3, "activity_emotion_match_rate": 75.0, "educational_alignment_rate": 91.7}   // or {"reviewed_interactions": 0}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 401 | `{"error": "Authentication is required."}  (missing / non-Bearer Authorization header)` |
| 401 | `{"error": "Token has been revoked. Please log in again."}` |
| 401 | `{"error": "Your session has expired. Please log in again."}` |
| 401 | `{"error": "Invalid authentication token."}  (bad signature / malformed / bad `sub`)` |
| 401 | `{"error": "User account was not found."}` |
| 503 | `{"error": "Authentication service is unavailable."}  (MongoDB error inside `require_auth`)` |
| 403 | `{"error": "Admin access required"}` |
| 503 | `{"error": "Could not calculate the evaluation summary."}` |


_Notes:_ Aggregation pipeline on controller_evaluations.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | Yes |
| Role-based authorization | Yes (admin) |
| Validates request data | n/a |
| Connects to MongoDB | Yes |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No |
| Unused / deprecated | No |

**Security notes:** Low.

---

### 23. Health Checks and System Monitoring

#### API-033 - Health check (API prefix)

**`GET /api/health`**

| Field | Value |
|---|---|
| API number | API-033 |
| Feature category | 23. Health Checks and System Monitoring |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/api/health` |
| Python file / function | `backend/server.py` - `health_check` - route decorator at **line 515** |
| Authentication | None (public) |
| Required headers | none |
| Required parameters | None |
| Success status | **200** |
| DB collections | none (admin ping command only) |
| Data operation | READ |
| Frontend usage | Not used. |
| Depends on | None. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
{"status": "healthy", "service": "empathy-guru-backend", "database": "healthy", "version": "1.0.0"}
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 503 | `{"status": "degraded", "service": "empathy-guru-backend", "database": "degraded" | "unconnected", "version": "1.0.0"}` |


_Notes:_ Runs MongoDB `ping`. Two decorators stack on one function.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | Yes (ping) |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No (infra probe) |
| Unused / deprecated | No |

**Security notes:** Reveals DB health to anonymous callers (low). Not rate limited.

---

#### API-034 - Health check (root alias)

**`GET /health`**

| Field | Value |
|---|---|
| API number | API-034 |
| Feature category | 23. Health Checks and System Monitoring |
| HTTP method | GET |
| Complete URL | `http://localhost:5000/health` |
| Python file / function | `backend/server.py` - `health_check` - route decorator at **line 516** |
| Authentication | None (public) |
| Required headers | none |
| Required parameters | None |
| Success status | **200** |
| DB collections | none |
| Data operation | READ |
| Frontend usage | Not used. |
| Depends on | None. |

**Request body**

```jsonc
(none)
```

**Success response**

```jsonc
Same as /api/health
```

**Error responses**

| HTTP | Example response / meaning |
|---|---|
| 503 | `Same as /api/health` |


_Notes:_ Same function registered at a second URL.

**Verification**

| Check | Result |
|---|---|
| Route registered / active | Yes / Yes |
| Authentication required | No |
| Role-based authorization | No |
| Validates request data | n/a |
| Connects to MongoDB | Yes (ping) |
| Calls Gemini / external | No |
| Modifies student progress | No |
| Error handling | Yes |
| Used by frontend | No (infra probe) |
| Unused / deprecated | No |

**Security notes:** Outside the `/api/*` CORS resource pattern, but `after_request` still adds CORS headers for allowed origins.

---

### 24. Other APIs discovered in the codebase

_No endpoint exists for this category._ None registered. Unregistered/legacy code is listed in API_GAPS_AND_ISSUES.md (server_backup.py, app/dependencies.py).

## 4. Classification of everything found

### 4.1 Implemented and registered (34) - listed above.

### 4.2 Implemented but NOT registered (not reachable)
| Location | Routes | Why unreachable |
|---|---|---|
| `backend/server_backup.py` (separate `Flask(__name__)`, never imported; `wsgi.py` imports `server`) | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/me/profile`, `GET /api/me/progress/<skill_id>`, `POST /api/learning-response`, `GET /api/students/<student_id>/progress/<skill_id>`, `POST /api/students/<student_id>/objectives/<objective_id>/complete`, `POST /api/interactions/<interaction_id>/evaluation`, `GET /api/evaluations/summary` (10 decorators; commented duplicates ignored) | Dead backup app; several handlers have **no auth** and take `student_id` from URL/body. If anyone ever runs it, it is an IDOR hole. |
| `backend/app/dependencies.py`, `backend/app/core/security.py` | FastAPI `Depends(HTTPBearer)` helpers (no routes) | Leftover FastAPI/argon2 auth code, not imported by `server.py` (only by `server_backup.py`); `fastapi`/`passlib` imports would fail unless installed. |
| `backend/app.py` | none | Offline knowledge-base build pipeline script (PDF -> JSON); NOT a web app despite its name. |

### 4.3 Internal Python functions that are NOT REST endpoints (do not test in Postman)
`attach_progress_item_id`, `resolve_legacy_progress_ids`, `_clean_registration`, `_duplicate_error`, `public_user`, `update_user_profile` (called by API-009/010), `_legacy_complete_objective` (called by API-025), `_grade_quiz_answers`, `_screening_status_response`, `_safety_store_or_error`, `get_skill_objectives`, `next_uncompleted_objective`, `get_current_student` (shared by 002/003/011), `register_with_assessments` (route API-006, also called by API-004), `orchestrator.orchestrate_turn`, `orchestrator.complete_objective_http`, `ObjectiveCompletionAdapter.handle_completion_request`, all `agents/*`, `learning/*`, `safety.py`, `registration_assessment.py`, `rate_limiter.py`, `auth.py` decorators.

### 4.4 Frontend-called but NOT implemented in backend
Defined in `frontend/src/utils/constants.js` `ENDPOINTS` but never called anywhere and with no backend route: `/api/assessment/pre`, `/api/assessment/post`, `/api/chat/message`, `/api/chat/history`, `/api/quiz`, `/api/quiz/submit`, `/api/progress/report`. (Note `GET /api/progress/report` would be swallowed by `/api/progress/<skill_id>` as skill_id='report'.)

### 4.5 Unit-test-only references
Backend `test_*.py` files (e.g. `test_server_progress.py`, `test_flask_adapter_integration.py`) exercise the above routes via Flask test client; no additional routes are defined in them.
