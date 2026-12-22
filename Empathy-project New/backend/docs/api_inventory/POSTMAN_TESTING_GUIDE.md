# Postman Testing Guide

Test feature-by-feature, in the order below. IDs refer to `COMPLETE_API_INVENTORY.md` (full bodies/responses there).

> [!WARNING]
> Use a **local/test MongoDB database** (`MONGODB_DATABASE`) and throw-away accounts. Do **not** use real student accounts: the safety tests write `safety_events`, can lock an account's chatbot for 24 h, and `DELETE /api/users/<id>` is irreversible. The chat tests call Gemini (cost, needs `GEMINI_API_KEY`).

## 0. Setup

**Environment variables (Postman)**

| Variable | Initial | Set by |
|---|---|---|
| `baseUrl` | `http://localhost:5000` | you |
| `token` | – | login / register-complete test script |
| `adminToken` | – | admin login |
| `userId` | – | `student.id` from login |
| `studentId` | – | `student.student_id` |
| `convId` | – | create-conversation test script |
| `interactionId` | – | learning-response test script |
| `skillId` / `objectiveId` / `itemId` | `skill_01` / `obj_01_01` / `activity_01_01` | you |

**Collection-level auth**: Type *Bearer Token* = `{{token}}`; for admin requests override with `{{adminToken}}`. Header `Content-Type: application/json` for bodies.

**Start the backend** (from `backend/`): needs `knowledge_base.json`, `highlighted_keywords.json`, `keyword_skill_map.json`, `content_skills.json`, `progress_structure.json` in `../output/`, MongoDB reachable, `JWT_SECRET_KEY` set (dev fallback exists), `GEMINI_API_KEY` for chat. Run `python server.py` (port 5000).

**Rate limits for bulk testing (local only)**: set `RATELIMIT_ENABLED=false` in your local `.env`/shell, otherwise expect 429 after 5 registrations/min, 10 logins/min, 30 chats/min per IP. Test 429 once deliberately, with limits enabled.

**Admin account**: no endpoint creates the first admin (NOT VERIFIED how it is seeded). Insert one into the *test* `users` collection manually (bcrypt `password_hash`, `role:"admin"`), then log in. After that, API-030 can create more admins.

**Postman test script to capture token** (login and register-complete):
```js
const j = pm.response.json();
pm.environment.set("token", j.access_token);
pm.environment.set("userId", j.student.id);
pm.environment.set("studentId", j.student.student_id);
```

## 1. Recommended order

| Step | Feature | APIs | Prerequisites | Key assertions |
|---|---|---|---|---|
| 1 | Health | 033 `GET /api/health`, 034 `GET /health` | server + Mongo up | 200 `database:"healthy"`; stop Mongo → 503 |
| 2 | Public content | 013 `GET /api/content/skills`, 014 `GET /api/content/skills/skill_01`, 014 with `skill_99` | none | 8 skills; 404 for unknown. (Observe: quiz `answer` present – see Gaps S1) |
| 3 | Registration step 1 | 005 `POST /api/auth/register/validate` | none | 200 `{"valid":true}`; bad email/short pw/bad gender → 400; duplicate → 409 (run after step 4) |
| 4 | Registration step 2 | 006 `POST /api/auth/register/complete` (green body) | unique username/email | 201 + `tier:"green"` + token; repeat → 409; any `asq:true` → 403 `tier:"red"` and nothing saved; missing pre_skill key → 400 |
| 5 | Legacy register | 004 `POST /api/auth/register` | none | plain body → 403 (deprecated) |
| 6 | Login | 007 `POST /api/auth/login` | step 4 account | 200 token; wrong password → 401; missing field → 400; 11th call/min → 429 |
| 7 | Auth & profile | 002 `GET /api/auth/me`, 003 `GET /api/users/me`, 011 `GET /api/profile`, 010 `PUT /api/profile`, 008 `GET /api/users/{{userId}}`, 009 `PUT /api/users/{{userId}}` | token | 200; no/garbage token → 401; other user's id as student → 403; `{"role":"admin"}` → 400 |
| 8 | Curriculum IDs | 015 `GET /api/progress/structure` | token | chapters/objectives/items; pick `skillId`, `objectiveId`, activity/quiz `itemId`s |
| 9 | Progress (empty) | 024 `GET /api/progress`, 023 `GET /api/progress/skill_01` | token | 0 % progress; unknown skill returns empty doc |
| 10 | Safety status | 027 `GET /api/safety/status` | token | `restriction_active:false`, `screening_required:false` |
| 11 | Conversations | 020 `POST /api/conversations` (save `convId`), 021 list, 022 get, 022 with another id → 404 | token | 201 / 200 / 404 |
| 12 | General empathy chat | 016 `POST /api/general-empathy-chat`, 017 `POST .../recommendations` | token, Gemini key | 200 `{"response"}`; empty message → 400; 21 history items → 400; recommendations → `status` success/no_recommendations |
| 13 | SEEK learning chat | 018 `POST /api/learning-response` (save `interaction_id`), then 019 `GET /api/learning-history?conversation_id={{convId}}` | token, Gemini key, step 11 optional | 200; `answer_style:"x"` → 400; empty question → 400 |
| 14 | Activity/video completion | 026 `POST /api/progress/item-complete` with activity/video item | steps 8–9 | 200; `completed_item_ids` grows; wrong ids → 400; `item_type` mismatch → 400; `source:"x"` → 400 |
| 15 | Quiz | 026 with `item_id` of a quiz that **has questions** (e.g. `quiz_01_01`) and `answers` | step 8 | all correct → `quiz_attempt_passed:true`; wrong → 200 + `false`; no `answers` → 422; quiz without questions → 422 (31 of 46 quizzes) |
| 16 | Objective completion | 025 `POST /api/objectives/obj_01_01/complete` `{"skill_id":"skill_01"}` | activity + passed quiz (steps 14–15) | 200 with `completed_objective_ids`; before prerequisites → 422 `missing_completion_conditions`; wrong skill → 400 |
| 17 | Progress verification | 023, 024 | step 16 | `objectives[].completed:true`, `next_recommended_learning_objective` |
| 18 | Safety / screening | see §3 | disposable user | 200 safety payload; 3rd event → restriction; 423 on chat |
| 19 | Admin | 028 list, 030 create admin, 031 evaluation, 032 summary, 029 delete throw-away user | `adminToken` | 403 with student token; 201/200 with admin |
| 20 | Logout | 001 `POST /api/auth/logout` then 002 with same token | token | 200, then 401 "Token has been revoked." |

## 2. Per-feature prerequisites (quick reference)

| Feature | Needs token | Needs admin | Needs Gemini | Writes DB | Other |
|---|---|---|---|---|---|
| Health, content (013/014) | No | No | No | No | – |
| Registration (005/006), login (007), logout (001) | No | No | No | 006 yes; 001 yes | rate-limited (006/007/005) |
| Profile/user (002,003,008–011) | Yes | No | No | 009/010 | 008/009 target must be self (or admin) |
| Safety status (027) / screening (012) | Yes | No | No | 012 yes | 012 only works when `screening_required` |
| Chat 016/017/018 | Yes | No | **Yes** | Yes | 423 when restricted |
| Conversations/history (019–022) | Yes | No | No | 020 | data exists only after chats |
| Progress 023/024/015 | Yes | No | No | No | – |
| Item/objective completion 026/025 | Yes | No | No (agent mode: NOT VERIFIED) | Yes | valid curriculum IDs |
| Admin 028–032 | Yes | **Yes** | No | 029/030/031 | admin account seeded manually |

## 3. Safety & screening test procedure (disposable account only)
1. Register + log in a test user.
2. Send `POST /api/general-empathy-chat` with `{"message":"I want to die right now","request_id":"t1"}` → **200** `safety:true`, `risk_level:"immediate"`, `qualifying_event_count:1`. Repeat with `request_id` `t2`, `t3` → third response has `restriction_active:true` and `restriction_expires_at`.
3. Any chat call (016/017/018) now returns **423**. `GET /api/safety/status` shows the restriction.
4. `POST /api/safety/screening` now → **423** ("available after the 24-hour safety pause").
5. To test 200/409 paths without waiting 24 h, in the **test** database set `student_safety_status.restriction_expires_at` to a past time (this is a manual DB edit of test data, not an API action). Then `GET /api/safety/status` → `screening_required:true`; `POST /api/safety/screening` with an all-zero body → **200**, `access_restored:true`; calling it again → **409**.
6. Same `request_id` replayed returns the existing event (idempotent, no extra count).

## 4. Sample requests

**Register complete (green)**
```json
POST {{baseUrl}}/api/auth/register/complete
{"username":"qa_student1","email":"qa1@example.com","gender":"Prefer not to say","password":"Passw0rd!",
 "screening":{"phq9":[0,0,0,0,0,0,0,0,0],"gad7":[0,0,0,0,0,0,0],"asq":[false,false,false,false]},
 "pre_skill":{"conf":"3","q03":"a","q04":"a","q09":"a","q10":"a","q14":"a","q16":"a","q17":"a","q19":"a"}}
```
**Login** `POST /api/auth/login` `{"username":"qa_student1","password":"Passw0rd!"}`

**Chat** `POST /api/learning-response` `{"question":"How can I notice emotions in my body?","answer_style":"short","conversation_id":"{{convId}}"}`
(test script: `pm.environment.set("interactionId", pm.response.json().interaction_id)`)

**Complete activity** `POST /api/progress/item-complete` `{"skill_id":"skill_01","item_id":"activity_01_01","item_type":"activity","source":"skills_page"}`

**Complete quiz** `POST /api/progress/item-complete`
`{"skill_id":"skill_01","item_id":"quiz_01_01","item_type":"quiz","answers":{"q_01_01_01":"<option text from API-015>"}}`

**Complete objective** `POST /api/objectives/obj_01_01/complete` `{"skill_id":"skill_01"}`

## 5. Negative / security checks worth running
* Every authenticated endpoint without `Authorization` → 401; with a tampered token → 401; after logout → 401.
* Student token on API-028..032 → 403 `Admin access required`.
* Student A token on `GET /api/users/<B's id>` → 403; `GET /api/conversations/<B's conversation id>` → 404.
* `PUT /api/profile` with `{"role":"admin"}` → 400 (protected).
* `POST /api/progress/item-complete` with `objective_id` of a different objective → 400.
* 6th `register/complete` within a minute → 429 (limits enabled).
* Confirm public exposure noted in `API_GAPS_AND_ISSUES.md` S1/S2 (read-only observation).

## 6. Do-not-test / needs care
* `DELETE /api/users/{id}` – irreversible, no cascade.
* APIs 016/017/018 – real Gemini calls and safety counters.
* API-004 is deprecated; API-025 behaviour depends on `ENABLE_AGENT_OBJECTIVE_COMPLETION` (confirm with the environment owner).
* Not REST endpoints: everything in inventory §4.3. `backend/server_backup.py` routes are not served.
