# Known backend test failures (unrelated to next-objective routing and quiz pass mark)

Recorded: 19 December 2026. Python 3.13, run from `backend/` with `venv\Scripts\python.exe -m pytest`.

These failures existed before the 19 December changes and are **not** caused by them. Each one was checked by
rerunning it with the new code switched off (via a pytest plugin) and confirming it fails the same way. They are
kept here so they can be fixed as separate tasks. No learning flow was changed to make them pass.

The 19 December changes were:

- **Objective routing:** `match_explicit_objective_title` in `learning/pedagogical_controller.py`, with tests in
  `tests/test_objective_title_routing.py`.
- **90% quiz pass mark:** `ProgressService.effective_quiz_passing_score` in `learning/progress_service.py` and
  `server.py`, with tests in `tests/test_quiz_passing_threshold.py`.
- **Test path fixes:** `tests/learning/test_pedagogical_controller.py`,
  `tests/learning/test_learning_relevance_regressions.py`, `tests/learning/test_semantic_search.py`,
  `tests/test_skill{1,3,6,7,8}_restructure.py` and `tests/test_phase2_progress.py`. These tests now find
  `output/*.json`. Some of them now run and fail on the expectations listed below.

Totals: 49 tests fail when run on their own, and 19 more fail only when run in the same pytest session as other suites.

## 1. Fail only in a combined run (pass when run on their own): 19

These fail because they share state with other test files. When run on their own they pass, including with the
90% pass mark.

- `tests/test_server_progress.py` (15 tests):
  - `test_activity_complete_but_failed_quiz_keeps_objective_incomplete`
  - `test_activity_completion_keeps_objective_incomplete_until_quiz_is_passed`
  - `test_chatbot_quick_check_cannot_complete_objective_without_saved_activity`
  - `test_chatbot_quick_check_does_not_complete_objective`
  - `test_completion_persists_across_requests_and_recommends_next_objective`
  - `test_completion_resolves_authored_grounding_item_and_updates_progress`
  - `test_failing_quiz_attempt_is_saved_without_completing_quiz_or_objective`
  - `test_historical_completion_remains_idempotent_without_new_evidence`
  - `test_node_0194_activity_completion_persists_and_reads_back_once`
  - `test_non_reflection_completion_rejects_id_only_request`
  - `test_non_reflection_completion_validates_answers_against_curriculum`
  - `test_objective_completes_after_activity_and_quiz_without_content_or_video`
  - `test_objective_completion_rejects_unverified_quick_check_answers`
  - `test_passing_quiz_without_activity_does_not_complete_objective`
  - `test_quick_check_completion_requires_chatbot_source_and_correct_answer`
- `tests/test_e2e_scenarios.py::test_scenario_g_duplicate_activity_submission_is_prevented`
- `tests/test_safety_gate_e2e.py::test_10_11_12_13_14_persistence_24h_expiry_screening_and_authorised_resolution`
- `tests/test_unified_orchestrator.py::TestApiBackwardCompatibilityAndSafety::test_legacy_learning_response_payload`
- `tests/test_unified_orchestrator.py::TestApiBackwardCompatibilityAndSafety::test_modern_learning_response_payload`
- 7 of the 8 cases of `tests/learning/test_learning_recommendation_service.py::test_all_eight_approved_skills_mapped`.
  The skill_08 case fails on its own too; see section 4.

To find the cause, run `test_server_progress.py` alone and then together with each other suite until it fails.

## 2. Tests expect old curriculum IDs or structure: 17

The curriculum was restructured, most recently in commit a10784c "Add 8 Quizes". Objective-level quizzes were
replaced by one final quiz per skill (`quiz_0X_final`), and objective titles, order and required items changed.
These tests still assert the old structure. Fixing them means updating the tests, or confirming a curriculum
change with the content owners.

| Test | Failure |
|---|---|
| `test_skill1_restructure.py::test_skill1_json_has_six_objectives_no_quizzes_and_valid_required_items` | expects no skill quiz; data has `quiz_01_final` |
| `test_skill3_restructure.py::test_01_objectives_and_required_items` | expects `quiz_03_01` in required items |
| `test_skill7_restructure.py::test_02_activities_reflections_and_quizzes_structure` | quiz structure missing (`NoneType` subscript) |
| `test_skill8_restructure.py::test_01_objective_order_and_ids` | objective titles differ |
| `test_skill8_restructure.py::test_02_existing_activity_mappings` | `video_08_01` not present |
| `test_skill8_restructure.py::test_03_objective_reflections_and_submission` | `KeyError: 'optional'` |
| `test_skill8_restructure.py::test_04_optional_grounding_practices` | expected 1 grounding practice, found 0 |
| `test_skill8_restructure.py::test_05_three_new_interactive_activities` | activity not found (`StopIteration`) |
| `test_skill8_restructure.py::test_06_to_13_final_quiz_gating_scoring_retry_and_no_old_quizzes` | expects 10–15 final quiz questions; data has 5 (its 90% check was updated to the enforced value and passes) |
| `test_phase2_progress.py::test_objective_validation_reports_all_canonical_objectives` | expects 33 objectives in the validation report; reports 2 |
| `test_phase3_e2e_validation.py::test_e2e_all_8_skills_quizzes_empty_placeholders_and_dashboard` | expects 15 quizzes with questions; finds 0 |
| `test_phase1_security_remediation.py::test_server_side_quiz_grading_still_works_after_sanitization` | expects an objective quiz with questions |
| `test_e2e_scenarios.py::test_scenario_e_quiz_passing_threshold_and_unlock` | now passes the 90% check; then fails because `quiz_01_01` is no longer assigned under skill_01 |
| `test_server_progress.py::test_skill_four_complete_action_receives_authored_activity_metadata` | gets `grounding_04_01` where it expects `activity_04_01` |
| `test_phase1_objective_flow_regressions.py::test_orchestrator_sets_and_clears_pending_reflection` | recommended activity is now `grounding_04_01`, so `pending_reflection` is not set |
| `learning/test_pedagogical_controller.py::test_persisted_completion_selects_next_incomplete_objective_in_order` | hard-codes the old Skill 1 order; current approved order is 01, 05, 02, 06, 03, 04 |
| `learning/test_learning_relevance_regressions.py::test_tracking_label_is_removed_without_truncating_node_0194` | reflection text in data changed |

Note on the pass mark: the project requirement is 90%. The curriculum files store 80 and are approved content, so they
were not edited. `ProgressService` enforces 90% as a minimum and reports 90 through the API. Tests should check the
enforced value (`ProgressService.effective_quiz_passing_score`) rather than the stored one, as
`test_skill8_restructure.py::test_06` now does. Video and content completion checks keep their 80% fallback.

## 3. Item completion now requires evidence: 9

Completing an item now requires a versioned `evidence` object, validated on the server. These tests post only
`item_id`/`item_type` and get 422 (400 for Skill 6).

- `test_e2e_scenarios.py::test_scenario_d_activity_reflection_and_progress_update`
- `test_flask_adapter_integration.py::test_flask_authenticated_successful_completion`
- `test_p0_2_activity_safety.py::test_6_structured_non_text_activity_answers_work_normally`
- `test_skill1_restructure.py::test_skill1_optional_grounding_does_not_change_required_progress`
- `test_skill3_restructure.py::test_02_quiz_90_percent_threshold_and_retry` (fails at the activity step, before any quiz)
- `test_skill3_restructure.py::test_03_video_video_activity_grounding_and_reflection_completion`
- `test_skill4_restructure.py::test_skill4_optional_grounding_persists_without_completing_objective`
- `test_skill6_restructure.py::test_skill6_required_items_and_90_percent_quiz_progression`
- `test_skill7_restructure.py::test_03_progress_completion_and_quiz_threshold`

## 4. Search and routing results differ from what tests expect: 15

Semantic search and skill ranking return different (often reasonable) skills, objectives or content nodes than these
tests expect. None of these tests name a full objective title, so the new objective-title routing step does not
apply to them. Results are the same with that step switched off.

- `learning/test_learning_recommendation_service.py::test_all_eight_approved_skills_mapped[skill_08-…]`: gets skill_07
- `learning/test_learning_relevance_regressions.py::test_beneficial_mental_states_uses_matching_objective_content`: gets obj_03_01, expects obj_03_06
- `learning/test_learning_relevance_regressions.py::test_self_compassion_practice_uses_only_its_approved_activity`: gets obj_04_06, expects obj_04_04
- `learning/test_pedagogical_controller.py`:
  - `test_compassion_uses_valid_reflection_when_ranked_primary`
  - `test_empathy_and_compassion_retain_relevant_skills`
  - `test_empathy_question_does_not_reuse_exam_content`
  - `test_question_relevant_content_is_scoped_ranked_and_bounded`
  - `test_runtime_retrieval_does_not_require_keyword_map_records`

  These expect specific node or skill IDs, for example node_0434 or skill_07.
- `learning/test_semantic_search.py`:
  - `test_emotional_awareness_question_selects_emotional_awareness_objective`: expects obj_03_05 from plain semantic search; gets 01 or 02
  - `test_semantic_search_returns_relevant_content_nodes`
- `test_semantic_intent_regressions.py`:
  - `test_pause_before_you_post_routes_to_skill_02_and_retrieves_reel`
  - `test_kind_and_firm_routes_to_skill_08_without_clarification`
  - `test_5_4_3_2_1_grounding_retrieval_surfaces_sensory_steps`
  - `test_two_voices_retrieval_surfaces_inner_critic_and_compassionate_voice`

  These are retrieved-content assertions.
- `test_suggested_questions_recommendations.py::test_orchestrator_returns_deterministic_objective_suggestions_ignoring_tutor_gemini_suggestions`: expects the word "equilibrium" in a suggestion built from the current Skill 1 title

## 5. Wording, state or configuration changes: 8

- `test_phase3_e2e_validation.py::test_e2e_safety_system_restriction_and_rescreening_preserves_baseline`: a safety restriction assertion returns False
- `test_flask_adapter_integration.py::test_flask_missing_prerequisites`: message is now "Complete the objective's required activities…"
- `test_unified_orchestrator.py::TestProgressAndSafetyIntegrity::test_dual_intent_preserves_support_intro_and_never_marks_completion`: support intro wording changed
- `test_unified_orchestrator.py::TestProgressAndSafetyIntegrity::test_objective_completion_updates_progress_with_authorized_rbac`
- `test_specialized_agents.py::test_assessment_agent_quick_check_correct`
- `test_specialized_agents.py::test_tutor_agent_preserves_support_intro_fallback`
- `test_phase2_assessment_orchestrator.py::test_combined_activity_reflection_uses_pending_assessment_flow`: `KeyError: 'pending_reflection'`
- `test_phase1_phase2_fixes.py::test_gemini_clients_configure_http_timeout`: Gemini client timeout setting not detected

## Also seen in logs

`_InMemoryLearningStore` has no `get_progress` method (it has `get_all_progress`). This shows up when
`update_student_progress` runs in tests that use the in-memory store.
