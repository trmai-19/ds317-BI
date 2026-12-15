CREATE TEMP TABLE enrollment_source AS
SELECT
    cast(s.id_student AS INTEGER) AS source_student_id,
    s.code_module AS module_code,
    s.code_presentation AS presentation_code,
    s.final_result AS outcome_code,
    s.age_band,
    s.region,
    s.highest_education,
    coalesce(nullif(rtrim(s.imd_band, '%'), '') || '%', 'Không rõ') AS imd_band,
    cast(r.date_registration AS SMALLINT) AS registration_day,
    cast(r.date_unregistration AS SMALLINT) AS withdrawal_day,
    cast(s.num_of_prev_attempts AS SMALLINT) AS num_previous_attempts,
    cast(s.studied_credits AS SMALLINT) AS studied_credits,
    coalesce(
        cast(r.date_registration AS SMALLINT) <= 0
        AND coalesce(cast(r.date_unregistration AS SMALLINT) >= 0, true),
        false
    ) AS eligible_first_week_flag
FROM raw_studentInfo s
JOIN raw_studentRegistration r
  USING (id_student, code_module, code_presentation);

CREATE TEMP TABLE student_keys AS
SELECT cast(row_number() OVER (ORDER BY source_student_id) AS INTEGER) AS student_key,
       source_student_id
FROM (SELECT DISTINCT source_student_id FROM enrollment_source);

CREATE TEMP TABLE dim_student AS
SELECT student_key, printf('SV%05d', student_key) AS student_code FROM student_keys;

CREATE TEMP TABLE dim_course_offering AS
SELECT cast(row_number() OVER (ORDER BY code_module, code_presentation) AS INTEGER) AS offering_key,
       code_module AS module_code,
       code_presentation AS presentation_code,
       cast(left(code_presentation, 4) AS SMALLINT) AS presentation_year,
       CASE right(code_presentation, 1) WHEN 'B' THEN 2 WHEN 'J' THEN 10 END::SMALLINT AS start_month,
       cast(module_presentation_length AS SMALLINT) AS duration_days
FROM raw_courses;

CREATE TEMP TABLE dim_learner_profile AS
SELECT cast(row_number() OVER (ORDER BY age_band, region, highest_education, imd_band) AS INTEGER) AS profile_key,
       age_band, region, highest_education, imd_band
FROM (SELECT DISTINCT age_band, region, highest_education, imd_band FROM enrollment_source);

CREATE TEMP TABLE dim_outcome AS
SELECT outcome_key::SMALLINT AS outcome_key, outcome_code, is_non_completion
FROM (VALUES (1, 'Pass', false), (2, 'Distinction', false),
             (3, 'Fail', true), (4, 'Withdrawn', true))
     AS outcomes(outcome_key, outcome_code, is_non_completion);

CREATE TEMP TABLE dim_relative_day AS
WITH used_days AS (
    SELECT registration_day AS day_offset FROM enrollment_source
    UNION ALL SELECT withdrawal_day FROM enrollment_source
    UNION ALL SELECT 0
), bounds AS (SELECT min(day_offset) AS start_day, max(day_offset) AS end_day FROM used_days)
SELECT day_offset::SMALLINT AS day_offset,
       CASE WHEN day_offset >= 0 THEN day_offset // 7 + 1 END::SMALLINT AS study_week,
       day_offset < 0 AS is_pre_start
FROM bounds, range(start_day::BIGINT, end_day::BIGINT + 1) AS day(day_offset);

CREATE TEMP TABLE weekly_vle AS
WITH distinct_logs AS (
    SELECT DISTINCT cast(id_student AS INTEGER) AS source_student_id,
           code_module AS module_code, code_presentation AS presentation_code,
           id_site, cast(date AS SMALLINT) AS event_day, cast(sum_click AS BIGINT) AS clicks
    FROM raw_studentVle
    WHERE cast(date AS SMALLINT) BETWEEN 0 AND 6 AND cast(sum_click AS BIGINT) > 0
)
SELECT source_student_id, module_code, presentation_code,
       sum(clicks)::BIGINT AS clicks_first_week,
       count(DISTINCT event_day)::SMALLINT AS active_days_first_week,
       coalesce(sum(clicks) FILTER (WHERE v.activity_type = 'forumng'), 0)::BIGINT AS forum_clicks_first_week,
       coalesce(sum(clicks) FILTER (WHERE v.activity_type IN ('quiz', 'externalquiz')), 0)::BIGINT AS quiz_clicks_first_week
FROM distinct_logs l
LEFT JOIN raw_vle v ON v.id_site = l.id_site
    AND v.code_module = l.module_code AND v.code_presentation = l.presentation_code
GROUP BY source_student_id, module_code, presentation_code;

CREATE TEMP TABLE submissions AS
WITH submitted AS (
    SELECT cast(s.id_student AS INTEGER) AS source_student_id,
           a.code_module AS module_code, a.code_presentation AS presentation_code,
           a.assessment_type, cast(s.date_submitted AS SMALLINT) AS submitted_day,
           cast(a.date AS SMALLINT) AS due_day
    FROM raw_studentAssessment s
    JOIN raw_assessments a USING (id_assessment)
    WHERE s.is_banked = '0'
)
SELECT source_student_id, module_code, presentation_code,
       count(*) FILTER (WHERE assessment_type = 'TMA')::SMALLINT AS tma_submissions,
       count(*) FILTER (WHERE assessment_type = 'CMA')::SMALLINT AS cma_submissions,
       count(*) FILTER (WHERE assessment_type = 'Exam')::SMALLINT AS exam_submissions,
       count(*) FILTER (WHERE submitted_day IS NOT NULL AND due_day IS NOT NULL)::SMALLINT AS submissions_with_known_deadline,
       count(*) FILTER (WHERE submitted_day <= due_day)::SMALLINT AS on_time_submissions
FROM submitted
GROUP BY source_student_id, module_code, presentation_code;

CREATE TEMP TABLE fact_enrollment AS
SELECT cast(row_number() OVER (ORDER BY k.student_key, o.offering_key) AS INTEGER) AS enrollment_key,
       k.student_key, o.offering_key, p.profile_key, r.outcome_key,
       e.registration_day, e.withdrawal_day, e.num_previous_attempts, e.studied_credits,
       e.eligible_first_week_flag,
       CASE WHEN e.eligible_first_week_flag THEN coalesce(v.clicks_first_week, 0) END AS clicks_first_week,
       CASE WHEN e.eligible_first_week_flag THEN coalesce(v.active_days_first_week, 0) END AS active_days_first_week,
       CASE WHEN e.eligible_first_week_flag THEN coalesce(v.forum_clicks_first_week, 0) END AS forum_clicks_first_week,
       CASE WHEN e.eligible_first_week_flag THEN coalesce(v.quiz_clicks_first_week, 0) END AS quiz_clicks_first_week,
       coalesce(s.tma_submissions, 0) AS tma_submissions,
       coalesce(s.cma_submissions, 0) AS cma_submissions,
       coalesce(s.exam_submissions, 0) AS exam_submissions,
       coalesce(s.submissions_with_known_deadline, 0) AS submissions_with_known_deadline,
       coalesce(s.on_time_submissions, 0) AS on_time_submissions
FROM enrollment_source e
JOIN student_keys k USING (source_student_id)
JOIN dim_course_offering o USING (module_code, presentation_code)
JOIN dim_learner_profile p USING (age_band, region, highest_education, imd_band)
JOIN dim_outcome r USING (outcome_code)
LEFT JOIN weekly_vle v USING (source_student_id, module_code, presentation_code)
LEFT JOIN submissions s USING (source_student_id, module_code, presentation_code);
