"""Shared filters and measurements for the historical overview."""

import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent
MISSING_VALUE = "—"
FILTER_COLUMNS = {
    "periods": "o.presentation_code",
    "modules": "o.module_code",
    "age": "p.age_band",
    "regions": "p.region",
    "education": "p.highest_education",
    "imd": "p.imd_band",
    "attempts": "least(f.num_previous_attempts, 2)",
}
OUTCOME_GROUPS = {
    "Học phần": "module_code", "Nhóm tuổi": "age_band", "Vùng": "region",
    "Học vấn": "highest_education", "Mức IMD": "imd_band",
    "Số lần học trước": "attempt_band", "Tải tín chỉ": "credit_band",
}
ACTIVITY_MEASURES = {
    "Số ngày có tương tác": ("active_days_first_week", (2, 4), ("0 ngày", "1–2 ngày", "3–4 ngày", "5–7 ngày")),
    "Lượt nhấp trên VLE": ("clicks_first_week", (10, 30), ("0 lượt", "1–10 lượt", "11–30 lượt", "31+ lượt")),
    "Lượt nhấp diễn đàn": ("forum_clicks_first_week", (5, 15), ("0 lượt", "1–5 lượt", "6–15 lượt", "16+ lượt")),
    "Lượt nhấp bài trắc nghiệm": ("quiz_clicks_first_week", (5, 15), ("0 lượt", "1–5 lượt", "6–15 lượt", "16+ lượt")),
}
DATE_BANDS = ("Trước khai giảng", "Ngày 0–6", "Ngày 7–27", "Từ ngày 28", "Chưa rõ ngày")

OUTCOME_MEASURES = """
    count(*) AS n,
    count(*) FILTER (WHERE is_non_completion) AS non_completion,
    count(*) FILTER (WHERE outcome_code = 'Fail') AS fail,
    count(*) FILTER (WHERE outcome_code = 'Withdrawn') AS withdrawn,
    count(*) FILTER (WHERE NOT is_non_completion) AS completed
"""


def snapshot_directory(data_root=ROOT / "data"):
    metadata = json.loads((data_root / "current.json").read_text(encoding="utf-8"))
    return data_root / "snapshots" / metadata["snapshot"]


def count_text(value):
    return f"{value:,}".replace(",", ".")


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def percent_text(value):
    return f"{value:.2%}".replace(".", ",") if value is not None else "Không có dữ liệu"


def query_rows(connection, statement, params=None):
    result = connection.execute(statement, params or [])
    fields = [column[0] for column in result.description]
    return [dict(zip(fields, row, strict=True)) for row in result.fetchall()]


def filter_catalog(snapshot):
    with duckdb.connect(config={"threads": "1"}) as connection:
        offerings = connection.execute("""
            SELECT presentation_code, module_code FROM read_parquet(?) ORDER BY 1, 2
        """, [str(snapshot / "dim_course_offering.parquet")]).fetchall()
        profiles = query_rows(connection, """
            SELECT age_band, region, highest_education, imd_band FROM read_parquet(?)
        """, [str(snapshot / "dim_learner_profile.parquet")])
    return {
        "offerings": offerings,
        "age": sorted({row["age_band"] for row in profiles}),
        "regions": sorted({row["region"] for row in profiles}),
        "education": sorted({row["highest_education"] for row in profiles}),
        "imd": sorted({row["imd_band"] for row in profiles}, key=imd_order),
    }


def imd_order(label):
    return int(label.split("-")[0]) if label[0].isdigit() else 101


def activity_distribution(connection, column, bounds, labels):
    rows = query_rows(connection, f"""
        WITH eligible AS (
            SELECT *, CASE WHEN {column} = 0 THEN 1
                           WHEN {column} <= ? THEN 2
                           WHEN {column} <= ? THEN 3 ELSE 4 END AS band
            FROM scoped WHERE eligible_first_week_flag AND {column} IS NOT NULL
        )
        SELECT band, {OUTCOME_MEASURES} FROM eligible GROUP BY band ORDER BY band
    """, list(bounds))
    for row in rows:
        row["label"] = labels[row["band"] - 1]
    return rows


def load_overview(snapshot, filters):
    params = [str(snapshot / f"{table}.parquet") for table in (
        "fact_enrollment", "dim_course_offering", "dim_learner_profile", "dim_outcome",
        "dim_student", "dim_relative_day", "dim_relative_day",
    )]
    conditions = []
    for key, column in FILTER_COLUMNS.items():
        values = filters.get(key)
        if values:
            conditions.append(f"{column} IN ({', '.join('?' for _ in values)})")
            params.extend(values)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""

    with duckdb.connect(config={"threads": "1"}) as connection:
        connection.execute(f"""
            CREATE TEMP TABLE scoped AS
            SELECT s.student_key, o.module_code, o.presentation_code, o.duration_days,
                   p.age_band, p.region, p.highest_education, p.imd_band,
                   d.outcome_code, d.is_non_completion,
                   CASE least(f.num_previous_attempts, 2)
                       WHEN 0 THEN '0 lần' WHEN 1 THEN '1 lần' ELSE 'Từ 2 lần' END AS attempt_band,
                   CASE WHEN f.studied_credits < 60 THEN 'Dưới 60 tín chỉ'
                        WHEN f.studied_credits < 120 THEN '60–119 tín chỉ' ELSE 'Từ 120 tín chỉ' END AS credit_band,
                   CASE WHEN registered.day_offset IS NULL THEN 5 WHEN registered.is_pre_start THEN 1
                        WHEN registered.study_week = 1 THEN 2 WHEN registered.study_week <= 4 THEN 3 ELSE 4 END AS registration_band,
                   CASE WHEN withdrawn.day_offset IS NULL THEN 5 WHEN withdrawn.is_pre_start THEN 1
                        WHEN withdrawn.study_week = 1 THEN 2 WHEN withdrawn.study_week <= 4 THEN 3 ELSE 4 END AS withdrawal_band,
                   f.eligible_first_week_flag, f.active_days_first_week,
                   f.clicks_first_week, f.forum_clicks_first_week, f.quiz_clicks_first_week,
                   f.tma_submissions, f.cma_submissions, f.exam_submissions,
                   f.submissions_with_known_deadline, f.on_time_submissions
            FROM read_parquet(?) f
            JOIN read_parquet(?) o USING (offering_key)
            JOIN read_parquet(?) p USING (profile_key)
            JOIN read_parquet(?) d USING (outcome_key)
            JOIN read_parquet(?) s ON s.student_key = f.student_key
            LEFT JOIN read_parquet(?) registered ON registered.day_offset = f.registration_day
            LEFT JOIN read_parquet(?) withdrawn ON withdrawn.day_offset = f.withdrawal_day
            {where}
        """, params)
        metrics = query_rows(connection, f"""
            SELECT {OUTCOME_MEASURES},
                   count(DISTINCT student_key) AS students,
                   count(*) FILTER (WHERE eligible_first_week_flag) AS week_eligible,
                   count(*) FILTER (WHERE eligible_first_week_flag AND active_days_first_week > 0) AS week_active
            FROM scoped
        """)[0]
        grouped = {
            name: query_rows(connection, f"""
                SELECT {column} AS label, {OUTCOME_MEASURES}
                FROM scoped GROUP BY {column} ORDER BY non_completion::DOUBLE / n DESC, label
            """) for name, column in OUTCOME_GROUPS.items()
        }
        periods = query_rows(connection, f"""
            SELECT presentation_code AS label, {OUTCOME_MEASURES},
                   count(DISTINCT module_code) AS modules, min(duration_days) AS min_days,
                   max(duration_days) AS max_days
            FROM scoped GROUP BY presentation_code ORDER BY presentation_code
        """)
        timing = query_rows(connection, """
            WITH registered AS (SELECT registration_band AS band, count(*) AS n FROM scoped GROUP BY band),
                 withdrawn AS (SELECT withdrawal_band AS band, count(*) AS n FROM scoped
                               WHERE outcome_code = 'Withdrawn' GROUP BY band)
            SELECT band, coalesce(registered.n, 0) AS registrations, coalesce(withdrawn.n, 0) AS withdrawals
            FROM range(1, 6) AS bands(band)
            LEFT JOIN registered USING (band) LEFT JOIN withdrawn USING (band) ORDER BY band
        """)
        activities = {name: activity_distribution(connection, *args) for name, args in ACTIVITY_MEASURES.items()}
        submissions = query_rows(connection, """
            SELECT outcome_code AS label, sum(submissions_with_known_deadline) AS n,
                   sum(on_time_submissions) AS on_time, sum(tma_submissions) AS tma,
                   sum(cma_submissions) AS cma, sum(exam_submissions) AS exam
            FROM scoped GROUP BY outcome_code
            ORDER BY CASE outcome_code WHEN 'Distinction' THEN 1 WHEN 'Pass' THEN 2
                                       WHEN 'Fail' THEN 3 ELSE 4 END
        """)
    for row in timing:
        row["label"] = DATE_BANDS[row["band"] - 1]
    return {"metrics": metrics, "grouped": grouped, "periods": periods, "timing": timing,
            "activities": activities, "submissions": submissions}
