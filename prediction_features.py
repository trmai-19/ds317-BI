"""Build ANN-LSTM's day-27 F2_base from the seven raw OULAD tables."""

import re

import numpy as np
import pandas as pd

from prediction_data import KEY_FIELDS, WEEK_FIELDS


CUTOFF = 27
KEYS = list(KEY_FIELDS)
COURSE_KEYS = KEYS[:2]
SITE_KEYS = [*COURSE_KEYS, "id_site"]
LOG_FIELDS = [*KEYS, "id_site", "date", "sum_click"]
PROFILE = ["region", "highest_education", "imd_band", "age_band", "num_of_prev_attempts", "studied_credits"]
NA_VALUES = ["?", " ", "na", "none", "<na>"]


def read_table(raw, name, columns, *, optional=(), **options):
    path = raw / name
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    missing = set(columns) - set(header.columns)
    if missing:
        raise ValueError(f"{name} thiếu cột {', '.join(sorted(missing))}.")
    usecols = [*columns, *(col for col in optional if col in header.columns)]
    return pd.read_csv(path, usecols=usecols, encoding="utf-8-sig", na_values=NA_VALUES, **options)


def normalize_keys(frame):
    for key in COURSE_KEYS:
        if key in frame:
            frame[key] = frame[key].astype("string").str.strip().str.upper().replace("", pd.NA)
    return frame


def valid_ids(frame, keys):
    valid = frame[keys].notna().all(axis=1)
    for key in keys:
        if key.startswith("id_"):
            valid &= frame[key].gt(0) & frame[key].mod(1).eq(0)
    return valid


def reference_table(raw, name, keys, columns, *, optional=()):
    frame = normalize_keys(read_table(raw, name, [*keys, *columns], optional=optional))
    frame = frame.loc[valid_ids(frame, keys)]
    return frame.loc[~frame.duplicated(keys, keep=False)]


def enrollment_frame(raw):
    courses = reference_table(raw, "courses.csv", COURSE_KEYS, ["module_presentation_length"])
    students = reference_table(raw, "studentInfo.csv", KEYS, PROFILE, optional=["final_result"])
    registrations = reference_table(raw, "studentRegistration.csv", KEYS,
                                    ["date_registration", "date_unregistration"])
    eligible = registrations.loc[
        registrations["date_registration"].le(CUTOFF)
        & (registrations["date_unregistration"].isna() | registrations["date_unregistration"].gt(CUTOFF))
    ]
    enrollments = (
        students.merge(eligible[KEYS + ["date_registration"]], on=KEYS, validate="one_to_one")
        .merge(courses, on=COURSE_KEYS, validate="many_to_one")
        .sort_values(KEYS, ignore_index=True)
    )
    if enrollments.empty:
        raise ValueError("Không có lượt đăng ký còn học ở cuối ngày 27.")
    for col in ("region", "highest_education", "imd_band", "age_band", "final_result"):
        if col in enrollments:
            enrollments[col] = enrollments[col].astype("string").str.strip().replace("", pd.NA)
    enrollments["imd_band"] = enrollments["imd_band"].replace("10-20", "10-20%")
    enrollments["id_student"] = enrollments["id_student"].astype("int64")
    enrollments["row_id"] = np.arange(len(enrollments))
    return enrollments


def read_vle(raw, enrollments):
    sites = reference_table(raw, "vle.csv", SITE_KEYS, ["activity_type"])
    sites["activity_type"] = sites["activity_type"].astype("string").str.strip().replace("", pd.NA)
    cohort = enrollments[KEYS + ["row_id"]]
    observed_columns = ["row_id", "id_site", "date", "sum_click", "activity_type"]
    chunks = []
    with read_table(raw, "studentVle.csv", LOG_FIELDS, chunksize=400_000) as reader:
        for chunk in reader:
            window = chunk.loc[chunk["date"].between(0, CUTOFF)]
            if window.empty:
                continue
            window = normalize_keys(window)
            valid = valid_ids(window, KEYS + ["id_site"]) & window["date"].mod(1).eq(0)
            window = window.loc[valid & window["sum_click"].ge(0) & window["sum_click"].mod(1).eq(0)]
            window = window.merge(cohort, on=KEYS, validate="many_to_one")
            if not window.empty:
                matched = window.merge(sites, on=SITE_KEYS, validate="many_to_one")
                if matched["activity_type"].isna().any():
                    raise ValueError("Có tài nguyên trong danh mục VLE thiếu loại hoạt động.")
                chunks.append(matched[observed_columns])

    if not chunks:
        return pd.DataFrame({column: pd.Series(dtype=str if column == "activity_type" else int)
                             for column in [*observed_columns, "week"]})
    # A row_id represents the three enrollment keys. Deduplicate across CSV chunks.
    logs = pd.concat(chunks, ignore_index=True)
    del chunks
    logs = logs.drop_duplicates(observed_columns[:-1])
    logs["week"] = logs["date"] // 7 + 1
    return logs


def base_vle_features(logs, index, activity_fields):
    if logs.empty:
        fields = ["total_clicks", "active_days", "active_weeks", "unique_sites", "has_vle_interaction",
                  *WEEK_FIELDS, "clicks_week_std", *activity_fields]
        return pd.DataFrame(0, index=index, columns=fields)
    grouped = logs.groupby("row_id", sort=False)
    counts = grouped.agg(total_clicks=("sum_click", "sum"), active_days=("date", "nunique"),
                         active_weeks=("week", "nunique"), unique_sites=("id_site", "nunique"))
    counts["has_vle_interaction"] = 1
    weeks = logs.pivot_table(index="row_id", columns="week", values="sum_click", aggfunc="sum", fill_value=0)
    weeks = weeks.reindex(index=index, columns=range(1, 5), fill_value=0)
    weeks.columns = list(WEEK_FIELDS)
    weeks["clicks_week_std"] = weeks[list(WEEK_FIELDS)].astype(float).std(axis=1, ddof=0)
    names = logs["activity_type"].map(lambda name: "clicks_type_" + re.sub(r"[^0-9a-zA-Z]+", "_", name.lower()).strip("_"))
    by_activity = logs.assign(feature=names).pivot_table(index="row_id", columns="feature",
                                                        values="sum_click", aggfunc="sum", fill_value=0)
    by_activity = by_activity.reindex(index=index, columns=activity_fields, fill_value=0)
    return pd.concat([counts.reindex(index, fill_value=0), weeks, by_activity], axis=1)


def clean_assessment_tables(raw):
    schedule = reference_table(raw, "assessments.csv", ["id_assessment"],
                               [*COURSE_KEYS, "assessment_type", "date"]).rename(columns={"date": "due_day"})
    submissions = reference_table(raw, "studentAssessment.csv", ["id_assessment", "id_student"],
                                  ["date_submitted", "is_banked"])
    return schedule, submissions


def assessment_features(schedule, submissions, enrollments):
    observed = submissions.loc[submissions["date_submitted"].le(CUTOFF) & submissions["is_banked"].isin([0, 1])]
    members = enrollments[KEYS + ["row_id", "date_registration"]]
    events = observed.merge(schedule, on="id_assessment", validate="many_to_one").merge(
        members, on=KEYS, validate="many_to_one",
    )
    current = events.loc[events["is_banked"].eq(0) & events["date_submitted"].ge(events["date_registration"])]
    counts = current.assign(tma=current["assessment_type"].eq("TMA"), cma=current["assessment_type"].eq("CMA"))
    counts = counts.groupby("row_id").agg(n_submissions_by_day27=("id_assessment", "size"),
                                           n_unique_assessments_submitted=("id_assessment", "nunique"),
                                           n_tma_submitted=("tma", "sum"), n_cma_submitted=("cma", "sum"))

    due = members.merge(schedule.loc[schedule["due_day"].le(CUTOFF)], on=COURSE_KEYS, validate="many_to_many")
    before_registration = due["due_day"].lt(due["date_registration"])
    required = due.loc[~before_registration].merge(
        observed, on=["id_assessment", "id_student"], how="left", validate="one_to_one",
    )
    required = required.loc[~required["is_banked"].eq(1)]
    dates = required["date_submitted"].where(required["date_submitted"].ge(required["date_registration"]))
    required = required.assign(submitted=dates.notna(), late=dates.gt(required["due_day"]),
                               earliness=required["due_day"] - dates)
    required_stats = required.groupby("row_id").agg(
        n_assessments_due_by_day27=("id_assessment", "size"),
        n_due_submitted_by_day27=("submitted", "sum"),
        n_late_submissions_by_day27=("late", "sum"),
        mean_submission_earliness=("earliness", "mean"),
    )
    index = enrollments.index
    missing = required.loc[~required["submitted"]]
    counts = counts.reindex(index, fill_value=0)
    counts["n_banked_submissions"] = events.loc[events["is_banked"].eq(1)].groupby("row_id").size().reindex(index, fill_value=0)
    counts["n_assessments_due_before_registration"] = due.loc[before_registration].groupby("row_id").size().reindex(index, fill_value=0)
    frame = counts.join(required_stats)
    for column in ("n_assessments_due_by_day27", "n_due_submitted_by_day27", "n_late_submissions_by_day27"):
        frame[column] = frame[column].fillna(0).astype(int)
    due_count = frame["n_assessments_due_by_day27"]
    submitted_count = frame["n_due_submitted_by_day27"]
    frame["n_missed_due_by_day27"] = due_count - submitted_count
    frame["submission_rate_due_by_day27"] = submitted_count / due_count.where(due_count.gt(0))
    frame["late_rate_due_by_day27"] = frame["n_late_submissions_by_day27"] / submitted_count.where(submitted_count.gt(0))
    frame["days_since_last_submission"] = CUTOFF - current.groupby("row_id")["date_submitted"].max().reindex(index)
    frame["has_assessment_due_before_registration"] = frame["n_assessments_due_before_registration"].gt(0).astype(int)
    frame["has_assessment_opportunity_by_day27"] = due_count.gt(0).astype(int)
    frame["has_submission_by_day27"] = frame["n_submissions_by_day27"].gt(0).astype(int)
    latest = required.groupby("row_id")["due_day"].max().reindex(index)
    oldest_missing = missing.groupby("row_id")["due_day"].min().reindex(index)
    return frame, latest.to_numpy(dtype=float), oldest_missing.to_numpy(dtype=float)


def participation_groups(vle, assessments):
    total = vle["total_clicks"]
    early = vle[list(WEEK_FIELDS[:2])].sum(axis=1)
    late = vle[list(WEEK_FIELDS[2:])].sum(axis=1)
    return pd.DataFrame({
        "assessment_progress_group": np.select(
            [assessments["n_assessments_due_by_day27"].eq(0), assessments["n_missed_due_by_day27"].gt(0),
             assessments["n_late_submissions_by_day27"].gt(0)],
            ["no_due", "missed_any", "all_submitted_some_late"], default="all_submitted_on_time",
        ),
        "vle_timing_group": np.select(
            [vle["has_vle_interaction"].eq(0), total.lt(20), early * 5 >= total * 3, late * 5 >= total * 3],
            ["no_log", "low_signal", "early_heavy", "late_heavy"], default="balanced_halves",
        ),
    })


def recent_activity(observed, enrollments, extensions):
    # Same F5 calculations as the experiment, with missing values retained for smaller cohorts.
    last_14 = extensions.LAST_14_START
    last_week = extensions.LAST_WEEK_START
    registered = enrollments["date_registration"].to_numpy(dtype=int)
    practice = np.zeros((len(enrollments), CUTOFF + 1 - last_14), dtype=bool)
    quiz = observed.loc[observed["activity_type"].isin(extensions.PRACTICE_TYPES) & observed["date"].ge(last_14)]
    practice[quiz["row_id"].to_numpy(dtype=int), quiz["date"].to_numpy(dtype=int) - last_14] = True
    change = (practice[:, 7:].sum(axis=1) - practice[:, :7].sum(axis=1)) / 7
    forum = observed.loc[observed["activity_type"].eq("forumng")].groupby("row_id")["date"].max()
    visits = observed.groupby(["row_id", "id_site"])["date"].agg(first="min", last="max")
    recent = visits.loc[visits["last"].ge(last_week)]
    novelty = recent["first"].ge(last_week).groupby(level="row_id").mean()
    return pd.DataFrame({
        "practice_active_rate_last14": practice.sum(axis=1) / (CUTOFF + 1 - np.maximum(registered, last_14)),
        "practice_active_rate_change_7d": np.where(registered <= last_14, change, np.nan),
        "days_since_last_forum": CUTOFF - forum.reindex(enrollments.index),
        "new_site_share_last7": novelty.reindex(enrollments.index),
    })


def build_f2_base(raw, activity_fields, report_progress):
    from build_features import deadline_features, vle_features
    import build_features_f5 as extensions

    report_progress("clean")
    enrollments = enrollment_frame(raw)
    logs = read_vle(raw, enrollments)
    schedule, submissions = clean_assessment_tables(raw)

    report_progress("f0")
    vle = base_vle_features(logs, enrollments.index, activity_fields)
    registration_days = logs["row_id"].map(enrollments["date_registration"])
    observed = logs.loc[logs["sum_click"].gt(0) & logs["date"].ge(registration_days)]
    active = np.zeros((len(enrollments), CUTOFF + 1), dtype=bool)
    active[observed["row_id"].to_numpy(dtype=int), observed["date"].to_numpy(dtype=int)] = True
    registered = enrollments["date_registration"].to_numpy(dtype=int)
    f3 = vle_features(active, registered, vle["clicks_week_3"].to_numpy(dtype=float),
                      vle["clicks_week_4"].to_numpy(dtype=float))
    f0 = pd.concat([
        enrollments.drop(columns="row_id"), vle, f3,
        recent_activity(observed, enrollments, extensions),
    ], axis=1)

    report_progress("f1")
    assessments, latest, oldest_missing = assessment_features(schedule, submissions, enrollments)
    f4 = deadline_features(active, registered, latest, oldest_missing, f3["active_rate_last_7d"].to_numpy())
    f1 = pd.concat([f0, assessments, f4], axis=1)

    report_progress("f2")
    return pd.concat([f1, participation_groups(vle, assessments)], axis=1)
