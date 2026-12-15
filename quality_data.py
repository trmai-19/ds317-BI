"""Read the published OULAD quality reports without rerunning the raw-data pipeline."""

from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ALL_TABLES = "ALL_TABLES"
ALL_PERIODS = "ALL"
DIMENSIONS = {
    "Completeness": "Đầy đủ", "Uniqueness": "Duy nhất", "Validity": "Hợp lệ",
    "Consistency": "Nhất quán", "Timeliness": "Kịp thời", "Accuracy": "Chính xác",
}
TABLES = ("courses", "assessments", "vle", "studentInfo", "studentRegistration", "studentAssessment", "studentVle")
REPORTS = {
    "scorecard": "scorecard_comparison.csv",
    "scorecard_period": "scorecard_comparison_by_presentation.csv",
    "rules": "comparison.csv",
    "rules_period": "comparison_by_presentation.csv",
}
REFERENCE_REPORTS = {
    "references": "internal_reference_comparison.csv",
    "references_period": "internal_reference_comparison_by_presentation.csv",
}
AUDITS = {"clean_tables": "table_stats.csv", "clean_actions": "clean_actions.csv"}
RULE_COUNTS = ("units", "applicable", "eligible", "unmeasured", "passed", "violations")
SUMMARY_COUNTS = ("rules_defined", "rules_measured", "eligible", "applicable", "grains_total", "grains_measured")
INT_FIELDS = {f"{stage}_{field}" for stage in ("before", "after") for field in (*RULE_COUNTS, *SUMMARY_COUNTS)} | {
    "rows_before", "rows_after", "exact_duplicate_rows_removed", "question_mark_cells",
    "imd_values_standardized", "clicks_before", "clicks_after", "clicks_removed", "affected",
}
FLOAT_FIELDS = {f"{stage}_{field}" for stage in ("before", "after") for field in ("score", "coverage", "grain_mean")} | {
    "score_delta_pp", "grain_mean_delta_pp",
}
SHARED_COLUMNS = {"presentation", "table", "dimension", "comparison_state", "score_delta_pp"}
DETAIL_COLUMNS = SHARED_COLUMNS | {"rule_id", "rule", "unit", "basis", "main"} | {
    f"{stage}_{field}" for stage in ("before", "after") for field in (*RULE_COUNTS, "score", "coverage")
}
SUMMARY_COLUMNS = SHARED_COLUMNS | {"grain_mean_delta_pp"} | {
    f"{stage}_{field}" for stage in ("before", "after")
    for field in (*SUMMARY_COUNTS, "score", "coverage", "grain_mean")
}
AUDIT_COLUMNS = {
    "clean_tables": {"table", "rows_before", "rows_after", "exact_duplicate_rows_removed", "question_mark_cells",
                     "imd_values_standardized", "clicks_before", "clicks_after", "clicks_removed"},
    "clean_actions": {"table", "column", "action", "affected"},
}


class ReportChangedError(OSError):
    pass


def file_version(path):
    info = Path(path).stat()
    return info.st_mtime_ns, info.st_size, info.st_ino


def report_inputs():
    report = ROOT / "data" / "quality"
    files = {key: report / filename for key, filename in REPORTS.items()}
    files.update({key: report / filename for key, filename in (REFERENCE_REPORTS | AUDITS).items()
                  if (report / filename).is_file()})
    # File versions form the Streamlit cache key, so remeasuring refreshes the dashboard.
    return "data/quality", tuple((key, str(path), file_version(path)) for key, path in files.items())


def read_report(key, path):
    required = AUDIT_COLUMNS.get(key)
    if required is None:
        required = DETAIL_COLUMNS if key.startswith("rules") or key in REFERENCE_REPORTS else SUMMARY_COLUMNS
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{Path(path).name} thiếu các cột {', '.join(sorted(missing))}.")
        rows = []
        for row in reader:
            for field in row.keys() & INT_FIELDS:
                row[field] = int(row[field]) if row[field] not in (None, "") else None
            for field in row.keys() & FLOAT_FIELDS:
                row[field] = float(row[field]) if row[field] not in (None, "") else None
            if "main" in row:
                row["main"] = row["main"] == "True"
            rows.append(row)
    return rows


def internal_accuracy_row(scorecard, rules):
    row = {**scorecard, "accuracy_basis": "internal_reference"}
    measured_ids = {}
    for stage in ("before", "after"):
        stage_rules = [rule for rule in rules if rule[f"{stage}_units"] is not None]
        measured = [rule for rule in stage_rules if rule[f"{stage}_score"] is not None]
        applicable = sum(rule[f"{stage}_applicable"] or 0 for rule in stage_rules)
        eligible = sum(rule[f"{stage}_eligible"] or 0 for rule in stage_rules)
        measured_ids[stage] = sorted(rule["rule_id"] for rule in measured)
        row.update({
            f"{stage}_rules_defined": len(stage_rules),
            f"{stage}_rules_measured": len(measured),
            f"{stage}_measured_rule_ids": "|".join(measured_ids[stage]),
            f"{stage}_applicable": applicable,
            f"{stage}_eligible": eligible,
            f"{stage}_violations": sum(rule[f"{stage}_violations"] or 0 for rule in stage_rules),
            f"{stage}_score": mean(rule[f"{stage}_score"] for rule in measured) if measured else None,
            f"{stage}_coverage": eligible / applicable if applicable else None,
        })

    row["score_delta_pp"] = None
    if row["before_score"] is None or row["after_score"] is None:
        row["comparison_state"] = "not_measurable_in_both"
    elif measured_ids["before"] != measured_ids["after"]:
        row["comparison_state"] = "different_measured_rule_sets"
    else:
        row["comparison_state"] = "comparable"
        row["score_delta_pp"] = round(100 * (row["after_score"] - row["before_score"]), 6)
    return row


def apply_internal_accuracy(scorecards, references):
    by_scope = defaultdict(list)
    for rule in references:
        if rule["basis"] == "internal_reference":
            for table in (rule["table"], ALL_TABLES):
                by_scope[rule["presentation"], table].append(rule)

    for index, row in enumerate(scorecards):
        rules = by_scope.get((row["presentation"], row["table"]))
        if (row["dimension"] == "Accuracy" and rules and not row.get("accuracy_basis")
                and not (row["before_rules_defined"] or row["after_rules_defined"])):
            scorecards[index] = internal_accuracy_row(row, rules)


def load_reports(inputs):
    reports = {key: read_report(key, path) for key, path, _ in inputs}
    if any(file_version(path) != version for _, path, version in inputs):
        raise ReportChangedError("Báo cáo CLDL vừa được thay trong lúc đọc.")
    for suffix in ("", "_period"):
        apply_internal_accuracy(reports[f"scorecard{suffix}"], reports.get(f"references{suffix}", ()))
    return reports


def scope_rows(rows, table, period, *, scorecard=False):
    return [row for row in rows if row["presentation"] == period and (
        row["table"] == table if scorecard or table != ALL_TABLES else True
    )]
