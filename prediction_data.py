"""Shared labels and enrollment identifiers for the forecast and SHAP views."""

from hashlib import blake2s
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PREDICTIONS_FILE = ROOT / "data" / "predictions" / "test_predictions.csv"
ALERT_THRESHOLD = 0.50
KEY_FIELDS = ("code_module", "code_presentation", "id_student")
RAW_FILES = ("courses.csv", "studentInfo.csv", "studentRegistration.csv", "vle.csv",
             "studentVle.csv", "assessments.csv", "studentAssessment.csv")
WEEK_FIELDS = tuple(f"clicks_week_{week}" for week in range(1, 5))
DETAIL_FIELDS = (*WEEK_FIELDS, "days_since_last_vle", "n_assessments_due_by_day27", "n_missed_due_by_day27")
OUTCOMES = {
    "Pass": "Đạt",
    "Distinction": "Đạt xuất sắc",
    "Fail": "Không đạt",
    "Withdrawn": "Rút học phần",
}


def display_id(key):
    return "LH-" + blake2s("\x1f".join(key).encode("utf-8"), digest_size=8).hexdigest().upper()
