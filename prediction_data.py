"""Load the exported per-enrollment predictions for the alert page."""

import csv
from decimal import Decimal, InvalidOperation
from hashlib import blake2s
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PREDICTIONS_FILE = ROOT / "data" / "predictions" / "test_predictions.csv"
KEY_FIELDS = ("code_module", "code_presentation", "id_student")
SCORE_FIELDS = ("p_Fail", "p_Withdrawn")
WEEK_FIELDS = tuple(f"clicks_week_{week}" for week in range(1, 5))
DETAIL_FIELDS = (*WEEK_FIELDS, "days_since_last_vle", "n_assessments_due_by_day27", "n_missed_due_by_day27")
DIRECTIONS = ("Fail", "Withdrawn", "Chưa phân biệt")


def enrollment_key(row):
    return tuple((row.get(field) or "").strip() for field in KEY_FIELDS)


def display_id(key):
    return "LH-" + blake2s("\x1f".join(key).encode("utf-8"), digest_size=8).hexdigest().upper()


def probability(raw, field, line):
    raw = (raw or "").strip()
    if raw in ("", "?"):
        return None
    try:
        value = Decimal(raw)
    except InvalidOperation as error:
        raise ValueError(f"Dòng {line} có {field} không đọc được.") from error
    if not value.is_finite() or not 0 <= value <= 1:
        raise ValueError(f"Dòng {line} có {field} ngoài khoảng 0–1.")
    return value


def load_predictions():
    if not PREDICTIONS_FILE.is_file():
        return None

    predictions = []
    seen = set()
    with PREDICTIONS_FILE.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {*KEY_FIELDS, *SCORE_FIELDS} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Thiếu cột {', '.join(sorted(missing))}.")
        for row in reader:
            key = enrollment_key(row)
            if not all(key) or key in seen:
                raise ValueError(f"Dòng {reader.line_num} có khóa lượt học thiếu hoặc trùng.")
            seen.add(key)
            fail, withdrawn = (probability(row.get(field), field, reader.line_num) for field in SCORE_FIELDS)
            risk, direction = None, None
            if fail is not None and withdrawn is not None:
                risk = fail + withdrawn
                if risk > Decimal("1.000001"):
                    raise ValueError(f"Dòng {reader.line_num} có tổng hai xác suất lớn hơn 1.")
                risk = min(risk, Decimal(1))
                direction = DIRECTIONS[0] if fail > withdrawn else DIRECTIONS[1] if withdrawn > fail else DIRECTIONS[2]
            predictions.append({
                "key": key, "case_id": display_id(key), "module": key[0], "period": key[1],
                "fail": fail, "withdrawn": withdrawn, "risk": risk, "direction": direction,
                "features": {field: row.get(field) for field in DETAIL_FIELDS},
            })
    return predictions


def detail_features(prediction):
    features = prediction["features"].copy()
    path = PREDICTIONS_FILE.with_name("alert_features.csv")
    if path.is_file() and any(not features[field] for field in DETAIL_FIELDS):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if enrollment_key(row) == prediction["key"]:
                    features = {field: features[field] or row.get(field) for field in DETAIL_FIELDS}
                    break

    numbers = {}
    for field, raw in features.items():
        try:
            value = Decimal(raw) if raw is not None else None
        except InvalidOperation:
            value = None
        numbers[field] = value if value is not None and value.is_finite() and value >= 0 else None
    return numbers
