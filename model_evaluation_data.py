"""Read published DS317 scores and optional evaluation and SHAP exports."""

import csv
import json
from collections import Counter
from math import isfinite

from overview import ROOT


REPORT_DIR = ROOT / "data" / "model_evaluation"
MODELS = ("LR", "DT", "LSVC", "LGBM", "RF", "TabM", "ANN-LSTM v1", "EDuHINet adapted")
FEATURES = {
    "F0": "F0", "F1": "F1", "F2_base": "F2-B", "F2_gomcum": "F2-G",
    "F2_phanvi": "F2-P", "F2_gomcum_phanvi": "F2-GP",
}
DEFAULT_FEATURE = "F2_gomcum_phanvi"
STRATEGIES = {"S0": "S0 · Không cân bằng", "S1": "S1 · Trọng số lớp", "S2": "S2 · SMOTENC"}
SPLITS = {"test": "Test · 2014J", "dev": "Dev · 2014B"}
CLASSES = ("Pass", "Distinction", "Fail", "Withdrawn")
METRICS = {
    "macro_f1": "Macro-F1", "risk_recall_mean": "Risk Recall", "recall_fail": "Recall Fail",
    "recall_withdrawn": "Recall Withdrawn", "accuracy": "Accuracy", "mcc": "MCC",
}
CASE_FIELDS = ("model", "feature_set", "strategy", "split")


def read_json(path):
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_report():
    path = REPORT_DIR / "metrics.csv"
    if not path.is_file():
        path = REPORT_DIR / "report_metrics.csv"

    scores = {}
    sources = Counter()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {*CASE_FIELDS, "macro_f1"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} thiếu cột cấu hình hoặc macro_f1.")
        for row in reader:
            key = tuple(row[field] for field in CASE_FIELDS)
            if key in scores or any(value not in options for value, options in zip(
                key, (MODELS, FEATURES, STRATEGIES, SPLITS), strict=True
            )):
                raise ValueError(f"{path.name} có cấu hình trùng hoặc ngoài phạm vi: {key}.")
            scores[key] = {}
            if row.get("source"):
                sources[row["source"]] += 1
            for metric in METRICS:
                value = float(row[metric]) if row.get(metric) not in (None, "") else None
                lower = -1 if metric == "mcc" else 0
                if value is not None and not lower <= value <= 1:
                    raise ValueError(f"{path.name} có {metric} ngoài miền tại {key}.")
                scores[key][metric] = value

    return scores, read_json(REPORT_DIR / "report_summary.json"), path.name, sources


def confusion_matrix(case, published):
    model, feature, strategy, split = case
    path = REPORT_DIR / "details" / model / feature / strategy / f"{split}.json"
    bundled = REPORT_DIR / "confusion_matrices.json"
    matrix, source = None, ""
    if path.is_file():
        matrix, source = read_json(path)["matrix"], "Kết quả xuất từ lần chạy"
    elif bundled.is_file():
        matrix = read_json(bundled).get("/".join(case))
        if matrix is not None:
            source = "Ma trận từ lần chạy chính thức ANN-LSTM v1"
    if matrix is None and case == tuple(published[field] for field in CASE_FIELDS):
        matrix, source = published["matrix"], "Báo cáo kết quả, mục 5.2"
    if matrix is None:
        return None, ""
    if len(matrix) != len(CLASSES) or any(
        len(row) != len(CLASSES) or any(type(value) is not int or value < 0 for value in row) for row in matrix
    ):
        raise ValueError(f"Ma trận của {model} cần 4 × 4 số đếm nguyên không âm.")
    return matrix, source


def class_metrics(matrix):
    results = []
    for index, label in enumerate(CLASSES):
        correct = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        results.append({
            "class": label, "support": support, "precision": correct / predicted if predicted else 0,
            "recall": correct / support if support else 0,
            "f1": 2 * correct / (predicted + support) if predicted + support else 0,
        })
    return results


def shap_result(model, feature, strategy, label):
    path = REPORT_DIR / "shap" / model / feature / strategy / f"{label}.json"
    if not path.is_file():
        return None
    result = read_json(path)
    samples = result["samples"]
    if not result["unit"] or not result["background"] or not samples:
        raise ValueError("Tệp SHAP cần đơn vị, mô tả tập nền và ít nhất một lượt giải thích.")
    feature_names = {item["name"] for item in samples[0]["features"]}
    ids = set()
    for sample in samples:
        features = sample["features"]
        if (not sample["case_id"] or sample["case_id"] in ids or not feature_names
                or len(features) != len(feature_names) or {item["name"] for item in features} != feature_names
                or not all(isfinite(sample[field]) for field in ("base_value", "output_value"))
                or not all(isfinite(item["shap_value"]) for item in features)):
            raise ValueError("Tệp SHAP có mã lượt trùng, danh sách đặc trưng lệch hoặc điểm không hợp lệ.")
        ids.add(sample["case_id"])
    return result
