"""Read the bundled DS317 experiment scores, matrices, and SHAP exports."""

import csv
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from math import isfinite

from display_labels import model_label
from prediction_data import ROOT


REPORT_DIR = ROOT / "data" / "model_evaluation"
MODELS = ("LR", "DT", "LSVC", "LGBM", "RF", "TabM", "ANN-LSTM v1", "EDuHINet adapted")
FEATURES = {
    "F0": "F0", "F1": "F1", "F2_base": "F2-B", "F2_gomcum": "F2-G",
    "F2_phanvi": "F2-P", "F2_gomcum_phanvi": "F2-GP",
}
DEFAULT_FEATURE = "F2_gomcum_phanvi"
STRATEGIES = {"S0": "S0 · Không cân bằng", "S1": "S1 · Trọng số lớp", "S2": "S2 · SMOTENC"}
SPLITS = {"test": "Tập kiểm tra · 2014J", "dev": "Tập hiệu chỉnh · 2014B"}
CLASSES = ("Pass", "Distinction", "Fail", "Withdrawn")
CLASS_METRICS = ("precision", "recall", "f1")
METRICS = {
    "macro_f1": "Macro-F1", "risk_recall_mean": "Risk Recall", "recall_fail": "Recall Fail",
    "recall_withdrawn": "Recall Withdrawn", "accuracy": "Accuracy", "mcc": "MCC",
}
CASE_FIELDS = ("model", "feature_set", "strategy", "split")


def read_json(path):
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_summary():
    return read_json(REPORT_DIR / "report_summary.json")


def best_test_configuration(model):
    summary = load_summary()
    row = next((row for row in summary["model_summary"] if row["model"] == model), None)
    if row is None:
        raise ValueError(f"Chưa có cấu hình Test cao nhất cho {model_label(model)}.")
    feature, strategy, score = (row[key] for key in ("peak_feature_set", "peak_strategy", "peak_macro_f1"))
    if feature not in FEATURES or strategy not in STRATEGIES or not 0 <= score <= 1:
        raise ValueError(f"Cấu hình Test cao nhất của {model_label(model)} không hợp lệ.")
    return feature, strategy, score


def metric_value(row, field, filename, case, *, lower=0):
    raw = row.get(field)
    if raw in (None, ""):
        return None
    value = float(raw)
    if not lower <= value <= 1:
        raise ValueError(f"{filename} có {field} ngoài miền tại {case}.")
    return value


def reported_class_scores(row, filename, case):
    classes = []
    for label in CLASSES:
        suffix = label.lower()
        support = row.get(f"support_{suffix}")
        if support in (None, ""):
            return []
        try:
            count = Decimal(support)
        except InvalidOperation as error:
            raise ValueError(f"{filename} có số lượt của lớp {label} không hợp lệ tại {case}.") from error
        if not count.is_finite() or count < 0 or count != count.to_integral_value():
            raise ValueError(f"{filename} có số lượt của lớp {label} không hợp lệ tại {case}.")
        values = {metric: metric_value(row, f"{metric}_{suffix}", filename, case) for metric in CLASS_METRICS}
        if None in values.values():
            return []
        classes.append({"class": label, "support": int(count), **values})
    return classes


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
            if row.get("source"):
                sources[row["source"]] += 1
            scores[key] = {metric: metric_value(row, metric, path.name, key, lower=-1 if metric == "mcc" else 0)
                           for metric in METRICS}
            scores[key]["classes"] = reported_class_scores(row, path.name, key)

    return scores, load_summary(), path.name, sources


def confusion_matrix(case, published):
    model, feature, strategy, split = case
    path = REPORT_DIR / "details" / model / feature / strategy / f"{split}.json"
    bundled = REPORT_DIR / "confusion_matrices.json"
    matrix, source = None, ""
    if path.is_file():
        matrix, source = read_json(path)["matrix"], "Kết quả xuất từ lần chạy"
    elif bundled.is_file():
        record = read_json(bundled).get("/".join(case))
        if isinstance(record, dict):
            matrix, source = record["matrix"], record.get("source") or "Ma trận từ bộ bàn giao DS317"
        elif record is not None:
            matrix, source = record, "Ma trận từ lần chạy chính thức"
    if matrix is None and published and case == tuple(published[field] for field in CASE_FIELDS):
        matrix, source = published["matrix"], "Báo cáo kết quả, mục 5.2"
    if matrix is None:
        return None, ""
    if len(matrix) != len(CLASSES) or any(
        len(row) != len(CLASSES) or any(type(value) is not int or value < 0 for value in row) for row in matrix
    ):
        raise ValueError(f"Ma trận của {model_label(model)} cần 4 × 4 số đếm nguyên không âm.")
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


def available_shap_configuration(model, preferred, scores):
    root = REPORT_DIR / "shap" / model
    if not root.is_dir():
        return None
    available = [(feature, strategy) for feature in FEATURES for strategy in STRATEGIES
                 if all((root / feature / strategy / f"{label}.json").is_file() for label in CLASSES)]
    if preferred[:2] in available:
        return preferred
    if not available:
        return None

    candidates = []
    for feature, strategy in available:
        score = scores.get((model, feature, strategy, "test"), {}).get("macro_f1")
        if score is not None:
            candidates.append((feature, strategy, score))
    return max(candidates, key=lambda case: case[2], default=None)


def load_shap_results(model, feature, strategy):
    results = {label: shap_result(model, feature, strategy, label) for label in CLASSES}
    if not all(results.values()):
        return None

    cohorts = [frozenset(sample["case_id"] for sample in result["samples"]) for result in results.values()]
    if len({result["unit"] for result in results.values()}) != 1 or len(set(cohorts)) != 1:
        raise ValueError("Các tệp SHAP phải có cùng đơn vị và danh sách lượt được giải thích.")
    return results
