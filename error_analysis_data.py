"""Analyse the locked Test predictions of the two deployed models."""

from hashlib import sha256
from io import BytesIO
from math import isclose

import numpy as np
import pandas as pd

from model_evaluation_data import CLASSES, FEATURES, STRATEGIES, class_metrics, confusion_matrix, load_report, load_shap_results
from prediction_data import ALERT_THRESHOLD, KEY_FIELDS, PREDICTIONS_FILE, WEEK_FIELDS, display_id
from prediction_runtime import MODEL_CONFIGS


RISK_CLASSES = ("Fail", "Withdrawn")
# Canonical LF digests of the verified exports also work in a Linux Git checkout.
PREDICTION_EXPORTS = {
    "ANN-LSTM": (PREDICTIONS_FILE, "71a42e10556dbf6e4f7c3bcf3dfd9877b7d41b1ea8336a6853872eafe4377547"),
    "LightGBM": (PREDICTIONS_FILE.with_name("lightgbm_test_predictions.csv"),
                 "9908faeb7290d92b70acaa59252ec9331208f14ee4fd96bcbd511a2c035fd7fd"),
}
PROFILE_EXPORT = (PREDICTIONS_FILE.with_name("error_profile_features.csv"),
                  "2e9b599b7b7f665c2ae20458d15b7a7c850d33aee32adde1ecf38eb85545e393")
PROBABILITY_FIELDS = tuple(f"p_{label}" for label in CLASSES)
PROFILE_FIELDS = ("total_clicks", "active_days", *WEEK_FIELDS, "active_rate_last_7d",
                  "module_active_rate_last_7d_percentile", "days_since_last_vle",
                  "n_assessments_due_by_day27", "n_missed_due_by_day27", "n_submissions_by_day27")
PROFILE_MEASURES = ("total_clicks", "active_days", "clicks_week_4", "active_rate_last_7d",
                    "days_since_last_vle", "missed_rate")
DRIFT_FIELDS = ("total_clicks", "active_days", "active_rate_last_7d", "days_since_last_vle",
                "n_assessments_due_by_day27", "module_active_rate_last_7d_percentile")


def read_export(path, digest, required, *, keys=KEY_FIELDS):
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"{path.name} không khớp tệp đã đối chiếu với bộ bàn giao.")
    frame = pd.read_csv(BytesIO(content), dtype={field: "string" for field in keys})
    if not set(required).issubset(frame.columns):
        raise ValueError(f"{path.name} thiếu cột bắt buộc.")
    if frame.empty or frame[list(keys)].isna().any().any() or frame.duplicated(list(keys)).any():
        raise ValueError(f"{path.name} có khóa lượt học thiếu hoặc trùng lặp.")
    return frame


def verified_predictions(model, scores, report):
    config = MODEL_CONFIGS[model]
    case = (config.report_name, config.feature_set, config.strategy, "test")
    frame = read_export(*PREDICTION_EXPORTS[model], (*KEY_FIELDS, "y_true", "y_pred", *PROBABILITY_FIELDS))
    if not frame["code_presentation"].eq("2014J").all():
        raise ValueError(f"{model} có lượt học ngoài tập Test 2014J.")
    if not frame["y_true"].isin(CLASSES).all() or not frame["y_pred"].isin(CLASSES).all():
        raise ValueError(f"{model} có nhãn thực tế hoặc dự báo không hợp lệ.")
    probabilities = frame[list(PROBABILITY_FIELDS)].to_numpy(dtype=float)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError(f"{model} có xác suất dự báo không hợp lệ.")

    matrix, _ = confusion_matrix(case, report.get("documented_detail"))
    observed = pd.crosstab(frame["y_true"], frame["y_pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    if matrix is None or observed.to_numpy().tolist() != matrix:
        raise ValueError(f"Ma trận nhầm lẫn của {model} không khớp kết quả Test đã bàn giao.")
    test = scores[case]
    accuracy = np.trace(observed.to_numpy()) / len(frame)
    per_class = class_metrics(matrix)
    macro_f1 = sum(row["f1"] for row in per_class) / len(CLASSES)
    risk_recall = sum(row["recall"] for row in per_class if row["class"] in RISK_CLASSES) / len(RISK_CLASSES)
    for metric, value in (("accuracy", accuracy), ("macro_f1", macro_f1), ("risk_recall_mean", risk_recall)):
        if not isclose(value, test[metric], abs_tol=1e-8):
            raise ValueError(f"{metric} của {model} không khớp bảng điểm Test.")

    predicted_indices = frame["y_pred"].map({label: index for index, label in enumerate(CLASSES)}).to_numpy(dtype=int)
    frame["confidence"] = probabilities[np.arange(len(frame)), predicted_indices]
    frame["correct"] = frame["y_true"].eq(frame["y_pred"])
    frame["actual_risk"] = frame["y_true"].isin(RISK_CLASSES)
    frame["risk_score"] = (frame["p_Fail"] + frame["p_Withdrawn"]).clip(upper=1)
    frame["priority"] = frame["risk_score"].ge(ALERT_THRESHOLD)
    frame["case_id"] = [display_id(key) for key in frame[list(KEY_FIELDS)].itertuples(index=False, name=None)]
    return frame, matrix, test, per_class


def verified_shap(model, frame):
    config = MODEL_CONFIGS[model]
    raw = load_shap_results(config.report_name, config.feature_set, config.strategy)
    if raw is None:
        return {"unit": "", "samples": {}}
    unit = raw[CLASSES[0]]["unit"]
    by_label = {label: {sample["case_id"]: sample for sample in raw[label]["samples"]} for label in CLASSES}
    predictions = frame.set_index("case_id")
    samples = {}
    for case_id in by_label[CLASSES[0]]:
        if case_id not in predictions.index:
            raise ValueError(f"SHAP của {model} có lượt nằm ngoài tập Test.")
        row = predictions.loc[case_id]
        outputs = []
        for label in CLASSES:
            sample = by_label[label][case_id]
            if (sample.get("true_label") != row["y_true"] or sample.get("predicted_label") != row["y_pred"]
                    or not isclose(sample["base_value"] + sum(item["shap_value"] for item in sample["features"]),
                                   sample["output_value"], abs_tol=1e-5)):
                raise ValueError(f"SHAP của {model} không khớp lượt dự báo hoặc tổng đóng góp.")
            outputs.append(sample["output_value"])
        values = np.array(outputs)
        if unit == "logit":
            values = np.exp(values - values.max())
            values /= values.sum()
        if unit not in ("logit", "xác suất") or not np.allclose(values, row[list(PROBABILITY_FIELDS)].to_numpy(dtype=float),
                                                               atol=1e-5, rtol=0):
            raise ValueError(f"Đầu ra SHAP của {model} không khớp xác suất Test.")
        samples[case_id] = {label: by_label[label][case_id] for label in CLASSES}
    return {"unit": unit, "samples": samples}


def load_analysis():
    scores, report, _, _ = load_report()
    profiles = read_export(*PROFILE_EXPORT, ("case_id", "code_module", "code_presentation", "dataset_split", "pa2_label",
                                              *PROFILE_FIELDS), keys=("case_id",))
    for field in PROFILE_FIELDS:
        profiles[field] = pd.to_numeric(profiles[field], errors="raise")
    split_periods = {"Train": ("2013B", "2013J"), "Dev": ("2014B",), "Test": ("2014J",)}
    if not profiles["dataset_split"].isin(split_periods).all() or not profiles["pa2_label"].isin(CLASSES).all():
        raise ValueError("Tệp đặc trưng phân tích có nhãn hoặc tập dữ liệu không hợp lệ.")
    for split, periods in split_periods.items():
        if not profiles.loc[profiles["dataset_split"].eq(split), "code_presentation"].isin(periods).all():
            raise ValueError("Tệp đặc trưng phân tích không khớp cách chia theo thời gian.")
    features = profiles[profiles["dataset_split"].eq("Test")].rename(columns={"pa2_label": "y_true"})
    cohort = features.set_index("case_id")[["code_module", "code_presentation", "y_true"]].sort_index()
    reference = profiles[profiles["dataset_split"].isin(("Train", "Dev"))]
    result = {}
    case_codes = None
    for model in MODEL_CONFIGS:
        frame, matrix, test, per_class = verified_predictions(model, scores, report)
        joined = frame.set_index("case_id")[["code_module", "code_presentation", "y_true"]].sort_index()
        if not joined.astype(str).equals(cohort.astype(str)):
            raise ValueError(f"Tập lượt học của {model} không khớp dữ liệu Test dùng chung.")
        if case_codes is None:
            case_codes = {key: f"LH-{index:04d}" for index, key in enumerate(frame["case_id"], start=1)}
        frame["case_code"] = frame["case_id"].map(case_codes)
        frame = frame.merge(features[["case_id", *PROFILE_FIELDS]], on="case_id", how="left", validate="one_to_one")
        shap = verified_shap(model, frame)
        frame["has_shap"] = frame["case_id"].isin(shap["samples"])
        config = MODEL_CONFIGS[model]
        balance = {strategy: scores[(config.report_name, config.feature_set, strategy, "test")] for strategy in STRATEGIES}
        variants = {feature: scores[(config.report_name, feature, config.strategy, "test")] for feature in FEATURES}
        result[model] = {"rows": frame, "matrix": matrix, "test": test, "class_scores": per_class,
                         "balance": balance, "variants": variants, "shap": shap}
    return result, reference


def error_pairs(matrix):
    rows = []
    for actual_index, actual in enumerate(CLASSES):
        support = sum(matrix[actual_index])
        for predicted_index, predicted in enumerate(CLASSES):
            count = matrix[actual_index][predicted_index]
            if actual != predicted and count:
                rows.append({"actual": actual, "predicted": predicted, "count": count,
                             "support": support, "rate": count / support})
    return sorted(rows, key=lambda row: -row["count"])


def alert_counts(frame):
    actual, predicted = frame["actual_risk"], frame["priority"]
    return {
        "tp": int((actual & predicted).sum()), "fn": int((actual & ~predicted).sum()),
        "fp": int((~actual & predicted).sum()), "tn": int((~actual & ~predicted).sum()),
    }


def error_groups(frame, actual, predicted):
    return [(label, decision, frame[frame["y_true"].eq(label) & frame["y_pred"].eq(decision)])
            for label, decision in ((actual, actual), (actual, predicted), (predicted, predicted))]


def measure_values(frame, field):
    if field == "missed_rate":
        eligible = frame[frame["n_assessments_due_by_day27"].gt(0)]["n_missed_due_by_day27"].dropna()
        return eligible.gt(0).astype(float)
    return frame[field].dropna()


def profile_summary(frame, groups):
    rows = []
    for field in PROFILE_MEASURES:
        overall = measure_values(frame, field)
        center, scale = overall.mean(), overall.std(ddof=0)
        cells = []
        for _, _, group in groups:
            values = measure_values(group, field)
            value = (values.mean() if field == "missed_rate" else values.median()) if not values.empty else None
            z = (value - center) / scale if value is not None and scale > 0 else None
            cells.append({"value": value, "z": z, "n": len(values)})
        rows.append({"field": field, "cells": cells})
    return rows


def drift_scores(reference, test):
    rows = []
    for field in DRIFT_FIELDS:
        before, after = reference[field].dropna(), test[field].dropna()
        if before.empty or after.empty:
            continue
        bins = np.r_[-np.inf, np.unique(before.quantile([.2, .4, .6, .8]).to_numpy()), np.inf]
        a = np.r_[np.histogram(before, bins=bins)[0], len(reference) - len(before)].astype(float)
        b = np.r_[np.histogram(after, bins=bins)[0], len(test) - len(after)].astype(float)
        # A half-count for empty bins keeps the logarithm finite without altering the source records.
        a, b = np.maximum(a, .5), np.maximum(b, .5)
        a, b = a / a.sum(), b / b.sum()
        rows.append({"field": field, "psi": float(np.sum((b - a) * np.log(b / a)))})
    return sorted(rows, key=lambda row: -row["psi"])


def bootstrap_macro_f1(frame, repeats=1000):
    students, ids = pd.factorize(frame["id_student"])
    classes = {label: index for index, label in enumerate(CLASSES)}
    actual = frame["y_true"].map(classes).to_numpy(dtype=int)
    predicted = frame["y_pred"].map(classes).to_numpy(dtype=int)
    by_student = np.zeros((len(ids), len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(by_student, (students, actual, predicted), 1)
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(repeats):
        matrix = by_student[rng.integers(0, len(ids), size=len(ids))].sum(axis=0)
        denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2 * np.diag(matrix), denominator, out=np.zeros(len(CLASSES)), where=denominator > 0)
        estimates.append(f1.mean())
    return tuple(np.quantile(estimates, [.025, .975]))
