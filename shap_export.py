"""Shared sampling and JSON format for offline DS317 SHAP exports."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from prediction_data import KEY_FIELDS, display_id


CLASSES = ("Pass", "Distinction", "Fail", "Withdrawn")


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Cần số nguyên dương.")
    return count


def feature_donors(frame, features):
    # Integer donor IDs preserve original values and dtypes when SHAP masks a feature.
    donors = np.empty((len(frame), len(features)), dtype=np.int32)
    for index, feature in enumerate(features):
        codes, _ = pd.factorize(frame[feature], use_na_sentinel=False)
        _, first = np.unique(codes, return_index=True)
        donors[:, index] = first[codes]
    return donors


def permutation_values(predict, donors, background_size, features, expected, permutations, seed):
    import shap

    background, samples = donors[:background_size], donors[background_size:]
    np.testing.assert_allclose(predict(samples), expected, rtol=1e-4, atol=5e-6,
                               err_msg="Dữ liệu đầu vào SHAP không tái lập đầu ra của mô hình.")
    masker = shap.maskers.Independent(background, max_samples=background_size)
    explainer = shap.PermutationExplainer(predict, masker, feature_names=features,
                                         output_names=list(CLASSES), seed=seed)
    explanation = explainer(samples, max_evals=permutations * (2 * len(features) + 1), batch_size=16)
    values, bases = np.asarray(explanation.values), np.asarray(explanation.base_values)
    if values.shape != (len(samples), len(features), len(CLASSES)) or bases.shape != expected.shape:
        raise ValueError(f"Định dạng SHAP không khớp: values={values.shape}, base_values={bases.shape}.")
    np.testing.assert_allclose(bases + values.sum(axis=1), expected, rtol=1e-4, atol=5e-5,
                               err_msg="Tổng đóng góp SHAP và điểm nền không khớp đầu ra của mô hình.")
    return values, bases


def json_value(value):
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def export_shap(output, samples, predicted, features, outputs, values, bases, metadata):
    keys = samples[list(KEY_FIELDS)].astype(str).itertuples(index=False, name=None)
    identifiers = [display_id(key) for key in keys]
    true_labels = samples["pa2_label"].tolist()
    observed = [[{"name": feature, "value": json_value(value)}
                 for feature, value in zip(features, row, strict=True)]
                for row in samples[features].itertuples(index=False, name=None)]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".shap-", dir=output.parent) as staging:
        temporary = Path(staging)
        for class_index, label in enumerate(CLASSES):
            payload = dict(metadata, target_class=label, samples=[{
                "case_id": case_id,
                "true_label": true_labels[index],
                "predicted_label": predicted[index],
                "base_value": float(bases[index, class_index]),
                "output_value": float(outputs[index, class_index]),
                "features": [dict(item, shap_value=float(value)) for item, value in zip(
                    observed[index], values[index, :, class_index], strict=True
                )],
            } for index, case_id in enumerate(identifiers)])
            (temporary / f"{label}.json").write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
            )

        lock = output.parent / f".{output.name}.shap.lock"
        with lock.open("x", encoding="utf-8"):
            pass
        try:
            output.mkdir(exist_ok=True)
            for label in CLASSES:
                (temporary / f"{label}.json").replace(output / f"{label}.json")
        finally:
            lock.unlink()
