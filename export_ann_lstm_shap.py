"""Export class-wise SHAP values from the official DS317 ANN-LSTM v1 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import shap
import torch

from prediction_data import KEY_FIELDS, PREDICTIONS_FILE, ROOT, WEEK_FIELDS, display_id


MODEL = "ANN-LSTM-v1"
FEATURE_SET = "F2_gomcum_phanvi"
STRATEGY = "S1"
SEED = 42
CLASSES = ("Pass", "Distinction", "Fail", "Withdrawn")
OUTPUT = ROOT / "data" / "model_evaluation" / "shap" / "ANN-LSTM v1" / FEATURE_SET / STRATEGY


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path, *, normalize_newlines=False):
    raw = path.read_bytes()
    if normalize_newlines:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def verify_run(model_root, data_root, run):
    metadata = read_json(run / "run_metadata.json")
    expected = {"model": MODEL, "feature": FEATURE_SET, "condition": STRATEGY, "seed": SEED, "smoke": False}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Metadata không khớp cấu hình final ANN-LSTM v1 / F2-GP / S1 / 42.")

    completion = read_json(run / "completion.json")
    identity = completion["identity"]
    manifest = data_root / "metadata" / "data_manifest.csv"
    if digest(manifest) != identity["manifest"]:
        raise ValueError("Manifest gói retrain/Test không khớp lần chạy đã lưu.")
    for relative, expected_hash in identity["identity"]["code"].items():
        if digest(model_root / relative, normalize_newlines=True) != expected_hash:
            raise ValueError(f"Mã nguồn hoặc cấu hình đã thay đổi kể từ lần chạy: {relative}")
    for filename in ("pipeline.joblib", "test_predictions.csv"):
        if digest(run / filename) != completion["files"][filename]:
            raise ValueError(f"SHA-256 không khớp completion.json: {filename}")
    if digest(PREDICTIONS_FILE) != completion["files"]["test_predictions.csv"]:
        raise ValueError("CSV dự báo trong demo_BI không khớp lần chạy đang giải thích.")
    return metadata


def batch_logits(model, arrays, device, batch_size):
    with torch.inference_mode():
        chunks = []
        for start in range(0, len(arrays[0]), batch_size):
            tensors = [torch.from_numpy(array[start:start + batch_size]).to(device) for array in arrays]
            chunks.append(model(*tensors).cpu().numpy())
    return np.concatenate(chunks)


def verify_predictions(model, prep, test, published, device, batch_size):
    if (not test[list(KEY_FIELDS)].equals(published[list(KEY_FIELDS)])
            or not np.array_equal(test["pa2_label"], published["y_true"])):
        raise ValueError("Khóa lượt học hoặc nhãn thật không khớp CSV Test chính thức.")

    logits = batch_logits(model, prep.arrays(test), device, batch_size)
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    expected = published[[f"p_{name}" for name in CLASSES]].to_numpy(dtype=float)
    np.testing.assert_allclose(probabilities, expected, rtol=1e-4, atol=5e-6,
                               err_msg="Checkpoint không tái lập xác suất Test đã lưu.")
    if not np.array_equal(np.asarray(CLASSES)[probabilities.argmax(axis=1)], published["y_pred"]):
        raise ValueError("Checkpoint không tái lập nhãn dự báo Test đã lưu.")
    return logits, float(np.max(np.abs(probabilities - expected)))


def feature_donors(frame, features):
    # Mask whole source features using row indices so category IDs and missing flags stay paired.
    donors = np.empty((len(frame), len(features)), dtype=np.int32)
    for index, feature in enumerate(features):
        codes, _ = pd.factorize(frame[feature], use_na_sentinel=False)
        _, first = np.unique(codes, return_index=True)
        donors[:, index] = first[codes]
    return donors


def masked_predictor(model, prep, frame, features, device):
    sequence, numeric, categories = prep.arrays(frame)
    metadata = prep.metadata()
    positions = {feature: index for index, feature in enumerate(features)}
    numeric_features = metadata["numeric_columns"] + metadata["binary_columns"] + metadata["indicator_columns"]
    week_columns = [positions[name] for name in WEEK_FIELDS]
    number_columns = [positions[name] for name in numeric_features]
    category_columns = [positions[name] for name in metadata["categorical_columns"]]

    def predict(donors):
        indices = np.asarray(donors, dtype=np.intp)
        arrays = (
            sequence[indices[:, week_columns], np.arange(len(week_columns)), :],
            numeric[indices[:, number_columns], np.arange(len(number_columns))],
            categories[indices[:, category_columns], np.arange(len(category_columns))],
        )
        return batch_logits(model, arrays, device, batch_size=512)

    return predict


def compute_shap(model, prep, background, samples, features, expected_logits, device, permutations):
    frame = pd.concat((background, samples), ignore_index=True)
    donors = feature_donors(frame, features)
    predict = masked_predictor(model, prep, frame, features, device)
    background_donors, sample_donors = donors[:len(background)], donors[len(background):]
    np.testing.assert_allclose(predict(sample_donors), expected_logits, rtol=1e-4, atol=5e-6,
                               err_msg="Đầu vào của SHAP không tái lập logit của mô hình.")
    masker = shap.maskers.Independent(background_donors, max_samples=len(background_donors))
    explainer = shap.PermutationExplainer(predict, masker, feature_names=features,
                                         output_names=list(CLASSES), seed=SEED)
    explanation = explainer(sample_donors, max_evals=permutations * (2 * len(features) + 1), batch_size=16)
    values, bases = np.asarray(explanation.values), np.asarray(explanation.base_values)
    if values.shape != (len(samples), len(features), len(CLASSES)) or bases.shape != expected_logits.shape:
        raise ValueError(f"Định dạng SHAP không khớp: values={values.shape}, base_values={bases.shape}.")
    np.testing.assert_allclose(bases + values.sum(axis=1), expected_logits, rtol=1e-4, atol=5e-5,
                               err_msg="Tổng đóng góp SHAP và điểm nền không khớp logit.")
    return values, bases


def json_value(value):
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def export_shap(samples, predicted, features, logits, values, bases, metadata):
    keys = samples[list(KEY_FIELDS)].astype(str).itertuples(index=False, name=None)
    identifiers = [display_id(key) for key in keys]
    true_labels = samples["pa2_label"].tolist()
    example_values = samples[features].itertuples(index=False, name=None)
    observed = [[{"name": feature, "value": json_value(value)}
                 for feature, value in zip(features, row, strict=True)] for row in example_values]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ann-shap-", dir=OUTPUT.parent) as staging:
        temporary = Path(staging)
        for class_index, label in enumerate(CLASSES):
            payload = dict(metadata, target_class=label, samples=[{
                "case_id": case_id,
                "true_label": true_labels[index],
                "predicted_label": predicted[index],
                "base_value": float(bases[index, class_index]),
                "output_value": float(logits[index, class_index]),
                "features": [dict(item, shap_value=float(value)) for item, value in zip(
                    observed[index], values[index, :, class_index], strict=True
                )],
            } for index, case_id in enumerate(identifiers)])
            (temporary / f"{label}.json").write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
            )
        OUTPUT.mkdir(exist_ok=True)
        for label in CLASSES:
            (temporary / f"{label}.json").replace(OUTPUT / f"{label}.json")


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Cần số nguyên dương.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=Path("D:/Thuc-nghiem-v3"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--samples", type=positive_int, default=80)
    parser.add_argument("--background", type=positive_int, default=24)
    parser.add_argument("--permutations", type=positive_int, default=2)
    args = parser.parse_args()

    model_root = args.experiment_root.resolve() / MODEL
    data_root = args.experiment_root.resolve() / "BAN_GIAO_DATA_RETRAIN_TEST"
    run = model_root / "results" / "test" / MODEL / FEATURE_SET / STRATEGY / str(SEED)
    metadata = verify_run(model_root, data_root, run)
    sys.path.insert(0, str(model_root / "src"))
    from common import load_data
    from engine import device_name
    from models import build_model

    device = device_name(args.device)
    torch.set_num_threads(2)
    pipeline = joblib.load(run / "pipeline.joblib")
    checkpoint = run / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (pipeline["name"] != MODEL or pipeline["fill"] is not None or state.keys() != pipeline["state"].keys()
            or any(not torch.equal(tensor, pipeline["state"][key].cpu()) for key, tensor in state.items())):
        raise ValueError("Checkpoint không khớp trọng số trong pipeline đã xác minh.")
    prep = pipeline["prep"]
    model, _ = build_model(MODEL, prep.numeric_width, prep.cardinalities, params=pipeline["params"])
    model.load_state_dict(state)
    model.to(device).eval()

    test, spec, test_hash = load_data(data_root, FEATURE_SET, "test")
    if test_hash != metadata["test_sha256"]:
        raise ValueError("SHA-256 của CSV Test không khớp metadata lần chạy.")
    train, _, _ = load_data(data_root, FEATURE_SET, "train")
    dev, _, _ = load_data(data_root, FEATURE_SET, "dev")
    fit_data = pd.concat((train, dev), ignore_index=True)
    if args.samples > len(test) or args.background > len(fit_data):
        parser.error("Kích thước mẫu vượt số lượt của tập nguồn.")

    published = pd.read_csv(run / "test_predictions.csv", encoding="utf-8-sig")
    print(f"Đối chiếu dự báo của {len(test)} lượt Test trên {device}.", flush=True)
    logits, replay_error = verify_predictions(model, prep, test, published, device, int(pipeline["params"]["batch_size"]))
    features = [name for kind in ("numeric", "binary", "categorical") for name in spec[kind]]
    rng = np.random.default_rng(SEED)
    background = fit_data.iloc[rng.choice(len(fit_data), size=args.background, replace=False)]
    indices = np.sort(rng.choice(len(test), size=args.samples, replace=False))
    samples = test.iloc[indices]
    print(f"Tính SHAP cho {len(samples)} lượt Test, nền {len(background)} lượt Train + Dev.", flush=True)
    values, bases = compute_shap(model, prep, background, samples, features, logits[indices], device, args.permutations)
    export_shap(samples, published.iloc[indices]["y_pred"].tolist(), features, logits[indices], values, bases, {
        "unit": "logit",
        "method": "PermutationExplainer",
        "background": f"{len(background)} lượt thật lấy từ Train + Dev với seed {SEED}",
        "sample_selection": f"{len(samples)} lượt lấy ngẫu nhiên từ Test 2014J với seed {SEED}",
        "model": MODEL, "feature_set": FEATURE_SET, "strategy": STRATEGY, "seed": SEED,
        "permutations": args.permutations, "shap_version": shap.__version__,
        "checkpoint_sha256": digest(checkpoint), "test_sha256": test_hash,
        "max_probability_replay_error": replay_error,
    })
    print(f"Đã xuất 4 tệp SHAP vào {OUTPUT}.", flush=True)


if __name__ == "__main__":
    main()
