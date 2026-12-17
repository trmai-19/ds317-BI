"""Export class-wise SHAP from a verified DS317 final model on Test 2014J."""

import argparse
from ast import literal_eval
import csv
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from model_evaluation_data import FEATURES, STRATEGIES, best_test_configuration
from prediction_data import KEY_FIELDS, ROOT
from shap_export import CLASSES, export_shap, feature_donors, permutation_values, positive_int


RUNTIMES = {
    "LR": ("BAN_GIAO_BASELINE", "Baseline"),
    "DT": ("BAN_GIAO_BASELINE", "Baseline"),
    "LSVC": ("BAN_GIAO_ML", "Linear_Boosting"),
    "LGBM": ("BAN_GIAO_ML", "Linear_Boosting"),
    "RF": ("BAN_GIAO_ML", "RF"),
    "TabM": ("BAN_GIAO_DL", "TabM"),
    "EDuHINet": ("BAN_GIAO_DL", "EDuHINet"),
}
SEED = 42
DEEP_MODELS = ("TabM", "EDuHINet")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_hash(path, expected, *, text=False):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual == expected:
        return
    if text:
        # Some Windows checkouts change line terminators of the historical text files.
        lf = path.read_bytes().replace(b"\r\n", b"\n")
        if any(hashlib.sha256(data).hexdigest() == expected for data in (lf, lf.replace(b"\n", b"\r\n"))):
            return
    raise ValueError(f"SHA-256 không khớp bản ghi lần chạy: {path.name}")


def verify_identity(record, model, feature, strategy):
    expected = {"model": model, "feature": feature, "condition": strategy, "seed": SEED}
    if any(record.get(key) != value for key, value in expected.items()) or record.get("smoke", False):
        raise ValueError("Thông tin lần chạy không khớp mô hình, bộ F, chiến lược hoặc seed 42 đã chọn.")


def recover_rf_params(dev_run, completion, training):
    lock_path = dev_run / "selection_lock.json"
    lock_hash = completion["identity"]["dev_lock"]
    verify_hash(lock_path, lock_hash, text=True)
    lock = read_json(lock_path)
    dev_predictions = dev_run / "dev_predictions.csv"
    verify_hash(dev_predictions, lock["files"][dev_predictions.name], text=True)

    with (dev_run / "trials.csv").open(encoding="utf-8-sig", newline="") as handle:
        completed = [row for row in csv.DictReader(handle) if row["state"] == "COMPLETE"]
    if len(completed) != lock["trial_budget"]:
        raise ValueError("Bảng trial RF không đủ số trial đã khóa.")
    cutoff = max(float(row["value"]) for row in completed) - training["tie_threshold_macro_f1"]
    near = [row for row in completed if float(row["value"]) >= cutoff]
    winner = min(near, key=lambda row: (-literal_eval(row["user_attrs_metrics"])["risk_recall_mean"],
                                        int(row["number"])))
    labels = pd.read_csv(dev_predictions, encoding="utf-8-sig", usecols=["y_pred"])["y_pred"]
    label_hash = hashlib.sha256("\n".join(labels).encode("utf-8")).hexdigest()
    if label_hash != winner["user_attrs_prediction_sha256"]:
        raise ValueError("Trial RF tìm được không khớp nhãn Dev đã khóa.")

    depth, features = winner["params_max_depth"], winner["params_max_features"]
    params = {name: int(winner[f"params_{name}"]) for name in ("n_estimators", "min_samples_split", "min_samples_leaf")}
    params["max_depth"] = int(float(depth)) if depth else None
    params["max_features"] = features if features in ("sqrt", "log2") else float(features)
    return params, {"dev_selection_lock_sha256": lock_hash, "selected_trial": int(winner["number"])}


def load_final_item(args, run, dev_run, runtime, data_root, spec, fit_frame, metadata, completion, device):
    pipeline = (args.artifact_dir or run) / "pipeline.joblib"
    if pipeline.is_file():
        artifact_hash = completion["files"]["pipeline.joblib"]
        verify_hash(pipeline, artifact_hash)
        return joblib.load(pipeline), {"fit_origin": "pipeline_goc", "pipeline_sha256": artifact_hash}
    if args.artifact_dir is not None or not args.refit_missing:
        raise FileNotFoundError(f"Thiếu {pipeline}. Có thể chỉ định pipeline gốc qua --artifact-dir "
                                "hoặc dùng --refit-missing để tái lập từ tham số final.")

    best_path = run / "best_params.json"
    if not best_path.is_file():
        best_path = dev_run / "best_params.json"
    training = read_json(runtime / "config" / "training.json") if args.model in ("RF", "EDuHINet") else None
    if args.model == "RF" and (not best_path.is_file() or not metadata):
        params, provenance = recover_rf_params(dev_run, completion, training)
        epochs = None
    else:
        verify_hash(best_path, metadata["best_params_sha256"], text=True)
        best = read_json(best_path)
        verify_identity(best, args.model, args.feature, args.strategy)
        params, epochs = best["params"], best["best_epoch"]
        provenance = {"best_params_sha256": metadata["best_params_sha256"]}
    print(f"Tái lập {args.model} trên {len(fit_frame)} lượt Train + Dev theo tham số final đã khóa.", flush=True)
    if args.model in ("RF", "EDuHINet"):
        from engine import fit

        item = fit(args.model, params, args.strategy, spec, fit_frame, None, training, device=device, epochs=epochs)
    elif args.model == "TabM":
        from engines import fit_dl

        item = fit_dl(args.model, params, args.strategy, spec, fit_frame, None,
                      read_json(runtime / "config" / "early_stopping_TabM.json"),
                      device=device, epochs=epochs)
    else:
        from engines import fit_ml

        config = read_json(data_root / "config" / "feature_sets.json")
        item = fit_ml(args.model, params, args.strategy, args.feature, config, fit_frame)
    return item, {"fit_origin": "tai_lap_tu_tham_so_final", **provenance}


def predictor(model, item, device):
    if model not in DEEP_MODELS:
        pipe = item["pipeline"]
        columns = item["columns"]
        order = [list(pipe.classes_).index(label) for label in CLASSES]
        inference = pipe.decision_function if model == "LSVC" else pipe.predict_proba

        def score(frame):
            return inference(frame[columns])[:, order]

        def labels(frame, _):
            return pipe.predict(frame[columns])

        return score, labels

    prep, fill = item["prep"], item["fill"]
    if model == "TabM":
        from engines import dl_arrays, make_network, predict_network

        network = make_network(model, item["params"], prep, device)

        def score(frame):
            view = fill.transform(frame) if fill is not None else frame
            arrays = dl_arrays(model, view, prep, item["sequence_scale"])
            return predict_network(network, arrays, device)
    else:
        from engine import probabilities
        from models import build_model

        network, _ = build_model(model, prep.numeric_width, prep.cardinalities, params=item["params"])
        network.to(device)

        def score(frame):
            view = fill.transform(frame) if fill is not None else frame
            return probabilities(network, *prep.arrays(view), int(item["params"]["batch_size"]), device)

    network.load_state_dict(item["state"])
    network.eval()

    def labels(_, scores):
        return np.asarray(CLASSES)[scores.argmax(axis=1)]

    return score, labels


def verified_outputs(test, published, score, labels, score_prefix):
    keys = list(KEY_FIELDS)
    if (not test[keys].equals(published[keys])
            or not np.array_equal(test["pa2_label"], published["y_true"])):
        raise ValueError("Khóa lượt học hoặc nhãn thật không khớp dự đoán Test gốc.")
    scores = score(test)
    expected = published[[f"{score_prefix}_{label}" for label in CLASSES]].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or not np.isfinite(expected).all():
        raise ValueError("Đầu ra của mô hình hoặc dự đoán Test gốc chứa giá trị không hữu hạn.")
    np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=5e-6,
                               err_msg="Đầu ra khác dự đoán Test gốc. Kiểm tra phiên bản runtime, thiết bị và pipeline.")
    if not np.array_equal(labels(test, scores), published["y_pred"]):
        raise ValueError("Nhãn dự báo tái lập khác nhãn Test gốc.")
    return scores, float(np.max(np.abs(scores - expected)))


def export_model(args):
    import shap

    branch, runtime_name = RUNTIMES[args.model]
    package = args.experiment_root.resolve() / branch
    runtime = package / "src" / "runtimes" / runtime_name
    if not (runtime / "src" / "common.py").is_file():
        raise FileNotFoundError(f"Không tìm thấy runtime {runtime_name} trong bộ bàn giao: {runtime}")
    data_root = package.parent / "BAN_GIAO_DATA_RETRAIN_TEST" / "outputs"
    case = (args.model, args.feature, args.strategy)
    runs = package / "results"
    run = runs.joinpath("test", *case, str(SEED))
    dev_run = runs.joinpath("dev", *case)
    metadata_path = run / "run_metadata.json"
    metadata = {} if args.model == "RF" and not metadata_path.is_file() else read_json(metadata_path)
    if metadata:
        verify_identity(metadata, *case)
    completion = read_json(run / "completion.json")
    if completion["identity"]["identity"].get("smoke", False):
        raise ValueError("Completion phải thuộc thực nghiệm final đầy đủ.")
    verify_hash(data_root / "metadata" / "data_manifest.csv", completion["identity"]["manifest"], text=True)
    predictions = run / "test_predictions.csv"
    verify_hash(predictions, completion["files"][predictions.name], text=True)

    # Each invocation uses a single runtime because its pipeline imports bare module names.
    sys.path.insert(0, str(runtime / "src"))
    from common import LABELS, load_data

    if tuple(LABELS) != CLASSES:
        raise ValueError("Thứ tự lớp của runtime không khớp định dạng SHAP của dashboard.")
    train, spec, _ = load_data(data_root, args.feature, "train")
    dev, _, _ = load_data(data_root, args.feature, "dev")
    test, _, test_hash = load_data(data_root, args.feature, "test")
    fit_frame = pd.concat((train, dev), ignore_index=True)
    if metadata:
        verify_hash(data_root / "data" / f"{args.feature}_test.csv", metadata["test_sha256"], text=True)
        if len(fit_frame) != metadata["fit_rows"] or len(test) != metadata["test_rows"]:
            raise ValueError("Số lượt của tập Train + Dev hoặc Test không khớp metadata.")
    if args.samples > len(test) or args.background > len(fit_frame):
        raise ValueError("Kích thước mẫu vượt số lượt của tập nguồn.")

    device = "cpu"
    if args.model in DEEP_MODELS:
        import torch

        if args.device == "auto":
            device = metadata.get("device_requested") or "auto"
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Runtime cần CUDA cho cấu hình này. Dùng môi trường CUDA hoặc chọn --device cpu để thử đối chiếu.")
    elif args.device == "cuda":
        raise ValueError(f"Runtime của {args.model} dùng CPU.")

    item, provenance = load_final_item(args, run, dev_run, runtime, data_root, spec, fit_frame,
                                       metadata, completion, device)
    score, labels = predictor(args.model, item, device)
    prefix = "decision" if args.model == "LSVC" else "p"
    published = pd.read_csv(predictions, encoding="utf-8-sig")
    print(f"Đối chiếu toàn bộ {len(test)} lượt Test gốc trên {device}.", flush=True)
    official_scores, replay_error = verified_outputs(test, published, score, labels, prefix)

    features = [name for kind in ("numeric", "binary", "categorical") for name in spec[kind]]
    rng = np.random.default_rng(SEED)
    background = fit_frame.iloc[rng.choice(len(fit_frame), size=args.background, replace=False)]
    indices = np.sort(rng.choice(len(test), size=args.samples, replace=False))
    samples = test.iloc[indices]
    frame = pd.concat((background[features], samples[features]), ignore_index=True)
    donors = feature_donors(frame, features)

    def masked_score(donor_ids):
        indices = np.asarray(donor_ids, dtype=np.intp)
        return score(pd.DataFrame({name: frame[name].array.take(indices[:, column])
                                   for column, name in enumerate(features)}))

    expected = official_scores[indices]
    print(f"Tính SHAP cho {len(samples)} lượt Test với {len(background)} lượt nền Train + Dev.", flush=True)
    values, bases = permutation_values(masked_score, donors, len(background), features, expected,
                                       args.permutations, SEED)
    output = ROOT / "data" / "model_evaluation" / "shap" / args.display_model / args.feature / args.strategy
    export_shap(output, samples, published.iloc[indices]["y_pred"].tolist(), features, expected, values, bases, {
        "unit": "điểm quyết định" if prefix == "decision" else "xác suất",
        "method": "PermutationExplainer",
        "background": f"{len(background)} lượt thật lấy từ Train + Dev với seed {SEED}",
        "sample_selection": f"{len(samples)} lượt lấy ngẫu nhiên từ Test 2014J với seed {SEED}",
        "model": args.display_model, "feature_set": args.feature, "strategy": args.strategy, "seed": SEED,
        "permutations": args.permutations, "shap_version": shap.__version__, "device": device,
        "test_sha256": test_hash, "test_predictions_sha256": completion["files"][predictions.name],
        "max_test_replay_error": replay_error, **provenance,
    })
    print(f"Đã xuất 4 tệp SHAP vào {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(RUNTIMES), required=True)
    parser.add_argument("--experiment-root", type=Path, default=Path("D:/Tong_hop_ket_qua_thuc_nghiem"))
    parser.add_argument("--feature", choices=tuple(FEATURES), help="Mặc định lấy bộ F của cấu hình có Macro-F1 Test cao nhất.")
    parser.add_argument("--strategy", choices=tuple(STRATEGIES), help="Mặc định lấy S của cấu hình có Macro-F1 Test cao nhất.")
    parser.add_argument("--artifact-dir", type=Path, help="Thư mục chứa pipeline.joblib gốc của cấu hình final.")
    parser.add_argument("--refit-missing", action="store_true", help="Tái lập final nếu thiếu pipeline.joblib gốc.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--samples", type=positive_int, default=80)
    parser.add_argument("--background", type=positive_int, default=24)
    parser.add_argument("--permutations", type=positive_int, default=2)
    args = parser.parse_args()
    args.display_model = "EDuHINet adapted" if args.model == "EDuHINet" else args.model
    try:
        if args.feature is None or args.strategy is None:
            feature, strategy, _ = best_test_configuration(args.display_model)
            args.feature = args.feature or feature
            args.strategy = args.strategy or strategy
        export_model(args)
    except (OSError, ValueError, SyntaxError, TypeError, KeyError, AssertionError, ImportError, RuntimeError) as error:
        parser.exit(1, f"{args.model} / {args.feature} / {args.strategy}: {error}\n")


if __name__ == "__main__":
    main()
