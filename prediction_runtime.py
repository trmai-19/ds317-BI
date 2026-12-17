"""Run the bundled experiment models on the application's host."""

from dataclasses import dataclass
import hashlib
import io
import json
from math import isfinite
import os
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Timer
from zipfile import BadZipFile, ZipFile

from prediction_data import DETAIL_FIELDS, KEY_FIELDS, OUTCOMES, RAW_FILES, ROOT, WEEK_FIELDS, display_id


@dataclass(frozen=True)
class ModelConfig:
    run_name: str
    report_name: str
    feature_set: str
    strategy: str
    bundle: Path
    pipeline_sha256: str
    checkpoint_sha256: str | None = None


MODEL_CONFIGS = {
    "ANN-LSTM": ModelConfig(
        run_name="ANN-LSTM-v1", report_name="ANN-LSTM v1", feature_set="F2_gomcum_phanvi", strategy="S1",
        bundle=ROOT / "ann_lstm",
        pipeline_sha256="925ae86b3692ea8e179025eb7590190f1e18001f2863a2d7c320ade8447c1eb6",
        checkpoint_sha256="649226e621a3d5a49073e2307aa84ac113396ff9bf89f802b5caec0dd5023f8b",
    ),
    "LightGBM": ModelConfig(
        run_name="LGBM", report_name="LGBM", feature_set="F2_gomcum_phanvi", strategy="S1",
        bundle=ROOT / "lgbm",
        pipeline_sha256="de406fadfeec61351e0163243784dd0c9d98a822ebba723c331f528d1a093816",
    ),
}
FEATURE_PIPELINE_HASHES = {
    "F2_gomcum_phanvi": "eda7e9168f5c18a35d68bb98133179e6396477e97cb6f9831c12c0c50b12a578",
}
MAX_UPLOAD_MIB = 1024
MAX_RAW_MIB = 2048
MAX_RAW_BYTES = MAX_RAW_MIB * 1024 * 1024


class ForecastError(ValueError):
    """An input, model artifact or runtime error that the demo can display."""


def filename(path):
    return PurePosixPath(path.replace("\\", "/")).name


def raw_uploads(files):
    archives = [file for file in files if file.name.lower().endswith(".zip")]
    if archives:
        if len(files) != 1:
            raise ForecastError("Chọn một tệp ZIP hoặc chọn riêng bảy tệp CSV.")
        return {}, archives[0]
    tables = {}
    for file in files:
        name = filename(file.name)
        if name in RAW_FILES:
            if name in tables:
                raise ForecastError(f"Chọn một bản duy nhất của {name}.")
            tables[name] = file
    return tables, None


def validate_inputs(tables, expanded_size):
    missing = [name for name in RAW_FILES if name not in tables]
    if missing:
        raise ForecastError(f"Thiếu tệp {', '.join(missing)}.")
    if expanded_size > MAX_RAW_BYTES:
        raise ForecastError(f"Tổng dung lượng bảy CSV gốc vượt {MAX_RAW_MIB} MiB.")


def stage_uploads(directory, tables, archive_file):
    if archive_file is None:
        validate_inputs(tables, sum(file.size for file in tables.values()))
        for name in RAW_FILES:
            file = tables[name]
            file.seek(0)
            with (directory / name).open("wb") as target:
                copyfileobj(file, target, length=1024 * 1024)
        return

    try:
        with ZipFile(archive_file) as archive:
            entries = {}
            for member in archive.infolist():
                name = filename(member.filename)
                if not member.is_dir() and name in RAW_FILES:
                    if name in entries:
                        raise ForecastError(f"Tệp ZIP có nhiều bản của {name}.")
                    entries[name] = member
            validate_inputs(entries, sum(member.file_size for member in entries.values()))
            for name in RAW_FILES:
                with archive.open(entries[name]) as source, (directory / name).open("wb") as target:
                    copyfileobj(source, target, length=1024 * 1024)
    except (BadZipFile, NotImplementedError, RuntimeError) as error:
        raise ForecastError("Không mở được tệp ZIP. Hãy dùng ZIP thông thường, không đặt mật khẩu.") from error


def read_worker_result(raw, model_name, report_progress):
    command = [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), str(raw), model_name]
    with TemporaryFile(mode="w+b") as errors, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8", bufsize=1,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    ) as worker:
        timed_out = Event()

        def stop_on_timeout():
            if worker.poll() is None:
                timed_out.set()
                worker.kill()

        timer = Timer(180, stop_on_timeout)
        timer.daemon = True
        timer.start()
        result = None
        try:
            for line in worker.stdout:
                if timed_out.is_set():
                    break
                message = json.loads(line)
                if "stage" in message:
                    report_progress(message["stage"])
                else:
                    result = message
            worker.wait()
        finally:
            timer.cancel()
            if worker.poll() is None:
                worker.kill()
                worker.wait()
        if timed_out.is_set():
            raise ForecastError("Luồng dựng đặc trưng và dự báo chạy quá 3 phút.")
        if worker.returncode:
            errors.seek(0)
            details = errors.read().decode("utf-8", errors="replace").strip().splitlines()
            message = details[-1] if details else f"mã thoát {worker.returncode}"
            raise ForecastError(f"Tiến trình {model_name} gặp lỗi. {message}")
        if result is None:
            raise ForecastError(f"Tiến trình {model_name} chưa trả kết quả.")
    return result


def run_forecast(tables, archive=None, *, model_name, report_progress):
    """Stage raw uploads and start inference with the app's Python environment."""
    if model_name not in MODEL_CONFIGS:
        raise ForecastError("Cần chọn một mô hình dự báo hợp lệ.")
    try:
        with TemporaryDirectory(prefix="ds317-oulad-") as temp:
            raw = Path(temp)
            report_progress("load")
            stage_uploads(raw, tables, archive)
            result = read_worker_result(raw, model_name, report_progress)
    except ForecastError:
        raise
    except (OSError, ValueError) as error:
        raise ForecastError(f"Không nhận được kết quả từ tiến trình {model_name}. {error}") from error
    if "error" in result:
        raise ForecastError(result["error"])
    return result


def verified_artifact(path, expected_hash):
    try:
        contents = path.read_bytes()
    except OSError as error:
        raise ForecastError(f"Không đọc được tệp bàn giao {path}.") from error
    if hashlib.sha256(contents).hexdigest() != expected_hash:
        raise ForecastError(f"{path.name} không khớp tệp của lần chạy đã chốt.")
    return io.BytesIO(contents)


def augment_features(frame, transformer, pd):
    cluster = transformer.named_steps["cluster"]
    percentile = transformer.named_steps["percentile"]
    numeric = list(dict.fromkeys([*cluster.input_columns, percentile.rate_column]))
    source = frame[numeric + [percentile.module_column]].copy()
    # Mirror the numeric parsing of F2_base CSV in build_handoffs.py.
    for column in numeric:
        source[column] = pd.to_numeric(source[column].astype(str), errors="coerce")
    augmented = transformer.transform(source)
    return frame.join(augmented[[*cluster.output_columns, *percentile.output_columns]])


def split_features(features, periods_by_split):
    split_by_period = {period: split for split, periods in periods_by_split.items() for period in periods}
    split = features["code_presentation"].map(split_by_period)
    if split.isna().any():
        periods = ", ".join(sorted(features.loc[split.isna(), "code_presentation"].unique()))
        raise ForecastError(f"Dữ liệu có kỳ mở ngoài cách chia đã chốt ({periods}).")
    tagged = features.assign(dataset_split=split.str.title())
    return {name: tagged.loc[split.eq(name)] for name in periods_by_split}


def observed_count(value):
    value = float(value)
    if not isfinite(value) or value < 0:
        return None
    return int(value) if value.is_integer() else value


def emit_progress(stage):
    print(json.dumps({"stage": stage}), flush=True)


def score_raw(raw, model_name):
    import joblib
    import numpy as np
    import pandas as pd

    if model_name not in MODEL_CONFIGS:
        raise ForecastError("Mô hình dự báo không hợp lệ.")
    config = MODEL_CONFIGS[model_name]
    # Both runs use the same V3 feature builders. Pickled model modules resolve
    # from the selected model's original runtime before the shared builders.
    shared_source = ROOT / "ann_lstm" / "src"
    sys.path[:0] = list(dict.fromkeys([str(config.bundle / "src"), str(shared_source)]))
    from common import LABELS, PERIODS, metrics
    from prediction_features import build_f2_base

    if tuple(LABELS) != tuple(OUTCOMES):
        raise ForecastError("Thứ tự lớp của mô hình khác báo cáo thực nghiệm.")
    artifacts = config.bundle / "artifacts"
    item = joblib.load(verified_artifact(artifacts / "pipeline.joblib", config.pipeline_sha256))
    if config.checkpoint_sha256 is not None:
        import torch
        from engine import probabilities
        from models import build_model

        torch.set_num_threads(2)
        state = torch.load(
            verified_artifact(artifacts / "checkpoint.pt", config.checkpoint_sha256),
            map_location="cpu", weights_only=True,
        )
        if item["name"] != config.run_name or item["fill"] is not None:
            raise ForecastError("Pipeline ANN-LSTM không khớp cấu hình đã chốt.")
        prep = item["prep"]
        input_fields = list(dict.fromkeys([*WEEK_FIELDS, *prep.numeric, *prep.binary, *prep.categorical]))
    else:
        from engines import predict_ml
        from lightgbm import LGBMClassifier

        pipe = item["pipeline"]
        estimator = pipe.named_steps["model"]
        if (item["kind"] != "sklearn" or not isinstance(estimator, LGBMClassifier)
                or estimator.get_params()["class_weight"] != "balanced"
                or set(pipe.named_steps) != {"pre", "model"}):
            raise ForecastError("Pipeline LightGBM không khớp cấu hình S1 đã chốt.")
        input_fields = list(item["columns"])

    transformer = joblib.load(verified_artifact(
        artifacts / f"{config.feature_set}.joblib", FEATURE_PIPELINE_HASHES[config.feature_set],
    ))
    activity_fields = [field for field in input_fields if field.startswith("clicks_type_")]
    base = build_f2_base(raw, activity_fields, emit_progress)
    emit_progress("variant")
    features = augment_features(base, transformer, pd)
    emit_progress("split")
    splits = split_features(features, PERIODS)
    test_enrollments = splits["test"]
    if test_enrollments.empty:
        raise ForecastError("Dữ liệu không có lượt học đủ điều kiện trong tập kiểm thử (2014J).")
    emit_progress("transform")
    # Match the final runner's CSV parsing while keeping the intermediate F table in memory.
    model_input = pd.read_csv(io.StringIO(test_enrollments[input_fields].to_csv(index=False)))
    if config.checkpoint_sha256 is not None:
        arrays = prep.arrays(model_input)
        emit_progress("predict")
        params = item["params"]
        model, _ = build_model(config.run_name, prep.numeric_width, prep.cardinalities, params=params)
        model.load_state_dict(state)
        scores = probabilities(model, arrays, int(params["batch_size"]), "cpu")
        labels = np.asarray(LABELS)[scores.argmax(axis=1)]
    else:
        emit_progress("predict")
        # Use the original V3 prediction function on the fitted imblearn pipeline.
        labels, scores, _ = predict_ml(item, model_input)
        labels = np.asarray(labels)
    if scores is None or scores.shape != (len(test_enrollments), len(LABELS)) or not np.isfinite(scores).all():
        raise ForecastError(f"{model_name} chưa trả đủ xác suất của bốn lớp.")
    emit_progress("summarize")
    rows = []
    case_fields = [*KEY_FIELDS, *DETAIL_FIELDS]
    cases = test_enrollments[case_fields].itertuples(index=False, name=None)
    for values, score, label in zip(cases, scores, labels, strict=True):
        key = tuple(str(part) for part in values[:len(KEY_FIELDS)])
        observed = {field: observed_count(value) for field, value in zip(
            DETAIL_FIELDS, values[len(KEY_FIELDS):], strict=True,
        )}
        rows.append({
            "case_id": display_id(key), "module": key[0],
            "probabilities": dict(zip(LABELS, map(float, score), strict=True)), "label": str(label),
            "features": observed,
        })
    test = None
    if "final_result" in test_enrollments:
        true_labels = test_enrollments["final_result"]
        has_label = true_labels.isin(LABELS)
        if has_label.any():
            test = {
                "rows": int(has_label.sum()),
                "metrics": metrics(true_labels[has_label], labels[has_label.to_numpy(dtype=bool)]),
            }
    return {"model": model_name, "rows": rows, "test": test}


if __name__ == "__main__":
    try:
        output = score_raw(Path(sys.argv[1]), sys.argv[2])
    except ModuleNotFoundError as error:
        if error.name in {"common", "engine", "engines", "models", "ann_v1", "legacy_data", "pa2_preprocessing",
                          "f5_variant_features", "build_features", "build_features_f5"}:
            output = {"error": f"Thiếu mô-đun {error.name} trong gói mã nguồn của mô hình."}
        else:
            output = {"error": f"Môi trường chạy app thiếu mô-đun {error.name}. Kiểm tra requirements.txt."}
    except (OSError, ValueError) as error:
        output = {"error": str(error)}
    print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)
