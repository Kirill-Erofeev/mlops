"""Compare apartment price models and export the selected MLflow artifact."""

import csv
import hashlib
import json
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import yaml
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from service.predict import FEATURES, build_features

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "apartment-prices"
TRAIN_FILE = Path("features/train.csv")
SEED = 42
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def load_data(path):
    """Group by raw values before room and floor encoding discards detail."""
    raw, prices = [], []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            raw.append(
                (float(row["area"]), int(row["rooms"]), int(row["floor"]), int(row["total_floors"]))
            )
            prices.append(float(row["price"]))
    inputs = np.asarray([build_features(*values) for values in raw])
    target = np.asarray(prices)
    if not np.isfinite(inputs).all() or not np.isfinite(target).all() or np.any(target <= 0):
        raise ValueError("Нужны конечные значения признаков и положительные цены")
    groups = np.unique(raw, axis=0, return_inverse=True)[1].ravel()
    return inputs, target, groups


def split_indices(groups):
    """Split 60/20/20 by unique groups, not rows."""
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    development, test = next(outer.split(groups, groups=groups))
    train, validation = next(inner.split(development, groups=groups[development]))
    return development[train], development[validation], test


def candidates():
    yield "median", Pipeline([("median", DummyRegressor(strategy="median"))])
    for alpha in ALPHAS:
        yield (
            f"ridge-{alpha}",
            Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))]),
        )
    # Log inputs make the area effect multiplicative on the log-price scale.
    yield (
        "log-ridge",
        Pipeline(
            [
                ("log_inputs", FunctionTransformer(np.log1p)),
                ("scale", StandardScaler()),
                (
                    "log_ridge",
                    TransformedTargetRegressor(
                        regressor=Ridge(alpha=1.0), func=np.log, inverse_func=np.exp
                    ),
                ),
            ]
        ),
    )
    yield (
        "boosting",
        Pipeline(
            [
                (
                    "boost",
                    HistGradientBoostingRegressor(
                        loss="absolute_error", max_iter=100, random_state=SEED, early_stopping=False
                    ),
                )
            ]
        ),
    )


def scores(actual, predicted):
    return {
        "mae_rub": float(mean_absolute_error(actual, predicted)),
        "mape_pct": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def slice_scores(inputs, actual, predicted):
    flags = ("rooms_1", "rooms_2", "rooms_3", "first_floor", "last_floor")
    masks = {name: inputs[:, FEATURES.index(name)] == 1 for name in flags}
    masks["middle_floor"] = ~(masks["first_floor"] | masks["last_floor"])
    return {
        name: {"count": int(mask.sum()), **scores(actual[mask], predicted[mask])}
        for name, mask in masks.items()
        if mask.any()
    }


def versions():
    dvc = yaml.safe_load(Path("data.dvc").read_text(encoding="utf-8"))
    with TRAIN_FILE.open("rb") as stream:
        data_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "data_dvc_md5": dvc["outs"][0]["md5"],
        "train_csv_sha256": data_hash,
        "python": platform.python_version(),
        **{name: version(name) for name in ("scikit-learn", "numpy", "joblib", "mlflow")},
    }


def main():
    import mlflow

    inputs, prices, groups = load_data(TRAIN_FILE)
    train, validation, test = split_indices(groups)
    split = {"seed": SEED, "group_by": "area,rooms,floor,total_floors"}
    for part, indices in (("train", train), ("validation", validation), ("test", test)):
        split[part] = len(indices)
        split[f"{part}_groups"] = len(np.unique(groups[indices]))
    data_versions = versions()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    runs = []
    with TemporaryDirectory(dir=TRAIN_FILE.parent) as tmp:
        model_path = Path(tmp) / "model.joblib"
        for name, model in candidates():
            with mlflow.start_run(run_name=name) as run:
                params = {"model": name}
                if "ridge" in model.named_steps:
                    params["alpha"] = model.named_steps["ridge"].alpha
                if "log_ridge" in model.named_steps:
                    params.update(alpha=1.0, transform="log1p features, log target")
                if "boost" in model.named_steps:
                    params.update(loss="absolute_error", max_iter=100, early_stopping=False)
                mlflow.log_params({**params, **split, **data_versions})
                model.fit(inputs[train], prices[train])
                predicted = model.predict(inputs[validation])
                metrics = scores(prices[validation], predicted)
                mlflow.log_metrics({f"validation_{k}": v for k, v in metrics.items()})
                joblib.dump(model, model_path)
                mlflow.log_artifact(str(model_path))
                runs.append(
                    {
                        "run_id": run.info.run_id,
                        **params,
                        "validation": metrics,
                        "control_prediction_rub": float(predicted[0]),
                    }
                )
                print(f"{name}  MAE на валидации {metrics['mae_rub']:,.2f} руб.")

        # A tie favors the simpler median baseline, yielded first.
        selected = min(runs, key=lambda item: item["validation"]["mae_rub"])
        with mlflow.start_run(run_id=selected["run_id"]):
            download = Path(tmp) / "download"
            download.mkdir()
            artifact = mlflow.artifacts.download_artifacts(
                run_id=selected["run_id"],
                artifact_path="model.joblib",
                dst_path=str(download),
            )
            winner = joblib.load(artifact)
            control = inputs[validation[0]]
            prediction = float(winner.predict([control])[0])
            np.testing.assert_allclose(
                prediction, selected["control_prediction_rub"], atol=1e-6, rtol=0
            )

            predicted = winner.predict(inputs[test])
            metrics = scores(prices[test], predicted)
            report = {
                "experiment": EXPERIMENT,
                "tracking_uri": TRACKING_URI,
                "versions": data_versions,
                "features": FEATURES,
                "split": split,
                "runs": runs,
                "selection_metric": "validation_mae_rub",
                "selected_run_id": selected["run_id"],
                "selected_model": selected["model"],
                "test": metrics,
                "training_area_mean": float(inputs[train, 0].mean()),
                "test_slices": slice_scores(inputs[test], prices[test], predicted),
                "control": {"features": control.tolist(), "prediction_rub": prediction},
            }
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            result = Path(tmp) / "metrics.json"
            result.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            mlflow.log_artifact(str(result))
            mlflow.set_tag("selected", "true")
            shutil.copyfile(artifact, model_path)
            model_path.replace(TRAIN_FILE.parent / "model.joblib")
            result.replace(TRAIN_FILE.parent / "metrics.json")
            print(f"Лучшая модель {selected['model']}, MAE на тесте {metrics['mae_rub']:,.2f} руб.")


if __name__ == "__main__":
    main()
