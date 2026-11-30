"""Model training, evaluation, and MLflow experiment tracking for Classification & Regression."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import uuid
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import mlflow
    import mlflow.sklearn
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


NUMERIC_FEATURES = [
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Year_Built",
    "Floor_No",
    "Total_Floors",
    "Age_of_Property",
    "Nearby_Schools",
    "Nearby_Hospitals",
    "Parking_Space",
    "Floor_Ratio",
    "School_Density_Score",
    "Hospital_Density_Score",
    "Transport_Score",
    "Furnished_Score",
    "Security_Score",
    "Amenity_Score",
    "Availability_Score",
    "Infrastructure_Score",
    "City_Median_PSF",
    "Price_to_City_Median_Ratio",
]

CATEGORICAL_FEATURES = [
    "State",
    "City",
    "Locality",
    "Property_Type",
    "Furnished_Status",
    "Public_Transport_Accessibility",
    "Facing",
    "Owner_Type",
    "Availability_Status",
]


class ExperimentTracker:
    """Logs runs to MLflow when installed, or to a local MLflow-structured mlruns/ directory offline."""

    def __init__(self, experiment_name: str, tracking_dir: Path = Path("mlruns")) -> None:
        self.experiment_name = experiment_name
        self.tracking_dir = tracking_dir
        self.tracking_dir.mkdir(parents=True, exist_ok=True)
        self.runs_log_path = self.tracking_dir / "runs_summary.json"
        if HAS_MLFLOW:
            mlflow.set_tracking_uri(self.tracking_dir.resolve().as_uri())
            mlflow.set_experiment(experiment_name)

    def log_run(
        self,
        run_name: str,
        task_type: str,
        params: dict,
        metrics: dict,
        model: Pipeline,
    ) -> str:
        run_id = uuid.uuid4().hex[:12]
        if HAS_MLFLOW:
            with mlflow.start_run(run_name=run_name) as run:
                run_id = run.info.run_id
                mlflow.log_params({**params, "task_type": task_type})
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(model, artifact_path="model")

        # Always append structured JSON summary for easy dashboard inspection
        run_dir = self.tracking_dir / "local_runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        existing = []
        if self.runs_log_path.exists():
            existing = json.loads(self.runs_log_path.read_text(encoding="utf-8"))
        existing.append(
            {
                "run_id": run_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "experiment": self.experiment_name,
                "run_name": run_name,
                "task_type": task_type,
                "mlflow_native": HAS_MLFLOW,
                "params": params,
                "metrics": metrics,
            }
        )
        self.runs_log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return run_id


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def _extract_feature_importance(pipeline: Pipeline, top_n: int = 15) -> list[dict]:
    """Extract top feature importances or coefficients from a fitted sklearn Pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = list(pre.get_feature_names_out())

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = np.ravel(model.coef_)
        importances = np.abs(coef)
    else:
        return []

    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:top_n]
    return [{"feature": name.replace("num__", "").replace("cat__", ""), "importance": round(float(val), 5)} for name, val in pairs]


def train_and_evaluate(data_path: Path, models_dir: Path, mlruns_dir: Path) -> dict:
    df = pd.read_csv(data_path)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y_cls = df["Good_Investment"].astype(int)
    y_reg = df["Future_Price_5Y"].astype(float)

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
    )

    tracker = ExperimentTracker("Real_Estate_Investment_Advisor", tracking_dir=mlruns_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # --- Classification Models ---
    cls_candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1),
    }
    if HAS_XGBOOST:
        cls_candidates["XGBClassifier"] = xgb.XGBClassifier(
            n_estimators=180, max_depth=6, learning_rate=0.08, random_state=42, eval_metric="logloss"
        )
    else:
        cls_candidates["HistGradientBoostingClassifier"] = HistGradientBoostingClassifier(
            max_iter=180, max_depth=6, learning_rate=0.08, random_state=42
        )

    cls_results: dict[str, dict] = {}
    best_cls_name = ""
    best_cls_f1 = -1.0
    best_cls_pipeline = None

    for name, estimator in cls_candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_cls_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else preds.astype(float)

        metrics = {
            "accuracy": round(float(accuracy_score(y_cls_test, preds)), 4),
            "precision": round(float(precision_score(y_cls_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_cls_test, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_cls_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_cls_test, probs)), 4),
        }
        run_id = tracker.log_run(
            run_name=name,
            task_type="classification",
            params={"model": name, "train_rows": len(X_train), "test_rows": len(X_test)},
            metrics=metrics,
            model=pipe,
        )
        cls_results[name] = {**metrics, "run_id": run_id}
        if metrics["f1_score"] > best_cls_f1:
            best_cls_f1 = metrics["f1_score"]
            best_cls_name = name
            best_cls_pipeline = pipe

    joblib.dump(best_cls_pipeline, models_dir / "best_classifier.joblib")

    # --- Regression Models ---
    reg_candidates = {
        "RidgeRegression": Ridge(alpha=1.0, random_state=42),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=150, max_depth=16, random_state=42, n_jobs=-1),
    }
    if HAS_XGBOOST:
        reg_candidates["XGBRegressor"] = xgb.XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42
        )
    else:
        reg_candidates["HistGradientBoostingRegressor"] = HistGradientBoostingRegressor(
            max_iter=200, max_depth=6, learning_rate=0.08, random_state=42
        )

    reg_results: dict[str, dict] = {}
    best_reg_name = ""
    best_reg_rmse = float("inf")
    best_reg_pipeline = None

    for name, estimator in reg_candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_reg_train)
        preds = pipe.predict(X_test)

        metrics = {
            "rmse": round(float(root_mean_squared_error(y_reg_test, preds)), 4),
            "mae": round(float(mean_absolute_error(y_reg_test, preds)), 4),
            "r2": round(float(r2_score(y_reg_test, preds)), 4),
        }
        run_id = tracker.log_run(
            run_name=name,
            task_type="regression",
            params={"model": name, "train_rows": len(X_train), "test_rows": len(X_test)},
            metrics=metrics,
            model=pipe,
        )
        reg_results[name] = {**metrics, "run_id": run_id}
        if metrics["rmse"] < best_reg_rmse:
            best_reg_rmse = metrics["rmse"]
            best_reg_name = name
            best_reg_pipeline = pipe

    joblib.dump(best_reg_pipeline, models_dir / "best_regressor.joblib")

    # Save metadata & feature importances
    cls_importance = _extract_feature_importance(best_cls_pipeline)
    if not cls_importance and "RandomForestClassifier" in cls_candidates:
        rf_cls_pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", cls_candidates["RandomForestClassifier"])])
        rf_cls_pipe.fit(X_train, y_cls_train)
        cls_importance = _extract_feature_importance(rf_cls_pipe)

    reg_importance = _extract_feature_importance(best_reg_pipeline)
    if not reg_importance and "RandomForestRegressor" in reg_candidates:
        rf_reg_pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", reg_candidates["RandomForestRegressor"])])
        rf_reg_pipe.fit(X_train, y_reg_train)
        reg_importance = _extract_feature_importance(rf_reg_pipe)

    summary = {
        "best_classifier": best_cls_name,
        "best_regressor": best_reg_name,
        "classification_models": cls_results,
        "regression_models": reg_results,
        "classifier_feature_importance": cls_importance,
        "regressor_feature_importance": reg_importance,
        "xgboost_available": HAS_XGBOOST,
        "mlflow_available": HAS_MLFLOW,
    }
    (models_dir / "model_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classification and regression models")
    parser.add_argument("--data", type=Path, default=Path("data/cleaned_housing_prices.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--mlruns-dir", type=Path, default=Path("mlruns"))
    args = parser.parse_args()

    summary = train_and_evaluate(args.data, args.models_dir, args.mlruns_dir)
    print(f"Best Classifier: {summary['best_classifier']} -> {summary['classification_models'][summary['best_classifier']]}")
    print(f"Best Regressor:  {summary['best_regressor']} -> {summary['regression_models'][summary['best_regressor']]}")


if __name__ == "__main__":
    main()
