"""Train PD models: Logistic Regression, XGBoost, LightGBM.

Pipeline:
  1. Load clean credit data.
  2. Build preprocessing (numeric imputation + scaling, categorical one-hot).
  3. Stratified train/test split.
  4. Fit each model, calibrate probabilities (isotonic by default).
  5. Save fitted models + test predictions for evaluation.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.config_loader import load_config, resolve_paths


NUMERIC_FEATURES = ["facility_amount", "monthly_income", "debt_to_income",
                    "credit_score", "employment_length"]
CATEGORICAL_FEATURES = ["loan_purpose", "home_ownership"]


def _build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def _build_models(cfg):
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    lr = cfg["credit_risk"]["models"]["logistic_regression"]
    xgb_c = cfg["credit_risk"]["models"]["xgboost"]
    lgb_c = cfg["credit_risk"]["models"]["lightgbm"]

    return {
        "logistic_regression": LogisticRegression(
            C=lr["C"], max_iter=lr["max_iter"],
            class_weight=lr.get("class_weight"),
        ),
        "xgboost": XGBClassifier(
            n_estimators=xgb_c["n_estimators"], max_depth=xgb_c["max_depth"],
            learning_rate=xgb_c["learning_rate"], subsample=xgb_c["subsample"],
            colsample_bytree=xgb_c["colsample_bytree"],
            use_label_encoder=False, eval_metric="logloss", verbosity=0,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=lgb_c["n_estimators"], max_depth=lgb_c["max_depth"],
            learning_rate=lgb_c["learning_rate"], num_leaves=lgb_c["num_leaves"],
            verbose=-1,
        ),
    }


def train_all(cfg=None) -> dict:
    cfg = cfg or load_config()
    paths = resolve_paths(cfg)
    models_dir = paths["processed"] / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(paths["processed"] / "credit_clean.parquet")
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["default_flag"].astype(int)

    test_size = cfg["credit_risk"]["test_size"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=cfg["project"]["seed"],
    )
    print(f"[train] train={len(X_train):,}  test={len(X_test):,}  "
          f"default_rate_train={y_train.mean():.3f}")

    pre = _build_preprocessor()
    calib = cfg["credit_risk"]["calibration"]
    calib_method = {"isotonic": "isotonic", "platt": "sigmoid"}.get(calib)

    results = {}
    for name, clf in _build_models(cfg).items():
        print(f"\n[train] fitting {name} ...")
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        if calib_method:
            pipe = CalibratedClassifierCV(pipe, method=calib_method, cv=3)
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        results[name] = {
            "pipeline": pipe,
            "y_test": y_test.values,
            "y_proba": proba,
        }
        joblib.dump(pipe, models_dir / f"{name}.joblib")
        print(f"[train] {name} fitted and saved")

    # Persist test predictions for evaluation
    preds_df = pd.DataFrame({"y_true": y_test.values})
    for name, r in results.items():
        preds_df[f"proba_{name}"] = r["y_proba"]
    preds_df.to_parquet(paths["processed"] / "pd_test_predictions.parquet", index=False)
    print(f"\n[train] test predictions saved to pd_test_predictions.parquet")
    return results


if __name__ == "__main__":
    train_all()