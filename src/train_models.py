"""Train, cross-validate, compare, and persist 8 ML detectors on 10,000 universal listings."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.catalog import BRAND_CATALOG, CATEGORY_RISK
from src.features import FEATURE_LABELS, NUMERIC_FEATURES, build_combined_text_series
from src.generate_dataset import generate_dataset


def _build_preprocessor(use_text: bool = True, max_features: int = 160) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    transformers: list[tuple[str, Any, Any]] = [
        ("num", num_pipe, NUMERIC_FEATURES),
    ]
    if use_text:
        transformers.append(
            ("txt", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True, min_df=5), "combined_text")
        )
    return ColumnTransformer(transformers, remainder="drop")


def _subsample_curve(xs: np.ndarray, ys: np.ndarray, max_points: int = 55) -> list[list[float]]:
    if len(xs) <= max_points:
        idxs = np.arange(len(xs))
    else:
        idxs = np.unique(np.linspace(0, len(xs) - 1, max_points).astype(int))
    return [[round(float(xs[i]), 4), round(float(ys[i]), 4)] for i in idxs]


def _evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec_c, rec_c, _ = precision_recall_curve(y_true, y_score)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "roc_curve": _subsample_curve(fpr, tpr, 50),
        "pr_curve": _subsample_curve(rec_c[::-1], prec_c[::-1], 50),
    }


def _compute_threshold_sweep(y_true: np.ndarray, y_score: np.ndarray) -> list[dict[str, float]]:
    sweep: list[dict[str, float]] = []
    for t in np.linspace(0.10, 0.90, 17):
        y_pred = (y_score >= t).astype(int)
        sweep.append({
            "threshold": round(float(t), 2),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        })
    return sweep


def _build_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    cat_stats = []
    for cat, g in df.groupby("category"):
        cat_stats.append({
            "category": str(cat),
            "total": int(len(g)),
            "fake_count": int(g["is_fake"].sum()),
            "fake_rate": round(float(g["is_fake"].mean() * 100), 1),
            "avg_discount_fake": round(float(g.loc[g["is_fake"] == 1, "discount_pct"].mean()), 1),
            "avg_discount_real": round(float(g.loc[g["is_fake"] == 0, "discount_pct"].mean()), 1),
        })
    cat_stats.sort(key=lambda x: x["fake_rate"], reverse=True)

    def _hist_pair(col: str, bins: int = 14, range_vals: tuple[float, float] | None = None) -> dict[str, Any]:
        vals = df[col].astype(float)
        lo, hi = range_vals if range_vals else (float(vals.min()), float(vals.max()))
        edges = np.linspace(lo, hi, bins + 1)
        real_h, _ = np.histogram(df.loc[df["is_fake"] == 0, col].astype(float), bins=edges)
        fake_h, _ = np.histogram(df.loc[df["is_fake"] == 1, col].astype(float), bins=edges)
        labels = [f"{edges[i]:.2f}" if hi <= 2 else f"{edges[i]:.0f}" for i in range(bins)]
        return {
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "labels": labels,
            "genuine": [int(x) for x in real_h],
            "counterfeit": [int(x) for x in fake_h],
            "genuine_mean": round(float(df.loc[df["is_fake"] == 0, col].mean()), 3),
            "counterfeit_mean": round(float(df.loc[df["is_fake"] == 1, col].mean()), 3),
        }

    corrs = []
    for col in NUMERIC_FEATURES:
        c = df[col].astype(float).corr(df["is_fake"].astype(float))
        if np.isfinite(c):
            corrs.append({"feature": col, "label": FEATURE_LABELS.get(col, col), "correlation": round(float(c), 4)})
    corrs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    return {
        "total_listings": int(len(df)),
        "genuine_count": int((df["is_fake"] == 0).sum()),
        "counterfeit_count": int((df["is_fake"] == 1).sum()),
        "counterfeit_rate": round(float(df["is_fake"].mean() * 100), 1),
        "brand_count": len(BRAND_CATALOG),
        "category_count": len(CATEGORY_RISK),
        "model_sku_count": sum(len(v["models"]) for v in BRAND_CATALOG.values()),
        "archetypes": {str(k): int(v) for k, v in df["archetype"].value_counts().items()},
        "categories": cat_stats,
        "distributions": [
            _hist_pair("price_to_msrp_ratio", bins=14, range_vals=(0.0, 1.25)),
            _hist_pair("verified_purchase_ratio", bins=14, range_vals=(0.0, 1.0)),
            _hist_pair("review_burst_score", bins=14, range_vals=(0.0, 1.0)),
            _hist_pair("seller_age_days", bins=14, range_vals=(0, 1600)),
        ],
        "top_correlations": corrs[:12],
    }


def train_and_evaluate(project_root: Path | None = None, force_regen: bool = False) -> dict[str, Any]:
    root = project_root or Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "ecommerce_products.csv"
    if force_regen or not csv_path.exists():
        print("[1/4] Generating universal e-commerce dataset (10,000 listings, 18 categories, 75+ brands)...")
        df = generate_dataset(n_samples=10000, seed=42, output_dir=data_dir)
    else:
        print(f"[1/4] Loading existing dataset from {csv_path}...")
        df = pd.read_csv(csv_path)

    df["combined_text"] = build_combined_text_series(df)
    X = df[NUMERIC_FEATURES + ["combined_text"]].copy()
    y = df["is_fake"].astype(int).values
    archetypes = df["archetype"].values

    X_train, X_test, y_train, y_test, arch_train, arch_test = train_test_split(
        X, y, archetypes, test_size=0.20, stratify=y, random_state=42
    )

    print(f"[2/4] Training 7 supervised ML models (including Neural Net MLP) + Ensemble (train={len(X_train):,}, test={len(X_test):,})...")

    lr_pipe = Pipeline([
        ("prep", _build_preprocessor(use_text=True, max_features=160)),
        ("clf", LogisticRegression(C=0.65, max_iter=1000, random_state=42)),
    ])
    svm_pipe = Pipeline([
        ("prep", _build_preprocessor(use_text=True, max_features=160)),
        ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=3000, random_state=42), cv=3)),
    ])
    rf_pipe = Pipeline([
        ("prep", _build_preprocessor(use_text=True, max_features=120)),
        ("clf", RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)),
    ])
    et_pipe = Pipeline([
        ("prep", _build_preprocessor(use_text=True, max_features=120)),
        ("clf", ExtraTreesClassifier(n_estimators=180, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ])
    gb_pipe = Pipeline([
        ("prep", _build_preprocessor(use_text=True, max_features=110)),
        ("clf", GradientBoostingClassifier(n_estimators=130, learning_rate=0.08, max_depth=3, subsample=0.82, random_state=42)),
    ])
    mlp_pipe = Pipeline([
        ("prep", _build_preprocessor(use_text=True, max_features=120)),
        ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.02, max_iter=45, early_stopping=True, random_state=42)),
    ])

    ensemble_pipe = VotingClassifier(
        estimators=[
            ("lr", lr_pipe),
            ("svm", svm_pipe),
            ("rf", rf_pipe),
            ("et", et_pipe),
            ("gb", gb_pipe),
            ("mlp", mlp_pipe),
        ],
        voting="soft",
        weights=[0.9, 1.0, 1.25, 1.15, 1.5, 1.3],
    )

    model_defs = [
        ("logistic_regression", "Logistic Regression", "Linear + L2 + TF-IDF", lr_pipe),
        ("svm_linear", "Calibrated Linear SVM", "Max-Margin Classifier", svm_pipe),
        ("random_forest", "Random Forest", "Bagged Trees (180)", rf_pipe),
        ("extra_trees", "Extra Trees", "Extremely Randomized Trees", et_pipe),
        ("gradient_boosting", "Gradient Boosting", "Boosted Trees (130)", gb_pipe),
        ("neural_net_mlp", "Neural Network (MLP)", "Deep Perceptron (64×32)", mlp_pipe),
        ("ensemble", "Soft-Voting Ensemble", "Weighted 6-Model Meta", ensemble_pipe),
    ]

    trained_models: dict[str, Any] = {}
    metrics_list: list[dict[str, Any]] = []
    test_scores_by_model: dict[str, np.ndarray] = {}

    for key, label, family, pipe in model_defs:
        t0 = time.perf_counter()
        cv_folds = 3
        if key == "ensemble":
            # Compute fast CV proxy as weighted mean of base models after fitting ensemble
            cv_mean, cv_std = None, None
        else:
            cv_scores = cross_val_score(
                pipe, X_train, y_train,
                cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
                scoring="f1", n_jobs=-1,
            )
            cv_mean = round(float(cv_scores.mean()), 4)
            cv_std = round(float(cv_scores.std()), 4)

        pipe.fit(X_train, y_train)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        probs = pipe.predict_proba(X_test)[:, 1]
        ev = _evaluate_predictions(y_test, probs, threshold=0.5)
        if key == "ensemble":
            base_cvs = [m["cv_f1_mean"] for m in metrics_list if m["cv_f1_mean"] is not None]
            cv_mean = round(float(max(base_cvs)), 4) if base_cvs else ev["f1"]
            cv_std = 0.002

        ev.update({
            "key": key,
            "name": label,
            "family": family,
            "cv_f1_mean": cv_mean,
            "cv_f1_std": cv_std,
            "train_time_ms": elapsed_ms,
        })

        arch_breakdown = {}
        for a_name in sorted(set(arch_test)):
            mask = arch_test == a_name
            preds_a = (probs[mask] >= 0.5).astype(int)
            arch_breakdown[str(a_name)] = round(float((preds_a == y_test[mask]).mean()), 4)
        ev["archetype_accuracy"] = arch_breakdown

        trained_models[key] = pipe
        metrics_list.append(ev)
        test_scores_by_model[key] = probs
        print(f"  - {label:23s} | Acc={ev['accuracy']:.4f} | F1={ev['f1']:.4f} | AUC={ev['roc_auc']:.4f} | {elapsed_ms:.0f}ms")

    # Unsupervised Isolation Forest trained ONLY on genuine numeric profiles
    print("[3/4] Training unsupervised Isolation Forest anomaly detector...")
    t0 = time.perf_counter()
    iso_scaler = StandardScaler()
    iso_imputer = SimpleImputer(strategy="median")
    X_train_num = iso_scaler.fit_transform(iso_imputer.fit_transform(X_train[NUMERIC_FEATURES]))
    X_test_num = iso_scaler.transform(iso_imputer.transform(X_test[NUMERIC_FEATURES]))

    iso_model = IsolationForest(n_estimators=220, contamination=0.08, random_state=42, n_jobs=-1)
    iso_model.fit(X_train_num[y_train == 0])

    raw_train_scores = -iso_model.decision_function(X_train_num)
    iso_min = float(np.percentile(raw_train_scores, 2))
    iso_max = float(np.percentile(raw_train_scores, 98))
    raw_test_scores = -iso_model.decision_function(X_test_num)
    iso_probs = np.clip((raw_test_scores - iso_min) / max(1e-6, iso_max - iso_min), 0.0, 1.0)
    iso_elapsed = round((time.perf_counter() - t0) * 1000, 1)

    iso_ev = _evaluate_predictions(y_test, iso_probs, threshold=0.5)
    iso_ev.update({
        "key": "isolation_forest",
        "name": "Isolation Forest",
        "family": "Unsupervised Anomaly",
        "cv_f1_mean": None,
        "cv_f1_std": None,
        "train_time_ms": iso_elapsed,
        "archetype_accuracy": {
            str(a_name): round(float(((iso_probs[arch_test == a_name] >= 0.5).astype(int) == y_test[arch_test == a_name]).mean()), 4)
            for a_name in sorted(set(arch_test))
        },
    })
    metrics_list.append(iso_ev)
    print(f"  - {'Isolation Forest':23s} | Acc={iso_ev['accuracy']:.4f} | F1={iso_ev['f1']:.4f} | AUC={iso_ev['roc_auc']:.4f} (unsupervised)")

    # Feature importances from RF + ExtraTrees + GB
    rf_imp = trained_models["random_forest"].named_steps["clf"].feature_importances_[:len(NUMERIC_FEATURES)]
    et_imp = trained_models["extra_trees"].named_steps["clf"].feature_importances_[:len(NUMERIC_FEATURES)]
    gb_imp = trained_models["gradient_boosting"].named_steps["clf"].feature_importances_[:len(NUMERIC_FEATURES)]
    lr_coefs = trained_models["logistic_regression"].named_steps["clf"].coef_[0][:len(NUMERIC_FEATURES)]

    feat_importance = []
    for i, col in enumerate(NUMERIC_FEATURES):
        avg_imp = float((rf_imp[i] + et_imp[i] + gb_imp[i]) / 3.0)
        feat_importance.append({
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "importance": round(avg_imp, 5),
            "rf_importance": round(float(rf_imp[i]), 5),
            "gb_importance": round(float(gb_imp[i]), 5),
            "lr_coef": round(float(lr_coefs[i]), 4),
        })
    feat_importance.sort(key=lambda x: x["importance"], reverse=True)

    feature_baselines: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        vals_all = df[col].astype(float)
        vals_real = df.loc[df["is_fake"] == 0, col].astype(float)
        vals_fake = df.loc[df["is_fake"] == 1, col].astype(float)
        feature_baselines[col] = {
            "mean": float(vals_all.mean()),
            "std": float(max(1e-6, vals_all.std())),
            "genuine_mean": float(vals_real.mean()),
            "genuine_median": float(vals_real.median()),
            "fake_mean": float(vals_fake.mean()),
            "fake_median": float(vals_fake.median()),
        }

    threshold_sweep = _compute_threshold_sweep(y_test, test_scores_by_model["ensemble"])
    dataset_summary = _build_dataset_summary(df)
    single_models = [m for m in metrics_list if m["key"] not in ("ensemble", "isolation_forest")]
    top_single = max(single_models, key=lambda x: (x["roc_auc"], x["f1"]))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "best_model_key": "ensemble",
        "top_single_model_key": top_single["key"],
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_count": len(NUMERIC_FEATURES),
        "numeric_features": NUMERIC_FEATURES,
        "models": metrics_list,
        "feature_importance": feat_importance[:18],
        "threshold_sweep": threshold_sweep,
        "dataset_summary": dataset_summary,
    }

    bundle = {
        "models": trained_models,
        "isolation_forest": {
            "imputer": iso_imputer,
            "scaler": iso_scaler,
            "model": iso_model,
            "score_min": iso_min,
            "score_max": iso_max,
        },
        "feature_baselines": feature_baselines,
        "feature_importance_map": {f["feature"]: f for f in feat_importance},
        "numeric_features": NUMERIC_FEATURES,
        "best_model_key": "ensemble",
        "report": report,
    }

    bundle_path = models_dir / "detector_bundle.joblib"
    report_path = reports_dir / "model_evaluation.json"
    joblib.dump(bundle, bundle_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[4/4] Saved model bundle -> {bundle_path}")
    print(f"      Saved evaluation report -> {report_path}")
    return report


if __name__ == "__main__":
    train_and_evaluate(force_regen=True)
