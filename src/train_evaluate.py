"""Train, tune, compare, and export SVM, Random Forest, and kNN models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    DEFAULT_DATASET_CSV,
    DEFAULT_METRICS_JSON,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
)


def _model_search_specs() -> dict[str, dict[str, Any]]:
    """Define uniform pipeline and hyperparameter grids for all three models."""
    return {
        "svm": {
            "display_name": "Support Vector Machine (SVM)",
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(probability=False, random_state=RANDOM_STATE)),
                ]
            ),
            "param_grid": {
                "scaler": [None, StandardScaler()],
                "clf__kernel": ["rbf", "linear"],
                "clf__C": [5.0, 10.0, 50.0, 1.0],
                "clf__gamma": ["scale", 0.01, 0.001],
                "clf__class_weight": ["balanced", None],
            },
        },
        "rf": {
            "display_name": "Random Forest",
            "pipeline": Pipeline(
                [("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]
            ),
            "param_grid": {
                "clf__n_estimators": [200, 100],
                "clf__max_depth": [None, 20, 40],
                "clf__min_samples_split": [2, 5],
                "clf__class_weight": ["balanced", None],
            },
        },
        "knn": {
            "display_name": "k-Nearest Neighbors (kNN)",
            "pipeline": Pipeline(
                [("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]
            ),
            "param_grid": {
                "scaler": [None, StandardScaler()],
                "clf__n_neighbors": [3, 5, 7, 9],
                "clf__weights": ["distance", "uniform"],
                "clf__metric": ["manhattan", "euclidean"],
            },
        },
    }


def _split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Split using predefined train/val folders, group folds, or stratified hold-out."""
    unique_groups = np.unique(groups)
    unique_set = set(unique_groups.tolist())
    if "train" in unique_set and ("val" in unique_set or "test" in unique_set):
        val_key = "val" if "val" in unique_set else "test"
        train_mask = groups == "train"
        test_mask = groups == val_key
        return (
            X[train_mask],
            X[test_mask],
            y[train_mask],
            y[test_mask],
            np.array([]),
            "kaggle_predefined_split",
        )

    has_real_groups = len(unique_groups) >= 3 and not (
        len(unique_groups) == 1 and unique_groups[0] == "unknown"
    )
    if has_real_groups:
        n_classes = len(np.unique(y))
        best_split: tuple[np.ndarray, np.ndarray] | None = None
        best_diff = float("inf")
        n_splits = min(5, len(unique_groups))
        gkf = GroupKFold(n_splits=n_splits)
        for train_idx, test_idx in gkf.split(X, y, groups):
            if len(np.unique(y[train_idx])) < n_classes:
                continue
            frac = len(test_idx) / len(y)
            diff = abs(frac - test_size)
            if diff < best_diff:
                best_diff = diff
                best_split = (train_idx, test_idx)
        if best_split is not None:
            train_idx, test_idx = best_split
            return (
                X[train_idx],
                X[test_idx],
                y[train_idx],
                y[test_idx],
                groups[train_idx],
                "group_independent_split",
            )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test, np.array([]), "stratified_train_test_split"


def _evaluate_model(
    estimator: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute classification metrics and average per-sample inference latency."""
    start = time.perf_counter()
    y_pred = estimator.predict(X_test)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    latency_ms = elapsed_ms / max(len(X_test), 1)

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "inference_ms_per_sample": round(float(latency_ms), 4),
    }

    try:
        y_prob = estimator.predict_proba(X_test)
        if len(classes) == 2:
            auc = roc_auc_score(y_test, y_prob[:, 1])
        else:
            auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro", labels=classes)
        metrics["roc_auc_ovr_macro"] = round(float(auc), 4)
    except Exception:
        metrics["roc_auc_ovr_macro"] = None

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    return metrics, cm


def _save_plots(
    results: dict[str, Any],
    cm_svm: np.ndarray,
    classes: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    figures_dir: Path,
) -> None:
    """Save model comparison, SVM confusion matrix, and PCA 2D projection plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model Comparison Bar Chart
    names = [v["display_name"] for v in results.values()]
    accs = [v["test_metrics"]["accuracy"] for v in results.values()]
    f1s = [v["test_metrics"]["macro_f1"] for v in results.values()]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, accs, width, label="Accuracy")
    ax.bar(x + width / 2, f1s, width, label="Macro F1-Score")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=10, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Perbandingan Kinerja Model (SVM vs Random Forest vs kNN)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix for Main Model (SVM)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm_svm,
        annot=len(classes) <= 15,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Support Vector Machine (SVM)")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix_svm.png", dpi=150)
    plt.close(fig)

    # 3. PCA 2D Feature Visualization (Materi 07)
    scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(scaled)
    var_ratio = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(9, 7))
    for lbl in classes:
        mask = y == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1], s=18, alpha=0.7, label=lbl)
    ax.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var_ratio[1] * 100:.1f}% variance)")
    ax.set_title("Proyeksi PCA 2D Fitur Landmark BISINDO (129-D)")
    if len(classes) <= 26:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures_dir / "pca_2d_projection.png", dpi=150)
    plt.close(fig)


def run_training_pipeline(
    dataset_csv: Path,
    models_dir: Path,
    figures_dir: Path,
    metrics_json: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Run full tuning, evaluation, artifact export, and figure generation."""
    df = pd.read_csv(dataset_csv)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    groups = (
        df["participant"].astype(str).to_numpy()
        if "participant" in df.columns
        else np.array(["unknown"] * len(df))
    )
    source_kinds = df["source_kind"].astype(str).to_numpy() if "source_kind" in df.columns else None
    classes = np.array(sorted(np.unique(y)))

    X_train, X_test, y_train, y_test, train_groups, split_strategy = _split_dataset(X, y, groups)
    X_orig_val: np.ndarray | None = None
    y_orig_val: np.ndarray | None = None
    if split_strategy == "kaggle_predefined_split" and source_kinds is not None:
        val_key = "val" if "val" in set(groups.tolist()) else "test"
        orig_val_mask = (groups == val_key) & (source_kinds == "original")
        if np.any(orig_val_mask):
            X_orig_val = X[orig_val_mask]
            y_orig_val = y[orig_val_mask]

    if split_strategy == "group_independent_split" and len(np.unique(train_groups)) >= 3:
        n_splits = min(5, len(np.unique(train_groups)))
        cv_splitter: Any = GroupKFold(n_splits=n_splits)
        cv_groups: np.ndarray | None = train_groups
        cv_name = f"GroupKFold(n_splits={n_splits})"
    else:
        min_class_count = int(pd.Series(y_train).value_counts().min())
        n_splits = max(2, min(5, min_class_count))
        cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        cv_groups = None
        cv_name = f"StratifiedKFold(n_splits={n_splits})"

    models_dir.mkdir(parents=True, exist_ok=True)
    specs = _model_search_specs()
    results: dict[str, Any] = {}
    cm_svm = np.zeros((len(classes), len(classes)), dtype=int)

    for key, spec in specs.items():
        print(f"Tuning {spec['display_name']}...", flush=True)
        param_grid = spec["param_grid"]
        if quick:
            param_grid = {k: v[:1] for k, v in param_grid.items()}

        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=param_grid,
            cv=cv_splitter,
            scoring="f1_macro",
            n_jobs=-1,
            refit=(key != "svm"),
        )
        search.fit(X_train, y_train, groups=cv_groups)
        from sklearn.base import clone

        if key == "svm":
            # Tune with probability=False (predict() is identical), then refit once with probability=True
            best_model: Pipeline = clone(spec["pipeline"])
            best_model.set_params(**search.best_params_, clf__probability=True)
            best_model.fit(X_train, y_train)
        else:
            best_model = search.best_estimator_

        test_metrics, cm = _evaluate_model(best_model, X_test, y_test, classes)
        if key == "svm":
            cm_svm = cm

        original_val_metrics: dict[str, Any] | None = None
        if X_orig_val is not None and y_orig_val is not None:
            original_val_metrics, _ = _evaluate_model(best_model, X_orig_val, y_orig_val, classes)

        # Compare against Stratified K-Fold CV on training set to inspect leakage vs generalization
        strat_n = max(2, min(5, int(pd.Series(y_train).value_counts().min())))
        strat_cv = StratifiedKFold(n_splits=strat_n, shuffle=True, random_state=RANDOM_STATE)
        cv_eval_model = clone(best_model)
        if key == "svm":
            cv_eval_model.set_params(clf__probability=False)
        strat_scores = cross_val_score(
            cv_eval_model, X_train, y_train, cv=strat_cv, scoring="f1_macro", n_jobs=-1
        )

        # Stratified 80/20 Hold-Out benchmark on full dataset (same-pool baseline comparison)
        X_s_tr, X_s_te, y_s_tr, y_s_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )

        strat_model = clone(best_model)
        strat_model.fit(X_s_tr, y_s_tr)
        strat_holdout_metrics, _ = _evaluate_model(strat_model, X_s_te, y_s_te, classes)

        model_path = models_dir / f"{key}_bisindo.joblib"
        joblib.dump(best_model, model_path, compress=3)

        best_params_serializable = {
            k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
            for k, v in search.best_params_.items()
        }

        results[key] = {
            "display_name": spec["display_name"],
            "model_path": str(model_path),
            "best_params": best_params_serializable,
            "cv_macro_f1": round(float(search.best_score_), 4),
            "stratified_cv_macro_f1": round(float(np.mean(strat_scores)), 4),
            "stratified_holdout_metrics": strat_holdout_metrics,
            "original_val_metrics": original_val_metrics,
            "test_metrics": test_metrics,
        }

    # Materi 07 comparison: PCA dimensionality reduction (129-D -> 40-D) on main SVM model
    pca_comp = min(40, X_train.shape[1], len(X_train))
    pca_svm = Pipeline(
        [
            ("pca", PCA(n_components=pca_comp, random_state=RANDOM_STATE)),
            ("clf", SVC(C=5.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=RANDOM_STATE)),
        ]
    )
    pca_svm.fit(X_train, y_train)
    pca_metrics, _ = _evaluate_model(pca_svm, X_test, y_test, classes)

    _save_plots(results, cm_svm, classes, X, y, figures_dir)

    summary = {
        "dataset_csv": str(dataset_csv),
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_classes": int(len(classes)),
        "split_strategy": split_strategy,
        "cv_strategy": cv_name,
        "models": results,
        "pca_experiment": {
            "n_components": int(pca_comp),
            "explained_variance_ratio_sum": round(float(np.sum(pca_svm.named_steps["pca"].explained_variance_ratio_)), 4),
            "test_metrics": pca_metrics,
        },
    }
    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate BISINDO models.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_CSV)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--quick", action="store_true", help="Run minimal grid for smoke testing.")
    args = parser.parse_args()

    summary = run_training_pipeline(
        args.dataset, args.models_dir, args.figures_dir, args.metrics_json, quick=args.quick
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
