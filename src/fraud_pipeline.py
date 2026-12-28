"""Modular fraud detection pipeline (P0-P3) for the Kaggle Credit Card Fraud dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud"
)

NUMERIC_FEATURES: list[str] = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
]

BINARY_FEATURES: list[str] = [
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + BINARY_FEATURES
TARGET_COLUMN: str = "fraud"

FEATURE_LABELS_PT: dict[str, str] = {
    "ratio_to_median_purchase_price": "Proporção do Preço à Mediana",
    "distance_from_last_transaction": "Distância da Última Transação",
    "distance_from_home": "Distância de Casa",
    "online_order": "Pedido Online",
    "used_chip": "Uso de Chip",
    "used_pin_number": "Uso de PIN",
    "repeat_retailer": "Mesmo Varejista",
}

DEFAULT_THRESHOLDS: list[float] = [0.1, 0.3, 0.5, 0.7, 0.9]


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve dataset path from argument, FRAUD_DATA_PATH env var, or default."""
    if data_path is not None:
        return Path(data_path)
    env_path = os.environ.get("FRAUD_DATA_PATH", "card_transdata.csv")
    return Path(env_path)


def load_fraud_data(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the Kaggle Credit Card Fraud dataset or raise a clear FileNotFoundError."""
    resolved = resolve_data_path(data_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em '{resolved}'.\n"
            "O arquivo 'card_transdata.csv' não é versionado neste repositório.\n"
            f"Baixe o dataset oficial do Kaggle em: {KAGGLE_DATASET_URL}\n"
            "Salve como 'card_transdata.csv' na raiz do projeto ou defina a variável "
            "de ambiente FRAUD_DATA_PATH=/caminho/para/card_transdata.csv."
        )

    df = pd.read_csv(resolved)
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(expected - set(df.columns))
    if missing:
        raise ValueError(
            f"Colunas esperadas ausentes no CSV ({resolved}): {missing}"
        )
    return df


def compute_eda_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive EDA statistics including nulls, duplicates, and class rates."""
    n_rows, n_cols = df.shape
    class_counts = df[TARGET_COLUMN].value_counts().to_dict()
    n_normal = int(class_counts.get(0, class_counts.get(0.0, 0)))
    n_fraud = int(class_counts.get(1, class_counts.get(1.0, 0)))
    fraud_pct = float((n_fraud / n_rows) * 100.0) if n_rows else 0.0

    null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    n_duplicates = int(df.duplicated().sum())
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    describe_raw = df.describe().T.to_dict(orient="index")
    describe_dict = {
        col: {stat: float(val) for stat, val in stats.items()}
        for col, stats in describe_raw.items()
    }

    continuous_by_class: dict[str, dict[str, dict[str, float]]] = {}
    for col in NUMERIC_FEATURES:
        grouped = df.groupby(TARGET_COLUMN)[col].agg(["mean", "median", "std"])
        continuous_by_class[col] = {
            str(int(cls)): {
                "mean": float(row["mean"]),
                "median": float(row["median"]),
                "std": float(row["std"]) if pd.notna(row["std"]) else 0.0,
            }
            for cls, row in grouped.iterrows()
        }

    binary_fraud_rates: dict[str, dict[str, float]] = {}
    for col in BINARY_FEATURES:
        rates = df.groupby(col)[TARGET_COLUMN].mean()
        counts = df[col].value_counts()
        binary_fraud_rates[col] = {
            f"rate_when_{int(k)}": float(v) for k, v in rates.items()
        }
        for k, cnt in counts.items():
            binary_fraud_rates[col][f"count_{int(k)}"] = int(cnt)

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "null_counts": null_counts,
        "total_nulls": int(sum(null_counts.values())),
        "n_duplicates": n_duplicates,
        "n_normal": n_normal,
        "n_fraud": n_fraud,
        "fraud_pct": fraud_pct,
        "describe": describe_dict,
        "continuous_by_class": continuous_by_class,
        "binary_fraud_rates": binary_fraud_rates,
    }


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate and save EDA plots (class distribution, continuous log1p, binary rates)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Class distribution (no FutureWarning: hue='fraud', legend=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(
        x=TARGET_COLUMN,
        hue=TARGET_COLUMN,
        data=df,
        palette="pastel",
        legend=False,
        ax=ax,
    )
    ax.set_title("Distribuição das Classes (0: Normal, 1: Fraude)")
    ax.set_xlabel("Classe (fraud)")
    ax.set_ylabel("Contagem")
    p1 = figures_dir / "class_distribution.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Continuous feature distributions by class (log1p scale)
    fig, axes = plt.subplots(1, len(NUMERIC_FEATURES), figsize=(15, 4.5))
    plot_df = df[NUMERIC_FEATURES + [TARGET_COLUMN]].copy()
    plot_df["Classe"] = plot_df[TARGET_COLUMN].map({0: "Normal", 1: "Fraude", 0.0: "Normal", 1.0: "Fraude"})
    for idx, col in enumerate(NUMERIC_FEATURES):
        ax_i = axes[idx]
        vals = np.log1p(np.clip(plot_df[col].to_numpy(), a_min=0.0, a_max=None))
        temp = pd.DataFrame({"log1p_val": vals, "Classe": plot_df["Classe"]})
        sns.boxplot(data=temp, x="Classe", y="log1p_val", hue="Classe", palette="pastel", legend=False, ax=ax_i)
        ax_i.set_title(FEATURE_LABELS_PT.get(col, col))
        ax_i.set_ylabel("log1p(valor)")
        ax_i.set_xlabel("")
    fig.suptitle("Distribuição das Variáveis Contínuas por Classe (escala log1p)")
    p2 = figures_dir / "continuous_distributions.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Binary feature fraud rates
    rates_rows = []
    for col in BINARY_FEATURES:
        grp = df.groupby(col)[TARGET_COLUMN].mean()
        for val, rate in grp.items():
            rates_rows.append(
                {
                    "Feature": FEATURE_LABELS_PT.get(col, col),
                    "Valor": f"{int(val)}",
                    "Taxa de Fraude (%)": float(rate) * 100.0,
                }
            )
    rates_df = pd.DataFrame(rates_rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=rates_df, x="Feature", y="Taxa de Fraude (%)", hue="Valor", palette="Set2", ax=ax)
    ax.set_title("Taxa de Fraude (%) por Atributo Binário")
    ax.tick_params(axis="x", rotation=15)
    p3 = figures_dir / "binary_fraud_rates.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def compute_scale_pos_weight(y_train: pd.Series | np.ndarray) -> float:
    """Compute scale_pos_weight strictly from training target values."""
    y_arr = np.asarray(y_train)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("y_train não contém exemplos positivos (fraude == 1).")
    return float(n_neg / n_pos)


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer that scales continuous features and preserves column names."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_lgbm_pipeline(
    scale_pos_weight: float,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """Create the scikit-learn Pipeline wrapping ColumnTransformer + LGBMClassifier.

    Note: Does NOT pass metric='auc' without eval_set.
    """
    lgbm = LGBMClassifier(
        objective="binary",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", lgbm),
        ]
    )


def evaluate_baselines(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate DummyClassifier and LogisticRegression baselines on identical CV folds."""
    models = {
        "dummy_most_frequent": lambda: DummyClassifier(strategy="most_frequent"),
        "logistic_regression_balanced": lambda: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, Any] = {}
    for name, builder in models.items():
        recalls, precisions, f1s, roc_aucs, pr_aucs = [], [], [], [], []
        for train_idx, test_idx in cv.split(X, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            clf = builder()
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)[:, 1]

            recalls.append(float(recall_score(y_test, y_pred, zero_division=0)))
            precisions.append(float(precision_score(y_test, y_pred, zero_division=0)))
            f1s.append(float(f1_score(y_test, y_pred, zero_division=0)))
            roc_aucs.append(float(roc_auc_score(y_test, y_proba)))
            pr_aucs.append(float(average_precision_score(y_test, y_proba)))

        results[name] = {
            "recall_mean": float(np.mean(recalls)),
            "recall_std": float(np.std(recalls)),
            "precision_mean": float(np.mean(precisions)),
            "precision_std": float(np.std(precisions)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "roc_auc_mean": float(np.mean(roc_aucs)),
            "roc_auc_std": float(np.std(roc_aucs)),
            "pr_auc_mean": float(np.mean(pr_aucs)),
            "pr_auc_std": float(np.std(pr_aucs)),
        }
    return results


def evaluate_threshold_sensitivity(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Compute confusion matrix and metrics across decision thresholds."""
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS
    y_true_arr = np.asarray(y_true).astype(int)
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(thr),
                "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
                "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return rows


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> list[dict[str, float]]:
    if len(x) <= max_points:
        indices = np.arange(len(x))
    else:
        indices = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))
    return [{"x": float(x[i]), "y": float(y[i])} for i in indices]


def run_cross_validation(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run StratifiedKFold CV with per-fold scale_pos_weight, baselines, curves, and importances."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_pred = np.zeros(len(df), dtype=int)
    oof_proba = np.zeros(len(df), dtype=float)

    fold_metrics: list[dict[str, Any]] = []
    gain_importances: list[np.ndarray] = []
    split_importances: list[np.ndarray] = []
    ordered_feature_names: list[str] = []

    last_fold_y_test: np.ndarray | None = None
    last_fold_y_pred: np.ndarray | None = None
    last_fold_y_proba: np.ndarray | None = None
    last_fold_X_test: pd.DataFrame | None = None
    last_fold_pipeline: Pipeline | None = None

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Strictly computed inside fold using y_train only
        fold_scale_pos_weight = compute_scale_pos_weight(y_train)
        pipeline = build_lgbm_pipeline(
            scale_pos_weight=fold_scale_pos_weight,
            random_state=random_state,
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        oof_pred[test_idx] = y_pred
        oof_proba[test_idx] = y_proba

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        fold_metrics.append(
            {
                "fold": fold_idx,
                "scale_pos_weight": float(fold_scale_pos_weight),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_proba)),
                "pr_auc": float(average_precision_score(y_test, y_proba)),
                "confusion_matrix": {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
            }
        )

        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        ordered_feature_names = list(preprocessor.get_feature_names_out())
        booster = classifier.booster_
        gain_importances.append(booster.feature_importance(importance_type="gain"))
        split_importances.append(booster.feature_importance(importance_type="split"))

        last_fold_y_test = y_test.to_numpy()
        last_fold_y_pred = np.asarray(y_pred)
        last_fold_y_proba = np.asarray(y_proba)
        last_fold_X_test = X_test
        last_fold_pipeline = pipeline

    oof_tn, oof_fp, oof_fn, oof_tp = confusion_matrix(y, oof_pred, labels=[0, 1]).ravel()
    oof_report = classification_report(y, oof_pred, output_dict=True, zero_division=0)

    fpr, tpr, _ = roc_curve(y, oof_proba)
    prec_curve, rec_curve, _ = precision_recall_curve(y, oof_proba)
    oof_roc_auc = float(roc_auc_score(y, oof_proba))
    oof_pr_auc = float(average_precision_score(y, oof_proba))

    mean_gain = np.mean(gain_importances, axis=0)
    mean_split = np.mean(split_importances, axis=0)
    feature_importances = sorted(
        [
            {
                "feature": fname,
                "label_pt": FEATURE_LABELS_PT.get(fname, fname),
                "gain": float(mean_gain[i]),
                "split": float(mean_split[i]),
            }
            for i, fname in enumerate(ordered_feature_names)
        ],
        key=lambda item: item["gain"],
        reverse=True,
    )

    baselines = evaluate_baselines(X, y, skf, random_state=random_state)
    threshold_sensitivity = evaluate_threshold_sensitivity(y, oof_proba)

    cv_summary = {
        metric: {
            "mean": float(np.mean([f[metric] for f in fold_metrics])),
            "std": float(np.std([f[metric] for f in fold_metrics])),
        }
        for metric in ["recall", "precision", "f1", "roc_auc", "pr_auc"]
    }

    if figures_dir is not None and last_fold_y_test is not None and last_fold_y_pred is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        _save_cv_figures(
            figures_dir=figures_dir,
            fold5_cm=fold_metrics[-1]["confusion_matrix"],
            oof_cm={"tn": int(oof_tn), "fp": int(oof_fp), "fn": int(oof_fn), "tp": int(oof_tp)},
            fpr=fpr,
            tpr=tpr,
            oof_roc_auc=oof_roc_auc,
            rec_curve=rec_curve,
            prec_curve=prec_curve,
            oof_pr_auc=oof_pr_auc,
            threshold_rows=threshold_sensitivity,
            feature_importances=feature_importances,
        )

    return {
        "n_splits": n_splits,
        "folds": fold_metrics,
        "cv_metrics": cv_summary,
        "fold_5_confusion_matrix": fold_metrics[-1]["confusion_matrix"],
        "oof_confusion_matrix": {
            "tn": int(oof_tn),
            "fp": int(oof_fp),
            "fn": int(oof_fn),
            "tp": int(oof_tp),
        },
        "oof_classification_report": oof_report,
        "oof_roc_auc": oof_roc_auc,
        "oof_pr_auc": oof_pr_auc,
        "roc_curve": _downsample_curve(fpr, tpr),
        "pr_curve": _downsample_curve(rec_curve, prec_curve),
        "threshold_sensitivity": threshold_sensitivity,
        "feature_importances": feature_importances,
        "baselines": baselines,
        "_last_fold_artifacts": {
            "pipeline": last_fold_pipeline,
            "X_test": last_fold_X_test,
            "y_test": last_fold_y_test,
            "y_pred": last_fold_y_pred,
            "y_proba": last_fold_y_proba,
        },
    }


def _save_cv_figures(
    figures_dir: Path,
    fold5_cm: dict[str, int],
    oof_cm: dict[str, int],
    fpr: np.ndarray,
    tpr: np.ndarray,
    oof_roc_auc: float,
    rec_curve: np.ndarray,
    prec_curve: np.ndarray,
    oof_pr_auc: float,
    threshold_rows: list[dict[str, Any]],
    feature_importances: list[dict[str, Any]],
) -> None:
    # Confusion matrices (Fold 5 and OOF)
    for tag, cm_dict, title in [
        ("confusion_matrix_fold5.png", fold5_cm, "Matriz de Confusão — Dobra 5 (LightGBM)"),
        ("confusion_matrix_oof.png", oof_cm, "Matriz de Confusão — Out-Of-Fold (5 Dobras)"),
    ]:
        arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Fraude"],
            yticklabels=["Normal", "Fraude"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_ylabel("Classe Real")
        ax.set_xlabel("Classe Prevista")
        fig.tight_layout()
        fig.savefig(figures_dir / tag, dpi=150)
        plt.close(fig)

    # ROC & PR curves side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, color="#003F5C", lw=2, label=f"LightGBM (AUC = {oof_roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Aleatório")
    axes[0].set_title("Curva ROC (Out-Of-Fold)")
    axes[0].set_xlabel("Taxa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Taxa de Verdadeiros Positivos (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(rec_curve, prec_curve, color="#BC5090", lw=2, label=f"LightGBM (PR-AUC = {oof_pr_auc:.4f})")
    axes[1].set_title("Curva Precision-Recall (Out-Of-Fold)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Threshold sensitivity
    thr_df = pd.DataFrame(threshold_rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thr_df["threshold"], thr_df["recall"], marker="o", label="Recall", color="#003F5C")
    ax.plot(thr_df["threshold"], thr_df["precision"], marker="s", label="Precision", color="#BC5090")
    ax.plot(thr_df["threshold"], thr_df["f1"], marker="^", label="F1-Score", color="#FFA600")
    ax.set_title("Sensibilidade de Métricas por Threshold de Decisão")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "threshold_sensitivity.png", dpi=150)
    plt.close(fig)

    # Feature importance (Gain & Split)
    fi_df = pd.DataFrame(feature_importances)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=fi_df, y="label_pt", x="gain", color="#58508D", ax=axes[0])
    axes[0].set_title("Importância Média das Features (Gain)")
    axes[0].set_xlabel("Ganho Médio (Gain)")
    axes[0].set_ylabel("")

    fi_split = fi_df.sort_values("split", ascending=False)
    sns.barplot(data=fi_split, y="label_pt", x="split", color="#003F5C", ax=axes[1])
    axes[1].set_title("Importância Média das Features (Split)")
    axes[1].set_xlabel("Divisões Médias (Split)")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def _extract_positive_shap_values(shap_raw: Any, expected_raw: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP values across SHAP/LightGBM versions to (n_samples, n_features) for class 1."""
    if isinstance(shap_raw, list):
        arr = np.asarray(shap_raw[1] if len(shap_raw) > 1 else shap_raw[0])
        base = (
            float(expected_raw[1])
            if isinstance(expected_raw, (list, np.ndarray)) and len(expected_raw) > 1
            else float(np.asarray(expected_raw).ravel()[0])
        )
        return arr, base

    arr = np.asarray(shap_raw)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    base_arr = np.asarray(expected_raw).ravel()
    base = float(base_arr[1] if len(base_arr) > 1 else base_arr[0])
    return arr, base


def compute_shap_explanations(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    figures_dir: Path | None = None,
    max_samples: int = 2000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute SHAP TreeExplainer beeswarm plot and individual TP/FP/FN explanations."""
    n_total = len(X_test)
    if n_total > max_samples:
        rng = np.random.default_rng(random_state)
        pos_idx = np.where(y_test == 1)[0]
        neg_idx = np.where(y_test == 0)[0]
        n_pos = min(len(pos_idx), max(1, int(max_samples * (len(pos_idx) / n_total))))
        n_neg = min(len(neg_idx), max_samples - n_pos)
        chosen = np.concatenate(
            [
                rng.choice(pos_idx, size=n_pos, replace=False) if n_pos > 0 else np.array([], dtype=int),
                rng.choice(neg_idx, size=n_neg, replace=False) if n_neg > 0 else np.array([], dtype=int),
            ]
        )
        # Ensure any available FP/FN examples are included in the sample
        fp_idx = np.where((y_test == 0) & (y_pred == 1))[0]
        fn_idx = np.where((y_test == 1) & (y_pred == 0))[0]
        extra = np.concatenate([fp_idx[:1], fn_idx[:1]])
        chosen = np.unique(np.concatenate([chosen, extra]))
    else:
        chosen = np.arange(n_total)

    X_sample_raw = X_test.iloc[chosen]
    y_sample = y_test[chosen]
    y_pred_sample = y_pred[chosen]
    y_proba_sample = y_proba[chosen]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    X_sample_proc = preprocessor.transform(X_sample_raw)
    if not isinstance(X_sample_proc, pd.DataFrame):
        X_sample_proc = pd.DataFrame(
            X_sample_proc,
            columns=list(preprocessor.get_feature_names_out()),
            index=X_sample_raw.index,
        )

    explainer = shap.TreeExplainer(classifier)
    shap_raw = explainer.shap_values(X_sample_proc)
    shap_pos, base_value = _extract_positive_shap_values(shap_raw, explainer.expected_value)

    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_pos,
            X_sample_proc,
            show=False,
            plot_type="dot",
        )
        plt.title("SHAP Summary (Beeswarm) — Impacto nas Previsões de Fraude")
        plt.tight_layout()
        plt.savefig(figures_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    mean_abs_shap = np.mean(np.abs(shap_pos), axis=0)
    global_shap = sorted(
        [
            {
                "feature": col,
                "mean_abs_shap": float(mean_abs_shap[i]),
            }
            for i, col in enumerate(X_sample_proc.columns)
        ],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    cases: dict[str, Any] = {}
    masks = {
        "true_positive": np.where((y_sample == 1) & (y_pred_sample == 1))[0],
        "false_positive": np.where((y_sample == 0) & (y_pred_sample == 1))[0],
        "false_negative": np.where((y_sample == 1) & (y_pred_sample == 0))[0],
    }
    for case_name, idxs in masks.items():
        if len(idxs) == 0:
            cases[case_name] = None
            continue
        i = int(idxs[0])
        contributions = {
            col: float(shap_pos[i, j])
            for j, col in enumerate(X_sample_proc.columns)
        }
        raw_values = {
            col: float(X_sample_raw.iloc[i][col])
            for col in X_sample_raw.columns
        }
        cases[case_name] = {
            "y_true": int(y_sample[i]),
            "y_pred": int(y_pred_sample[i]),
            "y_proba": float(y_proba_sample[i]),
            "base_value": base_value,
            "raw_features": raw_values,
            "shap_values": contributions,
        }

    return {
        "sample_size": int(len(X_sample_proc)),
        "base_value": base_value,
        "global_mean_abs_shap": global_shap,
        "individual_cases": cases,
    }


def train_and_export_model(
    df: pd.DataFrame,
    artifact_path: Path = Path("artifacts/fraud_pipeline.joblib"),
    random_state: int = 42,
) -> Pipeline:
    """Fit the final Pipeline on the full dataset and persist with joblib."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)
    scale_pos_weight = compute_scale_pos_weight(y)
    pipeline = build_lgbm_pipeline(
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )
    pipeline.fit(X, y)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_path)
    return pipeline


def run_full_pipeline(
    data_path: str | Path | None = None,
    output_json_path: str | Path = Path("reports/metrics_summary.json"),
    figures_dir: str | Path = Path("reports/figures"),
    artifact_path: str | Path = Path("artifacts/fraud_pipeline.joblib"),
    n_splits: int = 5,
    random_state: int = 42,
    source_status: str = "local_execution",
) -> dict[str, Any]:
    """Execute the complete P0-P3 fraud detection workflow and export JSON, PNGs, and joblib."""
    df = load_fraud_data(data_path)
    fig_dir = Path(figures_dir)

    eda = compute_eda_stats(df)
    generate_eda_figures(df, fig_dir)

    cv_results = run_cross_validation(
        df=df,
        n_splits=n_splits,
        random_state=random_state,
        figures_dir=fig_dir,
    )

    last_artifacts = cv_results.pop("_last_fold_artifacts")
    shap_summary = compute_shap_explanations(
        pipeline=last_artifacts["pipeline"],
        X_test=last_artifacts["X_test"],
        y_test=last_artifacts["y_test"],
        y_pred=last_artifacts["y_pred"],
        y_proba=last_artifacts["y_proba"],
        figures_dir=fig_dir,
        random_state=random_state,
    )

    train_and_export_model(
        df=df,
        artifact_path=Path(artifact_path),
        random_state=random_state,
    )

    summary: dict[str, Any] = {
        "source_status": source_status,
        "dataset": {
            "name": "Credit Card Fraud (Dhanush Narayanan - Kaggle)",
            "kaggle_url": KAGGLE_DATASET_URL,
            "nature": "synthetic_simulated_benchmark",
            "n_rows": eda["n_rows"],
            "n_cols": eda["n_cols"],
            "n_normal": eda["n_normal"],
            "n_fraud": eda["n_fraud"],
            "fraud_pct": eda["fraud_pct"],
            "total_nulls": eda["total_nulls"],
            "n_duplicates": eda["n_duplicates"],
        },
        "eda": eda,
        "cv_metrics": cv_results["cv_metrics"],
        "folds": cv_results["folds"],
        "fold_5_confusion_matrix": cv_results["fold_5_confusion_matrix"],
        "oof_confusion_matrix": cv_results["oof_confusion_matrix"],
        "oof_classification_report": cv_results["oof_classification_report"],
        "oof_roc_auc": cv_results["oof_roc_auc"],
        "oof_pr_auc": cv_results["oof_pr_auc"],
        "roc_curve": cv_results["roc_curve"],
        "pr_curve": cv_results["pr_curve"],
        "threshold_sensitivity": cv_results["threshold_sensitivity"],
        "feature_importances": cv_results["feature_importances"],
        "baselines": cv_results["baselines"],
        "shap": shap_summary,
        "artifact_path": str(artifact_path),
        "pending_local_execution": [],
    }

    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    result = run_full_pipeline()
    print(
        f"Pipeline concluído ({result['source_status']}). "
        f"Recall CV: {result['cv_metrics']['recall']['mean']:.4f}, "
        f"PR-AUC CV: {result['cv_metrics']['pr_auc']['mean']:.4f}"
    )
