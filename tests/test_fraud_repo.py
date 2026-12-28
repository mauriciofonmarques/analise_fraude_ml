"""Black-box acceptance and regression tests for analise_fraude_ml (Milestone B3)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pytest
from bs4 import BeautifulSoup
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.fraud_pipeline import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    FEATURE_COLUMNS,
    KAGGLE_DATASET_URL,
    TARGET_COLUMN,
    compute_scale_pos_weight,
    compute_shap_explanations,
    load_fraud_data,
    run_full_pipeline,
)
from src.predict import load_model, predict_transactions  # noqa: E402


def _make_synthetic_fraud_df(n_normal: int = 104, n_fraud: int = 19, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic, imbalanced synthetic dataset matching the 7-feature schema."""
    rng = np.random.default_rng(seed)

    normal_df = pd.DataFrame(
        {
            "distance_from_home": rng.uniform(1.0, 25.0, size=n_normal),
            "distance_from_last_transaction": rng.uniform(0.1, 6.0, size=n_normal),
            "ratio_to_median_purchase_price": rng.uniform(0.2, 2.2, size=n_normal),
            "repeat_retailer": rng.integers(0, 2, size=n_normal),
            "used_chip": rng.binomial(1, 0.7, size=n_normal),
            "used_pin_number": rng.binomial(1, 0.4, size=n_normal),
            "online_order": rng.binomial(1, 0.35, size=n_normal),
            "fraud": np.zeros(n_normal, dtype=int),
        }
    )

    fraud_df = pd.DataFrame(
        {
            "distance_from_home": rng.uniform(40.0, 180.0, size=n_fraud),
            "distance_from_last_transaction": rng.uniform(12.0, 60.0, size=n_fraud),
            "ratio_to_median_purchase_price": rng.uniform(3.5, 12.0, size=n_fraud),
            "repeat_retailer": rng.integers(0, 2, size=n_fraud),
            "used_chip": rng.binomial(1, 0.2, size=n_fraud),
            "used_pin_number": rng.binomial(1, 0.05, size=n_fraud),
            "online_order": rng.binomial(1, 0.9, size=n_fraud),
            "fraud": np.ones(n_fraud, dtype=int),
        }
    )

    # Inject mild boundary overlap on 2 rows so metrics and thresholds remain non-trivial
    combined = pd.concat([normal_df, fraud_df], ignore_index=True)
    combined.loc[0, "ratio_to_median_purchase_price"] = 5.5
    combined.loc[0, "distance_from_home"] = 70.0
    combined.loc[n_normal, "ratio_to_median_purchase_price"] = 1.1
    combined.loc[n_normal, "distance_from_home"] = 8.0
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _visible_text(html_path: Path) -> str:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)


def _inline_scripts(html_path: Path) -> list[str]:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "html.parser")
    return [s.string or "" for s in soup.find_all("script") if not s.get("src")]


# ---------------------------------------------------------------------------
# 1. Pipeline & Mathematical Invariants (src/fraud_pipeline.py & src/predict.py)
# ---------------------------------------------------------------------------


def test_load_fraud_data_missing_file_raises_with_kaggle_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing_path = tmp_path / "does_not_exist_card_transdata.csv"
    with pytest.raises(FileNotFoundError) as exc_info:
        load_fraud_data(missing_path)
    assert KAGGLE_DATASET_URL in str(exc_info.value)

    # Also verify FRAUD_DATA_PATH env var fallback when data_path is None
    monkeypatch.setenv("FRAUD_DATA_PATH", str(missing_path))
    with pytest.raises(FileNotFoundError) as env_exc:
        load_fraud_data()
    assert KAGGLE_DATASET_URL in str(env_exc.value)


def test_compute_scale_pos_weight_rejects_all_negative() -> None:
    with pytest.raises(ValueError):
        compute_scale_pos_weight(np.array([0, 0, 0]))


def test_full_pipeline_invariants_and_p3_roundtrip(tmp_path: Path) -> None:
    df = _make_synthetic_fraud_df()
    csv_path = tmp_path / "synthetic_card_transdata.csv"
    df.to_csv(csv_path, index=False)

    output_json = tmp_path / "reports" / "metrics_summary.json"
    figures_dir = tmp_path / "reports" / "figures"
    artifact_path = tmp_path / "artifacts" / "fraud_pipeline.joblib"

    summary = run_full_pipeline(
        data_path=csv_path,
        output_json_path=output_json,
        figures_dir=figures_dir,
        artifact_path=artifact_path,
        n_splits=5,
        random_state=42,
        source_status="synthetic_test_fixture",
    )

    assert output_json.exists()
    persisted = json.loads(output_json.read_text(encoding="utf-8"))
    assert persisted["source_status"] == "synthetic_test_fixture"
    assert persisted["dataset"]["n_rows"] == len(df)
    assert persisted["dataset"]["n_normal"] == 104
    assert persisted["dataset"]["n_fraud"] == 19

    # Verify scale_pos_weight was computed strictly from y_train inside each fold (not global)
    global_ratio = (df[TARGET_COLUMN] == 0).sum() / (df[TARGET_COLUMN] == 1).sum()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y = df[TARGET_COLUMN].astype(int)
    fold_weights = []
    for fold_info, (train_idx, test_idx) in zip(summary["folds"], skf.split(df[FEATURE_COLUMNS], y)):
        y_train = y.iloc[train_idx]
        expected_spw = float((y_train == 0).sum() / (y_train == 1).sum())
        assert fold_info["scale_pos_weight"] == pytest.approx(expected_spw)
        fold_weights.append(fold_info["scale_pos_weight"])

        cm = fold_info["confusion_matrix"]
        tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
        assert tn + fp + fn + tp == len(test_idx)

        expected_recall = tp / (tp + fn)
        expected_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        expected_f1 = (
            2 * expected_precision * expected_recall / (expected_precision + expected_recall)
            if (expected_precision + expected_recall) > 0
            else 0.0
        )
        assert fold_info["recall"] == pytest.approx(expected_recall)
        assert fold_info["precision"] == pytest.approx(expected_precision)
        assert fold_info["f1"] == pytest.approx(expected_f1)
        assert 0.0 <= fold_info["pr_auc"] <= 1.0
        assert 0.0 <= fold_info["roc_auc"] <= 1.0

    # At least one fold weight differs from global_ratio because 123 and 19 are not divisible by 5
    assert any(not np.isclose(w, global_ratio) for w in fold_weights)

    # Verify OOF confusion matrix & summary metrics
    oof_cm = summary["oof_confusion_matrix"]
    assert oof_cm["tn"] + oof_cm["fp"] + oof_cm["fn"] + oof_cm["tp"] == len(df)
    assert summary["fold_5_confusion_matrix"] == summary["folds"][-1]["confusion_matrix"]
    for metric_key in ("recall", "precision", "f1", "roc_auc", "pr_auc"):
        vals = [f[metric_key] for f in summary["folds"]]
        assert summary["cv_metrics"][metric_key]["mean"] == pytest.approx(float(np.mean(vals)))
        assert summary["cv_metrics"][metric_key]["std"] == pytest.approx(float(np.std(vals)))

    # Baselines: DummyClassifier & LogisticRegression present; LightGBM outperforms DummyClassifier
    baselines = summary["baselines"]
    assert "dummy_most_frequent" in baselines
    assert "logistic_regression_balanced" in baselines
    assert baselines["dummy_most_frequent"]["recall_mean"] == pytest.approx(0.0)
    assert summary["cv_metrics"]["pr_auc"]["mean"] > baselines["dummy_most_frequent"]["pr_auc_mean"]
    assert summary["cv_metrics"]["roc_auc"]["mean"] > baselines["dummy_most_frequent"]["roc_auc_mean"]

    # Threshold sensitivity [0.1, 0.3, 0.5, 0.7, 0.9]
    thr_rows = summary["threshold_sensitivity"]
    assert [row["threshold"] for row in thr_rows] == DEFAULT_THRESHOLDS
    for row in thr_rows:
        assert row["tn"] + row["fp"] + row["fn"] + row["tp"] == len(df)
        assert 0.0 <= row["recall"] <= 1.0
        assert 0.0 <= row["precision"] <= 1.0
        assert 0.0 <= row["f1"] <= 1.0
    assert thr_rows[0]["recall"] >= thr_rows[-1]["recall"]

    # Feature importances (Gain & Split) for all 7 features
    fis = summary["feature_importances"]
    assert len(fis) == len(FEATURE_COLUMNS)
    assert {item["feature"] for item in fis} == set(FEATURE_COLUMNS)
    gains = [item["gain"] for item in fis]
    splits = [item["split"] for item in fis]
    assert gains == sorted(gains, reverse=True)
    assert sum(gains) > 0.0
    assert sum(splits) > 0.0

    # Expected PNG figures generated
    expected_figs = {
        "class_distribution.png",
        "continuous_distributions.png",
        "binary_fraud_rates.png",
        "confusion_matrix_fold5.png",
        "confusion_matrix_oof.png",
        "roc_pr_curves.png",
        "threshold_sensitivity.png",
        "feature_importance.png",
        "shap_summary.png",
    }
    for fname in expected_figs:
        fpath = figures_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0

    # P3 SHAP assertions (summary + individual TP/FP/FN decomposition)
    shap_info = summary["shap"]
    assert shap_info["sample_size"] > 0
    assert len(shap_info["global_mean_abs_shap"]) == len(FEATURE_COLUMNS)
    assert "individual_cases" in shap_info
    assert set(shap_info["individual_cases"].keys()) == {
        "true_positive",
        "false_positive",
        "false_negative",
    }

    # P3 joblib save/load/predict roundtrip via src/predict.py
    assert artifact_path.exists()
    loaded = load_model(artifact_path)
    sample_records = df[FEATURE_COLUMNS].head(5).to_dict(orient="records")
    preds_df = predict_transactions(sample_records, model=loaded, threshold=0.5)
    assert list(preds_df.columns) == FEATURE_COLUMNS + ["fraud_probability", "fraud_prediction"]
    assert len(preds_df) == 5
    assert ((preds_df["fraud_probability"] >= 0.0) & (preds_df["fraud_probability"] <= 1.0)).all()
    assert set(preds_df["fraud_prediction"].unique()).issubset({0, 1})

    # Single dict input + path-based model loading + threshold sensitivity in predict_transactions
    single_pred = predict_transactions(sample_records[0], model_path=artifact_path, threshold=0.1)
    assert len(single_pred) == 1
    high_thr = predict_transactions(sample_records, model_path=artifact_path, threshold=0.99)
    low_thr = predict_transactions(sample_records, model_path=artifact_path, threshold=0.01)
    assert (low_thr["fraud_prediction"] >= high_thr["fraud_prediction"]).all()


def test_compute_shap_explanations_handles_tp_fp_fn_cases(tmp_path: Path) -> None:
    df = _make_synthetic_fraud_df()
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)
    artifact_path = tmp_path / "model.joblib"
    run_full_pipeline(
        data_path=csv_path,
        output_json_path=tmp_path / "metrics.json",
        figures_dir=tmp_path / "figs",
        artifact_path=artifact_path,
        n_splits=5,
        random_state=42,
    )
    model = load_model(artifact_path)
    X_sample = df[FEATURE_COLUMNS].head(20)
    y_proba = model.predict_proba(X_sample)[:, 1]
    # Construct deterministic y_test and y_pred containing TP, FP, FN simultaneously
    y_test = np.array([1, 0, 1] + [0] * 17, dtype=int)
    y_pred = np.array([1, 1, 0] + [0] * 17, dtype=int)

    shap_out = compute_shap_explanations(
        pipeline=model,
        X_test=X_sample,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        figures_dir=tmp_path / "shap_figs",
    )
    assert (tmp_path / "shap_figs" / "shap_summary.png").exists()
    for key in ("true_positive", "false_positive", "false_negative"):
        case = shap_out["individual_cases"][key]
        assert case is not None
        assert set(case["shap_values"].keys()) == set(FEATURE_COLUMNS)
        assert set(case["raw_features"].keys()) == set(FEATURE_COLUMNS)


def test_predict_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
    with pytest.raises(ValueError):
        predict_transactions({"distance_from_home": 1.0}, model=object(), threshold=1.5)
    with pytest.raises(ValueError):
        predict_transactions({"distance_from_home": 1.0}, model=object(), threshold=0.5)


def test_predict_transactions_empty_inputs_and_boundary_validation(tmp_path: Path) -> None:
    # Fit a real StandardScaler pipeline; StandardScaler.transform crashes on 0 rows if not guarded.
    df = _make_synthetic_fraud_df(n_normal=10, n_fraud=5)
    scaler_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", DummyClassifier(strategy="prior")),
        ]
    )
    scaler_pipeline.fit(df[FEATURE_COLUMNS], df[TARGET_COLUMN])

    expected_cols = [*FEATURE_COLUMNS, "fraud_probability", "fraud_prediction"]

    # Empty DataFrame with full schema
    empty_df_pred = predict_transactions(pd.DataFrame(columns=FEATURE_COLUMNS), model=scaler_pipeline)
    assert list(empty_df_pred.columns) == expected_cols
    assert len(empty_df_pred) == 0
    assert pd.api.types.is_float_dtype(empty_df_pred["fraud_probability"])
    assert pd.api.types.is_integer_dtype(empty_df_pred["fraud_prediction"])

    # Empty list input
    empty_list_pred = predict_transactions([], model=scaler_pipeline)
    assert list(empty_list_pred.columns) == expected_cols
    assert len(empty_list_pred) == 0
    assert pd.api.types.is_float_dtype(empty_list_pred["fraud_probability"])
    assert pd.api.types.is_integer_dtype(empty_list_pred["fraud_prediction"])

    # CLI roundtrip with persisted joblib model and empty JSON list
    model_path = tmp_path / "scaler_dummy.joblib"
    joblib.dump(scaler_pipeline, model_path)
    empty_json_path = tmp_path / "empty_list.json"
    empty_json_path.write_text("[]", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.predict",
            "--model",
            str(model_path),
            "--input-json",
            str(empty_json_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert json.loads(proc.stdout) == []

    # Validation still runs on empty inputs: invalid threshold bounds & missing model_path
    for bad_threshold in (-0.1, 1.5):
        with pytest.raises(ValueError):
            predict_transactions(pd.DataFrame(columns=FEATURE_COLUMNS), model=scaler_pipeline, threshold=bad_threshold)
        with pytest.raises(ValueError):
            predict_transactions([], model=scaler_pipeline, threshold=bad_threshold)

    missing_model = tmp_path / "missing_model.joblib"
    with pytest.raises(FileNotFoundError):
        predict_transactions(pd.DataFrame(columns=FEATURE_COLUMNS), model_path=missing_model)
    with pytest.raises(FileNotFoundError):
        predict_transactions([], model_path=missing_model)

    # Empty DataFrame without columns or with missing required columns still raises ValueError
    with pytest.raises(ValueError):
        predict_transactions(pd.DataFrame(), model=scaler_pipeline)
    with pytest.raises(ValueError):
        predict_transactions(pd.DataFrame(columns=FEATURE_COLUMNS[:-1]), model=scaler_pipeline)


# ---------------------------------------------------------------------------
# 2. Real Historical Baseline Invariants & Cross-Artifact Parity
# ---------------------------------------------------------------------------


def test_historical_metrics_summary_invariants() -> None:
    metrics_path = REPO_ROOT / "reports" / "metrics_summary.json"
    docs_metrics_path = REPO_ROOT / "docs" / "assets" / "metrics_summary.json"
    assert metrics_path.exists()
    assert docs_metrics_path.exists()

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    docs_data = json.loads(docs_metrics_path.read_text(encoding="utf-8"))
    assert data == docs_data

    assert data["source_status"] in {"historical_baseline_pending_local_csv", "local_execution"}
    assert data["dataset"]["n_rows"] == 1_000_000
    assert data["dataset"]["n_normal"] == 912_597
    assert data["dataset"]["n_fraud"] == 87_403
    assert data["dataset"]["n_normal"] + data["dataset"]["n_fraud"] == data["dataset"]["n_rows"]
    assert data["dataset"]["fraud_pct"] == pytest.approx(8.7403)
    if data["source_status"] == "local_execution":
        assert isinstance(data["feature_importances"], list)
        assert len(data["feature_importances"]) == 7
        assert data["pending_local_execution"] == []
    else:
        assert data["feature_importances"] is None

    assert data["cv_metrics"]["recall"]["mean"] == pytest.approx(0.9994, abs=1e-4)
    assert data["cv_metrics"]["recall"]["std"] == pytest.approx(0.0004, abs=1e-4)
    assert data["cv_metrics"]["precision"]["mean"] == pytest.approx(0.9789, abs=1e-4)
    assert data["cv_metrics"]["precision"]["std"] == pytest.approx(0.0033, abs=1e-4)
    assert data["cv_metrics"]["roc_auc"]["mean"] == pytest.approx(1.0, abs=1e-4)
    assert data["cv_metrics"]["roc_auc"]["std"] == pytest.approx(0.0, abs=1e-4)

    cm5 = data["fold_5_confusion_matrix"]
    assert cm5 == {"tn": 182125, "fp": 394, "fn": 10, "tp": 17471}
    tn, fp, fn, tp = cm5["tn"], cm5["fp"], cm5["fn"], cm5["tp"]
    assert tn + fp == 182_519
    assert fn + tp == 17_481
    assert tn + fp + fn + tp == 200_000

    fold5 = data["folds"][4]
    assert fold5["confusion_matrix"] == cm5
    assert round(tp / (tp + fn), 4) == round(fold5["recall"], 4)
    assert round(tp / (tp + fp), 4) == round(fold5["precision"], 4)


def test_cross_artifact_parity_and_no_fake_numbers() -> None:
    metrics = json.loads((REPO_ROOT / "reports" / "metrics_summary.json").read_text(encoding="utf-8"))
    cm5 = metrics["fold_5_confusion_matrix"]

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    resumo_text = _visible_text(REPO_ROOT / "Resumo.html")
    docs_text = _visible_text(REPO_ROOT / "docs" / "index.html")

    # Verify exact parity of historical numbers across README, Resumo.html, and docs/index.html
    for text in (readme_text, resumo_text, docs_text):
        assert "1.000.000" in text
        assert "912.597" in text
        assert "87.403" in text
        assert "8,74%" in text
        assert "0.0004" in text
        assert "0.0033" in text
        assert "1.0000" in text
        assert "182.125" in text
        assert str(cm5["fp"]) in text
        assert str(cm5["fn"]) in text
        assert "17.471" in text
        assert "182.519" in text
        assert "17.481" in text

    assert "0.9994" in readme_text
    assert "0.9789" in readme_text
    for html_text in (resumo_text, docs_text):
        assert "99.94%" in html_text
        assert "97.89%" in html_text

    # Verify zero fake/impossible values anywhere across JSON, README, and both HTML files
    forbidden_literals = ["[1850, 1600", "1850, 1600"]
    forbidden_numbers = ["182522", "182.522", "17087", "17.087", "384"]
    raw_files = [
        (REPO_ROOT / "reports" / "metrics_summary.json").read_text(encoding="utf-8"),
        readme_text,
        (REPO_ROOT / "Resumo.html").read_text(encoding="utf-8"),
        (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8"),
    ]
    for content in raw_files:
        for bad in forbidden_literals:
            assert bad not in content, f"Forbidden fake/legacy snippet {bad!r} found"
        for bad in forbidden_numbers:
            assert not re.search(rf"(?<![\d.]){re.escape(bad)}(?!\d)", content), (
                f"Forbidden fake/legacy number {bad!r} found"
            )


# ---------------------------------------------------------------------------
# 3. HTML/JS & GitHub Pages Hygiene (Resumo.html & docs/index.html)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "html_rel_path",
    ["Resumo.html", "docs/index.html"],
)
def test_html_and_js_hygiene(html_rel_path: str, tmp_path: Path) -> None:
    html_path = REPO_ROOT / html_rel_path
    assert html_path.exists()
    raw_html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_html, "html.parser")

    # Zero markdown '**' or literal backticks in visible text
    visible = _visible_text(html_path)
    assert "**" not in visible
    assert "`" not in visible

    # Semantic aligned confusion matrix (table with 4 cells and no broken grid-cols-3)
    cm_cells = {
        cell.get("data-cm-cell"): cell.get_text(strip=True)
        for cell in soup.find_all(attrs={"data-cm-cell": True})
    }
    assert cm_cells == {
        "tn": "182.125",
        "fp": "394",
        "fn": "10",
        "tp": "17.471",
    }
    cm_table = soup.find("table", attrs={"aria-label": True})
    assert cm_table is not None
    assert not any("grid-cols-3" in (p.get("class") or []) for p in cm_table.parents)

    # No white grid on white background and no dead brilliantBluesReversed constant
    assert "rgba(255, 255, 255" not in raw_html
    assert "brilliantBluesReversed" not in raw_html

    # Validate inline JS syntax via node --check
    scripts = _inline_scripts(html_path)
    assert scripts, f"Expected inline <script> in {html_rel_path}"
    for idx, js_code in enumerate(scripts):
        js_file = tmp_path / f"{html_path.stem}_{idx}.js"
        js_file.write_text(js_code, encoding="utf-8")
        proc = subprocess.run(
            ["node", "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed for {html_rel_path}: {proc.stderr}"


def test_github_pages_docs_relative_paths_and_assets() -> None:
    docs_dir = REPO_ROOT / "docs"
    index_html = docs_dir / "index.html"
    raw_html = index_html.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_html, "html.parser")

    assert "../" not in raw_html

    for tag in soup.find_all(["a", "link", "script", "img"]):
        ref = tag.get("href") or tag.get("src")
        if not ref or ref.startswith(("http://", "https://", "#", "mailto:")):
            continue
        assert not ref.startswith("../")
        resolved = (docs_dir / ref).resolve()
        assert resolved.is_relative_to(docs_dir.resolve())
        assert resolved.exists(), f"Missing local asset referenced by docs/index.html: {ref}"

    for match in re.findall(r"fetch\(['\"]([^'\"]+)['\"]\)", raw_html):
        assert not match.startswith("../")
        assert match.startswith("./assets/")
        resolved = (docs_dir / match).resolve()
        assert resolved.is_relative_to(docs_dir.resolve())
        assert resolved.exists(), f"Missing fetch target in docs/: {match}"


# ---------------------------------------------------------------------------
# 4. Repo Hygiene & Safe Notebook Execution
# ---------------------------------------------------------------------------


def test_repo_hygiene() -> None:
    top_entries = set(os.listdir(REPO_ROOT))
    assert "README.md" in top_entries
    assert "Readme.md" not in top_entries
    assert "requirements.txt" in top_entries
    assert ".gitignore" in top_entries
    assert "LICENSE" in top_entries
    assert (REPO_ROOT / "docs" / "index.html").is_file()

    gitignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "card_transdata.csv" in gitignore_lines
    assert "*.csv" in gitignore_lines
    assert ".venv/" in gitignore_lines

    ipynb_txts = list(REPO_ROOT.rglob("*.ipynb.txt"))
    assert ipynb_txts == []


def test_notebook_safe_execution_in_tmp_dir(tmp_path: Path) -> None:
    notebook_path = REPO_ROOT / "classificador_transacoes.ipynb"
    metrics_path = REPO_ROOT / "reports" / "metrics_summary.json"
    nb_hash_before = _sha256(notebook_path)
    metrics_hash_before = _sha256(metrics_path)

    df = _make_synthetic_fraud_df()
    synth_csv = tmp_path / "synthetic_card_transdata.csv"
    df.to_csv(synth_csv, index=False)

    out_dir = tmp_path / "nb_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["FRAUD_DATA_PATH"] = str(synth_csv)
    env["FRAUD_OUTPUT_ROOT"] = str(out_dir)
    env["MPLBACKEND"] = "Agg"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(notebook_path),
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"nbconvert failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    executed_nb_path = out_dir / "classificador_transacoes.ipynb"
    assert executed_nb_path.exists()
    executed_nb: dict[str, Any] = json.loads(executed_nb_path.read_text(encoding="utf-8"))
    for cell in executed_nb["cells"]:
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", f"Notebook cell raised error: {output}"

    assert (out_dir / "reports" / "metrics_summary.json").exists()
    assert (out_dir / "reports" / "figures" / "shap_summary.png").exists()
    assert (out_dir / "artifacts" / "fraud_pipeline.joblib").exists()

    # Committed files must remain completely untouched
    assert _sha256(notebook_path) == nb_hash_before
    assert _sha256(metrics_path) == metrics_hash_before
