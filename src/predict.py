"""Reusable inference helper (P3) for the persisted fraud detection pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.fraud_pipeline import FEATURE_COLUMNS

DEFAULT_MODEL_PATH = Path("artifacts/fraud_pipeline.joblib")


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the persisted scikit-learn Pipeline from disk."""
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Artefato do modelo não encontrado em '{resolved}'. "
            "Execute 'python -m src.fraud_pipeline' com o dataset local para treinar e exportar o modelo."
        )
    return joblib.load(resolved)


def predict_transactions(
    transactions: pd.DataFrame | list[dict[str, Any]] | tuple[dict[str, Any], ...] | dict[str, Any],
    model: Any = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Score one or more transactions and return features, probabilities, and binary alerts."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold deve estar entre 0 e 1, recebido: {threshold}")

    if isinstance(transactions, dict):
        df = pd.DataFrame([transactions])
    elif isinstance(transactions, (list, tuple)):
        if len(transactions) == 0:
            df = pd.DataFrame(columns=FEATURE_COLUMNS)
        else:
            df = pd.DataFrame(transactions)
    else:
        df = transactions.copy()

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes para inferência: {missing}")

    loaded_model = model if model is not None else load_model(model_path)
    X = df[FEATURE_COLUMNS]
    if len(X) == 0:
        output = X.copy()
        output["fraud_probability"] = pd.Series(dtype=float, index=output.index)
        output["fraud_prediction"] = pd.Series(dtype=int, index=output.index)
        return output

    probas = loaded_model.predict_proba(X)[:, 1]
    preds = (probas >= threshold).astype(int)

    output = X.copy()
    output["fraud_probability"] = probas
    output["fraud_prediction"] = preds
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferência de fraude com pipeline salvo.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Caminho para o arquivo .joblib")
    parser.add_argument("--input-json", required=True, help="JSON inline ou arquivo .json com lista/objeto de transações")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold de decisão (padrão 0.5)")
    args = parser.parse_args()

    input_path = Path(args.input_json)
    payload = json.loads(input_path.read_text(encoding="utf-8")) if input_path.exists() else json.loads(args.input_json)

    preds = predict_transactions(payload, model_path=args.model, threshold=args.threshold)
    print(preds.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
