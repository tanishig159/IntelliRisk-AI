"""
Local Explainable AI (SHAP) utilities for IntelliRisk AI Phase 3.

Supports global feature importance, summary distributions, and local
per-prediction explanations using serialized Joblib pipelines and
`shap.TreeExplainer` — completely offline with zero external APIs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


@dataclass
class ShapExplainerBundle:
    """Container holding a loaded inference pipeline and its SHAP explainer."""

    task_name: str
    model_name: str
    pipeline: Pipeline
    preprocessor: Any
    classifier: Any
    explainer: Any
    feature_names: list[str]
    base_value: float
    threshold: float


def _extract_positive_class_shap(
    shap_values: Any, expected_value: Any
) -> tuple[np.ndarray, float]:
    """
    Normalize SHAP outputs across versions/models to:
    - 2D array of shape (n_samples, n_features) for the positive class (class 1)
    - scalar float base value (expected value) for class 1
    """
    if isinstance(shap_values, list):
        pos_sv = np.asarray(shap_values[-1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            pos_sv = arr[:, :, -1]
        elif arr.ndim == 2:
            pos_sv = arr
        elif arr.ndim == 1:
            pos_sv = arr.reshape(1, -1)
        else:
            raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        exp_arr = np.asarray(expected_value, dtype=float).ravel()
        base_val = float(exp_arr[-1])
    else:
        base_val = float(expected_value)

    return pos_sv, base_val


def _resolve_feature_names(
    pipeline: Pipeline, metadata: dict[str, Any] | None = None
) -> list[str]:
    """Resolve transformed feature names matching the model's exact input matrix."""
    if metadata and metadata.get("feature_names_processed"):
        return [str(f) for f in metadata["feature_names_processed"]]

    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is not None and "column_transformer" in getattr(
        preprocessor, "named_steps", {}
    ):
        return [
            str(f)
            for f in preprocessor.named_steps["column_transformer"]
            .get_feature_names_out()
            .tolist()
        ]
    raise ValueError("Unable to determine transformed feature names for SHAP.")


def build_shap_bundle(
    model_path: str | Path,
    metadata_path: str | Path | None = None,
    task_name: str = "model",
) -> ShapExplainerBundle:
    """
    Load a serialized Joblib pipeline and construct a TreeExplainer bundle.
    """
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model artifact not found: '{model_file}'")

    pipeline: Pipeline = joblib.load(model_file)
    metadata: dict[str, Any] = {}
    if metadata_path is not None:
        meta_file = Path(metadata_path)
        if meta_file.exists():
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = _resolve_feature_names(pipeline, metadata)
    threshold = float(metadata.get("threshold", 0.5))
    model_name = str(metadata.get("selected_model", type(classifier).__name__))

    explainer = shap.TreeExplainer(classifier)
    _, base_val = _extract_positive_class_shap(
        np.zeros((1, len(feature_names))), explainer.expected_value
    )

    return ShapExplainerBundle(
        task_name=task_name,
        model_name=model_name,
        pipeline=pipeline,
        preprocessor=preprocessor,
        classifier=classifier,
        explainer=explainer,
        feature_names=feature_names,
        base_value=base_val,
        threshold=threshold,
    )


def compute_global_shap(
    bundle: ShapExplainerBundle,
    X_raw_sample: pd.DataFrame,
) -> dict[str, Any]:
    """
    Compute global SHAP values and feature importance over a sample DataFrame.
    """
    if X_raw_sample.empty:
        raise ValueError("Cannot compute SHAP on an empty sample.")

    X_transformed_arr = bundle.preprocessor.transform(X_raw_sample)
    X_transformed_df = pd.DataFrame(
        X_transformed_arr,
        columns=bundle.feature_names,
        index=X_raw_sample.index,
    )

    raw_sv = bundle.explainer.shap_values(X_transformed_arr)
    sv_matrix, base_val = _extract_positive_class_shap(
        raw_sv, bundle.explainer.expected_value
    )

    mean_abs = np.mean(np.abs(sv_matrix), axis=0)
    mean_signed = np.mean(sv_matrix, axis=0)

    importance_df = (
        pd.DataFrame(
            {
                "Feature": bundle.feature_names,
                "Mean |SHAP|": mean_abs,
                "Mean Signed SHAP": mean_signed,
            }
        )
        .sort_values("Mean |SHAP|", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["Direction"] = np.where(
        importance_df["Mean Signed SHAP"] >= 0,
        "Positive Avg Impact",
        "Negative Avg Impact",
    )

    probs = bundle.pipeline.predict_proba(X_raw_sample)[:, 1]

    return {
        "importance_df": importance_df,
        "shap_values": sv_matrix,
        "X_transformed": X_transformed_df,
        "probabilities": probs,
        "base_value": base_val,
    }


def explain_single_prediction(
    bundle: ShapExplainerBundle,
    X_raw_row: pd.DataFrame,
    top_n: int = 10,
) -> dict[str, Any]:
    """
    Generate a local SHAP explanation for a single raw input row (1-row DataFrame).
    """
    if len(X_raw_row) != 1:
        raise ValueError(
            f"explain_single_prediction expects exactly 1 row, got {len(X_raw_row)}."
        )

    probability = float(bundle.pipeline.predict_proba(X_raw_row)[:, 1][0])
    X_transformed_arr = bundle.preprocessor.transform(X_raw_row)

    raw_sv = bundle.explainer.shap_values(X_transformed_arr)
    sv_matrix, base_val = _extract_positive_class_shap(
        raw_sv, bundle.explainer.expected_value
    )
    row_sv = sv_matrix[0]
    row_vals = np.asarray(X_transformed_arr[0], dtype=float)

    contrib_df = (
        pd.DataFrame(
            {
                "Feature": bundle.feature_names,
                "Transformed Value": row_vals,
                "SHAP Contribution": row_sv,
                "Abs Contribution": np.abs(row_sv),
            }
        )
        .sort_values("Abs Contribution", ascending=False)
        .reset_index(drop=True)
    )
    contrib_df["Impact"] = np.where(
        contrib_df["SHAP Contribution"] >= 0,
        "Increases Risk (+)",
        "Decreases Risk (-)",
    )

    top_pos = contrib_df[contrib_df["SHAP Contribution"] > 0].head(3)
    top_neg = contrib_df[contrib_df["SHAP Contribution"] < 0].head(3)

    pos_str = (
        ", ".join(
            f"{r['Feature']} ({r['SHAP Contribution']:+.3f})"
            for _, r in top_pos.iterrows()
        )
        if not top_pos.empty
        else "none"
    )
    neg_str = (
        ", ".join(
            f"{r['Feature']} ({r['SHAP Contribution']:+.3f})"
            for _, r in top_neg.iterrows()
        )
        if not top_neg.empty
        else "none"
    )

    summary_text = (
        f"Model predicted probability {probability:.2%} (threshold {bundle.threshold:.2%}). "
        f"Top risk-increasing drivers: {pos_str}. "
        f"Top risk-reducing drivers: {neg_str}."
    )

    return {
        "probability": probability,
        "predicted_label": int(probability >= bundle.threshold),
        "threshold": bundle.threshold,
        "base_value": base_val,
        "shap_sum": float(np.sum(row_sv)),
        "contributions_df": contrib_df,
        "top_contributions_df": contrib_df.head(top_n).copy(),
        "summary_text": summary_text,
    }
