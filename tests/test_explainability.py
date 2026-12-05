"""Unit and integration tests for Phase 3 SHAP explainability."""

import unittest

import numpy as np

from src.config import MODELS_CREDIT_DIR, MODELS_FRAUD_DIR
from src.explainability.shap_explainer import (
    build_shap_bundle,
    compute_global_shap,
    explain_single_prediction,
)
from tests.test_preprocessing import (
    _make_synthetic_credit_df,
    _make_synthetic_fraud_df,
)


class TestShapExplainability(unittest.TestCase):
    """Verify TreeExplainer global and local explanations match model pipelines."""

    def test_credit_default_shap_global_and_local(self) -> None:
        bundle = build_shap_bundle(
            model_path=MODELS_CREDIT_DIR / "lightgbm.joblib",
            metadata_path=MODELS_CREDIT_DIR / "selected_model_metadata.json",
            task_name="credit_default",
        )
        sample_raw = _make_synthetic_credit_df(12).drop(
            columns=["ID", "default payment next month"]
        )
        global_res = compute_global_shap(bundle, sample_raw)
        self.assertEqual(global_res["shap_values"].shape, (12, 38))
        self.assertEqual(len(global_res["importance_df"]), 38)

        local_res = explain_single_prediction(bundle, sample_raw.iloc[[0]], top_n=10)
        direct_prob = float(bundle.pipeline.predict_proba(sample_raw.iloc[[0]])[:, 1][0])
        self.assertAlmostEqual(local_res["probability"], direct_prob, places=8)
        self.assertEqual(len(local_res["contributions_df"]), 38)
        self.assertEqual(len(local_res["top_contributions_df"]), 10)
        self.assertIn("Top risk-increasing drivers", local_res["summary_text"])

    def test_fraud_detection_shap_global_and_local(self) -> None:
        bundle = build_shap_bundle(
            model_path=MODELS_FRAUD_DIR / "lightgbm.joblib",
            metadata_path=MODELS_FRAUD_DIR / "selected_model_metadata.json",
            task_name="fraud_detection",
        )
        sample_raw = _make_synthetic_fraud_df(15).drop(columns=["Class"])
        global_res = compute_global_shap(bundle, sample_raw)
        self.assertEqual(global_res["shap_values"].shape, (15, 32))
        self.assertEqual(len(global_res["importance_df"]), 32)

        local_res = explain_single_prediction(bundle, sample_raw.iloc[[0]], top_n=10)
        direct_prob = float(bundle.pipeline.predict_proba(sample_raw.iloc[[0]])[:, 1][0])
        self.assertAlmostEqual(local_res["probability"], direct_prob, places=8)
        self.assertEqual(len(local_res["contributions_df"]), 32)
        self.assertTrue(np.isfinite(local_res["base_value"]))


if __name__ == "__main__":
    unittest.main()
