"""Unit and artifact verification tests for Phase 2 model training pipelines."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODELS_CREDIT_DIR,
    MODELS_FRAUD_DIR,
    REPORTS_PLOTS_DIR,
    REPORTS_RESULTS_DIR,
)
from src.models.train_credit_default import run_credit_default_training
from src.models.train_fraud_detection import run_fraud_detection_training
from tests.test_preprocessing import (
    _make_synthetic_credit_df,
    _make_synthetic_fraud_df,
)


class TestPhase2ModelPipelines(unittest.TestCase):
    """Verify training, SMOTE fold isolation, serialization, and saved artifacts."""

    def test_synthetic_credit_default_pipeline_end_to_end(self) -> None:
        df = _make_synthetic_credit_df(n_rows=180)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = run_credit_default_training(
                df=df,
                models_dir=tmp_path / "models",
                results_dir=tmp_path / "results",
                plots_dir=tmp_path / "plots",
                cv_splits=2,
                max_search_iter=2,
            )
            self.assertEqual(len(out["comparison_df"]), 5)
            for model_path in out["saved_model_paths"].values():
                self.assertTrue(model_path.exists())
                loaded = joblib.load(model_path)
                sample = df.drop(columns=["ID", "default payment next month"]).iloc[:5]
                probs = loaded.predict_proba(sample)[:, 1]
                self.assertEqual(probs.shape, (5,))
                self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_synthetic_fraud_pipeline_end_to_end_and_test_distribution(self) -> None:
        df = _make_synthetic_fraud_df(n_rows=300)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = run_fraud_detection_training(
                df=df,
                models_dir=tmp_path / "models",
                results_dir=tmp_path / "results",
                plots_dir=tmp_path / "plots",
                cv_splits=2,
                max_search_iter=2,
                smote_sampling_strategy=0.2,
            )
            self.assertEqual(len(out["comparison_df"]), 5)
            self.assertEqual(len(out["experiments_df"]), 10)
            # Untouched test set has 20% of 300 = 60 rows (no SMOTE applied to test!)
            row0 = out["comparison_df"].iloc[0]
            total_test = int(row0["TN"] + row0["FP"] + row0["FN"] + row0["TP"])
            self.assertEqual(total_test, 60)

            for model_path in out["saved_model_paths"].values():
                self.assertTrue(model_path.exists())
                loaded = joblib.load(model_path)
                sample = df.drop(columns=["Class"]).iloc[:5]
                probs = loaded.predict_proba(sample)[:, 1]
                self.assertEqual(probs.shape, (5,))
                self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_saved_production_artifacts_and_reports_load_and_predict(self) -> None:
        expected_slugs = [
            "logistic_regression.joblib",
            "decision_tree.joblib",
            "random_forest.joblib",
            "xgboost.joblib",
            "lightgbm.joblib",
        ]
        # Verify serialized Credit Default artifacts
        if (MODELS_CREDIT_DIR / "selected_model_metadata.json").exists():
            sample_credit = _make_synthetic_credit_df(10).drop(
                columns=["ID", "default payment next month"]
            )
            for fname in expected_slugs:
                path = MODELS_CREDIT_DIR / fname
                self.assertTrue(path.exists(), f"Missing {path}")
                pipe = joblib.load(path)
                probs = pipe.predict_proba(sample_credit)[:, 1]
                self.assertEqual(probs.shape, (10,))

            self.assertTrue(
                (REPORTS_RESULTS_DIR / "credit_default_model_comparison.csv").exists()
            )
            self.assertTrue(
                (REPORTS_PLOTS_DIR / "credit_default_roc_curves.png").exists()
            )

        # Verify serialized Fraud Detection artifacts
        if (MODELS_FRAUD_DIR / "selected_model_metadata.json").exists():
            sample_fraud = _make_synthetic_fraud_df(10).drop(columns=["Class"])
            for fname in expected_slugs:
                path = MODELS_FRAUD_DIR / fname
                self.assertTrue(path.exists(), f"Missing {path}")
                pipe = joblib.load(path)
                probs = pipe.predict_proba(sample_fraud)[:, 1]
                self.assertEqual(probs.shape, (10,))

            self.assertTrue(
                (REPORTS_RESULTS_DIR / "fraud_detection_model_comparison.csv").exists()
            )
            self.assertTrue(
                (REPORTS_RESULTS_DIR / "fraud_detection_imbalance_experiments.csv").exists()
            )
            self.assertTrue(
                (REPORTS_PLOTS_DIR / "fraud_detection_pr_curves.png").exists()
            )


if __name__ == "__main__":
    unittest.main()
