"""Unit tests for Phase 1 preprocessing preparation (leakage-free splits)."""

import unittest

import numpy as np
import pandas as pd

from src.config import CREDIT_DEFAULT_TARGET, FRAUD_TARGET
from src.preprocessing.credit_preprocessing import (
    CreditDefaultPreprocessorConfig,
    prepare_credit_default_data,
)
from src.preprocessing.fraud_preprocessing import (
    FraudPreprocessorConfig,
    analyze_class_imbalance,
    prepare_fraud_data,
)


def _make_synthetic_credit_df(n_rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {
        "ID": np.arange(1, n_rows + 1),
        "LIMIT_BAL": rng.integers(10000, 500000, size=n_rows),
        "SEX": rng.choice([1, 2], size=n_rows),
        "EDUCATION": rng.choice([0, 1, 2, 3, 4, 5, 6], size=n_rows),
        "MARRIAGE": rng.choice([0, 1, 2, 3], size=n_rows),
        "AGE": rng.integers(21, 70, size=n_rows),
        "PAY_0": rng.integers(-2, 4, size=n_rows),
        "PAY_2": rng.integers(-2, 4, size=n_rows),
        "PAY_3": rng.integers(-2, 4, size=n_rows),
        "PAY_4": rng.integers(-2, 4, size=n_rows),
        "PAY_5": rng.integers(-2, 4, size=n_rows),
        "PAY_6": rng.integers(-2, 4, size=n_rows),
    }
    for i in range(1, 7):
        data[f"BILL_AMT{i}"] = rng.integers(-1000, 100000, size=n_rows)
        data[f"PAY_AMT{i}"] = rng.integers(0, 20000, size=n_rows)
    data[CREDIT_DEFAULT_TARGET] = rng.choice([0, 1], size=n_rows, p=[0.78, 0.22])
    return pd.DataFrame(data)


def _make_synthetic_fraud_df(n_rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {"Time": np.linspace(0, 172792, n_rows)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0, 1, size=n_rows)
    data["Amount"] = rng.exponential(scale=80.0, size=n_rows)
    targets = np.zeros(n_rows, dtype=int)
    targets[:10] = 1
    rng.shuffle(targets)
    data[FRAUD_TARGET] = targets
    return pd.DataFrame(data)


class TestPreprocessingPreparation(unittest.TestCase):
    """Tests for independent credit default and fraud preprocessing preparation."""

    def test_prepare_credit_default_data_stratified_and_no_id_leakage(self) -> None:
        df = _make_synthetic_credit_df(100)
        cfg = CreditDefaultPreprocessorConfig(test_size=0.2, random_state=42)
        prepared = prepare_credit_default_data(df, config=cfg)

        self.assertNotIn("ID", prepared.X_train.columns)
        self.assertNotIn("ID", prepared.X_test.columns)
        self.assertEqual(prepared.X_train_processed.shape[0], 80)
        self.assertEqual(prepared.X_test_processed.shape[0], 20)
        self.assertEqual(
            prepared.X_train_processed.shape[1], len(prepared.feature_names)
        )
        self.assertFalse(np.isnan(prepared.X_train_processed).any())
        self.assertFalse(np.isnan(prepared.X_test_processed).any())

        edu_cols = [c for c in prepared.feature_names if c.startswith("EDUCATION_")]
        self.assertNotIn("EDUCATION_0", edu_cols)
        self.assertNotIn("EDUCATION_5", edu_cols)
        self.assertNotIn("EDUCATION_6", edu_cols)

    def test_prepare_fraud_data_stratified_and_imbalance_report(self) -> None:
        df = _make_synthetic_fraud_df(200)
        cfg = FraudPreprocessorConfig(test_size=0.2, random_state=42)
        prepared = prepare_fraud_data(df, config=cfg)

        self.assertEqual(prepared.X_train.shape[0], 160)
        self.assertEqual(prepared.X_test.shape[0], 40)
        self.assertEqual(int(prepared.y_train.sum()), 8)
        self.assertEqual(int(prepared.y_test.sum()), 2)
        self.assertEqual(
            prepared.X_train_processed.shape[1], len(prepared.feature_names)
        )
        self.assertIn("HOUR_OF_DAY", prepared.feature_names)
        self.assertIn("LOG_AMOUNT", prepared.feature_names)
        self.assertEqual(prepared.train_imbalance_report["fraud_count"], 8)
        self.assertEqual(prepared.test_imbalance_report["fraud_count"], 2)

    def test_analyze_class_imbalance_handles_zero_fraud(self) -> None:
        report = analyze_class_imbalance(pd.Series([0, 0, 0, 0]))
        self.assertEqual(report["fraud_count"], 0)
        self.assertIsNone(report["recommended_scale_pos_weight"])

    def test_credit_scaler_fits_only_on_train_split(self) -> None:
        df = _make_synthetic_credit_df(120)
        prepared = prepare_credit_default_data(df)
        self.assertTrue(set(prepared.X_train.index).isdisjoint(prepared.X_test.index))
        col_tf = prepared.preprocessor.named_steps["column_transformer"]
        eng = prepared.preprocessor.named_steps["feature_engineering"]
        train_eng = eng.transform(prepared.X_train)
        scaler = col_tf.named_transformers_["numeric"].named_steps["scaler"]
        num_cols = col_tf.transformers_[0][2]
        self.assertAlmostEqual(
            float(scaler.mean_[0]), float(train_eng[num_cols[0]].mean()), places=6
        )

    def test_fraud_robust_scaler_fits_only_on_train_split(self) -> None:
        df = _make_synthetic_fraud_df(200)
        prepared = prepare_fraud_data(df)
        self.assertTrue(set(prepared.X_train.index).isdisjoint(prepared.X_test.index))
        col_tf = prepared.preprocessor.named_steps["column_transformer"]
        eng = prepared.preprocessor.named_steps["feature_engineering"]
        train_eng = eng.transform(prepared.X_train)
        scaler = col_tf.named_transformers_["robust_scaled"].named_steps["scaler"]
        rob_cols = col_tf.transformers_[0][2]
        amt_idx = rob_cols.index("Amount")
        self.assertAlmostEqual(
            float(scaler.center_[amt_idx]), float(train_eng["Amount"].median()), places=6
        )


if __name__ == "__main__":
    unittest.main()
