"""Unit and integration tests for dataset loading and validation utilities."""

import tempfile
import unittest
from pathlib import Path

from src.config import (
    CREDIT_DEFAULT_TARGET,
    FRAUD_TARGET,
    RAW_CREDIT_DEFAULT_PATH,
    RAW_FRAUD_PATH,
)
from src.data.data_loader import (
    load_credit_default_data,
    load_csv_or_excel,
    load_fraud_data,
    validate_credit_default_data,
    validate_fraud_data,
)


class TestDataLoader(unittest.TestCase):
    """Tests for CSV/Excel loading and schema/quality validation."""

    def test_load_csv_or_excel_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_csv_or_excel(Path("non_existent_dataset_file.csv"))

    def test_load_csv_or_excel_unsupported_extension_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dummy = Path(tmp_dir) / "sample.parquet"
            dummy.write_text("dummy", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported dataset file format"):
                load_csv_or_excel(dummy)

    def test_credit_default_load_and_validate(self) -> None:
        self.assertTrue(
            RAW_CREDIT_DEFAULT_PATH.exists(), "UCI Credit Default .xls file missing"
        )
        df = load_credit_default_data()
        self.assertEqual(df.shape, (30000, 25))
        self.assertIn(CREDIT_DEFAULT_TARGET, df.columns)

        report = validate_credit_default_data(df)
        self.assertTrue(report.is_valid_schema)
        self.assertEqual(report.missing_values_total, 0)
        self.assertEqual(report.infinite_values_total, 0)
        self.assertEqual(report.duplicate_ids, 0)
        self.assertEqual(report.target_distribution_counts, {0: 23364, 1: 6636})

    def test_fraud_load_and_validate(self) -> None:
        self.assertTrue(RAW_FRAUD_PATH.exists(), "Kaggle Fraud .csv file missing")
        df = load_fraud_data()
        self.assertEqual(df.shape, (284807, 31))
        self.assertIn(FRAUD_TARGET, df.columns)

        report = validate_fraud_data(df)
        self.assertTrue(report.is_valid_schema)
        self.assertEqual(report.missing_values_total, 0)
        self.assertEqual(report.infinite_values_total, 0)
        self.assertEqual(report.duplicate_rows_exact, 1081)
        self.assertEqual(report.target_distribution_counts, {0: 284315, 1: 492})


if __name__ == "__main__":
    unittest.main()
