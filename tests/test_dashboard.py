"""Unit and AppTest integration tests for the IntelliRisk AI Streamlit dashboard."""

import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import app as intellirisk_app
from dashboard.components import (
    classify_credit_risk,
    load_selected_artifact,
)
from dashboard.credit_risk import _default_form_values, _validate_credit_inputs
from dashboard.fraud_detection import validate_and_prepare_fraud_csv
from tests.test_preprocessing import (
    _make_synthetic_credit_df,
    _make_synthetic_fraud_df,
)


class TestDashboardComponentsAndRendering(unittest.TestCase):
    """Verify dashboard imports, input validation, CSV checks, and page rendering."""

    def test_dashboard_modules_import_and_no_external_llm_apis(self) -> None:
        self.assertEqual(len(intellirisk_app.PAGES), 5)
        project_root = Path(__file__).resolve().parent.parent
        forbidden_tokens = ("openai", "anthropic", "google.generativeai", "genai.")
        for folder in ("src", "dashboard"):
            for py_file in (project_root / folder).rglob("*.py"):
                content = py_file.read_text(encoding="utf-8").lower()
                for token in forbidden_tokens:
                    self.assertNotIn(token, content, f"Forbidden token {token} in {py_file}")

    def test_credit_input_validation_and_prediction_consistency(self) -> None:
        valid_row = _default_form_values()
        self.assertEqual(_validate_credit_inputs(valid_row), [])

        bad_row = dict(valid_row, LIMIT_BAL=0, AGE=15, PAY_AMT1=-100)
        errors = _validate_credit_inputs(bad_row)
        self.assertEqual(len(errors), 3)

        art = load_selected_artifact("credit_default")
        thr = float(art["metadata"]["threshold"])
        self.assertEqual(classify_credit_risk(0.10, thr), "Low")
        self.assertEqual(classify_credit_risk(0.35, thr), "Medium")
        self.assertEqual(classify_credit_risk(0.65, thr), "High")

        df_sample = _make_synthetic_credit_df(3).drop(
            columns=["ID", "default payment next month"]
        )
        probs = art["pipeline"].predict_proba(df_sample)[:, 1]
        self.assertEqual(probs.shape, (3,))

    def test_fraud_csv_validation_handles_valid_with_or_without_class_and_invalid(self) -> None:
        art = load_selected_artifact("fraud_detection")
        req_cols = list(art["metadata"]["feature_names_raw"])

        # 1. Valid CSV without Class
        df_no_class = _make_synthetic_fraud_df(5).drop(columns=["Class"])
        X_ok, errs, ignored = validate_and_prepare_fraud_csv(df_no_class, req_cols)
        self.assertIsNotNone(X_ok)
        self.assertEqual(errs, [])
        self.assertFalse(ignored)
        probs = art["pipeline"].predict_proba(X_ok)[:, 1]
        self.assertEqual(probs.shape, (5,))

        # 2. Valid CSV WITH Class (must be ignored, not passed to model)
        df_with_class = _make_synthetic_fraud_df(5)
        X_ok2, errs2, ignored2 = validate_and_prepare_fraud_csv(df_with_class, req_cols)
        self.assertIsNotNone(X_ok2)
        self.assertEqual(errs2, [])
        self.assertTrue(ignored2)
        self.assertNotIn("Class", X_ok2.columns)

        # 3. Missing column
        X_bad, errs_bad, _ = validate_and_prepare_fraud_csv(
            df_no_class.drop(columns=["V14"]), req_cols
        )
        self.assertIsNone(X_bad)
        self.assertTrue(len(errs_bad) > 0)

        # 4. Empty DataFrame
        X_empty, errs_empty, _ = validate_and_prepare_fraud_csv(
            pd.DataFrame(columns=req_cols), req_cols
        )
        self.assertIsNone(X_empty)
        self.assertTrue(len(errs_empty) > 0)

    def test_streamlit_apptest_all_five_pages_render_without_exceptions(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"Overview exception: {at.exception}")

        # Navigate across all remaining sidebar pages and test interactive triggers
        at.sidebar.radio[0].set_value("Credit Default Risk").run(timeout=60)
        self.assertFalse(at.exception, f"Credit Default Risk error: {at.exception}")
        # Submit the credit assessment form and verify prediction + SHAP output render
        at.button[1].click().run(timeout=60)
        self.assertFalse(at.exception, f"Credit form submit error: {at.exception}")

        at.sidebar.radio[0].set_value("Fraud Detection").run(timeout=60)
        self.assertFalse(at.exception, f"Fraud Detection error: {at.exception}")
        # Trigger built-in 1,000 untouched test transaction screening
        at.button[0].click().run(timeout=60)
        self.assertFalse(at.exception, f"Fraud batch screen error: {at.exception}")

        for page_name in ["Model Performance", "Explainable AI (SHAP)"]:
            at.sidebar.radio[0].set_value(page_name).run(timeout=60)
            self.assertFalse(
                at.exception, f"Page '{page_name}' raised exception: {at.exception}"
            )


if __name__ == "__main__":
    unittest.main()
