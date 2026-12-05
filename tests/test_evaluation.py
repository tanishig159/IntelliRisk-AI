"""Unit tests for Phase 2 evaluation metrics, selection logic, and plots."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation.metrics import (
    compute_classification_metrics,
    evaluate_at_thresholds,
    select_threshold_from_oof,
)
from src.evaluation.model_comparison import (
    build_comparison_dataframe,
    save_comparison_reports,
    select_best_credit_default_model,
    select_best_fraud_model,
)
from src.evaluation.visualization import (
    generate_credit_default_plots,
    generate_fraud_plots,
)


class TestEvaluationMetrics(unittest.TestCase):
    """Tests for mandatory classification metrics, threshold tuning, and plots."""

    def test_compute_classification_metrics_values(self) -> None:
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])
        res = compute_classification_metrics(
            y_true=y_true,
            y_prob=y_prob,
            model_name="TestModel",
            task_name="test_task",
            threshold=0.5,
        )
        # TP=3 (0.7,0.8,0.9), FP=1 (0.6), FN=1 (0.4), TN=3
        self.assertEqual((res.tn, res.fp, res.fn, res.tp), (3, 1, 1, 3))
        self.assertAlmostEqual(res.accuracy_pct, 75.0)
        self.assertAlmostEqual(res.precision_pct, 75.0)
        self.assertAlmostEqual(res.recall_pct, 75.0)
        self.assertAlmostEqual(res.f1_pct, 75.0)
        self.assertGreater(res.roc_auc, 0.85)
        self.assertGreater(res.pr_auc, 0.80)

    def test_fraud_selection_does_not_pick_all_zero_high_accuracy_model(self) -> None:
        # 1000 samples with 2 frauds (99.8% baseline accuracy)
        y_true = np.zeros(1000, dtype=int)
        y_true[:2] = 1

        # Naive model: predicts tiny probs -> 99.8% accuracy, 0% recall, poor PR-AUC
        prob_naive = np.full(1000, 0.01)
        res_naive = compute_classification_metrics(
            y_true, prob_naive, model_name="Naive", task_name="fraud", threshold=0.5
        )

        # Real detector: catches both frauds with 1 false positive
        prob_good = np.full(1000, 0.05)
        prob_good[0] = 0.95
        prob_good[1] = 0.90
        prob_good[2] = 0.60
        res_good = compute_classification_metrics(
            y_true, prob_good, model_name="GoodModel", task_name="fraud", threshold=0.5
        )

        best, reason = select_best_fraud_model([res_naive, res_good])
        self.assertEqual(best.model_name, "GoodModel")
        self.assertIn("PR-AUC", reason)

    def test_credit_selection_and_report_export_and_plots(self) -> None:
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=100)
        y_prob_a = np.clip(y_true * 0.6 + rng.uniform(0, 0.4, size=100), 0, 1)
        y_prob_b = rng.uniform(0, 1, size=100)

        res_a = compute_classification_metrics(
            y_true, y_prob_a, model_name="ModelA", task_name="credit", threshold=0.5
        )
        res_b = compute_classification_metrics(
            y_true, y_prob_b, model_name="ModelB", task_name="credit", threshold=0.5
        )
        best, _ = select_best_credit_default_model([res_b, res_a])
        self.assertEqual(best.model_name, "ModelA")

        df = build_comparison_dataframe([res_a, res_b], sort_by="ROC-AUC")
        self.assertEqual(df.iloc[0]["Model"], "ModelA")

        thr = select_threshold_from_oof(y_true, y_prob_a, metric="f1")
        self.assertTrue(0.05 <= thr <= 0.95)
        sweep = evaluate_at_thresholds(y_true, y_prob_a, [0.3, 0.5, 0.7])
        self.assertEqual(len(sweep), 3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            saved = save_comparison_reports(
                results=[res_a, res_b],
                best_result=best,
                selection_reason="unit test",
                output_dir=tmp_path / "results",
                file_prefix="credit_default",
                sort_by="ROC-AUC",
            )
            for p in saved.values():
                self.assertTrue(p.exists())

            c_plots = generate_credit_default_plots(
                [res_a, res_b], best, y_true, tmp_path / "plots"
            )
            f_plots = generate_fraud_plots(
                [res_a, res_b], y_true, tmp_path / "plots"
            )
            for p in list(c_plots.values()) + list(f_plots.values()):
                self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
