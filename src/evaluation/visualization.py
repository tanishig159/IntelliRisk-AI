"""
Matplotlib/Seaborn evaluation visualizations for IntelliRisk AI Phase 2.

Saves reproducible PNG plots under `reports/model_evaluation/plots/`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless Windows execution
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.evaluation.metrics import ModelEvaluationResult

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_accuracy_comparison(
    results: list[ModelEvaluationResult],
    title: str,
    output_path: Path,
    baseline_accuracy_pct: float | None = None,
    baseline_label: str | None = None,
) -> Path:
    """Plot bar chart comparing test-set Accuracy (%) across all models."""
    names = [r.model_name for r in results]
    accs = [r.accuracy_pct for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, accs, color=sns.color_palette("viridis", len(names)))
    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.3,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    if baseline_accuracy_pct is not None:
        ax.axhline(
            baseline_accuracy_pct,
            color="crimson",
            linestyle="--",
            linewidth=1.5,
            label=baseline_label or f"Majority Baseline ({baseline_accuracy_pct:.2f}%)",
        )
        ax.legend(loc="lower right")

    min_y = max(0.0, min(accs) - 5.0) if baseline_accuracy_pct is None else max(0.0, min(accs + [baseline_accuracy_pct]) - 2.0)
    ax.set_ylim(min_y, min(102.0, max(accs) + 3.0))
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=18)
    return _save_fig(fig, output_path)


def plot_precision_recall_f1_comparison(
    results: list[ModelEvaluationResult],
    title: str,
    output_path: Path,
) -> Path:
    """Plot grouped bars comparing Precision, Recall, and F1 (%) across models."""
    names = [r.model_name for r in results]
    x = np.arange(len(names))
    width = 0.25

    precisions = [r.precision_pct for r in results]
    recalls = [r.recall_pct for r in results]
    f1s = [r.f1_pct for r in results]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - width, precisions, width, label="Precision (%)", color="#2b5c8f")
    b2 = ax.bar(x, recalls, width, label="Recall (%)", color="#d95f02")
    b3 = ax.bar(x + width, f1s, width, label="F1-Score (%)", color="#1b9e77")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18)
    ax.set_ylim(0, max(precisions + recalls + f1s + [10]) * 1.15)
    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.legend()
    return _save_fig(fig, output_path)


def plot_roc_curves(
    results: list[ModelEvaluationResult],
    title: str,
    output_path: Path,
) -> Path:
    """Plot overlaid ROC curves with AUC scores for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for res in results:
        ax.plot(
            res.fpr_curve,
            res.tpr_curve,
            linewidth=2,
            label=f"{res.model_name} (ROC-AUC = {res.roc_auc:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier (0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    return _save_fig(fig, output_path)


def plot_pr_curves(
    results: list[ModelEvaluationResult],
    title: str,
    output_path: Path,
    positive_rate: float | None = None,
) -> Path:
    """Plot overlaid Precision-Recall curves with PR-AUC (Average Precision)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for res in results:
        ax.plot(
            res.recall_curve,
            res.precision_curve,
            linewidth=2,
            label=f"{res.model_name} (PR-AUC = {res.pr_auc:.4f})",
        )
    if positive_rate is not None:
        ax.axhline(
            positive_rate,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=f"No-Skill Baseline ({positive_rate:.4f})",
        )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    return _save_fig(fig, output_path)


def plot_confusion_matrices_grid(
    results: list[ModelEvaluationResult],
    class_labels: tuple[str, str],
    title: str,
    output_path: Path,
) -> Path:
    """Plot confusion matrix heatmaps for all evaluated models in a grid."""
    n = len(results)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, res in enumerate(results):
        ax = axes_flat[idx]
        cm = np.array([[res.tn, res.fp], [res.fn, res.tp]])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_labels,
            yticklabels=class_labels,
            ax=ax,
        )
        ax.set_title(
            f"{res.model_name}\n(thr={res.threshold:.2f}, F1={res.f1_pct:.1f}%)",
            fontsize=10,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    return _save_fig(fig, output_path)


def plot_risk_prediction_distribution(
    y_true: np.ndarray,
    best_result: ModelEvaluationResult,
    title: str,
    output_path: Path,
) -> Path:
    """Plot predicted risk probability distribution split by actual class."""
    y_true_arr = np.asarray(y_true, dtype=int)
    probs_0 = best_result.y_prob[y_true_arr == 0]
    probs_1 = best_result.y_prob[y_true_arr == 1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(
        probs_0,
        bins=35,
        density=True,
        alpha=0.6,
        color="#2b5c8f",
        label="Actual Non-Default (0)",
    )
    ax.hist(
        probs_1,
        bins=35,
        density=True,
        alpha=0.6,
        color="#d95f02",
        label="Actual Default (1)",
    )
    ax.axvline(
        best_result.threshold,
        color="crimson",
        linestyle="--",
        linewidth=1.8,
        label=f"Decision Threshold ({best_result.threshold:.3f})",
    )
    ax.set_xlabel("Predicted Default Probability")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    return _save_fig(fig, output_path)


def plot_fraud_tp_vs_fp(
    results: list[ModelEvaluationResult],
    title: str,
    output_path: Path,
) -> Path:
    """Plot Frauds Detected (TP) vs. False Positives (FP) across fraud models."""
    names = [r.model_name for r in results]
    tps = [r.tp for r in results]
    fps = [r.fp for r in results]

    x = np.arange(len(names))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    b1 = ax1.bar(x - width / 2, tps, width, label="Frauds Detected (TP)", color="#1b9e77")
    b2 = ax1.bar(x + width / 2, fps, width, label="False Positives (FP)", color="#e7298a")

    for bar in b1:
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1,
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar in b2:
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1,
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=18)
    ax1.set_ylabel("Transaction Count")
    ax1.set_title(title)
    ax1.legend()
    return _save_fig(fig, output_path)


def generate_credit_default_plots(
    results: list[ModelEvaluationResult],
    best_result: ModelEvaluationResult,
    y_test: np.ndarray,
    plots_dir: Path,
) -> dict[str, Path]:
    """Generate and save all Phase 2 visualizations for Credit Default."""
    pos_rate = float(np.mean(y_test))
    return {
        "accuracy_comparison": plot_accuracy_comparison(
            results,
            title="Credit Default — Test Accuracy Comparison (5 Models)",
            output_path=plots_dir / "credit_default_accuracy_comparison.png",
        ),
        "prf1_comparison": plot_precision_recall_f1_comparison(
            results,
            title="Credit Default — Test Precision, Recall & F1 Comparison",
            output_path=plots_dir / "credit_default_prf1_comparison.png",
        ),
        "roc_curves": plot_roc_curves(
            results,
            title="Credit Default — Test ROC Curves",
            output_path=plots_dir / "credit_default_roc_curves.png",
        ),
        "pr_curves": plot_pr_curves(
            results,
            title="Credit Default — Test Precision-Recall Curves",
            output_path=plots_dir / "credit_default_pr_curves.png",
            positive_rate=pos_rate,
        ),
        "confusion_matrices": plot_confusion_matrices_grid(
            results,
            class_labels=("Non-Default (0)", "Default (1)"),
            title="Credit Default — Test Confusion Matrices",
            output_path=plots_dir / "credit_default_confusion_matrices.png",
        ),
        "risk_distribution": plot_risk_prediction_distribution(
            y_test,
            best_result,
            title=f"Credit Default — Predicted Risk Distribution ({best_result.model_name})",
            output_path=plots_dir / "credit_default_risk_distribution.png",
        ),
    }


def generate_fraud_plots(
    results: list[ModelEvaluationResult],
    y_test: np.ndarray,
    plots_dir: Path,
) -> dict[str, Path]:
    """Generate and save all Phase 2 visualizations for Fraud Detection."""
    pos_rate = float(np.mean(y_test))
    majority_acc = (1.0 - pos_rate) * 100.0
    return {
        "accuracy_comparison": plot_accuracy_comparison(
            results,
            title="Fraud Detection — Test Accuracy (Note: All-Zero Baseline = 99.83%)",
            output_path=plots_dir / "fraud_detection_accuracy_comparison.png",
            baseline_accuracy_pct=majority_acc,
            baseline_label=f"All-Genuine Baseline ({majority_acc:.2f}%)",
        ),
        "pr_curves": plot_pr_curves(
            results,
            title="Fraud Detection — Test Precision-Recall Curves",
            output_path=plots_dir / "fraud_detection_pr_curves.png",
            positive_rate=pos_rate,
        ),
        "roc_curves": plot_roc_curves(
            results,
            title="Fraud Detection — Test ROC Curves",
            output_path=plots_dir / "fraud_detection_roc_curves.png",
        ),
        "confusion_matrices": plot_confusion_matrices_grid(
            results,
            class_labels=("Genuine (0)", "Fraud (1)"),
            title="Fraud Detection — Test Confusion Matrices",
            output_path=plots_dir / "fraud_detection_confusion_matrices.png",
        ),
        "tp_vs_fp": plot_fraud_tp_vs_fp(
            results,
            title="Fraud Detection — Frauds Caught (TP) vs. False Positives (FP)",
            output_path=plots_dir / "fraud_detection_tp_vs_fp.png",
        ),
    }
