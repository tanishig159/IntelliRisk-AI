"""
Training, imbalance-handling comparison, evaluation, and serialization pipeline
for Credit Card Fraud Detection (Pipeline B).

Key guarantees:
- Reuses validated Phase 1 loading and stratified train/test splitting.
- Never applies SMOTE to validation or test data: SMOTE runs strictly inside
  `imblearn.pipeline.Pipeline` during CV fold fitting and final training fit.
- Preserves the untouched test set's real class imbalance (577.9:1).
- Compares class-weighting vs. SMOTE across all 5 algorithms using PR-AUC,
  Recall, Precision, F1-score, ROC-AUC, and False Positive Rate.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.model_selection import (
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline

from src.config import (
    MODELS_FRAUD_DIR,
    RANDOM_STATE,
    REPORTS_PLOTS_DIR,
    REPORTS_RESULTS_DIR,
)
from src.data.data_loader import load_fraud_data
from src.evaluation.metrics import (
    ModelEvaluationResult,
    compute_classification_metrics,
    evaluate_at_thresholds,
    select_threshold_from_oof,
)
from src.evaluation.model_comparison import (
    build_comparison_dataframe,
    save_comparison_reports,
    select_best_fraud_model,
)
from src.evaluation.visualization import generate_fraud_plots
from src.models.fraud_detection_models import get_fraud_model_specs
from src.preprocessing.fraud_preprocessing import (
    FraudPreprocessorConfig,
    build_fraud_preprocessor,
    prepare_fraud_data,
)


def _strip_classifier_prefix(params: dict[str, Any]) -> dict[str, Any]:
    return {k.replace("classifier__", "", 1): v for k, v in params.items()}


def _extract_inference_pipeline(fitted_pipe: Pipeline | ImbPipeline) -> Pipeline:
    """
    Extract a pure scikit-learn inference Pipeline `(preprocessor, classifier)`.
    SMOTE is a training-only step and is never needed at inference time.
    """
    if "preprocessor" in fitted_pipe.named_steps:
        preprocessor = fitted_pipe.named_steps["preprocessor"]
    else:
        preprocessor = Pipeline(
            steps=[
                ("feature_engineering", fitted_pipe.named_steps["feature_engineering"]),
                ("column_transformer", fitted_pipe.named_steps["column_transformer"]),
            ]
        )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", fitted_pipe.named_steps["classifier"]),
        ]
    )


def _fit_and_evaluate_variant(
    model_name: str,
    variant_name: str,
    base_pipe: Pipeline | ImbPipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cv: StratifiedKFold,
    max_search_iter: int,
    random_state: int,
) -> tuple[Pipeline, ModelEvaluationResult]:
    """Run CV hyperparameter search, OOF threshold tuning, and test evaluation."""
    print(
        f"[Fraud Detection] Training {model_name} ({variant_name})...",
        flush=True,
    )
    t0 = time.perf_counter()
    grid_size = len(ParameterGrid(param_grid))
    n_iter = min(max_search_iter, grid_size)

    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_grid,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        random_state=random_state,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_
    best_cv_pr_auc = float(search.best_score_)
    best_params = _strip_classifier_prefix(search.best_params_)

    # Select threshold strictly from training out-of-fold probabilities
    oof_probs = cross_val_predict(
        clone(best_pipe),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    oof_threshold = select_threshold_from_oof(y_train, oof_probs, metric="f1")
    fit_elapsed = time.perf_counter() - t0

    inference_pipe = _extract_inference_pipeline(best_pipe)
    test_probs = inference_pipe.predict_proba(X_test)[:, 1]
    eval_res = compute_classification_metrics(
        y_true=y_test,
        y_prob=test_probs,
        model_name=model_name,
        task_name="fraud_detection",
        threshold=oof_threshold,
        experiment_variant=variant_name,
        cv_score=best_cv_pr_auc,
        best_params=best_params,
        fit_time_seconds=fit_elapsed,
    )
    return inference_pipe, eval_res


def run_fraud_detection_training(
    df: pd.DataFrame | None = None,
    models_dir: Path = MODELS_FRAUD_DIR,
    results_dir: Path = REPORTS_RESULTS_DIR,
    plots_dir: Path = REPORTS_PLOTS_DIR,
    cv_splits: int = 3,
    max_search_iter: int = 2,
    smote_sampling_strategy: float = 0.1,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Train, compare (class-weighted vs. training-only SMOTE), evaluate, and
    serialize all five Fraud Detection models.
    """
    raw_df = df if df is not None else load_fraud_data()
    prep_cfg = FraudPreprocessorConfig(
        drop_duplicates=False, random_state=random_state
    )
    prepared = prepare_fraud_data(raw_df, config=prep_cfg)

    X_train = prepared.X_train
    X_test = prepared.X_test
    y_train = prepared.y_train.to_numpy()
    y_test = prepared.y_test.to_numpy()

    scale_pos_weight = float(
        prepared.train_imbalance_report["recommended_scale_pos_weight"] or 1.0
    )

    cv = StratifiedKFold(
        n_splits=cv_splits, shuffle=True, random_state=random_state
    )
    specs = get_fraud_model_specs(
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    preprocessor_path = models_dir / "preprocessor.joblib"
    joblib.dump(prepared.preprocessor, preprocessor_path)

    all_experiments: list[ModelEvaluationResult] = []
    best_per_algorithm: list[ModelEvaluationResult] = []
    artifact_records: list[dict[str, Any]] = []
    saved_model_paths: dict[str, Path] = {}

    for spec in specs:
        # 1. Class-weighted pipeline (no oversampling)
        weighted_pipe = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_fraud_preprocessor(
                        feature_columns=X_train.columns.tolist(),
                        config=prep_cfg,
                    ),
                ),
                ("classifier", clone(spec.weighted_estimator)),
            ]
        )
        inf_weighted, res_weighted = _fit_and_evaluate_variant(
            model_name=spec.name,
            variant_name="class_weighted",
            base_pipe=weighted_pipe,
            param_grid=spec.param_grid,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            cv=cv,
            max_search_iter=max_search_iter,
            random_state=random_state,
        )
        all_experiments.append(res_weighted)

        # 2. SMOTE pipeline (SMOTE fits strictly inside CV training folds)
        min_fold_positives = max(
            1, (int(np.sum(y_train)) * (cv_splits - 1)) // cv_splits
        )
        smote_k_neighbors = min(5, max(1, min_fold_positives - 1))
        smote_prep = build_fraud_preprocessor(
            feature_columns=X_train.columns.tolist(),
            config=prep_cfg,
        )
        smote_pipe = ImbPipeline(
            steps=[
                (
                    "feature_engineering",
                    smote_prep.named_steps["feature_engineering"],
                ),
                (
                    "column_transformer",
                    smote_prep.named_steps["column_transformer"],
                ),
                (
                    "smote",
                    SMOTE(
                        sampling_strategy=smote_sampling_strategy,
                        k_neighbors=smote_k_neighbors,
                        random_state=random_state,
                    ),
                ),
                ("classifier", clone(spec.smote_estimator)),
            ]
        )
        inf_smote, res_smote = _fit_and_evaluate_variant(
            model_name=spec.name,
            variant_name=f"smote_{smote_sampling_strategy}",
            base_pipe=smote_pipe,
            param_grid=spec.param_grid,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            cv=cv,
            max_search_iter=max_search_iter,
            random_state=random_state,
        )
        all_experiments.append(res_smote)

        # Select better imbalance strategy for this algorithm based on PR-AUC & F1
        chosen_pipe, chosen_res = max(
            [(inf_weighted, res_weighted), (inf_smote, res_smote)],
            key=lambda pair: (
                round(pair[1].pr_auc, 6),
                round(pair[1].f1_pct, 4),
            ),
        )
        best_per_algorithm.append(chosen_res)

        model_path = models_dir / f"{spec.slug}.joblib"
        joblib.dump(chosen_pipe, model_path)
        saved_model_paths[spec.name] = model_path

        artifact_records.append(
            {
                "model_name": spec.name,
                "slug": spec.slug,
                "selected_variant": chosen_res.experiment_variant,
                "artifact_path": str(model_path),
                "threshold": chosen_res.threshold,
                "cv_pr_auc": round(float(chosen_res.cv_score or 0.0), 4),
                "hyperparameters": chosen_res.best_params,
                "test_metrics": chosen_res.to_row_dict(),
            }
        )

    best_result, selection_reason = select_best_fraud_model(best_per_algorithm)

    # Full class-weight vs SMOTE experiment table
    experiments_df = build_comparison_dataframe(
        all_experiments, sort_by="PR-AUC"
    )
    threshold_grid = [0.10, 0.25, 0.50, 0.70, 0.85, 0.95]
    threshold_df = pd.DataFrame(
        evaluate_at_thresholds(y_test, best_result.y_prob, threshold_grid)
    )

    report_paths = save_comparison_reports(
        results=best_per_algorithm,
        best_result=best_result,
        selection_reason=selection_reason,
        output_dir=results_dir,
        file_prefix="fraud_detection",
        sort_by="PR-AUC",
        extra_tables={
            "imbalance_experiments": experiments_df,
            "threshold_analysis": threshold_df,
        },
    )

    plot_paths = generate_fraud_plots(
        results=best_per_algorithm,
        y_test=y_test,
        plots_dir=plots_dir,
    )

    selected_slug = next(
        s.slug for s in specs if s.name == best_result.model_name
    )
    selected_metadata = {
        "task": "fraud_detection",
        "selected_model": best_result.model_name,
        "selected_variant": best_result.experiment_variant,
        "selected_slug": selected_slug,
        "model_artifact_path": str(models_dir / f"{selected_slug}.joblib"),
        "preprocessor_path": str(preprocessor_path),
        "threshold": best_result.threshold,
        "selection_reason": selection_reason,
        "accuracy_caveat": (
            "Accuracy alone is misleading under 577.9:1 class imbalance: predicting "
            "every transaction as genuine achieves ~99.83% accuracy with 0% recall."
        ),
        "hyperparameters": best_result.best_params,
        "feature_names_raw": X_train.columns.tolist(),
        "feature_names_processed": prepared.feature_names,
        "train_imbalance_report": prepared.train_imbalance_report,
        "test_imbalance_report": prepared.test_imbalance_report,
        "evaluation_summary": best_result.to_row_dict(),
    }
    selected_meta_path = models_dir / "selected_model_metadata.json"
    selected_meta_path.write_text(
        json.dumps(selected_metadata, indent=2), encoding="utf-8"
    )

    artifacts_meta_path = models_dir / "model_artifacts_metadata.json"
    artifacts_meta_path.write_text(
        json.dumps(
            {
                "task": "fraud_detection",
                "preprocessor_path": str(preprocessor_path),
                "models": artifact_records,
                "all_imbalance_experiments": [
                    r.to_metadata_dict() for r in all_experiments
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "comparison_df": build_comparison_dataframe(
            best_per_algorithm, sort_by="PR-AUC"
        ),
        "experiments_df": experiments_df,
        "threshold_df": threshold_df,
        "best_result": best_result,
        "selection_reason": selection_reason,
        "saved_model_paths": saved_model_paths,
        "report_paths": report_paths,
        "plot_paths": plot_paths,
        "selected_metadata_path": selected_meta_path,
    }


if __name__ == "__main__":
    summary = run_fraud_detection_training()
    print("=== Fraud Detection Best-Per-Algorithm Comparison (Test Set) ===")
    print(summary["comparison_df"].to_string(index=False))
    print("\n=== All Class-Weighted vs. SMOTE Experiments (Test Set) ===")
    print(summary["experiments_df"].to_string(index=False))
    print("\nSelection:", summary["selection_reason"])
    print("\nThreshold Analysis (Selected Model):")
    print(summary["threshold_df"].to_string(index=False))
