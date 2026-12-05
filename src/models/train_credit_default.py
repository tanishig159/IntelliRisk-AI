"""
Training, cross-validation, evaluation, and serialization pipeline for
Credit Default Prediction (Pipeline A).

Key guarantees:
- Reuses validated Phase 1 loading and preprocessing preparation.
- Excludes ID and target columns from features.
- Performs StratifiedKFold cross-validation strictly inside Pipeline on X_train.
- Tunes classification thresholds using training out-of-fold probabilities only.
- Evaluates on the untouched test set and persists Joblib models + CSV/PNG reports.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline

from src.config import (
    MODELS_CREDIT_DIR,
    RANDOM_STATE,
    REPORTS_PLOTS_DIR,
    REPORTS_RESULTS_DIR,
)
from src.data.data_loader import load_credit_default_data
from src.evaluation.metrics import (
    ModelEvaluationResult,
    compute_classification_metrics,
    evaluate_at_thresholds,
    select_threshold_from_oof,
)
from src.evaluation.model_comparison import (
    build_comparison_dataframe,
    save_comparison_reports,
    select_best_credit_default_model,
)
from src.evaluation.visualization import generate_credit_default_plots
from src.models.credit_default_models import get_credit_default_model_specs
from src.preprocessing.credit_preprocessing import (
    CreditDefaultPreprocessorConfig,
    build_credit_preprocessor,
    prepare_credit_default_data,
)


def _strip_classifier_prefix(params: dict[str, Any]) -> dict[str, Any]:
    return {
        k.replace("classifier__", "", 1): v for k, v in params.items()
    }


def run_credit_default_training(
    df: pd.DataFrame | None = None,
    models_dir: Path = MODELS_CREDIT_DIR,
    results_dir: Path = REPORTS_RESULTS_DIR,
    plots_dir: Path = REPORTS_PLOTS_DIR,
    cv_splits: int = 5,
    max_search_iter: int = 8,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Train, tune, evaluate, and serialize all five Credit Default models.
    """
    raw_df = df if df is not None else load_credit_default_data()
    prep_cfg = CreditDefaultPreprocessorConfig(random_state=random_state)
    prepared = prepare_credit_default_data(raw_df, config=prep_cfg)

    X_train = prepared.X_train
    X_test = prepared.X_test
    y_train = prepared.y_train.to_numpy()
    y_test = prepared.y_test.to_numpy()

    cv = StratifiedKFold(
        n_splits=cv_splits, shuffle=True, random_state=random_state
    )
    specs = get_credit_default_model_specs(random_state=random_state)

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Save the fitted Phase 1 preprocessor alongside individual model pipelines
    preprocessor_path = models_dir / "preprocessor.joblib"
    joblib.dump(prepared.preprocessor, preprocessor_path)

    results: list[ModelEvaluationResult] = []
    artifact_records: list[dict[str, Any]] = []
    saved_model_paths: dict[str, Path] = {}

    for spec in specs:
        print(f"[Credit Default] Training & tuning {spec.name}...", flush=True)
        t0 = time.perf_counter()
        base_pipe = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_credit_preprocessor(
                        feature_columns=X_train.columns.tolist(),
                        config=prep_cfg,
                    ),
                ),
                ("classifier", clone(spec.estimator)),
            ]
        )

        grid_size = len(ParameterGrid(spec.param_grid))
        n_iter = min(max_search_iter, grid_size)

        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=spec.param_grid,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            random_state=random_state,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipeline: Pipeline = search.best_estimator_
        best_cv_auc = float(search.best_score_)
        best_params = _strip_classifier_prefix(search.best_params_)

        # Tune classification threshold strictly from training out-of-fold predictions
        oof_probs = cross_val_predict(
            clone(best_pipeline),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        oof_threshold = select_threshold_from_oof(
            y_train, oof_probs, metric="f1"
        )

        fit_elapsed = time.perf_counter() - t0

        # Evaluate strictly on the untouched test set
        test_probs = best_pipeline.predict_proba(X_test)[:, 1]
        eval_res = compute_classification_metrics(
            y_true=y_test,
            y_prob=test_probs,
            model_name=spec.name,
            task_name="credit_default",
            threshold=oof_threshold,
            experiment_variant="cv_tuned_oof_threshold",
            cv_score=best_cv_auc,
            best_params=best_params,
            fit_time_seconds=fit_elapsed,
        )
        results.append(eval_res)

        model_path = models_dir / f"{spec.slug}.joblib"
        joblib.dump(best_pipeline, model_path)
        saved_model_paths[spec.name] = model_path

        artifact_records.append(
            {
                "model_name": spec.name,
                "slug": spec.slug,
                "artifact_path": str(model_path),
                "threshold": eval_res.threshold,
                "cv_roc_auc": round(best_cv_auc, 4),
                "hyperparameters": best_params,
                "test_metrics": eval_res.to_row_dict(),
            }
        )

    best_result, selection_reason = select_best_credit_default_model(results)

    # Threshold sweep on the selected model for risk-tier decision support
    threshold_grid = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70]
    threshold_rows = evaluate_at_thresholds(
        y_test, best_result.y_prob, threshold_grid
    )
    threshold_df = pd.DataFrame(threshold_rows)

    report_paths = save_comparison_reports(
        results=results,
        best_result=best_result,
        selection_reason=selection_reason,
        output_dir=results_dir,
        file_prefix="credit_default",
        sort_by="ROC-AUC",
        extra_tables={"threshold_analysis": threshold_df},
    )

    plot_paths = generate_credit_default_plots(
        results=results,
        best_result=best_result,
        y_test=y_test,
        plots_dir=plots_dir,
    )

    selected_slug = next(
        s.slug for s in specs if s.name == best_result.model_name
    )
    selected_metadata = {
        "task": "credit_default",
        "selected_model": best_result.model_name,
        "selected_slug": selected_slug,
        "model_artifact_path": str(models_dir / f"{selected_slug}.joblib"),
        "preprocessor_path": str(preprocessor_path),
        "threshold": best_result.threshold,
        "selection_reason": selection_reason,
        "hyperparameters": best_result.best_params,
        "feature_names_raw": X_train.columns.tolist(),
        "feature_names_processed": prepared.feature_names,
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
                "task": "credit_default",
                "preprocessor_path": str(preprocessor_path),
                "models": artifact_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "comparison_df": build_comparison_dataframe(results, sort_by="ROC-AUC"),
        "threshold_df": threshold_df,
        "best_result": best_result,
        "selection_reason": selection_reason,
        "saved_model_paths": saved_model_paths,
        "report_paths": report_paths,
        "plot_paths": plot_paths,
        "selected_metadata_path": selected_meta_path,
    }


if __name__ == "__main__":
    summary = run_credit_default_training()
    print("=== Credit Default Model Comparison (Test Set) ===")
    print(summary["comparison_df"].to_string(index=False))
    print("\nSelection:", summary["selection_reason"])
    print("\nThreshold Analysis (Selected Model):")
    print(summary["threshold_df"].to_string(index=False))
