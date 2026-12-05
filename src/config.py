"""
Central configuration for IntelliRisk AI paths and dataset constants.

Original dataset files are kept in their existing workspace locations and
never modified or moved by the pipeline.
"""

from pathlib import Path

# Project root resolves to the workspace root directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Dataset 1: UCI Default of Credit Card Clients (Credit Default Pipeline)
# ---------------------------------------------------------------------------
RAW_CREDIT_DEFAULT_PATH: Path = (
    PROJECT_ROOT
    / "default+of+credit+card+clients"
    / "default of credit card clients.xls"
)
CREDIT_DEFAULT_SHEET_NAME: str = "Data"
CREDIT_DEFAULT_HEADER_ROW: int = 1  # Row 0 holds X1..X23, Y; Row 1 holds feature names
CREDIT_DEFAULT_ID_COL: str = "ID"
CREDIT_DEFAULT_TARGET: str = "default payment next month"

CREDIT_DEFAULT_EXPECTED_COLUMNS: tuple[str, ...] = (
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "default payment next month",
)

# ---------------------------------------------------------------------------
# Dataset 2: Kaggle Credit Card Fraud Detection (Fraud Pipeline)
# ---------------------------------------------------------------------------
RAW_FRAUD_PATH: Path = PROJECT_ROOT / "archive" / "creditcard.csv"
FRAUD_TARGET: str = "Class"

FRAUD_EXPECTED_COLUMNS: tuple[str, ...] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
    "Class",
)

# ---------------------------------------------------------------------------
# Workspace Directories
# ---------------------------------------------------------------------------
DATA_DIR: Path = PROJECT_ROOT / "data"
CREDIT_DATA_DIR: Path = DATA_DIR / "credit_default"
FRAUD_DATA_DIR: Path = DATA_DIR / "fraud"
MODELS_DIR: Path = PROJECT_ROOT / "models"
MODELS_CREDIT_DIR: Path = MODELS_DIR / "credit_default"
MODELS_FRAUD_DIR: Path = MODELS_DIR / "fraud_detection"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
REPORTS_EVAL_DIR: Path = REPORTS_DIR / "model_evaluation"
REPORTS_PLOTS_DIR: Path = REPORTS_EVAL_DIR / "plots"
REPORTS_RESULTS_DIR: Path = REPORTS_EVAL_DIR / "results"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Reproducibility defaults
RANDOM_STATE: int = 42
DEFAULT_TEST_SIZE: float = 0.20
