from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "customers_history.csv"
SCORING_INPUT_PATH = DATA_DIR / "scoring" / "new_customers.csv"
SCORING_OUTPUT_PATH = DATA_DIR / "scoring" / "new_customers_scored.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# Column configuration
ID_COL = "customer_id"
TARGET_COL = "will_buy_again"

NUMERIC_FEATURES = [
    "recency_days",
    "frequency_12m",
    "monetary_12m",
    "avg_order_value",
    "tenure_months",
]

CATEGORICAL_FEATURES = [
    "country",
    "channel",
    "segment",
]

# Train/test split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Classification threshold for converting probabilities to 0/1
DEFAULT_THRESHOLD = 0.5

