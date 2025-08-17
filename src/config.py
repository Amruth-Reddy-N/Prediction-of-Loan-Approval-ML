
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

TRAIN_CSV = DATA_DIR / "loan_applications.csv"

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METRICS_JSON = ARTIFACTS_DIR / "metrics.json"
REPORT_TXT = ARTIFACTS_DIR / "report.txt"
