import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.churn_pipeline import run_pipeline


def main() -> None:
    data_path = Path("data/raw/customer_churn.csv")
    if not data_path.exists():
        raise SystemExit("Data not found. Run: python scripts/download_data.py")
    summary = run_pipeline(data_path, Path("results"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
