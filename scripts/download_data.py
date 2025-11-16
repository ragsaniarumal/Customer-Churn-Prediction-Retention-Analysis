from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def main() -> None:
    dataset = fetch_ucirepo(id=563)
    features = dataset.data.features.reset_index(drop=True)
    targets = dataset.data.targets.reset_index(drop=True)
    target_col = targets.columns[0]
    frame = pd.concat([features, targets.rename(columns={target_col: "Churn"})], axis=1)

    out = Path("data/raw/customer_churn.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"Saved {len(frame):,} rows to {out}")


if __name__ == "__main__":
    main()
