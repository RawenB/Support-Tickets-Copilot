"""Drop two example batches into data/incoming/ for the `ingest-new-data` demo.

    python scripts/make_demo_batch.py

- ``demo_valid_batch.csv``: 20 labelled tickets in the raw-corpus format. They are repeats of
  tickets already in the corpus, so after `dedupe` the training data is unchanged: the batch is
  validated and versioned (new data/raw/batches.dvc hash), and DVC then shows that only the
  ingest/clean stages had to re-run.
- ``demo_invalid_batch.csv``: the same tickets with a blank body, a missing queue label and an
  unknown priority, which validation must reject (moved to data/incoming/rejected/ with reasons).

Undo after the demo:  git checkout data/raw/batches.dvc && dvc checkout data/raw/batches
                      && rm -rf data/incoming && dvc repro validate
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INCOMING = ROOT / "data" / "incoming"


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "raw" / "customer-support-tickets.csv")
    sample = raw[raw["language"] == "en"].dropna(subset=["body"]).sample(20, random_state=7)
    INCOMING.mkdir(parents=True, exist_ok=True)
    sample.to_csv(INCOMING / "demo_valid_batch.csv", index=False)

    broken = sample.head(5).copy()
    broken.iloc[0, broken.columns.get_loc("body")] = ""
    broken.iloc[1, broken.columns.get_loc("queue")] = None
    broken.iloc[2, broken.columns.get_loc("priority")] = "urgent!!"
    broken.to_csv(INCOMING / "demo_invalid_batch.csv", index=False)
    print(f"wrote {INCOMING / 'demo_valid_batch.csv'} (20 rows)")
    print(f"wrote {INCOMING / 'demo_invalid_batch.csv'} (5 rows, 3 deliberate errors)")


if __name__ == "__main__":
    main()
