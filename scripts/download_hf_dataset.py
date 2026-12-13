"""Download the raw corpus from Hugging Face, the source of truth when no DVC remote is reachable.

    python scripts/download_hf_dataset.py            # -> data/raw/customer-support-tickets.csv
    python scripts/download_hf_dataset.py --json     # also write a JSON copy (not tracked)

The CSV it writes is byte-identical to the DVC-tracked one: its md5 is checked against
data/raw/customer-support-tickets.csv.dvc, so `make from-scratch` rebuilds exactly the
versioned dataset, then every downstream stage with `dvc repro`.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw"
DATASET = "Tobi-Bueck/customer-support-tickets"
CSV_PATH = OUT_DIR / "customer-support-tickets.csv"
DVC_FILE = CSV_PATH.with_name(CSV_PATH.name + ".dvc")


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_md5() -> str | None:
    if not DVC_FILE.exists():
        return None
    return yaml.safe_load(DVC_FILE.read_text())["outs"][0]["md5"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="also write a JSON copy")
    args = parser.parse_args()

    from datasets import load_dataset  # heavy import, only when downloading

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading dataset: {DATASET}")
    df = load_dataset(DATASET, split="train").to_pandas()
    df.to_csv(CSV_PATH, index=False)
    print(f"Rows saved: {len(df)} -> {CSV_PATH.relative_to(ROOT)}")
    if args.json:
        json_path = CSV_PATH.with_suffix(".json")
        df.to_json(json_path, orient="records", indent=2)
        print(f"JSON: {json_path.relative_to(ROOT)}")

    got, want = md5(CSV_PATH), expected_md5()
    if want is None:
        print(f"md5 {got} (no .dvc file to compare with)")
    elif got == want:
        print(f"md5 {got} matches {DVC_FILE.relative_to(ROOT)}: same data version as DVC")
    else:
        print(f"md5 {got} != {want} in {DVC_FILE.relative_to(ROOT)}: the upstream dataset changed;"
              " `dvc add data/raw/customer-support-tickets.csv` to version it", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
