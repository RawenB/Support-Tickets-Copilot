"""Send real test tickets to a running API, to fill the monitoring dashboard during a demo.

    python scripts/send_traffic.py                       # 60 tickets to http://localhost:8000
    python scripts/send_traffic.py --n 200 --url http://localhost:18000 --errors 5

The key comes from --key, else COPILOT_API_KEY in the shell, else .env. Tickets are drawn
from the held-out test split, so the review share and accuracy look like real traffic.
--errors also sends a few invalid payloads (422) so the error panels and logs have data.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def api_key(cli_key: str | None) -> str:
    if cli_key:
        return cli_key
    if os.environ.get("COPILOT_API_KEY"):
        return os.environ["COPILOT_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("COPILOT_API_KEY="):
                return line.split("=", 1)[1].strip()
    return ""


def post(url: str, key: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "X-API-Key": key})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--errors", type=int, default=3)
    parser.add_argument("--key")
    parser.add_argument("--delay", type=float, default=0.1, help="seconds between requests")
    args = parser.parse_args()

    key = api_key(args.key)
    test = pd.read_csv(ROOT / "data" / "splits" / "test.csv").sample(args.n, random_state=random.randint(0, 9999))
    review = right = 0
    started = time.time()
    for row in test.itertuples():
        code, body = post(f"{args.url}/predict", key, {"subject": str(row.subject if pd.notna(row.subject) else ""),
                                                        "body": str(row.body)})
        if code != 200:
            print(f"HTTP {code}: stopping (is the API up and the key right?)")
            return
        review += body["needs_review"]
        right += body["queue"] == str(row.queue).strip().lower()
        time.sleep(args.delay)
    for _ in range(args.errors):
        post(f"{args.url}/predict", key, {"subject": "no body"})  # 422, logged and counted
    print(f"{args.n} tickets in {time.time() - started:.1f}s: {review / args.n:.0%} sent to review, "
          f"queue right {right / args.n:.0%}; {args.errors} invalid requests (422)")


if __name__ == "__main__":
    main()
