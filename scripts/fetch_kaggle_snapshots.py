#!/usr/bin/env python3
"""Capture Kaggle leaderboard and submission snapshots used by ``build_notebook_bundle.py``.

Requires the Kaggle CLI (``pip install kaggle``) with valid credentials. Set ``KAGGLE_BIN`` to
point at a specific executable; otherwise ``kaggle`` is taken from ``PATH``.

Outputs (written to ``tmp/lb_dl/``):
    submissions_all.csv       our submissions as listed by Kaggle (the CLI returns at most 200 rows)
    private_leaderboard.csv   final private leaderboard (rank, teamId, teamName, submissionDate, score)
    playground-series-s6e11-publicleaderboard-*.csv   public leaderboard (Kaggle's own download)

Run from the repository root:  python scripts/fetch_kaggle_snapshots.py
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "playground-series-s6e11"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "lb_dl"
KAGGLE = os.environ.get("KAGGLE_BIN") or shutil.which("kaggle") or "kaggle"


def run(args: list[str]) -> str:
    res = subprocess.run([KAGGLE, *args], capture_output=True, text=True, check=True)
    return res.stdout


def paged_csv(args: list[str], max_pages: int = 40) -> list[dict]:
    """Follow the CLI's ``Next Page Token`` until exhausted (page size 200)."""
    rows: list[dict] = []
    token = None
    for _ in range(max_pages):
        cmd = [*args, "--page-size", "200"]
        if token:
            cmd += ["--page-token", token]
        token, lines = None, []
        for line in run(cmd).splitlines():
            if line.startswith("Next Page Token ="):
                token = line.split("=", 1)[1].strip()
            elif not line.startswith("Warning"):
                lines.append(line)
        page = list(csv.DictReader(io.StringIO("\n".join(lines))))
        rows += page
        if not token or not page:
            break
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    subs = paged_csv(["competitions", "submissions", "-c", COMPETITION, "-v"])
    write_csv(OUT / "submissions_all.csv", subs, list(subs[0].keys()))
    print(f"submissions: {len(subs)} rows")

    # `--show` lists the final (private) leaderboard; `-d` downloads the public one as a zip.
    priv = paged_csv(["competitions", "leaderboard", "-c", COMPETITION, "--show", "--format", "csv"])
    with open(OUT / "private_leaderboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "teamId", "teamName", "submissionDate", "score"])
        for i, r in enumerate(priv, 1):
            w.writerow([i, r["teamId"], r["teamName"], r["submissionDate"], r["score"]])
    print(f"private leaderboard: {len(priv)} teams")

    run(["competitions", "leaderboard", "-c", COMPETITION, "-d", "-p", str(OUT)])
    zpath = OUT / f"{COMPETITION}.zip"
    with zipfile.ZipFile(zpath) as z:
        z.extractall(OUT)
    zpath.unlink()
    print("public leaderboard downloaded to", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
