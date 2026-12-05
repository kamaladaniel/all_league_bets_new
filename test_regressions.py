"""
Regression tests for bugs found in earlier SStats / all-league builds.
Run:  python tests/test_regressions.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import downloader, trainer  # noqa: E402
from src.utils import RAW_DIR, find_team_match, normalize_team_name  # noqa: E402

# 1. normalize_team_name used to crash (typo: `schanged = True`) which made EVERY
#    prediction fail and every league get skipped.
assert normalize_team_name("Arsenal FC") == "arsenal"
assert normalize_team_name("") == ""
print("ok 1: team-name normalisation no longer crashes")

# 2. Downloader must keep the NEWEST matches regardless of API order.
#    Real SStats without `from` returns oldest-first; our code always
#    requests a recent window and sorts explicitly.
games = []
for k in range(1000):  # simulate oldest-first payload
    d = pd.Timestamp("2010-08-01") + pd.Timedelta(days=k)
    games.append({
        "statusName": "Finished",
        "homeTeam": {"name": f"H{k % 20}"},
        "awayTeam": {"name": f"A{k % 20}"},
        "homeFTResult": 1,
        "awayFTResult": 0,
        "date": f"{d.date()}T15:00:00",
        "id": k,
    })
# Also append a modern block so a naive "take first 300" would fail
for k in range(300):
    d = pd.Timestamp("2025-11-01") + pd.Timedelta(days=k)
    games.append({
        "statusName": "Finished",
        "homeTeam": {"name": f"H{k % 20}"},
        "awayTeam": {"name": f"A{k % 20}"},
        "homeFTResult": 1,
        "awayFTResult": 0,
        "date": f"{d.date()}T15:00:00",
        "id": 10_000 + k,
    })


def _fake_get(endpoint, params=None, retries=3):
    # Honour from/to like the real API
    params = params or {}
    date_from = params.get("from") or "1900-01-01"
    date_to = params.get("to") or "2999-12-31"
    offset = int(params.get("offset") or 0)
    limit = int(params.get("limit") or 1000)
    filtered = [
        g for g in games
        if date_from <= (g["date"][:10]) <= date_to
    ]
    page = filtered[offset: offset + limit]
    return {"status": "ok", "count": len(filtered), "data": page, "offset": offset}


downloader._get = _fake_get
got = downloader.download_finished_matches(1, max_matches=300, seasons_back=4)
dates = [m["Date"] for m in got]
assert len(got) == 300, f"expected 300, got {len(got)}"
assert max(dates) >= "2025-11-01", f"must contain recent matches, got max={max(dates)}"
assert dates == sorted(dates), "must be chronological"
print("ok 2: downloader keeps the newest matches (honours from/to + sorts)")

# 3. stale data must be refused
slug = "zz_stale_test"
rows = [
    {
        "Date": f"2016-0{1 + k % 9}-{1 + k % 27:02d}",
        "HomeTeam": f"T{k % 10}",
        "AwayTeam": f"T{(k + 3) % 10}",
        "FTHG": k % 3,
        "FTAG": (k * 7) % 3,
    }
    for k in range(300)
]
pd.DataFrame(rows).to_csv(RAW_DIR / f"{slug}.csv", index=False)
assert trainer.train_league_model("Stale", slug, min_matches=100, max_stale_days=150) is None
(RAW_DIR / f"{slug}.csv").unlink()
print("ok 3: stale history is refused")

# 4. ambiguous / unknown names are treated as unknown, not guessed
hist = {t: {} for t in ["Real Madrid", "Real Betis", "Vipers"]}
assert find_team_match("Real Sociedad", hist) is None
assert find_team_match("Vipers SC", hist) == "Vipers"
print("ok 4: ambiguous team names are not guessed")
print("\nALL REGRESSION TESTS PASSED")
