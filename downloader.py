"""
Data Downloader for SStats.net (api.sstats.net)
Downloads historical matches and upcoming fixtures for any league.

IMPORTANT: without a `from` date the API returns the OLDEST matches first
(often 2010–2014). Always request a recent window and paginate with offset.
"""

import time
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone

from src.utils import RAW_DIR, get_sstats_key, get_enabled_leagues

BASE_URL = "https://api.sstats.net"
HEADERS = {"Authorization": f"ApiKey {get_sstats_key()}"}


# ----------------------------------------------------------------------
# Odds extraction (best effort – the API's odds schema is not documented
# here, so several common key names are tried). If nothing is found you
# can always supply odds yourself in data/odds.csv.
# ----------------------------------------------------------------------
_ODDS_KEYS = {
    "H": ["odds_home", "home_odds", "odds_1", "odds_home_win", "home_win_odds", "home", "1"],
    "D": ["odds_draw", "draw_odds", "odds_x", "draw", "x"],
    "A": ["odds_away", "away_odds", "odds_2", "odds_away_win", "away_win_odds", "away", "2"],
    "Over25": ["odds_over_25", "odds_over25", "over_25_odds", "over_2_5", "over25"],
    "Under25": ["odds_under_25", "odds_under25", "under_25_odds", "under_2_5", "under25"],
    "Over15": ["odds_over_15", "odds_over15", "over_15_odds", "over_1_5", "over15"],
    "Under35": ["odds_under_35", "odds_under35", "under_35_odds", "under_3_5", "under35"],
    "BTTS_Yes": ["odds_btts_yes", "btts_yes_odds", "btts_yes", "odds_btts"],
    "BTTS_No": ["odds_btts_no", "btts_no_odds", "btts_no"],
}


def _extract_odds(m: dict) -> dict:
    """Return {market: decimal_odds} found on an event payload (may be empty)."""
    sources = [m]
    for k in ("odds", "market_odds", "bookmaker_odds"):
        if isinstance(m.get(k), dict):
            sources.append(m[k])
    generic = {"home", "draw", "away", "1", "x", "2", "btts_yes", "btts_no"}
    found = {}
    for market, names in _ODDS_KEYS.items():
        for si, src in enumerate(sources):
            lowered = {str(k).lower(): v for k, v in src.items()}
            for name in names:
                # bare names like "home"/"1" are only trusted inside a nested odds dict
                if si == 0 and name in generic:
                    continue
                v = lowered.get(name)
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                if v > 1.0:
                    found[market] = v
                    break
            if market in found:
                break
    return found


def _get(endpoint: str, params: dict = None, retries: int = 3):
    """Safe GET request with retries."""
    url = f"{BASE_URL}/{endpoint}"
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=30)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 5))
                print(f"  Rate limited. Waiting {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == retries - 1:
                print(f"  Request failed: {e}")
                return None
            time.sleep(1.5)
    return None


def _parse_match_row(m: dict, league_id: int) -> dict | None:
    """Turn one API game object into our standard match dict, or None if unusable."""
    try:
        home_obj = m.get("homeTeam") or {}
        away_obj = m.get("awayTeam") or {}
        home = home_obj.get("name") if isinstance(home_obj, dict) else home_obj
        away = away_obj.get("name") if isinstance(away_obj, dict) else away_obj

        home_score = m.get("homeFTResult")
        if home_score is None:
            home_score = m.get("homeResult")
        away_score = m.get("awayFTResult")
        if away_score is None:
            away_score = m.get("awayResult")

        date_str = (m.get("date") or m.get("dateUtc") or "")[:10]

        if not home or not away or home_score is None or away_score is None or not date_str:
            return None

        return {
            "Date": date_str,
            "HomeTeam": str(home).strip(),
            "AwayTeam": str(away).strip(),
            "FTHG": int(home_score),
            "FTAG": int(away_score),
            "FTR": "H" if home_score > away_score else ("A" if away_score > home_score else "D"),
            "source": "sstats",
            "league_id": league_id,
            "match_id": m.get("id"),
        }
    except Exception:
        return None


def download_finished_matches(
    league_id: int,
    max_matches: int = 1500,
    seasons_back: int = 4,
):
    """
    Download finished matches for a league, keeping the most recent history.

    SStats without a `from` date returns the OLDEST games (often 2010-era).
    We always request a window of the last `seasons_back` years and paginate
    with offset/limit so we get current team strengths.
    """
    today = datetime.now(timezone.utc).date()
    # ~ seasons_back football seasons (~11 months each) plus a small buffer
    date_from = (today - timedelta(days=int(seasons_back * 365.25) + 60)).strftime("%Y-%m-%d")
    date_to = today.strftime("%Y-%m-%d")

    matches = []
    seen_ids = set()
    offset = 0
    page_size = 1000
    # Hard cap so a huge league cannot loop forever
    hard_cap = max(max_matches * 3, 2500)

    # The API returns oldest-first inside the from/to window. We must walk
    # every page, then keep only the newest `max_matches` rows. Stopping
    # early would leave us with ancient history only.
    while len(matches) < hard_cap:
        params = {
            "leagueId": league_id,
            "from": date_from,
            "to": date_to,
            "limit": page_size,
            "offset": offset,
        }
        data = _get("games/list", params)
        if not data:
            break

        results = data if isinstance(data, list) else data.get("data") or []
        if not results:
            break

        for m in results:
            status = str(m.get("statusName") or "").lower()
            # Accept finished matches; also accept numeric status 8 if present
            if "finish" not in status and m.get("status") != 8:
                continue
            row = _parse_match_row(m, league_id)
            if not row:
                continue
            key = row.get("match_id") or (row["Date"], row["HomeTeam"], row["AwayTeam"])
            if key in seen_ids:
                continue
            seen_ids.add(key)
            matches.append(row)

        # SStats `count` is the page size, NOT the grand total — only stop when
        # a page comes back shorter than requested (or empty).
        if len(results) < page_size:
            break
        offset += page_size
        time.sleep(0.2)

    # newest first -> keep the most recent N -> chronological for modelling
    matches.sort(key=lambda x: x["Date"], reverse=True)
    matches = matches[:max_matches]
    matches.sort(key=lambda x: x["Date"])
    return matches


def download_upcoming_fixtures(
    league_id: int,
    days_ahead: int = 21,
    max_matches: int = 15,
    target_date: str = None,
):
    """
    Download upcoming fixtures.

    - If target_date (YYYY-MM-DD) is given: only that single day is checked.
    - Otherwise: checks day-by-day for the next `days_ahead` days.
    """
    today = datetime.now(timezone.utc).date()
    fixtures = []

    if target_date:
        date_list = [target_date]
    else:
        date_list = [
            (today + timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(0, days_ahead + 1)
        ]

    for date_str in date_list:
        data = _get("games/list", {"leagueId": league_id, "date": date_str})
        if not data:
            continue

        results = data if isinstance(data, list) else data.get("data") or []

        for m in results:
            try:
                status = str(m.get("statusName") or "").lower()
                if "finish" in status:
                    continue

                home_obj = m.get("homeTeam") or {}
                away_obj = m.get("awayTeam") or {}
                home = home_obj.get("name") if isinstance(home_obj, dict) else home_obj
                away = away_obj.get("name") if isinstance(away_obj, dict) else away_obj
                match_date = (m.get("date") or m.get("dateUtc") or "")[:10]

                if not home or not away:
                    continue

                fixtures.append({
                    "Date": match_date,
                    "HomeTeam": str(home).strip(),
                    "AwayTeam": str(away).strip(),
                    "match_id": m.get("id"),
                    "league_id": league_id,
                    "source": "sstats",
                    "odds": _extract_odds(m),
                })
            except Exception:
                continue

        if len(fixtures) >= max_matches:
            break
        time.sleep(0.12)

    # Deduplicate, soonest first
    seen = set()
    unique = []
    for f in sorted(fixtures, key=lambda x: x["Date"]):
        key = (f["Date"], f["HomeTeam"], f["AwayTeam"])
        if key not in seen:
            seen.add(key)
            unique.append(f)

    return unique[:max_matches]


def has_fixtures_on_date(league_id: int, target_date: str) -> tuple:
    """
    Check whether a league has any non-finished fixtures on a given date.
    Returns (has_fixtures, count).
    """
    data = _get("games/list", {"leagueId": league_id, "date": target_date})
    if not data:
        return False, 0

    results = data if isinstance(data, list) else data.get("data") or []
    count = 0
    for m in results:
        try:
            status = str(m.get("statusName") or "").lower()
            if "finish" in status:
                continue
            home_obj = m.get("homeTeam") or {}
            away_obj = m.get("awayTeam") or {}
            home = home_obj.get("name") if isinstance(home_obj, dict) else home_obj
            away = away_obj.get("name") if isinstance(away_obj, dict) else away_obj
            if home and away:
                count += 1
        except Exception:
            continue

    return count > 0, count


def find_leagues_with_matches_today(all_leagues: list, target_date: str = None) -> list:
    """
    Scan every league in the provided list and return only those that have
    fixtures scheduled on target_date (defaults to today UTC).

    Returns list of league dicts augmented with 'today_fixtures' count.
    """
    if target_date is None:
        target_date = datetime.now(timezone.utc).date().strftime("%Y-%m-%d")

    print(f"\n{'='*70}")
    print(f"  SCANNING ALL LEAGUES FOR FIXTURES ON {target_date}")
    print(f"{'='*70}")
    print(f"  Checking {len(all_leagues)} competitions...\n")

    active = []
    for i, lg in enumerate(all_leagues, 1):
        name = lg.get("name", "?")
        country = lg.get("country", "")
        label = f"{name} ({country})" if country else name
        lid = lg.get("id")
        try:
            has, count = has_fixtures_on_date(lid, target_date)
            status = f"{count} match(es)" if has else "none"
            print(f"  [{i:4d}/{len(all_leagues)}] {label:<50} → {status}")
            if has:
                entry = dict(lg)
                entry["today_fixtures"] = count
                entry["enabled"] = True
                active.append(entry)
        except Exception as e:
            print(f"  [{i:4d}/{len(all_leagues)}] {label:<50} → ERROR: {e}")
        time.sleep(0.12)  # be polite – many leagues

    print(f"\n  → Found {len(active)} league(s) with matches today.\n")
    return active


def save_league_history(league_slug: str, matches: list):
    """Save matches to CSV in the format expected by the feature engineer."""
    if not matches:
        return None

    df = pd.DataFrame(matches)
    df = df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].copy()
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    df = df.sort_values("Date").reset_index(drop=True)

    path = RAW_DIR / f"{league_slug}.csv"
    df.to_csv(path, index=False)
    print(f"  Saved {len(df)} matches → {path.name}")
    return path


def download_league_data(league: dict, seasons_back: int = 4):
    """
    Full download pipeline for one league (SStats).
    Pulls recent finished matches only (not the ancient default dump).
    """
    name = league["name"]
    league_id = league["id"]
    slug = league["slug"]

    print(f"\n{'='*60}")
    print(f"DOWNLOADING: {name} (ID: {league_id})")
    print(f"{'='*60}")

    matches = download_finished_matches(
        league_id, max_matches=1500, seasons_back=seasons_back
    )
    print(f"  Finished matches found: {len(matches)}")
    if matches:
        print(f"  Date range: {matches[0]['Date']} → {matches[-1]['Date']}")

    path = save_league_history(slug, matches)
    return path, matches


def download_all_enabled_leagues():
    """Download data for every enabled league in config."""
    leagues = get_enabled_leagues()
    for league in leagues:
        try:
            download_league_data(league)
            time.sleep(0.4)
        except Exception as e:
            print(f"  Error on {league.get('name')}: {e}")
