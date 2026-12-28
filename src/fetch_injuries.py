"""Download past injury reports and keep the newest one printed before each game.

  data/injury_reports/history/  one PDF per game day, plus earlier ones for afternoon games
  data/injury_history.parquet   one row per listed player per game
  data/injury_games.parquet     one row per team per game: was its report in, and when

Usage: python src/fetch_injuries.py [--sample]
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import pandas as pd
import requests

from injuries import EASTERN, FOLDER, URL, read_report

HISTORY = FOLDER / "history"
TEAM_GAMES = FOLDER.parents[0] / "team_games.parquet"
FIRST_DAY = "2018-12-17"  # reports are not online before about this date
INTERVAL = 0.5  # seconds between requests; these are static files
MAX_ABSENT = 8  # the server answers 403 for "missing" and "blocked" alike, so stop on a streak


def names(day, hour):
    """Possible file names for a report. The style changed in late 2025."""
    t = pd.Timestamp(day) + pd.Timedelta(hours=hour)
    old, new = t.strftime("%Y-%m-%d_%I%p"), t.strftime("%Y-%m-%d_%I_%M%p")
    if t < pd.Timestamp("2025-12-01"):
        return [old]
    return [new] if t > pd.Timestamp("2026-01-15") else [new, old]


def path_for(day, hour):
    return HISTORY / f"{pd.Timestamp(day):%Y-%m-%d}_{hour:02d}00.pdf"


def fetch(session, day, hour):
    """Return 'cached', 'fetched' or 'absent'."""
    path = path_for(day, hour)
    if path.exists():
        return "cached"
    for name in names(day, hour):
        for attempt in range(4):
            time.sleep(INTERVAL)
            try:
                r = session.get(URL.format(name), timeout=20)
            except requests.RequestException as e:
                print(f"retry {name}: {type(e).__name__}", flush=True)
                time.sleep(30 * (attempt + 1))
                continue
            if r.status_code in (429, 500, 502, 503):
                print(f"retry {name}: HTTP {r.status_code}", flush=True)
                time.sleep(60 * (attempt + 1))
                continue
            break
        else:
            raise RuntimeError(f"gave up on {name}")
        if r.ok and r.content.startswith(b"%PDF"):
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return "fetched"
    return "absent"


def game_days():
    days = pd.read_parquet(TEAM_GAMES, columns=["GAME_DATE"]).GAME_DATE.drop_duplicates().sort_values()
    yesterday = pd.Timestamp(datetime.now(EASTERN).date()) - timedelta(days=1)
    return days[days.between(FIRST_DAY, yesterday)].tolist()


def download(jobs):
    HISTORY.mkdir(parents=True, exist_ok=True)
    counts, absent, streak = {}, [], 0
    with requests.Session() as session:
        for i, (day, hour) in enumerate(jobs, 1):
            result = fetch(session, day, hour)
            counts[result] = counts.get(result, 0) + 1
            streak = streak + 1 if result == "absent" else 0
            if streak >= MAX_ABSENT:
                raise SystemExit(f"stopped: {streak} reports in a row missing, up to {day:%Y-%m-%d}")
            if result == "absent":
                absent.append(f"{day:%Y-%m-%d} {hour}:00")
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {counts}", flush=True)
    if absent:
        print("not online:", ", ".join(absent), flush=True)


def tip_time(date, text):
    """Reports print '07:30(ET)' with no AM or PM. Only 11:xx is a morning start."""
    hour, minute = int(text[:2]), int(text[3:5])
    hour += 12 if hour < 11 else 0
    return date + pd.Timedelta(hours=hour, minutes=minute)


def read_one(path):
    players, pending = read_report(path)
    out = []
    for d, waiting in ((players, False), (pending, True)):
        d = d.assign(waiting=waiting, file=path.stem)
        d["tip"] = [tip_time(x, t) for x, t in zip(d.date, d.time)]
        out.append(d)
    rows = pd.concat(out, ignore_index=True)
    return rows.astype({"issued": "datetime64[us]", "date": "datetime64[us]", "tip": "datetime64[us]"})


def read_all():
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(read_one, sorted(HISTORY.glob("*.pdf")), chunksize=8))
    return pd.concat(parts, ignore_index=True)


def fetch_early(rows):
    """For afternoon games, find a report printed the same day but before tip-off."""
    usable = rows[rows.issued < rows.tip].groupby(["date", "matchup"]).issued.max().rename("newest")
    games = rows.groupby(["date", "matchup"]).tip.first().to_frame().join(usable)
    stale = games[(games.tip.dt.hour < 18) & ~(games.newest.dt.normalize() == games.tip.dt.normalize())]
    tips = sorted(stale.tip.unique())
    print(f"{len(stale)} afternoon games need a same-day report, at {len(tips)} distinct times", flush=True)
    HISTORY.mkdir(parents=True, exist_ok=True)
    missed = []
    with requests.Session() as session:
        for i, tip in enumerate(map(pd.Timestamp, tips), 1):
            day = tip.normalize()
            tries = [(day, h) for h in range(tip.hour - 1, 10, -1)] + [(day - pd.Timedelta(days=1), 20)]
            for when, hour in tries:
                if fetch(session, when, hour) != "absent":
                    if read_one(path_for(when, hour)).issued.min() < tip:
                        break
            else:
                missed.append(str(tip))
            if i % 50 == 0 or i == len(tips):
                print(f"early games {i}/{len(tips)}", flush=True)
    if missed:
        print("no earlier report for:", ", ".join(missed), flush=True)


def newest_before_tip(rows):
    """Keep, for each team and game, only the last report printed before tip-off."""
    rows = rows[rows.issued < rows.tip]
    key = ["date", "matchup", "team_key"]
    return rows[rows.issued == rows.groupby(["date", "matchup"]).issued.transform("max")].drop_duplicates(
        key + ["player_key"]).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true", help="only about 20 evenly spaced days")
    sample = parser.parse_args().sample
    days = game_days()
    if sample:
        days = days[:2] + days[60::len(days) // 18]
    download([(d, 17) for d in days])
    if not sample:
        fetch_early(read_all())
        rows = newest_before_tip(read_all())
        teams = rows.groupby(["date", "matchup", "team_key"], as_index=False).agg(
            waiting=("waiting", "max"), issued=("issued", "max"), tip=("tip", "first"))
        # Games moved at short notice leave a team listed twice in a day: keep the one it filed for.
        teams = teams.sort_values("waiting", kind="stable").drop_duplicates(["date", "team_key"])
        rows[~rows.waiting].drop(columns="waiting").to_parquet(FOLDER.parents[0] / "injury_history.parquet", index=False)
        teams.to_parquet(FOLDER.parents[0] / "injury_games.parquet", index=False)
        print(f"{(~rows.waiting).sum():,} player listings for {len(teams):,} team-games")
