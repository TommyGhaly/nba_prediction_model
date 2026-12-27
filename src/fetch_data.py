"""Download NBA game logs from stats.nba.com and cache them as parquet.

Tables written to data/:
  team_games.parquet     one row per team per game, box score,      1946-47 on
  player_games.parquet   one row per player per game, box score,    1946-47 on
  team_advanced.parquet  one row per team per game, ratings/pace,   1996-97 on

Raw per-season files live in data/raw/. Finished seasons are never re-fetched;
the current season is refreshed on every run.  Usage: python src/fetch_data.py
"""
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, teamgamelogs

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
# stats.nba.com stops answering after a burst of roughly 40 requests, so requests
# are spaced out, and one timeout pauses every worker.
WORKERS = 3
INTERVAL = 1.0  # seconds between request starts, across all workers
COOLDOWN = 60
RETRIES = 5
TIMEOUT = 20

TEXT = {"SEASON_ID", "SEASON", "SEASON_TYPE", "GAME_ID", "GAME_DATE", "MATCHUP", "WL",
        "TEAM_ABBREVIATION", "TEAM_NAME", "PLAYER_NAME"}


class Pacer:
    def __init__(self):
        self.lock, self.next_start = threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            start = max(time.monotonic(), self.next_start)
            self.next_start = start + INTERVAL + random.random() * 0.3
        time.sleep(max(0, start - time.monotonic()))

    def cool_down(self, seconds):
        with self.lock:
            self.next_start = max(self.next_start, time.monotonic() + seconds)


PACER = Pacer()


def season_label(start):
    return f"{start}-{(start + 1) % 100:02d}"


def current_start_year():
    today = date.today()
    return today.year if today.month >= 10 else today.year - 1


def season_types(start):
    types = ["Regular Season", "Playoffs"]
    if start >= 2019:
        types.append("PlayIn")
    if start >= 2023:
        types.append("IST")  # NBA Cup; the final is not a regular-season game
    return types


def request(table, start, season_type):
    season = season_label(start)
    if table == "team_advanced":
        ep = teamgamelogs.TeamGameLogs(
            season_nullable=season, season_type_nullable=season_type,
            measure_type_player_game_logs_nullable="Advanced", timeout=TIMEOUT)
    else:
        ep = leaguegamelog.LeagueGameLog(
            season=season, season_type_all_star=season_type,
            player_or_team_abbreviation="P" if table == "player_games" else "T",
            timeout=TIMEOUT)
    df = ep.get_data_frames()[0]
    # *_RANK columns rank a game against the full season, i.e. they use the future.
    df = df[[c for c in df.columns if not c.endswith("_RANK")]]
    df = df.drop(columns=["VIDEO_AVAILABLE", "AVAILABLE_FLAG"], errors="ignore")
    df = df.rename(columns={"SEASON_YEAR": "SEASON"})
    df["SEASON"] = season
    df["SEASON_TYPE"] = season_type
    for c in df.columns.difference(list(TEXT)):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in ("TEAM_ID", "PLAYER_ID"):
        if c in df:
            df[c] = df[c].astype("int64")
    for c in TEXT & set(df.columns):
        df[c] = df[c].astype("string")
    return df


def fetch(job):
    table, start, season_type = job
    path = RAW / table / f"{season_label(start)}_{season_type.replace(' ', '')}.parquet"
    if path.exists() and start < current_start_year():
        return "cached"
    for attempt in range(RETRIES):
        PACER.wait()
        try:
            df = request(*job)
            break
        except Exception as e:
            print(f"retry {attempt + 1} {job}: {type(e).__name__}", flush=True)
            if attempt == RETRIES - 1:
                raise
            PACER.cool_down(COOLDOWN * (attempt + 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return "fetched"


def combine(table):
    frames = [pd.read_parquet(p) for p in sorted((RAW / table).glob("*.parquet"))]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    df = df[df["WL"].notna()]  # cancelled or unfinished games have no winner
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"].str[:10])
    # The IST feed can repeat regular-season games: keep the regular-season copy.
    order = {"Regular Season": 0, "Playoffs": 1, "PlayIn": 2, "IST": 3}
    keys = ["GAME_ID", "TEAM_ID"] + (["PLAYER_ID"] if "PLAYER_ID" in df else [])
    df = (df.assign(_o=df["SEASON_TYPE"].map(order)).sort_values("_o", kind="stable")
            .drop_duplicates(keys).drop(columns="_o")
            .sort_values(["GAME_DATE"] + keys, ignore_index=True))
    df.to_parquet(DATA / f"{table}.parquet", index=False)
    print(f"{table}: {len(df):,} rows, {df.SEASON.min()} to {df.SEASON.max()}", flush=True)


def main():
    now = current_start_year()
    jobs = [(t, y, s) for t, first in
            (("team_games", 1946), ("team_advanced", 1996), ("player_games", 1946))
            for y in range(first, now + 1) for s in season_types(y)]
    failed, done = [], 0
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(fetch, j): j for j in jobs}
        for f in as_completed(futures):
            done += 1
            if f.exception():
                failed.append(futures[f])
                print("FAILED", futures[f], repr(f.exception())[:200], flush=True)
            if done % 25 == 0:
                print(f"{done}/{len(jobs)}", flush=True)
    for t in ("team_games", "team_advanced", "player_games"):
        combine(t)
    if failed:
        sys.exit(f"{len(failed)} requests failed; re-run to retry only those.")


if __name__ == "__main__":
    main()
