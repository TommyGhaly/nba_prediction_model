"""Check which NBA sites answer from this machine: one request each, no retries.

Usage: python scripts/check_nba_access.py
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from nba_api.live.nba.endpoints import boxscore, playbyplay, scoreboard
from nba_api.stats.endpoints import leaguegamelog, teamgamelogs

GAME, SEASON = "0022600458", "2026-27"
REPORT = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-28_08_45PM.pdf"


def injury_report():
    r = requests.get(REPORT, timeout=30)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("the answer is not a PDF")
    return f"{len(r.content):,} bytes"


def rows(endpoint):
    n = len(endpoint.get_data_frames()[0])
    if not n:
        raise ValueError("the table is empty")
    return f"{n:,} rows"


CHECKS = {
    "injury report": injury_report,
    "live scoreboard": lambda: f'{len(scoreboard.ScoreBoard(timeout=30).get_dict()["scoreboard"]["games"])} games',
    "live box score": lambda: boxscore.BoxScore(GAME, timeout=30).get_dict()["game"]["gameStatusText"],
    "live play-by-play": lambda: f'{len(playbyplay.PlayByPlay(GAME, timeout=30).get_dict()["game"]["actions"])} events',
    "game results": lambda: rows(leaguegamelog.LeagueGameLog(season=SEASON, timeout=30)),
    "advanced team stats": lambda: rows(teamgamelogs.TeamGameLogs(
        season_nullable=SEASON, measure_type_player_game_logs_nullable="Advanced", timeout=30)),
}


def run(name):
    start = time.time()
    try:
        ok, result = True, f"OK      {CHECKS[name]()}"
    except Exception as e:
        ok, result = False, f"FAILED  {type(e).__name__}: {str(e)[:150]}"
    print(f"{name:<20} {time.time() - start:5.1f}s  {result}", flush=True)
    return ok


def main():
    with ThreadPoolExecutor(len(CHECKS)) as pool:
        answered = sum(pool.map(run, CHECKS))
    print(f"{answered} of {len(CHECKS)} answered")
    return len(CHECKS) - answered


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
