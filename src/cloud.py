"""Update the picks on GitHub's servers, so the public page works while my computer is off.

.github/workflows/update-picks.yml runs this every few minutes until the day's games are over (see
scripts/cloud_loop.sh). Each run adds
finished games, reads the injury report, updates picks and projections, scores old ones, and writes:

  page.json, state.json   what the page shows and what the next run needs (branch "page", newest only)
  predictions/, results/  the logs and the running score (branch "cloud", with full history)

The logs are separate from the ones my computer keeps on the main branch, so the two never clash.

Usage:
  python src/cloud.py FOLDER       one update; FOLDER holds the last page.json and state.json
  python src/cloud.py --snapshot   from my computer: upload the models and data the job starts from.
                                   Run it after training again, and now and then for corrected stats
"""
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from nba_api.live.nba.endpoints import scoreboard

import box_scores
from dashboard import Dashboard, clean
from share import REPO, public_copy

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "cloud-data"
MODELS = ["game_ridge", "players", "live"]
FAILURES = 6  # this many failed checks in a row turn the job red


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def add_results(state):
    """Add finished games. Look for missed days only if there is a gap, and once a day at most."""
    board = scoreboard.ScoreBoard(timeout=20).get_dict()["scoreboard"]
    newest = pd.read_parquet(ROOT / "data/team_games.parquet", columns=["GAME_DATE"]).GAME_DATE.max()
    gap = (pd.Timestamp(board["gameDate"]) - newest).days > 1 and state.get("searched") != board["gameDate"]
    added = box_scores.update(board=board["games"], search=gap)
    if gap and not added:
        state["searched"] = board["gameDate"]
    return added


def remember(board, page, state):
    """Give a new Dashboard what the last run knew."""
    board.report = state.get("report")
    board.chances = {(g, t, name): p for g, t, name, p in state.get("chances", [])}
    for g in page.get("games", []):
        if g.get("pregame"):
            board.filed[g["id"]] = g["pregame"]["filed"]
            for side in ("home", "away"):
                board.notes[g["id"], g[side]] = g["pregame"].get(f"{side}_note")


def combine(games, page):
    """Today's games, with the last day's results kept until the next ones are in."""
    old = {g["id"]: g for g in [*page.get("games", []), *page.get("earlier", [])] if g["phase"] == "final"}
    games = [old[g["id"]] if g["phase"] == "final" and old.get(g["id"], {}).get("ticks") else g for g in games]
    for g in games:
        if g["phase"] == "final":
            g["label"] = f"Final, {pd.Timestamp(g['tipoff']).tz_convert('America/New_York'):%b %-d}"
    today = {g["id"] for g in games}
    if any(g["phase"] == "final" for g in games):
        return games, []
    return games, [g for i, g in old.items() if i not in today]


def seconds_to_next(games, now=None):
    """How long to wait before the next update. 0 when today's games are over, None when there are none.

    Often during games. Before them only the injury report can change, so every half hour, plus once
    20 minutes before each tip-off, when late scratches are known, and once at tip-off.
    """
    now = now or pd.Timestamp.now(tz="UTC")
    if not games:
        return None
    if any(g["phase"] == "live" for g in games):
        return 120
    # A postponed game never starts, so stop waiting four hours after its tip-off
    tips = [t for g in games if g["phase"] == "before" and (t := pd.Timestamp(g["tipoff"])) > now - pd.Timedelta(hours=4)]
    if not tips:
        return 0
    if min(tips) <= now:  # about to start
        return 120
    checks = [(t - now).total_seconds() - early for t in tips for early in (1200, 0)]
    return int(min(1800, max(120, min(c for c in checks if c > 0))))


def update(folder):
    page, state = read(folder / "page.json"), read(folder / "state.json")
    board = Dashboard()
    board.load_results = lambda: None  # add_results has done it
    remember(board, page, state)
    problems, wait = [], 300
    try:
        added = add_results(state)
    except (Exception, SystemExit) as e:  # play_by_play stops the program when the server refuses
        added = []
        problems.append(f"new results: {type(e).__name__}: {e}")
    board.check()
    if board.error:
        problems.append(board.error)
    if board.context:
        board.context.finished |= {g["id"] for g in [*page.get("games", []), *page.get("earlier", [])] if g["phase"] == "final" and g["ticks"]}
        board.reading.acquire()  # read_live releases it
        board.read_live()
    if board.live_at:
        board.live_due = time.time() + 600  # state() must not start another read
        now = board.state()
        wait = seconds_to_next(now["games"])
        games, earlier = combine(now["games"], page)
        ids = {g["id"] for g in games}
        page = {**public_copy(now, None), "games": games, "earlier": earlier, "record": now["record"],
                "scores": now["scores"] or page.get("scores"),
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        state["chances"] = [[*k, float(v)] for k, v in board.chances.items() if k[0] in ids]
        state["report"] = board.report
        (folder / "page.json").write_text(json.dumps(clean(page), allow_nan=False))
    else:
        problems.append(board.live_error or "no scoreboard")
    state["failures"] = state.get("failures", 0) + 1 if problems else 0
    (folder / "state.json").write_text(json.dumps(clean(state), allow_nan=False))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"added={len(added)}\nfailed={'yes' if state['failures'] >= FAILURES else 'no'}\nwait={'none' if wait is None else wait}\n")
    print(f"report {board.report}, {len(page.get('games', []))} games on the page")
    print("\n".join(f"problem: {p}" for p in problems))


def snapshot():
    """Models, box scores and injury reports as one file on the repository's releases page."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        players = pd.read_parquet(ROOT / "data/player_games.parquet")
        players[players.SEASON >= "1996-97"].to_parquet(tmp / "player_games.parquet", index=False)  # all the models use
        files = {"data/player_games.parquet": tmp / "player_games.parquet"}
        files |= {f"data/{t}.parquet": ROOT / f"data/{t}.parquet" for t in ("team_games", "team_advanced", "injury_history", "injury_games")}
        files |= {f"models/{m}.joblib": ROOT / f"models/{m}.joblib" for m in MODELS}
        with tarfile.open(tmp / "snapshot.tar", "w") as tar:
            for name, path in files.items():
                tar.add(path, name, filter=lambda t: t.replace(uid=0, gid=0, uname="", gname="", deep=False))
        gh = lambda *a: subprocess.run(["gh", "release", *a, "-R", REPO], capture_output=True, text=True)
        if gh("view", RELEASE).returncode:
            made = gh("create", RELEASE, "--title", "Data for the scheduled job", "--latest=false",
                      "--notes", "Trained models and box scores that the update-picks job starts from. Made by src/cloud.py --snapshot.")
            if made.returncode:
                raise SystemExit(made.stderr)
        sent = gh("upload", RELEASE, str(tmp / "snapshot.tar"), "--clobber")
        if sent.returncode:
            raise SystemExit(sent.stderr)
        print(f"uploaded {(tmp / 'snapshot.tar').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    if sys.argv[1:] == ["--snapshot"]:
        snapshot()
    elif len(sys.argv) == 2:
        os.environ["TZ"] = "America/New_York"  # the page shows Eastern times
        time.tzset()
        update(Path(sys.argv[1]))
    else:
        raise SystemExit(__doc__)
