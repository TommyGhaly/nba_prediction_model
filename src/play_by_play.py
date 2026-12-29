"""Download and cache raw play-by-play, one compressed file per game."""
import argparse
import gzip
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from nba_api.live.nba.endpoints import playbyplay

FOLDER = Path(__file__).resolve().parents[1] / "data/play_by_play"
# This server also runs the live scoreboard, and it blocked us after about 700 requests at
# 2 a second. Go slowly, stop at the first refusal, and do not download during games.
INTERVAL = 3.0  # seconds between requests; --every changes it for one run
_last_request = 0.0


def clock_seconds(text):
    """'PT07M12.50S' is 432.5 seconds. An empty clock means the period is over."""
    m = re.fullmatch(r"PT(\d+)M([\d.]+)S", (text or "").strip())
    return int(m[1]) * 60 + float(m[2]) if m else 0.0


def seconds_left(period, clock):
    """Seconds until the end of regulation, or of the current overtime."""
    return clock_seconds(clock) + max(0, 4 - period) * 720


def pause():
    """Wait until the next request to this server is allowed."""
    global _last_request
    time.sleep(max(0.0, _last_request + INTERVAL - time.monotonic()))
    _last_request = time.monotonic()


def actions(game_id):
    """Every event in a finished game, from the cache if it is there."""
    path = FOLDER / f"{game_id}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    for attempt in range(4):
        pause()
        try:
            data = playbyplay.PlayByPlay(game_id, timeout=20).get_dict()["game"]["actions"]
            break
        except json.JSONDecodeError:
            raise SystemExit(f"the server refused {game_id}; stop, wait an hour or more, then run again")
        except Exception as e:
            print(f"retry {game_id}: {type(e).__name__}", flush=True)
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))
    FOLDER.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data).encode()))
    tmp.replace(path)
    return data


def minute_snapshots(game_id):
    """The score at the start of every minute: what a viewer knew at that moment."""
    e = pd.DataFrame([{"period": a["period"], "clock": clock_seconds(a["clock"]),
                       "home": int(a["scoreHome"]), "away": int(a["scoreAway"])} for a in actions(game_id)])
    rows = []
    for period in range(1, e.period.max() + 1):
        for left in range(720 if period <= 4 else 300, 0, -60):
            seen = e[(e.period < period) | ((e.period == period) & (e.clock > left))]
            home, away = (seen.home.max(), seen.away.max()) if len(seen) else (0, 0)
            rows.append({"game_id": game_id, "period": period, "clock": left,
                         "seconds_left": left + max(0, 4 - period) * 720, "lead": home - away})
    return pd.DataFrame(rows).assign(final_margin=e.home.max() - e.away.max())


def download(seasons):
    """Fetch every game of the seasons given, one at a time. Safe to stop and restart."""
    games = pd.read_parquet(FOLDER.parent / "features/games.parquet", columns=["game_id", "season"])
    wanted = [g for g in games[games.season.isin(seasons)].game_id if not (FOLDER / f"{g}.json.gz").exists()]
    print(f"{len(wanted)} games to download", flush=True)
    for i, game_id in enumerate(wanted, 1):
        actions(game_id)
        if i % 100 == 0 or i == len(wanted):
            print(f"{i}/{len(wanted)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seasons", nargs="*", default=["2022-23", "2023-24", "2024-25"])
    parser.add_argument("--every", type=float, default=INTERVAL, metavar="SECONDS")
    args = parser.parse_args()
    if "2025-26" in args.seasons:
        sys.exit("2025-26 is held back for the live model's final test")
    INTERVAL = args.every
    download(args.seasons)
