"""Download and cache raw play-by-play, one compressed file per game."""
import gzip
import json
import re
import time
from pathlib import Path

import pandas as pd
from nba_api.live.nba.endpoints import playbyplay

FOLDER = Path(__file__).resolve().parents[1] / "data/play_by_play"
INTERVAL = 0.7


def clock_seconds(text):
    """'PT07M12.50S' is 432.5 seconds. An empty clock means the period is over."""
    m = re.fullmatch(r"PT(\d+)M([\d.]+)S", (text or "").strip())
    return int(m[1]) * 60 + float(m[2]) if m else 0.0


def seconds_left(period, clock):
    """Seconds until the end of regulation, or of the current overtime."""
    return clock_seconds(clock) + max(0, 4 - period) * 720


def actions(game_id):
    """Every event in a finished game, from the cache if it is there."""
    path = FOLDER / f"{game_id}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    for attempt in range(4):
        time.sleep(INTERVAL)
        try:
            data = playbyplay.PlayByPlay(game_id, timeout=20).get_dict()["game"]["actions"]
            break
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
