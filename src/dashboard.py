"""A page on your own computer with all three models: pregame picks, live odds and player projections.

Usage: python src/dashboard.py            then open http://127.0.0.1:8765
       python src/dashboard.py --share    also feed the public page, read-only (see share.py)

It replaces tonight.py --watch: it loads new results, scores old predictions, checks the injury
report on demand or every five minutes, and logs predictions the same way. Live scores are read
only while the page is open, every 15 seconds or slower.
"""
import argparse
import json
import math
import signal
import threading
import time
import traceback
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

import fetch_data
import injuries
import live
import player_tonight
import score
import tonight
from features import load

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("dashboard.html")
AUTO_EVERY = 300
STATS = ["MIN", "PTS", "REB", "AST"]


def clean(x):
    """Plain JSON values, with missing numbers as null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


class Dashboard:
    def __init__(self):
        self.working, self.lock = threading.Lock(), threading.Lock()
        self.data = self.context = self.day = None
        self.stage, self.error = "Starting", None
        self.auto, self.next_check = True, 0.0
        self.report = self.checked_at = self.results_through = None
        self.notes, self.filed, self.chances, self.changes = {}, {}, {}, []
        self.games, self.live_at, self.live_due, self.live_failures, self.live_error = [], None, 0.0, 0, None
        self.live_every = 300
        self.scores = None
        self.reading = threading.Lock()
        self.load_results = fetch_data.main  # cloud.py adds results another way

    # Injury report and predictions

    def start(self):
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        self.check()
        while True:
            time.sleep(2)
            if self.auto and time.time() >= self.next_check:
                self.check()

    def check(self):
        """Look for a new injury report and update whatever it changes. One check at a time."""
        if not self.working.acquire(blocking=False):
            return False
        try:
            self.error = None
            self.update()
            self.checked_at = datetime.now()
        except Exception as e:
            traceback.print_exc()
            self.error = f"The check failed ({type(e).__name__}). Showing the last saved predictions."
        finally:
            self.stage, self.next_check = None, time.time() + AUTO_EVERY
            self.working.release()
        return True

    def load_day(self, today):
        """Once a day: new results, scores of earlier predictions, and fresh player histories."""
        self.stage = "Loading the latest results"
        newest = pd.read_parquet(ROOT / "data/team_games.parquet", columns=["GAME_DATE"]).GAME_DATE.max()
        if newest < pd.Timestamp(today - timedelta(days=1)):
            try:
                self.load_results()
            except (Exception, SystemExit) as e:
                self.error = f"Could not load new results ({type(e).__name__}). Using those already downloaded."
        try:
            self.scores = score.main()
        except Exception:
            traceback.print_exc()
        self.stage = "Loading the models"
        self.data, self.context = load(), live.Context()
        self.results_through, self.day = self.data[0].GAME_DATE.max(), today

    def update(self):
        today = datetime.now(injuries.EASTERN).date()
        if self.day != today:
            self.load_day(today)
        self.stage = "Checking the injury report"
        new = tonight.games_left()
        path = injuries.download_latest()
        first, self.report = self.report is None, path.stem
        if new.empty:
            return
        self.stage = "Updating the picks"
        out, notes, chances = tonight.predict(new, self.data, path)
        before = tonight.last_saved()
        news = tonight.changed(out, before)
        tonight.save(news)
        moved = {k: (self.chances.get(k), v) for k, v in chances.items()}
        moved = {k: v for k, v in moved.items() if v[0] is not None and abs(v[1] - v[0]) >= .1}
        teams = new.drop_duplicates("TEAM_ID").set_index("TEAM_ID").TEAM_ABBREVIATION.to_dict()
        if not first:
            self.record_changes(news, before, moved, teams)
        with self.lock:
            self.notes.update(notes)
            self.chances.update(chances)
            for g in out.itertuples():
                self.filed[g.game_id] = {"home": bool(g.home_report_in), "away": bool(g.away_report_in)}
            for g in new.itertuples():
                self.notes[g.GAME_ID, g.TEAM_ABBREVIATION] = notes[g.GAME_ID, g.TEAM_ID]
        logged = self.last_projections()
        done = logged[logged.injury_report == path.stem] if first else logged
        if moved or set(new.GAME_ID) - set(done.GAME_ID):
            self.stage = "Updating the player projections"
            player_tonight.save(player_tonight.project_games(new, self.data, path))
        if not self.live_failures:
            self.live_due = 0

    def record_changes(self, news, before, moved, teams):
        now = f"{datetime.now():%-I:%M %p}"
        for g in news.itertuples():
            old = before.home_win_report.get(g.game_id)
            people = [f"{name} ({teams[t]}): {a:.0%} to {b:.0%} chance of sitting out"
                      for (gid, t, name), (a, b) in moved.items() if gid == g.game_id]
            if old is not None and (people or abs(old - g.home_win_report) >= .005):
                self.changes.insert(0, {"at": now, "game": f"{g.away_team} at {g.home_team}", "home": g.home_team,
                                        "from": old, "to": g.home_win_report, "people": people})
        del self.changes[30:]

    @staticmethod
    def last_projections():
        """Each game's newest set of projections. Players ruled out since then drop off."""
        if not player_tonight.LOG.exists():
            return pd.DataFrame(columns=["GAME_ID", "injury_report", "predicted_at_utc", "team"])
        d = pd.read_csv(player_tonight.LOG, dtype={"GAME_ID": str})
        return d[d.predicted_at_utc == d.groupby("GAME_ID").predicted_at_utc.transform("max")]

    # Live odds

    def refresh_live(self):
        """Read the scoreboard if it is time, without making the page wait."""
        if self.context is None or time.time() < self.live_due or not self.reading.acquire(blocking=False):
            return
        threading.Thread(target=self.read_live, daemon=True).start()

    def read_live(self):
        try:
            self.games, self.live_at = live.read_games(self.context), datetime.now()
            self.live_failures, self.live_error = 0, None
            soon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=10)
            busy = any(g["phase"] == "live" or g["phase"] == "before" and pd.Timestamp(g["tipoff"]) < soon for g in self.games)
            playing = sum(g["phase"] == "live" for g in self.games)
            wait = max(15, 3 * (playing + 1)) if busy else 300  # at most 20 requests a minute
            self.live_every = wait
        except Exception as e:  # wait longer each time: the server blocks eager clients
            self.live_failures += 1
            wait = min(30 * 2 ** self.live_failures, 600)
            self.live_error = f"Live scores did not load ({type(e).__name__}). Trying again in {max(1, round(wait / 60))} min."
        finally:
            self.live_due = time.time() + wait
            self.reading.release()

    def ticks(self, g):
        """[[seconds played, home chance, away score, home score, play], ...] from tip-off to now."""
        known = dict(self.context.ticks.get(g["id"], {})) if self.context else {}
        rows = [[t, *v] for t, v in sorted(known.items()) if v[0] is not None]
        if g["phase"] == "live" and g["home_win"] is not None:
            rows = [x for x in rows if x[0] <= g["elapsed"]]
            rows.append([g["elapsed"], g["home_win"], g["away_score"], g["home_score"], ""])
        return rows

    def player_rows(self, g, mine):
        """Projections with real numbers beside them, then anyone else who has played."""
        recent, rows = self.context.recent if self.context else {}, {"away": [], "home": []}
        for side in rows:
            seen = set()
            for p in mine[mine.team == g[side]].sort_values("MIN", ascending=False).itertuples():
                seen.add(int(p.PLAYER_ID))
                rows[side].append({"name": p.PLAYER_NAME, "sit": p.sit, "so_far": g["box"].get(int(p.PLAYER_ID)),
                                   "recent": recent.get(p.PLAYER_ID),
                                   **{c.lower(): [getattr(p, c), getattr(p, f"{c}_low"), getattr(p, f"{c}_high")] for c in STATS}})
            for pid, x in g["box"].items():
                if x["side"] == side and pid not in seen and x["min"] + x["pts"] > 0:
                    rows[side].append({"name": x["name"], "sit": 0, "so_far": x, "recent": recent.get(pid)})
        return rows

    def state(self):
        self.refresh_live()
        saved, people = tonight.last_saved(), self.last_projections()
        games = []
        with self.lock:
            for g in self.games:
                d = {k: v for k, v in g.items() if k != "box"}
                if g["id"] in saved.index:
                    s = saved.loc[g["id"]]
                    d["pregame"] = {"home_win": s.home_win_report, "margin": s.margin_report,
                                    "report": s.injury_report, "at": s.predicted_at_utc,
                                    "filed": self.filed.get(g["id"], {"home": bool(s.home_report_in), "away": bool(s.away_report_in)}),
                                    "home_note": self.notes.get((g["id"], g["home"])), "away_note": self.notes.get((g["id"], g["away"]))}
                d["ticks"] = self.ticks(g)
                d["players"] = self.player_rows(g, people[people.GAME_ID == g["id"]])
                games.append(d)
        clock = lambda t: f"{t:%-I:%M %p}" if t else None
        report = datetime.strptime(self.report, "%Y-%m-%d_%I_%M%p") if self.report else None
        return clean({
            "stage": self.stage, "error": self.error, "auto": self.auto, "report": clock(report),
            "checked": clock(self.checked_at), "live_at": f"{self.live_at:%-I:%M:%S %p}" if self.live_at else None,
            "live_error": self.live_error, "live_every": self.live_every, "results": f"{self.results_through:%B %-d}" if self.results_through is not None else None,
            "day": f"{self.day:%A, %B %-d}" if self.day else None, "games": games, "changes": self.changes,
            "record": score.RECORD.read_text() if score.RECORD.exists() else "", "scores": self.scores})


class Handler(BaseHTTPRequestHandler):
    board, hosts = None, ()

    def reply(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        for k, v in (("Content-Type", kind + "; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        """Only this computer's own page may talk to the server."""
        if self.headers.get("Host") in self.hosts:
            return True
        self.reply(403, {"error": "open the page at http://127.0.0.1"})
        return False

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/":
            self.reply(200, PAGE.read_bytes(), "text/html")
        elif self.path == "/api/state":
            self.reply(200, self.board.state())
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return
        if self.headers.get("X-Dashboard") != "1":  # other websites cannot send this header here
            return self.reply(403, {"error": "missing header"})
        if self.path == "/api/check":
            if not self.board.working.locked():
                self.board.stage = "Checking the injury report"
                threading.Thread(target=self.board.check, daemon=True).start()
            self.reply(202, {"ok": True})
        elif self.path in ("/api/auto/on", "/api/auto/off"):
            self.board.auto = self.path.endswith("on")
            self.board.next_check = time.time() + AUTO_EVERY
            self.reply(200, {"auto": self.board.auto})
        else:
            self.reply(404, {"error": "not found"})

    def log_message(self, *args):
        pass


def serve(board, port, share=False):
    Handler.board, Handler.hosts = board, (f"127.0.0.1:{port}", f"localhost:{port}")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        raise SystemExit(f"Port {port} is in use. If the dashboard is already running, open http://127.0.0.1:{port}")
    print(f"Dashboard: http://127.0.0.1:{port}   (Ctrl+C to stop)", flush=True)
    board.start()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))  # stop cleanly
    feed = None
    if share:
        from share import Feed
        feed = Feed(board)
        feed.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if feed:
            feed.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--share", action="store_true", help="feed the public page while this runs")
    args = parser.parse_args()
    serve(Dashboard(), args.port, args.share)
