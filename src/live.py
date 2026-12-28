"""Live win odds while games are being played.

The trained model (live_model.py) uses the score, time left, pregame prediction, possession, fouls,
lineups and player form. If play-by-play is missing or a game is in overtime, it falls back to a
simple formula that needs only the score, the time left and the pregame prediction.

In the simple formula the lead is treated as a random walk: the pregame margin arrives evenly over the game, and
the uncertainty shrinks with the square root of the time left. Scores swing more late in games
than a plain random walk allows, so the spread widens as time runs down.

Usage:
  python src/live.py               odds for today's games now
  python src/live.py --watch 30    refresh every 30 seconds until all games end
  python src/live.py --fit         refit how much the spread widens, on earlier seasons
  python src/live.py --backtest    replay past games to check the odds
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nba_api.live.nba.endpoints import boxscore, playbyplay, scoreboard
from scipy.stats import norm

import evaluation as ev
import game_model as gm
from game_state import GameState, elapsed_at, in_order, starters
from play_by_play import clock_seconds, minute_snapshots, seconds_left

ROOT = Path(__file__).resolve().parents[1]
GAME_SECONDS = 48 * 60
SAMPLE_GAMES = 120
FIT_SEASONS, FIT_GAMES = ["2020-21", "2021-22", "2022-23"], 200
LATE_SPREAD = 0.4  # extra spread by the final buzzer, as a share; from --fit


def live_win_probability(lead, seconds, pregame_margin, spread, late=None):
    """Chance the home team wins. A tie with no time left is 50%: overtime."""
    t = np.asarray(seconds, float) / GAME_SECONDS
    expected = np.asarray(lead, float) + np.asarray(pregame_margin, float) * t
    late = LATE_SPREAD if late is None else late
    wide = spread * (1 + late * (1 - np.minimum(t, 1)))
    return norm.cdf(expected / (wide * np.sqrt(np.maximum(t, 1e-9))))


def fair_odds(p):
    """American odds with no bookmaker margin, for example -150 or +150."""
    p = min(max(p, .001), .999)
    return f"{-100 * p / (1 - p):+.0f}" if p >= .5 else f"{100 * (1 - p) / p:+.0f}"


def pregame_predictions():
    """The last margin saved before tip-off for each game."""
    path = ROOT / "predictions/log.csv"
    if not path.exists():
        return {}
    log = pd.read_csv(path, dtype={"game_id": str}).sort_values("predicted_at_utc")
    return log.drop_duplicates("game_id", keep="last").set_index("game_id").margin_report.to_dict()


class Context:
    """What does not change during the evening: models and each player's normal level."""

    def __init__(self):
        from availability import load_players
        from live_features import norms_now
        self.spread = joblib.load(ROOT / "models/game_ridge.joblib")["spread"]
        path = ROOT / "models/live.joblib"
        self.model = joblib.load(path) if path.exists() else None
        players = load_players(pd.read_parquet(ROOT / "data/team_games.parquet"))
        self.norms = norms_now(players)
        self.names = players.drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID").PLAYER_NAME.to_dict()
        ten = players.sort_values("GAME_DATE").groupby("PLAYER_ID").tail(10).groupby("PLAYER_ID")
        self.recent = ten[["FGM", "FGA", "FG3M", "FG3A", "STL", "BLK"]].mean().round(2).to_dict("index")  # last 10 games
        self.lineups, self.ticks, self.finished, self.boxes = {}, {}, set(), {}

    def lineup(self, game_id, events):
        """Announced starters, from the box score once per game."""
        if game_id not in self.lineups:
            box = boxscore.BoxScore(game_id, timeout=15).get_dict()["game"]
            first = {box[s]["teamId"]: {p["personId"] for p in box[s]["players"] if p.get("starter") == "1"}
                     for s in ("homeTeam", "awayTeam")}
            if any(len(x) != 5 for x in first.values()):
                return starters(events)
            self.lineups[game_id] = first
        return self.lineups[game_id]


def add_ticks(context, g, margin, events, lineup):
    """Odds after every score change so far: {seconds played: [chance, away, home, play]}.

    Like the ticks of a share price. Only new or corrected moments are worked out again.
    """
    from live_features import current
    from live_model import chance
    ids, known = (g["homeTeam"]["teamId"], g["awayTeam"]["teamId"]), context.ticks.setdefault(g["gameId"], {})
    moments, score = {}, (0, 0)
    for e in in_order(events):
        now = int(e["scoreHome"]), int(e["scoreAway"])
        if now != score:
            at = elapsed_at(e["period"], clock_seconds(e["clock"]))
            moments[at] = now, seconds_left(e["period"], e["clock"]), e["period"], e.get("description") or ""
            score = now
    for at in set(known) - set(moments):
        del known[at]
    rows, times = [], []
    for at, (now, left, period, text) in moments.items():
        if at in known and known[at][1:] == [now[1], now[0], text]:
            continue
        known[at] = [None, now[1], now[0], text]
        if context.model and period <= 4 and left > 0:
            row, _ = current(events, *ids, context.norms, lineup, at, now)
            rows.append({**row, "pregame": margin})
            times.append(at)
        else:
            known[at][0] = float(live_win_probability(now[0] - now[1], left, margin, context.spread))
    if rows:
        for at, p in zip(times, chance(context.model, pd.DataFrame(rows))):
            known[at][0] = float(p)


def trained_odds(context, g, margin, left, events=None, lineup=None):
    """(chance the home team wins, the rebuilt game) from the trained model."""
    from live_features import current
    from live_model import chance
    if events is None:
        events = playbyplay.PlayByPlay(g["gameId"], timeout=15).get_dict()["game"]["actions"]
        lineup = context.lineup(g["gameId"], events)
        try:
            add_ticks(context, g, margin, events, lineup)
        except Exception as e:  # the chart is extra; the odds must not depend on it
            print(f"chart for {g['gameId']} failed: {type(e).__name__}: {e}")
    home, away = g["homeTeam"], g["awayTeam"]
    row, state = current(events, home["teamId"], away["teamId"], context.norms, lineup, GAME_SECONDS - left,
                         (home["score"], away["score"]))
    p = float(chance(context.model, pd.DataFrame([{**row, "pregame": margin}]))[0])
    if not 0 <= p <= 1:
        raise ValueError("no usable probability")
    return p, state


def player_notes(context, state):
    """Players far from their normal, in foul trouble, or off the court unusually long."""
    from live_features import production
    hot, cold, fouls, away = [], [], [], []
    for p in state.team_of:
        n, stats = context.norms.get(p), state.stats.get(p)
        if n is None or n["minutes"] < 20:
            continue
        name, played = context.names.get(p, str(p)), state.seconds[p] / 60
        heat = (production(stats) if stats else 0) - n["form"] * played
        if played >= 5 and abs(heat) >= 6:
            (hot if heat > 0 else cold).append((abs(heat), name))
        if stats and stats["PF"] >= 2 + state.time // 720 and stats["PF"] >= 3:
            fouls.append((stats["PF"], f"{name} ({stats['PF']})"))
        rest = (state.time - state.last_seen.get(p, 0)) / 60
        if rest >= 12:
            away.append((rest, f"{name} ({rest:.0f} min)"))
    parts = [f"{label}: " + ", ".join(x for _, x in sorted(items, reverse=True)[:4])
             for label, items in (("above normal", hot), ("below normal", cold), ("foul trouble", fouls),
                                  ("off the court", away)) if items]
    return "; ".join(parts)


def box_score(context, state):
    """What each player has done so far: {player: {side, name, min, pts, reb, ...}}."""
    out = {}
    for p, team in list(state.team_of.items()):
        x = state.stats[p]
        out[int(p)] = {"side": "home" if team == state.teams[0] else "away", "name": context.names.get(p, f"Player {p}"),
                       "on": p in state.court[team], "min": round(state.seconds[p] / 60), "pts": x["PTS"],
                       "reb": x["OREB"] + x["DREB"], "ast": x["AST"], "stl": x["STL"], "blk": x["BLK"], "tov": x["TOV"],
                       "fouls": x["PF"], "fgm": x["FGM"], "fga": x["FGA"], "fg3m": x["FG3M"], "fg3a": x["FG3A"],
                       "ftm": x["FTM"], "fta": x["FTA"]}
    return out


def read_games(context):
    """Every game today with its current odds. Also logs the odds of games in progress."""
    pregame = pregame_predictions()  # read every time, so new injury reports show up
    rows, log = [], []
    for g in scoreboard.ScoreBoard(timeout=20).get_dict()["scoreboard"]["games"]:
        home, away = g["homeTeam"], g["awayTeam"]
        margin, started = pregame.get(g["gameId"]), g["gameStatus"] == 2
        d = {"id": g["gameId"], "phase": {1: "before", 2: "live", 3: "final"}[g["gameStatus"]],
             "status": g["gameStatusText"].strip(), "tipoff": g["gameTimeUTC"],
             "home": home["teamTricode"], "away": away["teamTricode"],
             "home_name": f"{home.get('teamCity', '')} {home.get('teamName', '')}".strip(),
             "away_name": f"{away.get('teamCity', '')} {away.get('teamName', '')}".strip(),
             "home_score": home["score"], "away_score": away["score"], "margin": margin, "elapsed": None,
             "home_win": None, "how": None, "problem": None, "notes": "", "box": {}}
        rows.append(d)
        if d["phase"] == "final":
            if margin is not None and g["gameId"] not in context.finished:
                try:  # once, so a finished game keeps its full chart
                    events = playbyplay.PlayByPlay(g["gameId"], timeout=15).get_dict()["game"]["actions"]
                    lineup = context.lineup(g["gameId"], events)
                    add_ticks(context, g, margin, events, lineup)
                    state = GameState(home["teamId"], away["teamId"], lineup)
                    for e in in_order(events):
                        state.update(e)
                    context.boxes[g["gameId"]] = box_score(context, state)
                except Exception as e:
                    print(f"chart for {g['gameId']} failed: {type(e).__name__}")
                context.finished.add(g["gameId"])
            d["box"] = context.boxes.get(g["gameId"], {})
            continue
        left = seconds_left(g["period"], g["gameClock"]) if started else GAME_SECONDS
        lead = home["score"] - away["score"] if started else 0
        d["home_win"] = float(live_win_probability(lead, left, margin or 0, context.spread))
        d["how"] = "simple" if started else "pregame"
        if started:
            d["elapsed"] = elapsed_at(g["period"], clock_seconds(g["gameClock"]))
        if started and context.model and g["period"] <= 4 and left > 0:
            try:
                d["home_win"], state = trained_odds(context, g, margin or 0, left)
                d["how"], d["notes"] = "trained", player_notes(context, state)
                d["box"] = box_score(context, state)
            except Exception as e:
                d["problem"] = type(e).__name__
        if started:
            log.append({"seen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "game_id": g["gameId"], "period": g["period"], "seconds_left": left, "lead": lead,
                        "pregame_margin": margin, "home_win": round(d["home_win"], 4), "model": d["how"]})
    if log:
        path = ROOT / "data/live_log.csv"
        pd.DataFrame(log).to_csv(path, mode="a", header=not path.exists(), index=False)
    return rows


def show(context):
    """Print the current odds and return True once every game is over."""
    games = read_games(context)
    print(f"\n{datetime.now():%-I:%M:%S %p}")
    for d in games:
        name = f"{d['away']} at {d['home']}"
        if d["phase"] == "final":
            print(f"  {name:11s} final {d['away_score']}-{d['home_score']}")
            continue
        p = d["home_win"]
        score = f"{d['away_score']}-{d['home_score']}, {d['status']}" if d["phase"] == "live" else d["status"]
        note = "" if d["margin"] is not None else "  (no pregame prediction: assuming even teams)"
        note += f"  (simple formula: {d['problem']})" if d["problem"] else ""
        print(f"  {name:11s} {score:22s} {d['home']} {p:4.0%} ({fair_odds(p)})   "
              f"{d['away']} {1 - p:4.0%} ({fair_odds(1 - p)}){note}")
        if d["notes"]:
            print(f"              {d['notes']}")
    return all(d["phase"] == "final" for d in games)


def replay(seasons, count):
    """Minute-by-minute scores for a random sample of games, with their pregame predictions."""
    games = pd.read_parquet(ROOT / "data/features/games.parquet")
    params = joblib.load(ROOT / "models/game_ridge.joblib")["params"]
    parts = []
    for season in seasons:
        model, spread = gm.fit(gm.ridge, gm.RIDGE_COLUMNS, params, games[games.season < season])
        new = games[(games.season == season) & (games.neutral == 0)]
        parts.append(new[["game_id", "home_margin"]].assign(
            pregame=model.predict(new[gm.RIDGE_COLUMNS]), spread=spread))
    sample = pd.concat(parts).sample(count, random_state=0)
    with ThreadPoolExecutor(2) as pool:
        s = pd.concat(pool.map(minute_snapshots, sample.game_id)).merge(sample, on="game_id")
    if not (s.final_margin == s.home_margin).all():
        raise ValueError("play-by-play and box score disagree on a final score")
    return s


def fit_late_spread():
    """Most likely widening, given how far scores really moved after each minute."""
    s = replay(FIT_SEASONS, FIT_GAMES)
    s = s[s.period <= 4]
    t = (s.seconds_left / GAME_SECONDS).to_numpy()
    move = ((s.home_margin - s.lead - s.pregame * t) / np.sqrt(t)).to_numpy()
    grid = np.arange(0, 1.01, .02)
    nll = np.array([-norm.logpdf(move, scale=s.spread.to_numpy() * (1 + k * (1 - t))) for k in grid])
    by_game = pd.DataFrame(nll.T).groupby(s.game_id.to_numpy()).mean().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(by_game), (2000, len(by_game)))
    best = grid[by_game[pick].mean(1).argmin(1)]
    print(f"late spread {grid[by_game.mean(0).argmin()]:.2f} "
          f"(95% range {np.percentile(best, 2.5):.2f} to {np.percentile(best, 97.5):.2f}), {len(by_game)} games")
    for minutes in (36, 24, 12, 6, 2):
        print(f"  {minutes:2d} min left: scores moved like a spread of {move[t == minutes / 48].std():.1f}")


def backtest():
    """Replay validation games, using only pregame and in-game information."""
    s = replay(ev.VALIDATION, SAMPLE_GAMES)
    s["home_win"] = (s.home_margin > 0).astype(int)
    versions = {"pregame only": live_win_probability(0, GAME_SECONDS, s.pregame, s.spread),
                "score only": live_win_probability(s.lead, s.seconds_left, 0, s.spread),
                "no widening": live_win_probability(s.lead, s.seconds_left, s.pregame, s.spread, late=0),
                "live model": live_win_probability(s.lead, s.seconds_left, s.pregame, s.spread)}
    regulation = s.period <= 4
    rows = {}
    for label, minutes in (("tip-off", 48), ("after Q1", 36), ("halftime", 24), ("after Q3", 12),
                           ("6 min left", 6), ("2 min left", 2)):
        at = regulation & (s.seconds_left == minutes * 60)
        rows[label] = {n: gm.losses(s[at].assign(pred_win=p[at])).mean() for n, p in versions.items()}
        rows[label]["accuracy"] = ((versions["live model"][at] > .5) == (s.home_win[at] == 1)).mean()
    print(f"\nLog loss by moment, {s.game_id.nunique()} games")
    print(pd.DataFrame(rows).T.round(3).to_string())
    s["pred_win"] = versions["live model"]
    print("\nCalibration over every minute\n" + ev.calibration(s).round(3).to_string())
    by_game = pd.DataFrame({n: gm.losses(s.assign(pred_win=p)) for n, p in versions.items()}).groupby(
        s.game_id.to_numpy()).mean()
    pick = np.random.default_rng(0).integers(0, len(by_game), (4000, len(by_game)))
    for n in ("pregame only", "score only", "no widening"):
        gain = (by_game[n] - by_game["live model"]).to_numpy()
        low, high = np.percentile(gain[pick].mean(1), [2.5, 97.5])
        print(f"live model gain over {n}: {gain.mean():+.3f} ({low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", type=int, metavar="SECONDS")
    parser.add_argument("--backtest", action="store_true")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if args.fit:
        fit_late_spread()
    elif args.backtest:
        backtest()
    else:
        context = Context()
        try:
            failures = 0
            while True:
                try:
                    finished, failures = show(context), 0
                except Exception as e:  # wait longer each time: the server blocks eager clients
                    finished, failures = False, failures + 1
                    print(f"{datetime.now():%-I:%M:%S %p}  update failed ({type(e).__name__})")
                if finished or not args.watch:
                    break
                time.sleep(min(max(args.watch, 15) * 2 ** failures, 600))
        except KeyboardInterrupt:
            print("\nStopped.")
