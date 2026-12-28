"""Features for the live model, all home minus away, from the game so far.

Usage: python src/live_features.py   (writes data/features/live.parquet)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import game_model as gm
from availability import LEAGUE_WS, load_players
from game_state import COUNTS, GameState, elapsed_at, in_order, starters
from play_by_play import FOLDER, actions, clock_seconds

ROOT = Path(__file__).resolve().parents[1]
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
GAME_SECONDS = 2880
SNAPSHOTS = [s for s in range(GAME_SECONDS, 0, -60)] + [30, 15]  # seconds left in regulation

NORM_GAMES, NORM_PRIOR = 40, 200  # games of history, and minutes of average play mixed in
LEAGUE_FORM = 0.33                # box-score production per minute of an average player
NEW_PLAYER = {"minutes": 12.0, "ws": LEAGUE_WS, "form": LEAGUE_FORM}

STATE = ["ball", "bonus", "team_fouls", "timeouts"]
TEAM_PLAY = ["luck_3", "luck_ft", "shooting_2", "turnovers", "off_rebounds", "ft_attempts", "run_3", "run_6"]
PLAYERS = ["on_court", "minutes_left", "absent", "foul_trouble", "form", "star_form"]
FEATURES = STATE + TEAM_PLAY + PLAYERS


def production(s):
    return (s["PTS"] + .4 * s["FGM"] - .7 * s["FGA"] - .4 * (s["FTA"] - s["FTM"]) + .7 * s["OREB"] + .3 * s["DREB"]
            + s["STL"] + .7 * s["AST"] + .7 * s["BLK"] - .4 * s["PF"] - s["TOV"])


def player_norms(players):
    """Usual minutes, win shares and production per minute after each appearance."""
    p = players.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])
    d = p[["GAME_ID", "PLAYER_ID"]].assign(form=production(p), ws=p.WS, m=p.MIN)
    by = d.groupby("PLAYER_ID")
    total = {c: by[c].transform(lambda s: s.rolling(NORM_GAMES, min_periods=1).sum()) for c in ("form", "ws", "m")}
    weight = total["m"] + NORM_PRIOR
    return d[["GAME_ID", "PLAYER_ID"]].assign(
        minutes=by.m.transform(lambda s: s.rolling(10, min_periods=1).mean()),
        ws=(total["ws"] + LEAGUE_WS * NORM_PRIOR) / weight,
        form=(total["form"] + LEAGUE_FORM * NORM_PRIOR) / weight)


def norms_before_each_game(players):
    n = player_norms(players)
    values = ["minutes", "ws", "form"]
    n[values] = n.groupby("PLAYER_ID")[values].shift(1)
    return n.fillna(NEW_PLAYER)


def norms_now(players):
    n = player_norms(players).groupby("PLAYER_ID").last()
    return n[["minutes", "ws", "form"]].to_dict("index")


def snapshot(state, norms, past_leads):
    """One row describing the game at this moment. Norms: {player: {minutes, ws, form}}."""
    home, away = state.teams
    lead = state.score[home] - state.score[away]
    out = {"lead": lead, "seconds_left": GAME_SECONDS - state.time,
           "ball": 0 if state.ball is None else (1 if state.ball == home else -1),
           "bonus": int(state.team_fouls[away] >= 5) - int(state.team_fouls[home] >= 5),
           "team_fouls": state.team_fouls[away] - state.team_fouls[home],
           "timeouts": state.timeouts[away] - state.timeouts[home]}
    for name, ago in (("run_3", 180), ("run_6", 360)):
        before = [m for m in past_leads if m <= state.time - ago]
        out[name] = lead - (past_leads[max(before)] if before else 0)
    sides = {}
    for team in state.teams:
        squad = [p for p, t in state.team_of.items() if t == team]
        total = {c: sum(state.stats[p][c] for p in squad if p in state.stats) for c in COUNTS}
        two_a, two_m = total["FGA"] - total["FG3A"], total["FGM"] - total["FG3M"]
        d = {"luck_3": 3 * (total["FG3M"] - .36 * total["FG3A"]), "luck_ft": total["FTM"] - .78 * total["FTA"],
             "shooting_2": 2 * (two_m - .54 * two_a), "turnovers": total["TOV"],
             "off_rebounds": total["OREB"], "ft_attempts": total["FTA"],
             **dict.fromkeys(PLAYERS, 0.0)}
        known = {p: norms.get(p, NEW_PLAYER) for p in squad}
        stars = sorted(known, key=lambda p: -known[p]["ws"] * known[p]["minutes"])[:2]
        for p, n in known.items():
            played = state.seconds[p] / 60
            fouls = state.stats[p]["PF"] if p in state.stats else 0
            per_game = n["ws"] * n["minutes"]
            on = p in state.court[team]
            if on:
                d["on_court"] += n["ws"] * 48
            if fouls < 6:
                d["minutes_left"] += n["ws"] * max(0.0, n["minutes"] - played)
            if n["minutes"] >= 20 and not on:
                away_for = (state.time - state.last_seen.get(p, 0)) / 60
                d["absent"] += per_game * min(max((away_for - 8) / 8, 0), 1) if fouls < 6 else per_game
            early = fouls - (1 + state.time / 720)  # 2 in the 1st quarter, 3 in the 2nd, ...
            d["foul_trouble"] += per_game * max(0.0, early) if fouls < 6 else 0
            heat = (production(state.stats[p]) if p in state.stats else 0) - n["form"] * played
            d["form"] += heat
            d["star_form"] += heat if p in stars else 0
        sides[team] = d
    for c in sides[home]:
        out[c] = sides[home][c] - sides[away][c]
    return out


def replay(game_id, home_id, away_id, norms):
    """Snapshots through regulation, each using only what had already happened."""
    events = in_order(actions(game_id))
    state = GameState(home_id, away_id, starters(events))
    rows, leads, i = [], {}, 0
    moments = {GAME_SECONDS - s for s in SNAPSHOTS}
    # Runs need the lead exactly 3 and 6 minutes earlier, also for snapshots between whole minutes.
    lead_only = {m - ago for m in moments for ago in (180, 360) if m >= ago} - moments
    for moment in sorted(moments | lead_only):
        while i < len(events) and elapsed_at(events[i]["period"], clock_seconds(events[i]["clock"])) < moment:
            state.update(events[i])
            i += 1
        state.advance(moment)
        leads[moment] = state.score[home_id] - state.score[away_id]
        if moment in lead_only:
            continue
        if moment and moment % 720 == 0:  # a new quarter: team fouls start again
            fouls, state.team_fouls = state.team_fouls, dict.fromkeys(state.teams, 0)
            rows.append(snapshot(state, norms, leads))
            state.team_fouls = fouls
        else:
            rows.append(snapshot(state, norms, leads))
    return pd.DataFrame(rows).assign(game_id=game_id)


def current(events, home_id, away_id, norms, lineup, time, score):
    """The same features for a game in progress, at this moment. Returns (row, state).

    The scoreboard supplies the time and score; play-by-play supplies everything else.
    """
    state, then = GameState(home_id, away_id, lineup), {}
    marks = [m for m in (time - 360, time - 180) if m >= 0]
    for e in in_order(events):
        at = elapsed_at(e["period"], clock_seconds(e["clock"]))
        if at > time:
            break
        for m in marks:
            if at >= m and m not in then:
                then[m] = state.score[home_id] - state.score[away_id]
        state.update(e)
    state.advance(time)
    state.score = {home_id: score[0], away_id: score[1]}
    for m in marks:
        then.setdefault(m, state.score[home_id] - state.score[away_id])
    if time and time % 720 == 0:  # between quarters
        state.team_fouls = dict.fromkeys(state.teams, 0)
    return snapshot(state, norms, then), state


def _one(job):
    return replay(*job)


def pregame_margins(games, seasons):
    """Predictions for each season from a model trained only on earlier ones."""
    params = joblib.load(ROOT / "models/game_ridge.joblib")["params"]
    parts = []
    for season in seasons:
        model, spread = gm.fit(gm.ridge, gm.RIDGE_COLUMNS, params, games[games.season < season])
        new = games[(games.season == season) & (games.neutral == 0)]
        parts.append(new[["game_id", "season", "date", "home_id", "away_id", "home_margin", "home_win"]].assign(
            pregame=model.predict(new[gm.RIDGE_COLUMNS]), spread=spread))
    return pd.concat(parts, ignore_index=True)


def build(seasons=SEASONS):
    games = pregame_margins(pd.read_parquet(ROOT / "data/features/games.parquet"), seasons)
    have = {p.name[:10] for p in FOLDER.glob("*.json.gz")}
    print(f"{games.game_id.isin(have).sum()} of {len(games)} games have play-by-play")
    games = games[games.game_id.isin(have)]
    norms = norms_before_each_game(load_players(pd.read_parquet(ROOT / "data/team_games.parquet")))
    norms = norms[norms.GAME_ID.isin(games.game_id)]
    lookup = {g: d.set_index("PLAYER_ID")[["minutes", "ws", "form"]].to_dict("index")
              for g, d in norms.groupby("GAME_ID")}
    jobs = [(g.game_id, g.home_id, g.away_id, lookup[g.game_id]) for g in games.itertuples()]
    with ProcessPoolExecutor(5) as pool:
        rows = pd.concat(pool.map(_one, jobs, chunksize=20), ignore_index=True)
    return rows.merge(games, on="game_id")


if __name__ == "__main__":
    live = build()
    live.to_parquet(ROOT / "data/features/live.parquet", index=False)
    print(f"{len(live):,} snapshots from {live.game_id.nunique():,} games")
