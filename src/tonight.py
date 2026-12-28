"""Predict today's NBA games and keep a timestamped record.

Usage:
  python src/fetch_data.py       first, to load last night's results
  python src/tonight.py          predict games that have not started
  python src/tonight.py --score  check saved predictions against results
"""
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nba_api.live.nba.endpoints import scoreboard
from nba_api.stats.endpoints import commonteamroster

import evaluation as ev
import injuries
from availability import list_rosters
from features import build, load

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "predictions/log.csv"
SEASON_TYPES = {"2": "Regular Season", "4": "Playoffs", "5": "PlayIn", "6": "IST"}
MISSING = {"Out", "Doubtful"}


def upcoming_games():
    """Two rows per game that has not started, in the same shape as team_games."""
    board = scoreboard.ScoreBoard(timeout=20).get_dict()["scoreboard"]
    rows = []
    for g in board["games"]:
        kind = SEASON_TYPES.get(g["gameId"][2])
        if g["gameStatus"] != 1 or kind is None:
            continue
        start = int(g["gameId"][3:5]) + 2000
        neutral = bool(g.get("isNeutral", False))
        for us, them in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam")):
            sign = "vs." if us == "homeTeam" and not neutral else "@"
            rows.append({"GAME_ID": g["gameId"], "GAME_DATE": pd.Timestamp(board["gameDate"]),
                         "SEASON": f"{start}-{(start + 1) % 100:02d}", "SEASON_TYPE": kind,
                         "TEAM_ID": g[us]["teamId"], "TEAM_ABBREVIATION": g[us]["teamTricode"],
                         "TEAM_NAME": f"{g[us]['teamCity']} {g[us]['teamName']}",
                         "MATCHUP": f"{g[us]['teamTricode']} {sign} {g[them]['teamTricode']}",
                         "tipoff": g["gameTimeUTC"]})
    return pd.DataFrame(rows)


def add_unplayed(team, advanced, new):
    """Append unplayed games so the training code builds their features.

    The placeholder box scores are never used: every feature looks only at earlier games,
    which tests/test_pipeline.py checks.
    """
    new = new[~new.GAME_ID.isin(team.GAME_ID)].drop(columns="tipoff", errors="ignore")
    first = ~new.duplicated("GAME_ID")
    box = new.assign(WL=np.where(first, "W", "L"), PTS=np.where(first, 1.0, 0.0),
                     PLUS_MINUS=np.where(first, 1.0, -1.0),
                     **dict.fromkeys(["FGA", "FTA", "OREB", "DREB", "MIN"], 1.0))
    rates = new.assign(**dict.fromkeys(
        ["OFF_RATING", "DEF_RATING", "PACE", "EFG_PCT", "TM_TOV_PCT"], 1.0))
    return pd.concat([team, box], ignore_index=True), pd.concat([advanced, rates], ignore_index=True)


def current_players(team_id, season):
    """IDs on the team's roster now, or None if the site does not answer."""
    time.sleep(1)
    try:
        d = commonteamroster.CommonTeamRoster(team_id=team_id, season=season, timeout=20)
        return set(d.get_data_frames()[0].PLAYER_ID)
    except Exception as e:
        print(f"roster lookup failed for {team_id}: {type(e).__name__}")
        return None


def missing_from_report(team, players, new, report, lookup=current_players):
    """Strength listed out tonight per team, or None where no report has been submitted."""
    listed, pending = report
    _, squads = list_rosters(team, players)
    squads = squads[squads.GAME_ID.isin(new.GAME_ID)].copy()
    squads["key"] = squads.PLAYER_NAME.map(injuries.player_key)
    result = {}
    for g in new.itertuples():
        key = injuries.simple(g.TEAM_NAME)
        ours = listed[(listed.team_key == key) & (listed.date == g.GAME_DATE)]
        waiting = ((pending.team_key == key) & (pending.date == g.GAME_DATE)).any()
        squad = squads[(squads.GAME_ID == g.GAME_ID) & (squads.TEAM_ID == g.TEAM_ID)].copy()
        if waiting or ours.empty:
            result[g.GAME_ID, g.TEAM_ID] = None
            continue
        status = squad.key.map(ours.drop_duplicates("player_key").set_index("player_key").status)
        # Players who have left the team still count as missing, as they did in training.
        roster = lookup(g.TEAM_ID, g.SEASON) if (squad.lagged_out & status.isna()).any() else None
        left = squad.lagged_out & status.isna() & (~squad.PLAYER_ID.isin(roster) if roster else True)
        out = squad[status.isin(MISSING) | left]
        result[g.GAME_ID, g.TEAM_ID] = {
            "win_shares": out.win_shares.sum(), "minutes": out.minutes.sum(),
            "out": out.sort_values("win_shares", ascending=False).PLAYER_NAME.tolist(),
            "unsure": squad[status == "Questionable"].PLAYER_NAME.tolist()}
    return result


def use_report(games, missing):
    games = games.copy()
    for i, g in games.iterrows():
        for side in ("home", "away"):
            m = missing[g.game_id, g[f"{side}_id"]]
            if m:
                games.loc[i, [f"{side}_lagged_win_shares", f"{side}_lagged_minutes"]] = m["win_shares"], m["minutes"]
    for c in ("lagged_win_shares", "lagged_minutes"):
        games[f"diff_{c}"] = games[f"home_{c}"] - games[f"away_{c}"]
    return games


def predict():
    new = upcoming_games()
    if new.empty:
        return print("No games left to start today.")
    team, advanced, players = load()
    latest = team.GAME_DATE.max()
    if (new.GAME_DATE.min() - latest).days > 1:
        print(f"Warning: newest result is {latest:%b %d}. Run src/fetch_data.py if games were played since.")
    path = injuries.download_latest()
    team, advanced = add_unplayed(team, advanced, new)
    _, games = build(team, advanced, players)
    games = games[games.game_id.isin(new.GAME_ID)]
    missing = missing_from_report(team, players, new, injuries.read_report(path))

    saved = joblib.load(ROOT / "models/game_ridge.joblib")
    versions = {"last_game": games, "report": use_report(games, missing)}
    out = games[["game_id", "date", "home_team", "away_team"]].copy()
    for name, d in versions.items():
        margin = saved["model"].predict(d[saved["columns"]])
        out[f"margin_{name}"], out[f"home_win_{name}"] = margin, ev.win_probability(margin, saved["spread"])
    now = datetime.now(timezone.utc)
    out["tipoff_utc"] = out.game_id.map(new.drop_duplicates("GAME_ID").set_index("GAME_ID").tipoff)
    out["predicted_at_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["injury_report"], out["trained_through"] = path.stem, saved["trained_through"]
    for side in ("home", "away"):
        out[f"{side}_report_in"] = [missing[k] is not None for k in zip(games.game_id, games[f"{side}_id"])]
    out = out[pd.to_datetime(out.tipoff_utc, utc=True) > now]
    LOG.parent.mkdir(exist_ok=True)
    out.to_csv(LOG, mode="a", header=not LOG.exists(), index=False, float_format="%.4f")

    print(f"Injury report {path.stem}; results through {latest:%B %d}\n")
    for g in out.sort_values("tipoff_utc").itertuples():
        p, m = g.home_win_report, g.margin_report
        pick, chance = (g.home_team, p) if p >= .5 else (g.away_team, 1 - p)
        print(f"{g.away_team} at {g.home_team}: {pick} by {abs(m):.1f}, {chance:.0%} to win "
              f"(last-game rule: {g.home_team} {g.margin_last_game:+.1f})")
        for t in new[new.GAME_ID == g.game_id].itertuples():
            info = missing[t.GAME_ID, t.TEAM_ID]
            text = "nothing listed yet, used last game" if info is None else (
                "missing " + (", ".join(info["out"]) or "no regulars")
                + (f"; questionable {', '.join(info['unsure'])}" if info["unsure"] else ""))
            print(f"    {t.TEAM_ABBREVIATION}: {text}")
    print(f"\nSaved to {LOG.relative_to(ROOT)}")


def score():
    log = pd.read_csv(LOG, dtype={"game_id": str})
    log = log.sort_values("predicted_at_utc").drop_duplicates("game_id", keep="last")
    team = pd.read_parquet(ROOT / "data/team_games.parquet")
    done = log.merge(team[["GAME_ID", "TEAM_ABBREVIATION", "PLUS_MINUS"]], how="inner",
                     left_on=["game_id", "home_team"], right_on=["GAME_ID", "TEAM_ABBREVIATION"])
    if done.empty:
        return print("No predicted games have finished yet. Run src/fetch_data.py for new results.")
    done["home_margin"], done["home_win"] = done.PLUS_MINUS, (done.PLUS_MINUS > 0).astype(int)
    print(pd.DataFrame({n: ev.game_scores(done.assign(pred_margin=done[f"margin_{n}"], pred_win=done[f"home_win_{n}"]))
                        for n in ("report", "last_game")}).T.round(3).to_string())


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--score", action="store_true")
    score() if args.parse_args().score else predict()
