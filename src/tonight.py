"""Predict today's NBA games and keep a timestamped record.

Usage:
  python src/fetch_data.py       first, to load last night's results
  python src/tonight.py          predict games that have not started
  python src/tonight.py --score  check saved predictions against results
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nba_api.live.nba.endpoints import scoreboard

import evaluation as ev
import injuries
from availability import add_report_status, chance_of_sitting, format_reports, list_rosters
from features import build, load

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "predictions/log.csv"
SEASON_TYPES = {"2": "Regular Season", "4": "Playoffs", "5": "PlayIn", "6": "IST"}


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


def tonights_report(path, new):
    """The live report in the same shape as the training ones, for teams that have filed."""
    listed, pending = injuries.read_report(path)
    today = new.assign(team_key=new.TEAM_NAME.map(injuries.simple), date=new.GAME_DATE)[["date", "team_key"]]
    listed = listed.merge(today, on=["date", "team_key"])
    waiting = pending.merge(today, on=["date", "team_key"]).team_key
    listed = listed[~listed.team_key.isin(waiting)]
    return format_reports(listed, listed[["date", "team_key"]])


def without_news(games):
    return games.assign(**{c: 0.0 for c in games if "news_" in c})


def absences(team, players, reports, new):
    """Rotation players for tonight with their chance of sitting out, most valuable first."""
    _, squads = list_rosters(team, players)
    r = add_report_status(squads, reports)
    r["sit"] = chance_of_sitting(r).where(r.filed, r.lagged_out.astype(float))
    r = r[r.GAME_ID.isin(new.GAME_ID)].sort_values("win_shares", ascending=False)
    notes, filed = {}, {}
    for g in new.itertuples():
        d = r[(r.GAME_ID == g.GAME_ID) & (r.TEAM_ID == g.TEAM_ID)]
        filed[g.GAME_ID, g.TEAM_ID] = bool(d.filed.any())
        out, unsure = d[d.sit >= .9].PLAYER_NAME, d[(d.sit > .3) & (d.sit < .9)]
        text = "missing " + (", ".join(out) or "no regulars")
        if len(unsure):
            text += "; may sit: " + ", ".join(f"{x.PLAYER_NAME} {x.sit:.0%}" for x in unsure.itertuples())
        notes[g.GAME_ID, g.TEAM_ID] = text + ("" if d.filed.any() else " (nothing listed yet, used last game)")
    return notes, filed


def predict():
    new = upcoming_games()
    if new.empty:
        return print("No games left to start today.")
    team, advanced, players, reports = load()
    latest = team.GAME_DATE.max()
    if (new.GAME_DATE.min() - latest).days > 1:
        print(f"Warning: newest result is {latest:%b %d}. Run src/fetch_data.py if games were played since.")
    path = injuries.download_latest()
    team, advanced = add_unplayed(team, advanced, new)
    reports = pd.concat([reports[reports.GAME_DATE < new.GAME_DATE.min()], tonights_report(path, new)])
    _, games = build(team, advanced, players, reports)
    games = games[games.game_id.isin(new.GAME_ID)]
    notes, filed = absences(team, players, reports, new)

    saved = joblib.load(ROOT / "models/game_ridge.joblib")
    versions = {"last_game": without_news(games), "report": games}
    out = games[["game_id", "date", "home_team", "away_team"]].copy()
    for name, d in versions.items():
        margin = saved["model"].predict(d[saved["columns"]])
        out[f"margin_{name}"], out[f"home_win_{name}"] = margin, ev.win_probability(margin, saved["spread"])
    now = datetime.now(timezone.utc)
    out["tipoff_utc"] = out.game_id.map(new.drop_duplicates("GAME_ID").set_index("GAME_ID").tipoff)
    out["predicted_at_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["injury_report"], out["trained_through"] = path.stem, f"{saved['trained_through']} v{saved['version']}"
    for side in ("home", "away"):
        out[f"{side}_report_in"] = [filed[k] for k in zip(games.game_id, games[f"{side}_id"])]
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
            print(f"    {t.TEAM_ABBREVIATION}: {notes[t.GAME_ID, t.TEAM_ID]}")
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
