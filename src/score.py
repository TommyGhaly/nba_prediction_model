"""Score every logged prediction against what happened, next to a simple baseline.

Each game and player counts once, using the last prediction made before tip-off.

Usage: python src/score.py [--refresh]   (--refresh downloads new results first)
Writes results/live_record.txt. The dashboard shows the same numbers from summary(). tonight.py --watch runs this when it starts.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation as ev

ROOT = Path(__file__).resolve().parents[1]
GAME_LOG, PLAYER_LOG = ROOT / "predictions/log.csv", ROOT / "predictions/players.csv"
RECORD = ROOT / "results/live_record.txt"
STATS = {"MIN": 5, "PTS": 20, "REB": 20, "AST": 20}  # games in the simple average each stat faces


def last_logged(path, keys):
    log = pd.read_csv(path, dtype={"game_id": str, "GAME_ID": str})
    return log.sort_values("predicted_at_utc", kind="stable").drop_duplicates(keys, keep="last")


def finished_games(team):
    """Logged games that have been played, with their results, and how many are still to come."""
    log = last_logged(GAME_LOG, ["game_id"])
    result = team[["GAME_ID", "TEAM_ABBREVIATION", "PLUS_MINUS"]]
    d = log.merge(result, left_on=["game_id", "home_team"], right_on=["GAME_ID", "TEAM_ABBREVIATION"])
    d["home_margin"], d["home_win"] = d.PLUS_MINUS, (d.PLUS_MINUS > 0).astype(int)
    return d.sort_values("tipoff_utc", kind="stable"), len(log) - len(d)


def compare_games(d):
    """The model's scores, and those of the same model with last game's lineup."""
    return {n: ev.game_scores(d.assign(pred_margin=d[f"margin_{n}"], pred_win=d[f"home_win_{n}"])) for n in ("report", "last_game")}


def score_games(team):
    if not GAME_LOG.exists():
        return "No game predictions logged yet."
    d, waiting = finished_games(team)
    if d.empty:
        return f"Games: none finished yet, {waiting} waiting."
    scores = compare_games(d)
    rows = {"with injury report": scores["report"], "last-game rule": scores["last_game"]}
    lines = [f"Games: {len(d)} scored, {waiting} waiting", pd.DataFrame(rows).T.round(3).to_string(),
             f"always picking home: {d.home_win.mean():.1%} correct", "", "Latest results"]
    for g in d.tail(15).itertuples():
        p = g.home_win_report
        pick, chance = (g.home_team, p) if p >= .5 else (g.away_team, 1 - p)
        winner = g.home_team if g.home_win else g.away_team
        lines.append(f"  {g.date}  {g.away_team} at {g.home_team}: picked {pick} ({chance:.0%}), "
                     f"{winner} won by {abs(g.home_margin):.0f}  {'right' if pick == winner else 'wrong'}")
    return "\n".join(lines)


def simple_averages(players):
    p = players.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])[["GAME_ID", "PLAYER_ID", *STATS]].copy()
    for c, n in STATS.items():
        p[f"{c}_simple"] = p.groupby("PLAYER_ID")[c].transform(lambda s, n=n: s.shift(1).rolling(n, min_periods=1).mean())
    return p


def finished_players(players, team):
    """Projections for games that have been played, with real numbers and simple averages."""
    log = last_logged(PLAYER_LOG, ["GAME_ID", "PLAYER_ID"])
    log = log[log.GAME_ID.isin(team.GAME_ID)]
    recent = players[players.PLAYER_ID.isin(log.PLAYER_ID)]
    return log.merge(simple_averages(recent), on=["GAME_ID", "PLAYER_ID"], how="left", suffixes=("", "_real"))


def compare_players(played):
    return {c: {"model off by": (played[c] - played[f"{c}_real"]).abs().mean(),
                "simple average off by": (played[f"{c}_simple"] - played[f"{c}_real"]).abs().mean(),
                "inside range": ((played[f"{c}_real"] >= played[f"{c}_low"].round()) &
                                 (played[f"{c}_real"] <= played[f"{c}_high"].round())).mean()} for c in STATS}


def surprises(played):
    """The five largest scoring misses on the latest day."""
    day = played[played.predicted_at_utc.str[:10] == played.predicted_at_utc.str[:10].max()]
    return day.loc[(day.PTS_real - day.PTS).abs().sort_values(ascending=False).index[:5]]


def score_players(players, team):
    if not PLAYER_LOG.exists():
        return "No player projections logged yet."
    d = finished_players(players, team)
    if d.empty:
        return "Players: no projected games finished yet."
    played = d[d.MIN_real > 0]
    rows = compare_players(played)
    lines = [f"Players: {len(played)} projections scored; {len(d) - len(played)} did not play "
             f"({d.sit.sum():.1f} expected)", pd.DataFrame(rows).T.round(2).to_string(), "", "Biggest scoring surprises, latest day"]
    for g in surprises(played).itertuples():
        lines.append(f"  {g.PLAYER_NAME} ({g.team}): projected {g.PTS:.0f}, scored {g.PTS_real:.0f}")
    return "\n".join(lines)


def summary(players, team):
    """The same record as numbers, for the dashboard. games and players are None until something is scored."""
    out = {"through": f"{team.GAME_DATE.max():%B %-d}", "games": None, "players": None}
    if GAME_LOG.exists():
        d, waiting = finished_games(team)
        if len(d):
            right = (d.home_win_report >= .5) == (d.home_win == 1)
            shown = d.groupby("date").size()[::-1].cumsum()
            shown = shown.index[(shown <= 20) | (shown == shown.iloc[0])]  # whole days, about 20 games
            out["games"] = {
                "scored": len(d), "waiting": waiting, "right": int(right.sum()),
                "home_right": int(d.home_win.sum()), **compare_games(d),
                "days": [{"date": date, "right": int(right[g.index].sum()), "scored": len(g)} for date, g in d.groupby("date")][-30:],
                "latest": [{"date": g.date, "home": g.home_team, "away": g.away_team, "home_win": g.home_win_report,
                            "margin": g.home_margin} for g in d[d.date.isin(shown)].itertuples()]}
    if PLAYER_LOG.exists():
        d = finished_players(players, team)
        played = d[d.MIN_real > 0]
        if len(played):
            stats = compare_players(played)
            out["players"] = {
                "scored": len(played), "sat": len(d) - len(played), "sat_expected": d.sit.sum(),
                "stats": [{"stat": c, "model": v["model off by"], "simple": v["simple average off by"], "inside": v["inside range"]}
                          for c, v in stats.items()],
                "surprises": [{"name": p.PLAYER_NAME, "team": p.team, "projected": p.PTS, "scored": p.PTS_real}
                              for p in surprises(played).itertuples()]}
    return out


def main():
    team = pd.read_parquet(ROOT / "data/team_games.parquet")
    players = pd.read_parquet(ROOT / "data/player_games.parquet")
    players = players[players.GAME_DATE >= team.GAME_DATE.max() - pd.Timedelta(days=800)]
    text = (f"Live record, results through {team.GAME_DATE.max():%B %-d, %Y}\n\n{score_games(team)}\n\n"
            f"{score_players(players, team)}\n")
    RECORD.parent.mkdir(exist_ok=True)
    RECORD.write_text(text)
    print(text)
    return summary(players, team)


if __name__ == "__main__":
    if "--refresh" in sys.argv[1:]:
        import fetch_data
        fetch_data.main()
    main()
