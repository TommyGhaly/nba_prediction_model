"""Project minutes, points, rebounds and assists for tonight's players.

Projections assume the player plays; his chance of sitting out is shown beside them.

Usage:
  python src/player_tonight.py          every game that has not started
  python src/player_tonight.py TOR NOP  only these teams
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import injuries
from availability import add_report_status, chance_of_sitting, list_rosters
from features import load
from player_features import build_players
from player_model import likely_range
from tonight import add_unplayed, games_left, tonights_report

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "predictions/players.csv"
STATS = ["MIN", "PTS", "REB", "AST"]


def blank_rows(players, squad):
    """Tonight's players as empty box scores. Features never look at them, only at earlier games."""
    rows = squad[["GAME_ID", "GAME_DATE", "SEASON", "SEASON_TYPE", "TEAM_ID", "PLAYER_ID", "PLAYER_NAME"]].copy()
    for c in players.columns.difference(rows.columns):
        if pd.api.types.is_numeric_dtype(players[c]):
            rows[c] = 0.0
    return pd.concat([players, rows], ignore_index=True)


def project(rows, saved):
    out = rows[["GAME_ID", "TEAM_ID", "PLAYER_ID", "PLAYER_NAME"]].copy()
    x = rows[saved["columns"]]
    out["MIN"] = np.clip(saved["models"]["MIN"].predict(x), 0, 48)
    for c in STATS[1:]:
        out[c] = np.maximum(saved["models"][c].predict(x), 0) * out.MIN
    for c in STATS:
        out[f"{c}_low"], out[f"{c}_high"] = likely_range(saved["ranges"][c], out[c].to_numpy())
    return out


def project_games(new, data, path):
    """Projections for every regular who may play in these games."""
    team, advanced, players, reports = data
    team, advanced = add_unplayed(team, advanced, new)
    reports = pd.concat([reports[reports.GAME_DATE < new.GAME_DATE.min()], tonights_report(path, new)])
    _, r = list_rosters(team, players)
    r = add_report_status(r, reports)
    r["sit"] = chance_of_sitting(r).where(r.filed, r.lagged_out.astype(float))
    squad = r[r.GAME_ID.isin(new.GAME_ID)].merge(new[["GAME_ID", "SEASON_TYPE"]].drop_duplicates(), on="GAME_ID")
    squad = squad[squad.sit < .9]
    rows = build_players(team, advanced, blank_rows(players, squad), reports)
    rows = rows[rows.GAME_ID.isin(new.GAME_ID)]
    out = project(rows, joblib.load(ROOT / "models/players.joblib"))
    out = out.merge(squad[["GAME_ID", "PLAYER_ID", "sit"]], on=["GAME_ID", "PLAYER_ID"])
    out["team"] = out.TEAM_ID.map(new.drop_duplicates("TEAM_ID").set_index("TEAM_ID").TEAM_ABBREVIATION)
    out["predicted_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["injury_report"] = path.stem
    return out


def save(out):
    LOG.parent.mkdir(exist_ok=True)
    out.drop(columns="TEAM_ID").to_csv(LOG, mode="a", header=not LOG.exists(), index=False, float_format="%.2f")


def main(only):
    new = games_left()
    if new.empty:
        return print("No games left to start today.")
    path = injuries.download_latest()
    out = project_games(new, load(), path)
    save(out)

    print(f"Injury report {path.stem}. If he plays; brackets hold about 80% of results.")
    for g in new.drop_duplicates("GAME_ID").sort_values("tipoff").itertuples():
        sides = new[new.GAME_ID == g.GAME_ID].TEAM_ABBREVIATION.tolist()
        if only and not set(sides) & only:
            continue
        for side in sides:
            d = out[(out.GAME_ID == g.GAME_ID) & (out.team == side)].sort_values("MIN", ascending=False)
            print(f"\n{side} vs {next(s for s in sides if s != side)}\n  {'':24s}  min  points          reb  ast")
            for p in d.head(9).itertuples():
                note = f"   {p.sit:.0%} to sit" if p.sit >= .1 else ""
                print(f"  {p.PLAYER_NAME[:24]:24s} {p.MIN:4.0f} {p.PTS:5.1f} [{p.PTS_low:2.0f}-{p.PTS_high:2.0f}] "
                      f"{p.REB:6.1f} {p.AST:4.1f}{note}")
    print(f"\nSaved to {LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main({t.upper() for t in sys.argv[1:]})
