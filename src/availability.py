"""Who is missing, and how much is knowing it worth to the game model?

Adds up win shares per minute times usual minutes for missing rotation players, in two versions:
  oracle_*  missing = did not play tonight. Peeks at the game: for measurement only.
  lagged_*  missing = did not play in the team's previous game. Known before tip-off.

features.py uses the lagged version. Running this file compares it with the oracle.

Usage: python src/availability.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from win_shares import win_shares

DATA = Path(__file__).resolve().parents[1] / "data"
MINUTES_GAMES = 10    # appearances used for usual minutes
RATING_GAMES = 40     # appearances used for the rating, across seasons and teams
RATING_PRIOR = 200    # minutes of league-average play mixed into every rating
ROTATION_MINUTES = 12  # ignore players who usually play less than this
LEAGUE_WS = 0.1 / 48  # win shares per minute of an average player, by definition
MEASURES = ["win_shares", "minutes"]


def load_players(team):
    p = pd.read_parquet(DATA / "player_games.parquet")
    p = p[p.SEASON >= "1996-97"].reset_index(drop=True)
    return p.assign(WS=win_shares(p, team[team.SEASON >= "1996-97"]))


def rate_players(p):
    """Each player's standing after each appearance, from that game and earlier ones."""
    p = p.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).copy()
    by = p.groupby("PLAYER_ID")
    total = {c: by[c].transform(lambda s: s.rolling(RATING_GAMES, min_periods=1).sum())
             for c in ("WS", "MIN")}
    usual = by.MIN.transform(lambda s: s.rolling(MINUTES_GAMES, min_periods=1).mean())
    weight = total["MIN"] + RATING_PRIOR
    return pd.DataFrame({
        "PLAYER_ID": p.PLAYER_ID, "last_date": p.GAME_DATE, "last_team": p.TEAM_ID,
        "last_season": p.SEASON, "GAME_DATE": p.GAME_DATE, "minutes": usual,
        "win_shares": usual * (total["WS"] + LEAGUE_WS * RATING_PRIOR) / weight})


def list_rosters(team, p):
    """One row per team game per rotation player who last appeared for that team this season."""
    t = team[team.SEASON >= "1996-97"].sort_values(["GAME_DATE", "GAME_ID"])
    t = t[["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID"]].copy()
    t["previous_date"] = t.groupby(["TEAM_ID", "SEASON"]).GAME_DATE.shift(1)
    squad = p[["TEAM_ID", "SEASON", "PLAYER_ID", "PLAYER_NAME"]].drop_duplicates(
        ["TEAM_ID", "SEASON", "PLAYER_ID"])
    r = t.merge(squad, on=["TEAM_ID", "SEASON"]).sort_values("GAME_DATE", kind="stable")
    # allow_exact_matches=False: only appearances strictly before tonight are visible.
    r = pd.merge_asof(r, rate_players(p).sort_values("GAME_DATE", kind="stable"),
                      on="GAME_DATE", by="PLAYER_ID", allow_exact_matches=False)
    r = r[(r.last_team == r.TEAM_ID) & (r.last_season == r.SEASON) & (r.minutes >= ROTATION_MINUTES)]
    tonight = pd.MultiIndex.from_frame(p[["GAME_ID", "PLAYER_ID"]])
    r["oracle_out"] = ~pd.MultiIndex.from_frame(r[["GAME_ID", "PLAYER_ID"]]).isin(tonight)
    r["lagged_out"] = r.last_date < r.previous_date
    return t, r


def missing_strength(team, p):
    """Per team game: strength missing now, and the average missing in earlier games this season."""
    t, r = list_rosters(team, p)
    out = t.set_index(["GAME_ID", "TEAM_ID"])
    for kind in ("oracle", "lagged"):
        gone = r[r[f"{kind}_out"]].groupby(["GAME_ID", "TEAM_ID"])[MEASURES].sum()
        for c in MEASURES:
            out[f"{kind}_{c}"] = gone[c].reindex(out.index).fillna(0)
    by = out.groupby(["TEAM_ID", "SEASON"])
    for c in MEASURES:  # who sat out earlier games is public, so this is known before tip-off
        out[f"usual_{c}"] = by[f"oracle_{c}"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)
    return out.reset_index().drop(columns=["GAME_DATE", "SEASON", "previous_date"])


def add_oracle(games, missing):
    """Attach the peeking columns to the game table, for this experiment only."""
    for side in ("home", "away"):
        names = {f"oracle_{c}": f"{side}_oracle_{c}" for c in MEASURES}
        m = missing[["GAME_ID", "TEAM_ID", *names]].rename(
            columns={"GAME_ID": "game_id", "TEAM_ID": f"{side}_id", **names})
        games = games.merge(m, on=["game_id", f"{side}_id"], how="left", validate="one_to_one")
    for c in MEASURES:
        games[f"diff_oracle_{c}"] = games[f"home_oracle_{c}"] - games[f"away_oracle_{c}"]
    return games


def main():
    import evaluation as ev
    import game_model as gm

    team = pd.read_parquet(DATA / "team_games.parquet")
    games = add_oracle(pd.read_parquet(DATA / "features/games.parquet"),
                       missing_strength(team, load_players(team)))
    params = {"alpha": 1, "window": None}
    honest = gm.RIDGE_COLUMNS
    models = {"team stats only": [c for c in honest if "lagged_" not in c and "usual_" not in c],
              "honest (missed last game)": honest,
              "oracle (who really played)": [c.replace("lagged_", "oracle_") for c in honest]}
    for label, seasons in (("Tuning seasons", gm.TUNING), ("Validation seasons", ev.VALIDATION)):
        out = {n: ev.walk_forward(games, gm.predictor(gm.ridge, c, params), seasons)
               for n, c in models.items()}
        base = out["team stats only"]
        print(f"\n{label}: {seasons[0]} to {seasons[-1]}")
        print(pd.DataFrame({n: ev.game_scores(d) for n, d in out.items()}).T.round(4).to_string())
        for n in list(models)[1:]:
            print("  log loss gained, {:27s} {:+.4f} ({:+.4f} to {:+.4f})".format(n, *gm.improvement(base, out[n])))
    changed = (base[[f"{s}_oracle_win_shares" for s in ("home", "away")]].to_numpy()
               - base[[f"{s}_lagged_win_shares" for s in ("home", "away")]].to_numpy())
    news = np.abs(changed).max(1) >= 0.1
    print(f"\nValidation games where a big contributor's status changed since the last game: {news.mean():.0%}")
    for n in list(models)[1:]:
        print("  {:27s} {:+.4f} ({:+.4f} to {:+.4f}); other games {:+.4f}".format(
            n, *gm.improvement(base[news], out[n][news]), gm.improvement(base[~news], out[n][~news])[0]))


if __name__ == "__main__":
    main()
