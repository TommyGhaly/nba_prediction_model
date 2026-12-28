"""Who is missing, and how much is knowing it worth to the game model?

Adds up win shares per minute times usual minutes for missing rotation players, three ways:
  oracle_*  missing = did not play tonight. Peeks at the game: for measurement only.
  lagged_*  missing = did not play in the team's previous game. Known before tip-off.
  news_*    what the injury report changes: expected missing strength minus the lagged guess.
            Zero where no report was filed, including every game before December 2018.

features.py uses lagged and news. Running this file compares them with the oracle.

Usage: python src/availability.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from injuries import player_key, simple
from win_shares import win_shares

DATA = Path(__file__).resolve().parents[1] / "data"
MINUTES_GAMES = 10    # appearances used for usual minutes
RATING_GAMES = 40     # appearances used for the rating, across seasons and teams
RATING_PRIOR = 200    # minutes of league-average play mixed into every rating
ROTATION_MINUTES = 12  # ignore players who usually play less than this
LEAGUE_WS = 0.1 / 48  # win shares per minute of an average player, by definition
MEASURES = ["win_shares", "minutes"]
# Starting guess for the chance of sitting out, worth 50 players, until earlier seasons show the truth.
SIT_GUESS = {"Out": 1, "Doubtful": .95, "Questionable": .5, "Probable": .1, "Available": .1, "": .05}
SIT_GUESS_WEIGHT = 50


def load_players(team):
    p = pd.read_parquet(DATA / "player_games.parquet")
    p = p[p.SEASON >= "1996-97"].reset_index(drop=True)
    return p.assign(WS=win_shares(p, team[team.SEASON >= "1996-97"]))


def load_reports():
    """Newest report before each game: listed players, plus one blank row per team that filed."""
    listed = pd.read_parquet(DATA / "injury_history.parquet")
    listed["player_key"] = listed.player.map({n: player_key(n) for n in listed.player.unique()})
    filed = pd.read_parquet(DATA / "injury_games.parquet")
    filed = filed[~filed.waiting]
    listed = listed.merge(filed[["date", "matchup", "team_key"]], on=["date", "matchup", "team_key"])
    return format_reports(listed, filed)


def format_reports(listed, filed):
    r = pd.concat([listed[["date", "team_key", "player_key", "status"]],
                   filed[["date", "team_key"]].drop_duplicates().assign(player_key="", status="")])
    r = r.rename(columns={"date": "GAME_DATE"}).astype({"GAME_DATE": "datetime64[us]"})
    return r.drop_duplicates(["GAME_DATE", "team_key", "player_key"]).reset_index(drop=True)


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
    t = t[["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "TEAM_NAME"]].copy()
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


def add_report_status(r, reports):
    """Mark each roster row with whether the team filed, and the player's status ('' if unlisted)."""
    r = r.assign(team_key=r.TEAM_NAME.map({n: simple(n) for n in r.TEAM_NAME.unique()}),
                 player_key=r.PLAYER_NAME.map({n: player_key(n) for n in r.PLAYER_NAME.unique()}),
                 GAME_DATE=r.GAME_DATE.astype("datetime64[us]"))
    filed = reports[reports.player_key == ""][["GAME_DATE", "team_key"]].assign(filed=True)
    r = r.merge(filed, how="left", on=["GAME_DATE", "team_key"])
    r = r.merge(reports[reports.player_key != ""], how="left", on=["GAME_DATE", "team_key", "player_key"])
    return r.assign(filed=r.filed.eq(True), status=r.status.fillna("").astype(str))


def chance_of_sitting(r):
    """How often players in the same position sat out in earlier seasons."""
    known = r[r.filed]
    counts = known.groupby(["status", "lagged_out", "SEASON"]).oracle_out.agg(["sum", "size"])
    rates = {}
    for season in known.SEASON.unique():
        past = counts[counts.index.get_level_values("SEASON") < season].groupby(["status", "lagged_out"]).sum()
        for status, guess in SIT_GUESS.items():
            for lagged in (False, True):
                start = .8 if status == "" and lagged else guess
                sat, n = past.loc[(status, lagged)] if (status, lagged) in past.index else (0, 0)
                rates[season, status, lagged] = (sat + start * SIT_GUESS_WEIGHT) / (n + SIT_GUESS_WEIGHT)
    return pd.Series([rates.get(k, np.nan) for k in zip(r.SEASON, r.status, r.lagged_out)], r.index)


def missing_strength(team, p, reports=None):
    """Per team game: strength missing now, and the average missing in earlier games this season."""
    t, r = list_rosters(team, p)
    out = t.set_index(["GAME_ID", "TEAM_ID"])
    for kind in ("oracle", "lagged"):
        gone = r[r[f"{kind}_out"]].groupby(["GAME_ID", "TEAM_ID"])[MEASURES].sum()
        for c in MEASURES:
            out[f"{kind}_{c}"] = gone[c].reindex(out.index).fillna(0)
    out[[f"news_{c}" for c in MEASURES]] = 0.0
    if reports is not None:
        r = add_report_status(r, reports)
        r = r[r.filed].assign(sit=lambda d: chance_of_sitting(d))
        change = r[MEASURES].mul(r.sit - r.lagged_out, axis=0).groupby([r.GAME_ID, r.TEAM_ID]).sum()
        for c in MEASURES:
            out[f"news_{c}"] = change[c].reindex(out.index).fillna(0)
    by = out.groupby(["TEAM_ID", "SEASON"])
    for c in MEASURES:  # who sat out earlier games is public, so this is known before tip-off
        out[f"usual_{c}"] = by[f"oracle_{c}"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0)
    return out.reset_index().drop(columns=["GAME_DATE", "SEASON", "TEAM_NAME", "previous_date"])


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
    lagged = [c for c in gm.RIDGE_COLUMNS if "news_" not in c]
    models = {"last-game rule": lagged, "injury report": gm.RIDGE_COLUMNS,
              "oracle (who really played)": [c.replace("lagged_", "oracle_") for c in lagged]}
    for label, seasons in (("Tuning seasons", gm.TUNING[1:]), ("Validation seasons", ev.VALIDATION)):
        out = {n: ev.walk_forward(games, gm.predictor(gm.ridge, c, params), seasons)
               for n, c in models.items()}
        base = out["last-game rule"]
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
