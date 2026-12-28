"""Pregame features shared by the game model and the player model.

Every feature uses only games played before the date of the game it describes.

  data/features/team_pregame.parquet  one row per team per game
  data/features/games.parquet         one row per game: home_*, away_*, diff_*, targets

Usage: python src/features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from availability import load_players, load_reports, missing_strength

DATA = Path(__file__).resolve().parents[1] / "data"
FIRST_SEASON = "1997-98"  # advanced stats start in 1996-97, which only seeds the priors

PRIOR_GAMES = 10   # last season's estimate counts as this many games
PRIOR_WEIGHT = 0.5  # last season's estimate = this much team, the rest league average
RECENT = 10
MAX_REST = 7

ELO_START, ELO_K, ELO_CARRY = 1500.0, 20.0, 0.75
ELO_PER_POINT = 28.0      # Elo gap worth about one point of margin
HOME_EDGE_GAMES = 1230    # about one season of games
HOME_EDGE_START = 3.0

STATS = ["avg_margin", "win_pct", "off_rating", "def_rating", "pace", "efg", "opp_efg",
         "tov_pct", "opp_tov_pct", "oreb_pct", "ft_rate"]
# Win shares and minutes missing as of the last game, what the injury report changes,
# and the season average so far.
AVAILABILITY = ["lagged_win_shares", "lagged_minutes", "news_win_shares", "news_minutes",
                "usual_win_shares", "usual_minutes"]
FEATURES = STATS + AVAILABILITY + ["margin_recent", "elo", "rest", "back_to_back", "games_last_7", "games_played"]


def load():
    team = pd.read_parquet(DATA / "team_games.parquet")
    return team, pd.read_parquet(DATA / "team_advanced.parquet"), load_players(team), load_reports()


def make_games(team):
    """One row per game with the home side first, ordered by date."""
    t = team.assign(is_home=team.MATCHUP.str.contains("vs.", regex=False))
    # Neutral-site games list no home team, so the first team by ID stands in as "home".
    t = t.sort_values(["GAME_DATE", "GAME_ID", "is_home", "TEAM_ID"],
                      ascending=[True, True, False, True])
    first, second = t.iloc[::2].reset_index(drop=True), t.iloc[1::2].reset_index(drop=True)
    if not first.GAME_ID.equals(second.GAME_ID):
        raise ValueError("every game needs exactly two team rows")
    bubble = first.GAME_DATE.between("2020-07-01", "2020-10-31")
    return pd.DataFrame({
        "game_id": first.GAME_ID, "date": first.GAME_DATE, "season": first.SEASON,
        "season_type": first.SEASON_TYPE,
        "home_id": first.TEAM_ID, "home_team": first.TEAM_ABBREVIATION,
        "away_id": second.TEAM_ID, "away_team": second.TEAM_ABBREVIATION,
        "neutral": (~first.is_home | bubble).astype(int),
        "home_margin": first.PTS - second.PTS,
        "home_win": (first.PTS > second.PTS).astype(int),
        "total_points": first.PTS + second.PTS,
    })


def add_home_edge(games):
    """Average home margin over the latest HOME_EDGE_GAMES games before each date."""
    real = games[games.neutral == 0]
    rolling = real.home_margin.rolling(HOME_EDGE_GAMES, min_periods=200).mean()
    by_date = rolling.groupby(real.date).last()
    dates = pd.Index(games.date.unique()).sort_values()
    known = by_date.reindex(dates).ffill().shift(1).fillna(HOME_EDGE_START)
    return games.assign(home_edge=games.date.map(known))


def add_elo(games):
    """Team rating before each game, updated by the result and size of each win."""
    rating, last_season = {}, {}
    home_elo, away_elo = np.empty(len(games)), np.empty(len(games))
    for i, g in enumerate(games.itertuples(index=False)):
        for team in (g.home_id, g.away_id):
            if last_season.get(team) != g.season:
                rating[team] = ELO_START + ELO_CARRY * (rating.get(team, ELO_START) - ELO_START)
                last_season[team] = g.season
        h, a = rating[g.home_id], rating[g.away_id]
        home_elo[i], away_elo[i] = h, a
        gap = h - a + (0 if g.neutral else ELO_PER_POINT * g.home_edge)
        expected = 1 / (1 + 10 ** (-gap / 400))
        winner_gap = gap if g.home_win else -gap
        size = (abs(g.home_margin) + 3) ** 0.8 / (7.5 + 0.006 * winner_gap)
        change = ELO_K * size * (g.home_win - expected)
        rating[g.home_id], rating[g.away_id] = h + change, a - change
    return games.assign(home_elo=home_elo, away_elo=away_elo)


def make_team_stats(team, advanced):
    """What each team did in each game. These describe the game, so never use them unshifted."""
    a = advanced.rename(columns={
        "OFF_RATING": "off_rating", "DEF_RATING": "def_rating", "PACE": "pace",
        "EFG_PCT": "efg", "TM_TOV_PCT": "tov_pct"})
    a = a[["GAME_ID", "TEAM_ID", "off_rating", "def_rating", "pace", "efg", "tov_pct"]]
    s = team.merge(a, on=["GAME_ID", "TEAM_ID"], validate="one_to_one")
    s["avg_margin"], s["win_pct"] = s.PLUS_MINUS, (s.WL == "W").astype(float)
    s["ft_rate"] = s.FTA / s.FGA
    opp = s[["GAME_ID", "TEAM_ID", "efg", "tov_pct", "DREB"]].rename(
        columns={"TEAM_ID": "opp_id", "efg": "opp_efg", "tov_pct": "opp_tov_pct", "DREB": "opp_dreb"})
    s = s.merge(opp, on="GAME_ID")
    s = s[s.TEAM_ID != s.opp_id].copy()
    # The feed is missing OREB_PCT for thousands of games through 2016-17; the box score is not.
    s["oreb_pct"] = s.OREB / (s.OREB + s.opp_dreb)
    if s[STATS].isna().any().any():
        raise ValueError("missing game stats would leave holes in the features")
    return s.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"], ignore_index=True)


def make_priors(stats):
    """Starting estimate per team and season, from the previous regular season."""
    rs = stats[stats.SEASON_TYPE == "Regular Season"]
    league = rs.groupby("SEASON")[STATS].mean()
    team = rs.groupby(["TEAM_ID", "SEASON"])[STATS].mean()
    seasons = sorted(stats.SEASON.unique())
    rows = []
    for before, now in zip(seasons, seasons[1:]):
        for tid in stats.loc[stats.SEASON == now, "TEAM_ID"].unique():
            base = league.loc[before]
            own = team.loc[(tid, before)] if (tid, before) in team.index else base
            rows.append({"TEAM_ID": tid, "SEASON": now,
                         **(PRIOR_WEIGHT * own + (1 - PRIOR_WEIGHT) * base)})
    return pd.DataFrame(rows)


def make_team_pregame(team, advanced, players, reports, games):
    s = make_team_stats(team, advanced)
    prior = s[["TEAM_ID", "SEASON"]].merge(make_priors(s), how="left", on=["TEAM_ID", "SEASON"])
    by = s.groupby(["TEAM_ID", "SEASON"])
    out = s[["GAME_ID", "GAME_DATE", "SEASON", "SEASON_TYPE", "TEAM_ID", "TEAM_ABBREVIATION",
             "opp_id"]].copy()
    played = by.cumcount()
    for c in STATS:
        before = by[c].cumsum() - s[c]  # total entering the game
        out[c] = (before + PRIOR_GAMES * prior[c]) / (played + PRIOR_GAMES)
    recent = by.avg_margin.transform(lambda x: x.shift(1).rolling(RECENT, min_periods=1).sum()).fillna(0)
    n = played.clip(upper=RECENT)
    out["margin_recent"] = (recent + (RECENT - n) * prior.avg_margin) / RECENT
    out["rest"] = by.GAME_DATE.diff().dt.days.clip(upper=MAX_REST).fillna(MAX_REST)
    out["back_to_back"] = (out.rest == 1).astype(int)
    lags = [(s.GAME_DATE - by.GAME_DATE.shift(k)).dt.days <= 7 for k in range(1, 7)]
    out["games_last_7"] = sum(x.astype(int) for x in lags)
    out["games_played"] = played
    elo = pd.concat([games[["game_id", f"{x}_id", f"{x}_elo"]].set_axis(
        ["GAME_ID", "TEAM_ID", "elo"], axis=1) for x in ("home", "away")])
    out = out.merge(elo, on=["GAME_ID", "TEAM_ID"], validate="one_to_one")
    # Oracle columns are left behind on purpose: they peek at who played.
    missing = missing_strength(team, players, reports)[["GAME_ID", "TEAM_ID"] + AVAILABILITY]
    out = out.merge(missing, on=["GAME_ID", "TEAM_ID"], validate="one_to_one")
    out = out.rename(columns={"GAME_ID": "game_id", "GAME_DATE": "date", "SEASON": "season",
                              "SEASON_TYPE": "season_type", "TEAM_ID": "team_id",
                              "TEAM_ABBREVIATION": "team"})
    return out[out.season >= FIRST_SEASON].reset_index(drop=True)


def build(team, advanced, players, reports):
    """Return (team_pregame, games)."""
    games = add_elo(add_home_edge(make_games(team)))
    pregame = make_team_pregame(team, advanced, players, reports, games)
    g = games.drop(columns=["home_elo", "away_elo"])
    g = g[g.season >= FIRST_SEASON]
    for side in ("home", "away"):
        f = pregame[["game_id", "team_id"] + FEATURES].rename(
            columns={"team_id": f"{side}_id", **{c: f"{side}_{c}" for c in FEATURES}})
        if set(f) & set(g) != {"game_id", f"{side}_id"}:
            raise ValueError("a feature name clashes with an outcome")
        g = g.merge(f, on=["game_id", f"{side}_id"], how="left", validate="one_to_one")
    for c in FEATURES:
        g[f"diff_{c}"] = g[f"home_{c}"] - g[f"away_{c}"]
    g["home_edge"] = g.home_edge * (1 - g.neutral)
    g["playoffs"] = (g.season_type == "Playoffs").astype(int)
    return pregame, g


if __name__ == "__main__":
    pregame, games = build(*load())
    (DATA / "features").mkdir(exist_ok=True)
    pregame.to_parquet(DATA / "features/team_pregame.parquet", index=False)
    games.to_parquet(DATA / "features/games.parquet", index=False)
    print(f"team_pregame {pregame.shape}, games {games.shape}, "
          f"{games.season.min()} to {games.season.max()}")
