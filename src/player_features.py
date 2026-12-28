"""One row per player per game with what was known before tip-off.

Usage: python src/player_features.py   (writes data/features/players.parquet)
"""
import numpy as np
import pandas as pd

from availability import add_report_status, chance_of_sitting, list_rosters
from features import DATA, FIRST_SEASON, build, load

RECENT_MINUTES = ["min_last", "min_3", "min_5", "min_10", "min_20", "min_season", "min_spread"]
SITUATION = ["days_off", "team_games_missed", "season_games", "new_team", "status_code", "back_to_back",
             "team_games", "playoffs", "home"]
TEAMMATES = ["out_minutes", "out_change", "out_change_similar", "back_minutes", "back_similar"]
MATCHUP = ["strength_gap", "strength_gap_size"]
RATES = ["pts_rate", "pts_rate_10", "reb_rate", "reb_rate_10", "ast_rate", "ast_rate_10", "fga_rate", "style"]
OPPONENT = ["opp_defense", "opp_pace", "own_pace", "opp_shooting_allowed", "opp_rebounding", "opp_best_big",
            "allows_pts", "allows_pts_similar", "allows_reb", "allows_reb_similar",
            "allows_ast", "allows_ast_similar"]
VS_TEAM = ["vs_team_min", "vs_team_pts", "vs_team_reb"]
VS_TYPE = ["vs_top_defense_pts", "vs_top_defense_min", "vs_top_big_reb", "vs_top_big_pts", "top_defense", "top_big"]
# Win shares: missing on each side, his share of what is left, and how that differs from lately.
LINEUP = ["ws_out", "ws_out_change", "ws_back", "opp_ws_out", "opp_ws_out_change", "own_ws", "ws_share",
          "ws_share_change", "shot_share_change", "star_out", "star_out_min", "star_out_pts", "star_out_reb",
          "mates_minutes", "mates_available"]  # usual minutes and number of regulars expected to play with him
FEATURES = RECENT_MINUTES + SITUATION + TEAMMATES + MATCHUP + RATES + OPPONENT + LINEUP
TRIED = VS_TEAM + VS_TYPE  # his record in similar matchups: tested on 2023-24 and 2024-25, no gain
STATUS_CODES = {"": 0, "Available": 1, "Probable": 2, "Questionable": 3, "Doubtful": 4, "Out": 5}
RATE_PRIOR = 200       # minutes of average play mixed into a player's rates
HISTORY_PRIOR = 400    # minutes before a player's record in a matchup counts for half
ALLOWED_PRIOR = 1500   # the same for what a team allows
SIMILAR = 1.0  # how close two playing styles must be to share minutes, in standard deviations


def own_history(p):
    """Each player's earlier games. shift(1) keeps tonight out of every number."""
    p = p.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    by, season = p.groupby("PLAYER_ID"), p.groupby(["PLAYER_ID", "SEASON"])
    before = by.MIN.shift(1)
    g = before.groupby(p.PLAYER_ID)
    p["min_last"] = before
    for n in (3, 5, 10, 20):
        p[f"min_{n}"] = g.transform(lambda s, n=n: s.rolling(n, min_periods=1).mean())
    p["min_spread"] = g.transform(lambda s: s.rolling(10, min_periods=3).std())
    p["season_games"] = season.cumcount()
    p["min_season"] = (season.MIN.cumsum() - p.MIN) / p.season_games.where(p.season_games > 0)
    p["min_season"] = p.min_season.fillna(p.min_20)
    p["days_off"] = by.GAME_DATE.diff().dt.days.clip(upper=60).fillna(60)
    p["new_team"] = (by.TEAM_ID.shift(1) != p.TEAM_ID).astype(int)
    # Style: rebounds against assists per minute over earlier games. High for big men, low for guards.
    past = {c: by[c].shift(1).groupby(p.PLAYER_ID).transform(lambda s: s.rolling(40, min_periods=1).sum())
            for c in ("REB", "AST", "MIN", "PTS", "FGA")}
    style = (past["REB"] - past["AST"]) / (past["MIN"] + 100)
    p["style"] = (style / .12).fillna(0)
    for c, average in (("PTS", .45), ("REB", .18), ("AST", .10), ("FGA", .37)):
        p[f"{c.lower()}_rate"] = ((past[c].fillna(0) + average * RATE_PRIOR) / (past["MIN"].fillna(0) + RATE_PRIOR))
    ten = {c: by[c].shift(1).groupby(p.PLAYER_ID).transform(lambda s: s.rolling(10, min_periods=1).sum())
           for c in ("REB", "PTS", "AST", "MIN")}
    for c in ("PTS", "REB", "AST"):
        k = c.lower()
        p[f"{k}_rate_10"] = (ten[c].fillna(0) + p[f"{k}_rate"] * 60) / (ten["MIN"].fillna(0) + 60)
    return p


def before_tonight(d, keys, value, weight, prior):
    """Running average of value over earlier rows with the same keys, pulled toward zero."""
    by = d.groupby(keys, sort=False)
    total, n = by[value].cumsum() - d[value], by[weight].cumsum() - d[weight]
    return total / (n + prior)


def add_matchups(p):
    """How tonight's opponent defends, and the player's own record in games like this one.

    Everything is measured against what the player normally does, so a star facing a team is
    not mistaken for a team that defends badly.
    """
    p = p.sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"]).reset_index(drop=True).copy()
    for c in ("PTS", "REB", "AST"):
        p[f"x_{c.lower()}"] = p[c] - p[f"{c.lower()}_rate"] * p.MIN
    p["x_min"], p["one"] = (p.MIN - p.min_10).fillna(0), 1.0
    p["group"] = np.select([p["style"] < -.3, p["style"] > .8], [0, 2], 1)

    # What the opponent has allowed this season, to everyone and to this kind of player.
    for keys, tail in ((["opp_id", "SEASON"], ""), (["opp_id", "SEASON", "group"], "_similar")):
        g = p.groupby(keys + ["GAME_DATE", "GAME_ID"], as_index=False)[["x_pts", "x_reb", "x_ast", "MIN"]].sum()
        g = g.sort_values(["GAME_DATE", "GAME_ID"])
        prior = ALLOWED_PRIOR / (3 if tail else 1)
        for c in ("pts", "reb", "ast"):
            g[f"allows_{c}{tail}"] = before_tonight(g, keys, f"x_{c}", "MIN", prior)
        p = p.merge(g[keys + ["GAME_ID", f"allows_pts{tail}", f"allows_reb{tail}", f"allows_ast{tail}"]], on=keys + ["GAME_ID"], how="left")

    p["vs_team_pts"] = before_tonight(p, ["PLAYER_ID", "opp_id"], "x_pts", "MIN", HISTORY_PRIOR)
    p["vs_team_reb"] = before_tonight(p, ["PLAYER_ID", "opp_id"], "x_reb", "MIN", HISTORY_PRIOR)
    p["vs_team_min"] = before_tonight(p, ["PLAYER_ID", "opp_id"], "x_min", "one", 10)
    # Record against top defenses and top rebounding big men, shown only when he faces one tonight.
    for flag, items in (("top_defense", (("pts", "MIN"), ("min", "one"))), ("top_big", (("reb", "MIN"), ("pts", "MIN")))):
        for c, w in items:
            prior = HISTORY_PRIOR if w == "MIN" else 10
            p[f"vs_{flag}_{c}"] = before_tonight(p, ["PLAYER_ID", flag], f"x_{c}", w, prior).where(p[flag] == 1, 0)
    # And his record with this team when its best other player sat.
    for c, w in (("pts", "MIN"), ("reb", "MIN"), ("min", "one")):
        prior = HISTORY_PRIOR if w == "MIN" else 10
        p[f"star_out_{c}"] = before_tonight(p, ["PLAYER_ID", "TEAM_ID", "star_out"], f"x_{c}", w, prior).where(p.star_out == 1, 0)
    return p


def teammates(p, team, reports):
    """Usual minutes missing around each player tonight, and how that differs from recent games."""
    _, r = list_rosters(team, p)
    r = add_report_status(r, reports)
    r["sit"] = np.where(r.filed, chance_of_sitting(r), r.lagged_out.astype(float))
    r = r.sort_values(["PLAYER_ID", "TEAM_ID", "SEASON", "GAME_DATE", "GAME_ID"])
    r["was_out"] = r.groupby(["PLAYER_ID", "TEAM_ID", "SEASON"]).oracle_out.transform(
        lambda s: s.astype(float).shift(1).rolling(10, min_periods=1).mean()).fillna(0)
    status = r[["GAME_ID", "PLAYER_ID", "status"]]
    r["change"] = r.sit - r.was_out
    # A teammate's style is the one he showed before this date.
    known = p[["PLAYER_ID", "GAME_DATE", "style", "reb_rate", "fga_rate"]].sort_values("GAME_DATE", kind="stable")
    r = pd.merge_asof(r.sort_values("GAME_DATE", kind="stable"), known, on="GAME_DATE", by="PLAYER_ID",
                      allow_exact_matches=False)
    # Expected rebounding of each team tonight: everyone, and its best rebounder.
    r["boards"] = r.reb_rate * r.minutes * (1 - r.sit)
    big = r.groupby(["GAME_ID", "TEAM_ID"]).boards.agg(opp_rebounding="sum", opp_best_big="max").reset_index()
    lineup = lineup_shares(r)
    r = r[(r.sit > .02) | (r.was_out > 0)]
    pairs = p[["GAME_ID", "TEAM_ID", "PLAYER_ID", "style"]].merge(
        r[["GAME_ID", "TEAM_ID", "PLAYER_ID", "minutes", "sit", "change", "style"]],
        on=["GAME_ID", "TEAM_ID"], suffixes=("", "_mate"))
    pairs = pairs[pairs.PLAYER_ID != pairs.PLAYER_ID_mate]
    alike = np.exp(-((pairs["style"] - pairs.style_mate) / SIMILAR) ** 2)
    gone, back = pairs.minutes * pairs.change.clip(lower=0), pairs.minutes * (-pairs.change).clip(lower=0)
    sums = pd.DataFrame({"out_minutes": pairs.minutes * pairs.sit, "out_change": gone, "out_change_similar": gone * alike,
                         "back_minutes": back, "back_similar": back * alike}).groupby(
        [pairs.GAME_ID, pairs.PLAYER_ID]).sum().reset_index()
    return sums, status, big.rename(columns={"TEAM_ID": "opp_id"}), lineup


def lineup_shares(r):
    """Win shares and shots available tonight against recent games, for the team and each player."""
    r = r[["GAME_ID", "TEAM_ID", "PLAYER_ID", "win_shares", "minutes", "sit", "was_out", "change", "fga_rate"]].copy()
    r["ws"], r["shots"] = r.win_shares.clip(lower=0), r.fga_rate * r.minutes
    for c in ("ws", "shots"):
        r[f"{c}_now"], r[f"{c}_lately"] = r[c] * (1 - r.sit), r[c] * (1 - r.was_out)
    r["ws_out"] = r.ws * r.sit
    r["here"], r["here_minutes"] = 1 - r.sit, r.minutes * (1 - r.sit)
    r["ws_out_change"], r["ws_back"] = r.ws * r.change.clip(lower=0), r.ws * (-r.change).clip(lower=0)
    r["star_rank"] = r.groupby(["GAME_ID", "TEAM_ID"]).ws.rank(ascending=False, method="first")
    key = ["GAME_ID", "TEAM_ID"]
    totals = r.groupby(key)[["ws_out", "ws_out_change", "ws_back", "ws_now", "ws_lately", "shots_now", "shots_lately",
                             "here", "here_minutes"]].sum()
    for n in (1, 2):
        top = r[r.star_rank == n].set_index(key)
        totals[f"star_{n}"], totals[f"star_{n}_sits"] = top.PLAYER_ID, top.sit
    mine = r[key + ["PLAYER_ID", "ws", "shots", "ws_now", "ws_lately", "shots_now", "shots_lately", "here", "here_minutes"]]
    return totals.reset_index(), mine


def add_lineup(p, lineup):
    totals, mine = lineup
    key = ["GAME_ID", "TEAM_ID"]
    p = p.merge(totals, on=key, how="left").merge(mine, on=key + ["PLAYER_ID"], how="left", suffixes=("", "_own"))
    opp = totals[key + ["ws_out", "ws_out_change"]].set_axis(["GAME_ID", "opp_id", "opp_ws_out", "opp_ws_out_change"], axis=1)
    p = p.merge(opp, on=["GAME_ID", "opp_id"], how="left").copy()
    fill = [c for c in p if c.startswith(("ws", "shots", "opp_ws", "here"))]
    p[fill] = p[fill].fillna(0)
    p["own_ws"] = p.ws
    p["mates_minutes"], p["mates_available"] = p.here_minutes - p.here_minutes_own, p.here - p.here_own
    for c in ("ws", "shots"):  # he is playing, so his own part always counts in full
        now = p[f"{c}_now"] - p[f"{c}_now_own"] + p[c]
        lately = p[f"{c}_lately"] - p[f"{c}_lately_own"] + p[c]
        share, before = (p[c] / x.where(x > 0) for x in (now, lately))
        p[f"{c}_part"], p[f"{c}_shift"] = share.fillna(0), (share - before).fillna(0)
    p["ws_share"], p["ws_share_change"], p["shot_share_change"] = p.ws_part, p.ws_shift, p.shots_shift
    # The best teammate, or the second best when he is the best himself.
    p["star_out"] = (np.where(p.star_1 == p.PLAYER_ID, p.star_2_sits, p.star_1_sits) >= .5).astype(int)
    return p


def build_players(team, advanced, players, reports):
    pregame, games = build(team, advanced, players, reports)
    p = own_history(players)
    sums, status, big, lineup = teammates(p, team, reports)
    p = p.merge(sums, on=["GAME_ID", "PLAYER_ID"], how="left").merge(status, on=["GAME_ID", "PLAYER_ID"], how="left")
    p[TEAMMATES] = p[TEAMMATES].fillna(0)
    p["status_code"] = p.status.fillna("").map(STATUS_CODES)

    # Defense compared with the league lately. Pregame values, so nothing from tonight is in them.
    pregame = pregame.sort_values("date", kind="stable").reset_index(drop=True)
    lately = pregame.def_rating.rolling(300, min_periods=30)
    pregame["defense"] = ((pregame.def_rating - lately.mean()) / lately.std()).fillna(0)
    t = pregame[["game_id", "team_id", "opp_id", "elo", "back_to_back", "games_played", "pace"]].rename(
        columns={"games_played": "team_games", "game_id": "GAME_ID", "team_id": "TEAM_ID"})
    t = t.rename(columns={"pace": "own_pace"})
    opp = pregame[["game_id", "team_id", "elo", "pace", "opp_efg", "defense"]].set_axis(
        ["GAME_ID", "opp_id", "opp_elo", "opp_pace", "opp_shooting_allowed", "opp_defense"], axis=1)
    t = t.merge(opp, on=["GAME_ID", "opp_id"])
    p = p[p.SEASON >= FIRST_SEASON].merge(t, on=["GAME_ID", "TEAM_ID"], how="left", validate="many_to_one")
    g = games[["game_id", "home_id", "home_edge", "playoffs"]].rename(columns={"game_id": "GAME_ID"})
    p = p.merge(g, on="GAME_ID", how="left", validate="many_to_one")
    p["home"] = (p.TEAM_ID == p.home_id).astype(int)
    p["strength_gap"] = (p.elo - p.opp_elo) / 28 + p.home_edge * (2 * p.home - 1)
    p["strength_gap_size"] = p.strength_gap.abs()
    p = p.merge(big, on=["GAME_ID", "opp_id"], how="left", validate="many_to_one")
    p = p.fillna({"opp_rebounding": 39.5, "opp_best_big": 8.3})  # typical values, for season openers
    p["top_defense"] = (p.opp_defense < -.6).astype(int)  # lower is better
    p["top_big"] = (p.opp_best_big > 9).astype(int)
    p = add_matchups(add_lineup(p, lineup)).copy()
    # Team games since his last appearance, using dates of earlier games only.
    dates = {k: np.sort(d.to_numpy()) for k, d in team[team.SEASON >= "1996-97"].groupby(["TEAM_ID", "SEASON"]).GAME_DATE}
    last = p.GAME_DATE - pd.to_timedelta(p.days_off, unit="D")
    p["team_games_missed"] = 0
    for key, d in p.groupby(["TEAM_ID", "SEASON"]):
        when = dates[key]
        p.loc[d.index, "team_games_missed"] = (np.searchsorted(when, d.GAME_DATE.to_numpy()) -
                                               np.searchsorted(when, last[d.index].to_numpy(), side="right"))
    keep = ["GAME_ID", "GAME_DATE", "SEASON", "SEASON_TYPE", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "opp_id",
            "MIN", "PTS", "REB", "AST"]
    return p[keep + FEATURES + TRIED].sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"], ignore_index=True)


if __name__ == "__main__":
    rows = build_players(*load())
    rows.to_parquet(DATA / "features/players.parquet", index=False)
    print(f"{len(rows):,} player-games, {rows.SEASON.min()} to {rows.SEASON.max()}")
