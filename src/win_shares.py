"""Approximate win shares for every player in every game.

Follows the published Basketball Reference method (Dean Oliver's points produced and
individual defensive rating), applied to single games. League averages come from the
previous season, so a game's win shares never depend on later games.
"""
import numpy as np
import pandas as pd

BOX = ["MIN", "FGM", "FGA", "FG3M", "FTM", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF", "PTS"]


def ratio(a, b):
    """a / b, or 0 where b is not positive."""
    return np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)


def scoring_possessions(d, side):
    miss = 1 - ratio(d[side + "FTM"], d[side + "FTA"])
    return d[side + "FGM"] + (1 - miss ** 2) * 0.4 * d[side + "FTA"]


def with_opponent(team):
    t = team[["GAME_ID", "TEAM_ID", "SEASON", "SEASON_TYPE"] + BOX].rename(columns={c: "t_" + c for c in BOX})
    o = team[["GAME_ID", "TEAM_ID"] + BOX].rename(columns={"TEAM_ID": "opp_id", **{c: "o_" + c for c in BOX}})
    d = t.merge(o, on="GAME_ID")
    d = d[d.TEAM_ID != d.opp_id].copy()

    def possessions(a, b):
        oreb = ratio(d[a + "OREB"], d[a + "OREB"] + d[b + "DREB"])
        return d[a + "FGA"] + .4 * d[a + "FTA"] - 1.07 * oreb * (d[a + "FGA"] - d[a + "FGM"]) + d[a + "TOV"]
    d["poss"] = (possessions("t_", "o_") + possessions("o_", "t_")) / 2
    d["pace"] = 240 * d.poss / d.t_MIN.clip(lower=200)
    return d


def league_averages(d):
    """Averages to use in each season: those of the season before it."""
    rs = d[d.SEASON_TYPE == "Regular Season"].groupby("SEASON")
    own = pd.DataFrame({"lg_ppp": rs.t_PTS.sum() / rs.poss.sum(), "lg_ppg": rs.t_PTS.mean(),
                        "lg_pace": rs.pace.mean()})
    return own.shift(1).fillna(own.iloc[0]).reset_index()


def win_shares(players, team):
    """Offensive plus defensive win shares, aligned to the rows of players."""
    g = with_opponent(team)
    g = g.merge(league_averages(g), on="SEASON").drop(columns=["SEASON", "SEASON_TYPE"])
    d = players[["GAME_ID", "TEAM_ID"] + BOX].merge(g, on=["GAME_ID", "TEAM_ID"], how="left", validate="many_to_one")
    share = (d.MIN / (d.t_MIN / 5)).clip(upper=1)

    # Offense: points produced against possessions used.
    on_court = 5 * d.MIN / d.t_MIN
    q_ast = np.clip(share * 1.14 * ratio(d.t_AST - d.AST, d.t_FGM)
                    + (1 - share) * ratio(d.t_AST * on_court - d.AST, d.t_FGM * on_court - d.FGM), 0, 1)
    own_eff = ratio(d.PTS - d.FTM, 2 * d.FGA)
    mates_eff = ratio((d.t_PTS - d.t_FTM) - (d.PTS - d.FTM), 2 * (d.t_FGA - d.FGA))
    ft_miss = 1 - ratio(d.FTM, d.FTA)
    t_score = scoring_possessions(d, "t_")
    orb = ratio(d.t_OREB, d.t_OREB + d.o_DREB)
    play = ratio(t_score, d.t_FGA + .4 * d.t_FTA + d.t_TOV)
    orb_weight = ratio((1 - orb) * play, (1 - orb) * play + orb * (1 - play))
    keep = 1 - ratio(d.t_OREB, t_score) * orb_weight * play
    created = d.FGM * (1 - .5 * own_eff * q_ast) + .5 * mates_eff * d.AST + (1 - ft_miss ** 2) * .4 * d.FTA
    used = (created * keep + d.OREB * orb_weight * play + (d.FGA - d.FGM) * (1 - 1.07 * orb)
            + ft_miss ** 2 * .4 * d.FTA + d.TOV)
    mates_value = ratio(d.t_FGM - d.FGM + .5 * (d.t_FG3M - d.FG3M), d.t_FGM - d.FGM)
    produced = ((2 * (d.FGM + .5 * d.FG3M) * (1 - .5 * own_eff * q_ast) + mates_value * mates_eff * d.AST
                 + d.FTM) * keep + d.OREB * orb_weight * play * ratio(d.t_PTS, t_score))

    # Defense: team defense, adjusted by the player's own stops.
    dor = ratio(d.o_OREB, d.o_OREB + d.t_DREB)
    dfg = ratio(d.o_FGM, d.o_FGA)
    miss_weight = ratio(dfg * (1 - dor), dfg * (1 - dor) + (1 - dfg) * dor)
    o_ft_miss = 1 - ratio(d.o_FTM, d.o_FTA)
    stops = (d.STL + d.BLK * miss_weight * (1 - 1.07 * dor) + d.DREB * (1 - miss_weight)
             + ((d.o_FGA - d.o_FGM - d.t_BLK) * miss_weight * (1 - 1.07 * dor) + d.o_TOV - d.t_STL)
             * d.MIN / d.t_MIN + ratio(d.PF, d.t_PF) * .4 * d.o_FTA * o_ft_miss ** 2)
    stop_rate = ratio(stops * d.t_MIN, d.poss * d.MIN)
    team_def = ratio(d.o_PTS, d.poss)
    allowed = team_def + .2 * (ratio(d.o_PTS, scoring_possessions(d, "o_")) * (1 - stop_rate) - team_def)

    points_per_win = .32 * d.lg_ppg * d.pace / d.lg_pace
    offense = produced - .92 * d.lg_ppp * used
    defense = d.MIN / d.t_MIN * d.poss * (1.08 * d.lg_ppp - allowed)
    return ((offense + defense) / points_per_win).to_numpy()
