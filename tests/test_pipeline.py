"""Run with: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluation as ev  # noqa: E402
import features as ft  # noqa: E402

CUTOFF = pd.Timestamp("2024-01-15")
NOT_PREGAME = ["home_margin", "home_win", "total_points"]


@pytest.fixture(scope="session")
def raw():
    return ft.load()


@pytest.fixture(scope="session")
def built(raw):
    return ft.build(*raw)


def test_changing_results_never_changes_same_day_or_earlier_features(raw, built):
    """Scramble every result from the cutoff on. Features up to that day must not move."""
    team, adv = raw[0].copy(), raw[1].copy()
    rng = np.random.default_rng(0)
    late = team.GAME_DATE >= CUTOFF
    flip = team.GAME_ID.map(dict(zip(team.GAME_ID.unique(), rng.random(team.GAME_ID.nunique())))) < .5
    # Swap the two teams' lines in half the games and stretch the numbers in all of them.
    team["WL"] = team.WL.where(~(late & flip), team.WL.map({"W": "L", "L": "W"}))
    sign = np.where(late & flip, -1, 1)
    team["PTS"] = team.PTS + np.where(late & flip, -2 * team.PLUS_MINUS, 0)
    team["PLUS_MINUS"] = team.PLUS_MINUS * sign
    team.loc[late, "FTA"] += 40
    team.loc[late, "OREB"] += 15
    num = ["OFF_RATING", "DEF_RATING", "PACE", "EFG_PCT", "TM_TOV_PCT"]
    adv.loc[adv.GAME_DATE >= CUTOFF, num] *= 1.7

    pre, games = built
    from win_shares import win_shares
    keep = (raw[2].GAME_DATE < CUTOFF) | (rng.random(len(raw[2])) > .3)
    players = raw[2][keep]
    players = players.assign(WS=win_shares(players, team[team.SEASON >= "1996-97"]))
    pre2, games2 = ft.build(team, adv, players)
    pd.testing.assert_frame_equal(pre[pre.date <= CUTOFF], pre2[pre2.date <= CUTOFF])
    a, b = (g[g.date <= CUTOFF].drop(columns=NOT_PREGAME) for g in (games, games2))
    pd.testing.assert_frame_equal(a, b)
    # The scramble must matter afterwards, or this test proves nothing.
    after = pre.date > CUTOFF + pd.Timedelta(days=10)
    for c in ft.STATS + ft.AVAILABILITY + ["elo", "margin_recent"]:
        assert not np.allclose(pre.loc[after, c], pre2.loc[after, c]), c


def test_no_missing_values_and_one_row_per_game(built):
    pre, games = built
    assert not pre.isna().any().any()
    assert not games.isna().any().any()
    assert games.game_id.is_unique
    assert not any("oracle" in c for c in [*pre, *games])
    assert len(pre) == 2 * len(games)


def test_features_match_a_hand_calculation(raw, built):
    team, pre = raw[0], built[0]
    row = pre[(pre.team == "BOS") & (pre.season == "2023-24") & (pre.games_played == 25)].iloc[0]
    mine = team[team.TEAM_ID == row.team_id]
    past = mine[(mine.SEASON == "2023-24") & (mine.GAME_DATE < row.date)]
    last = mine[(mine.SEASON == "2022-23") & (mine.SEASON_TYPE == "Regular Season")]
    assert len(past) == 25
    expected = (past.PLUS_MINUS.sum() + 10 * 0.5 * last.PLUS_MINUS.mean()) / 35
    assert row.avg_margin == pytest.approx(expected, abs=1e-6)
    assert row.margin_recent == pytest.approx(past.sort_values("GAME_DATE").PLUS_MINUS.tail(10).mean())
    assert row.rest == min(7, (row.date - past.GAME_DATE.max()).days)
    week = past.GAME_DATE >= row.date - pd.Timedelta(days=7)
    assert row.games_last_7 == week.sum()


def test_test_season_is_locked(built):
    model = ev.linear_margin(["home_edge", "diff_elo"])
    with pytest.raises(ValueError, match="held back"):
        ev.walk_forward(built[1], model, seasons=[ev.TEST])


def test_walk_forward_hides_the_future(built):
    seen = []

    def spy(train, new):
        seen.append((train.season.max(), new.season.unique().tolist(), set(new.columns)))
        return pd.DataFrame({"pred_margin": np.zeros(len(new)), "pred_win": np.full(len(new), .5)})

    out = ev.walk_forward(built[1], spy)
    for newest, (season,), cols in seen:
        assert newest < season
        assert not cols & set(NOT_PREGAME)
    assert ev.game_scores(out)["log_loss"] == pytest.approx(np.log(2))
    assert ev.game_scores(out)["brier"] == pytest.approx(.25)


def test_ridge_is_symmetric_and_neutral(built):
    """Swapping the teams on a neutral court must flip the predicted margin exactly."""
    import game_model as gm
    train = built[1][built[1].season < "2010-11"]
    model, spread = gm.fit(gm.ridge, gm.RIDGE_COLUMNS, {"alpha": 1, "window": None}, train)
    x = train[gm.RIDGE_COLUMNS].tail(50).assign(home_edge=0.0)
    np.testing.assert_allclose(model.predict(x), -model.predict(-x), atol=1e-9)
    assert 10 < spread < 18


def test_model_inputs_exclude_outcomes():
    import game_model as gm
    for cols in (gm.RIDGE_COLUMNS, gm.TREE_COLUMNS):
        assert not set(cols) & set(NOT_PREGAME)
        assert len(cols) == len(set(cols))
        assert not any("oracle" in c for c in cols)


@pytest.fixture(scope="session")
def players(raw):
    return raw[2]


def test_missing_player_features_ignore_tonight_and_later(raw, players):
    """Remove and distort player games from the cutoff on. Only the oracle may notice that day."""
    import availability as av
    team = raw[0]
    late = players.GAME_DATE >= CUTOFF
    gone = late & (np.random.default_rng(0).random(len(players)) < .3)
    changed = players.assign(WS=players.WS.where(~late, players.WS * -5),
                             MIN=players.MIN.where(~late, 48))[~gone]
    a, b = av.missing_strength(team, players), av.missing_strength(team, changed)
    dates = a.GAME_ID.map(team.drop_duplicates("GAME_ID").set_index("GAME_ID").GAME_DATE)
    pregame = [c for c in a if not c.startswith("oracle")]
    pd.testing.assert_frame_equal(a.loc[dates <= CUTOFF, pregame], b.loc[dates <= CUTOFF, pregame])
    pd.testing.assert_frame_equal(a[dates < CUTOFF], b[dates < CUTOFF])
    assert not np.allclose(a.loc[dates == CUTOFF, "oracle_minutes"], b.loc[dates == CUTOFF, "oracle_minutes"])
    assert not np.allclose(a.loc[dates > CUTOFF, "lagged_minutes"], b.loc[dates > CUTOFF, "lagged_minutes"])


def test_win_shares_add_up_to_wins(raw, players):
    """The method is built so a league's win shares roughly equal its wins."""
    rs = players[(players.SEASON == "2023-24") & (players.SEASON_TYPE == "Regular Season")]
    assert np.isfinite(players.WS).all()
    assert rs.WS.sum() == pytest.approx(1230, rel=.08)
    assert rs.groupby("PLAYER_NAME").WS.sum().idxmax() == "Nikola Jokić"


def test_win_shares_do_not_use_later_seasons(raw, players):
    from win_shares import win_shares
    early = players[players.SEASON <= "2005-06"]
    team = raw[0][raw[0].SEASON.between("1996-97", "2005-06")]
    np.testing.assert_allclose(win_shares(early, team), early.WS)
