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
    pre2, games2 = ft.build(team, adv)
    pd.testing.assert_frame_equal(pre[pre.date <= CUTOFF], pre2[pre2.date <= CUTOFF])
    a, b = (g[g.date <= CUTOFF].drop(columns=NOT_PREGAME) for g in (games, games2))
    pd.testing.assert_frame_equal(a, b)
    # The scramble must matter afterwards, or this test proves nothing.
    after = pre.date > CUTOFF + pd.Timedelta(days=10)
    for c in ft.STATS + ["elo", "margin_recent"]:
        assert not np.allclose(pre.loc[after, c], pre2.loc[after, c]), c


def test_no_missing_values_and_one_row_per_game(built):
    pre, games = built
    assert not pre.isna().any().any()
    assert not games.isna().any().any()
    assert games.game_id.is_unique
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
