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
    pre2, games2 = ft.build(team, adv, players, raw[3])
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
    a, b = av.missing_strength(team, players, raw[3]), av.missing_strength(team, changed, raw[3])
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


def test_unplayed_games_get_the_same_features_as_played_ones(raw, built):
    """Predict a past day as if it had not happened. Features must equal the training ones."""
    import tonight
    team = raw[0]
    today = team[team.GAME_DATE == CUTOFF]
    keys = ["GAME_ID", "GAME_DATE", "SEASON", "SEASON_TYPE", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "MATCHUP"]
    before = [d[d.GAME_DATE < CUTOFF] for d in raw[:3]]
    team2, adv2 = tonight.add_unplayed(before[0], before[1], today[keys])
    _, live = ft.build(team2, adv2, before[2], raw[3][raw[3].GAME_DATE <= CUTOFF])
    a, b = (g[g.date == CUTOFF].drop(columns=NOT_PREGAME).reset_index(drop=True) for g in (built[1], live))
    assert len(a) == len(today) / 2 > 5
    pd.testing.assert_frame_equal(a, b)


def test_injury_names_match_across_sources():
    from injuries import player_key
    for report, ours in [("Barnes,Scottie", "Scottie Barnes"), ("PierreJr.,Jaron", "Jaron Pierre Jr."),
                         ("Jokic,Nikola", "Nikola Jokić"), ("Tomlin,Nae'Qwan", "Nae'Qwan Tomlin"),
                         ("PorterJr.,Michael", "Michael Porter Jr."), ("Jackson-Davis,Trayce", "Trayce Jackson-Davis"),
                         ("LivelyII,Dereck", "Dereck Lively II"), ("Claxton,Nicolas", "Nic Claxton"), ("Yang,Hansen", "Yang Hansen"), ("Gilgeous-Alexander,Shai", "Shai Gilgeous-Alexander")]:
        assert player_key(report) == player_key(ours), report


def test_injury_report_layout():
    from injuries import parse_pages
    x = [23, 120, 200, 264, 425, 586, 666]
    def line(top, *cells):
        return [{"text": c, "x0": x[i], "top": top} for i, c in cells]
    head = ["GameDate", "GameTime", "Matchup", "Team", "PlayerName", "CurrentStatus", "Reason"]
    one = line(108, *enumerate(head)) + line(129, (0, "12/28/2026"), (1, "07:30(ET)"), (2, "NOP@TOR"),
        (3, "TorontoRaptors"), (4, "Barnes,Scottie"), (5, "Out"), (6, "Knee")) + line(140, (6, "Strain"))
    two = line(60, (4, "Battle,Jamison"), (5, "Questionable")) + line(80, (2, "GSW@PHX"),
        (3, "GoldenStateWarriors"), (6, "NOTYETSUBMITTED"))
    players, pending = parse_pages([one, two])
    assert players[["team", "player", "status"]].values.tolist() == [
        ["TorontoRaptors", "Barnes,Scottie", "Out"], ["TorontoRaptors", "Battle,Jamison", "Questionable"]]
    assert pending.team.tolist() == ["GoldenStateWarriors"]
    with pytest.raises(ValueError, match="layout"):
        parse_pages([two])


def test_scoring_uses_the_last_prediction_for_each_game(raw, tmp_path, monkeypatch, capsys):
    import tonight
    home = raw[0][(raw[0].GAME_DATE == CUTOFF) & raw[0].MATCHUP.str.contains("vs.", regex=False)]
    def log(margin, win, when):
        return pd.DataFrame({"game_id": home.GAME_ID, "home_team": home.TEAM_ABBREVIATION, "predicted_at_utc": when,
                             **{f"margin_{n}": margin for n in ("report", "last_game")},
                             **{f"home_win_{n}": win for n in ("report", "last_game")}})
    wrong = log(-home.PLUS_MINUS, (home.PLUS_MINUS < 0) * .8 + .1, "2024-01-15T15:00:00Z")
    right = log(home.PLUS_MINUS, (home.PLUS_MINUS > 0) * .8 + .1, "2024-01-15T22:00:00Z")
    path = tmp_path / "log.csv"
    pd.concat([right, wrong]).to_csv(path, index=False)
    monkeypatch.setattr(tonight, "LOG", path)
    tonight.score()
    table = pd.read_csv(__import__("io").StringIO(capsys.readouterr().out), sep=r"\s+")
    assert (table.games == len(home)).all() and (table.accuracy == 1).all() and (table.margin_mae == 0).all()


def test_only_reports_printed_before_tipoff_are_kept():
    from fetch_injuries import newest_before_tip, tip_time
    day = pd.Timestamp("2021-03-21")
    assert tip_time(day, "01:00(ET)").hour == 13 and tip_time(day, "12:30(ET)").hour == 12
    assert tip_time(day, "11:00(ET)").hour == 11 and tip_time(day, "10:30(ET)").hour == 22
    tip = day + pd.Timedelta(hours=19)
    rows = pd.DataFrame({"date": day, "matchup": "A@B", "team_key": "a", "player_key": "x", "tip": tip,
                         "issued": [tip - pd.Timedelta(hours=h) for h in (20, 2, 0, -1)],
                         "status": ["Questionable", "Out", "Available", "Available"]})
    assert newest_before_tip(rows).status.tolist() == ["Out"]


def test_live_odds_behave():
    from live import GAME_SECONDS, fair_odds, live_win_probability as p
    from play_by_play import seconds_left
    assert p(0, GAME_SECONDS, 6, 14) == pytest.approx(ev.win_probability([6], 14)[0])  # same as pregame
    assert p(5, 720, 3, 14) == pytest.approx(1 - p(-5, 720, -3, 14))  # same from either side
    assert p(3, 0, -9, 14) == pytest.approx(1) and p(-1, 0, 9, 14) == pytest.approx(0)
    assert p(0, 0, 9, 14) == pytest.approx(.5, abs=1e-3)
    assert p(5, 120, 0, 14) > p(5, 720, 0, 14) > p(5, 1440, 0, 14)
    assert seconds_left(1, "PT12M00.00S") == 2880 and seconds_left(4, "PT00M30.50S") == 30.5
    assert seconds_left(2, "") == 1440 and seconds_left(5, "PT05M00.00S") == 300
    assert fair_odds(.6) == "-150" and fair_odds(.4) == "+150"


def test_injury_report_feature(raw, players):
    """The report shifts the last-game guess, only where filed, using earlier seasons' rates."""
    import availability as av
    team, reports = raw[0], raw[3]
    m = av.missing_strength(team, players, reports)
    dates = m.GAME_ID.map(team.drop_duplicates("GAME_ID").set_index("GAME_ID").GAME_DATE)
    assert (m.loc[dates < "2018-12-17", ["news_win_shares", "news_minutes"]] == 0).all().all()
    late = m[dates >= "2019-10-01"]
    expected, truth = late.lagged_win_shares + late.news_win_shares, late.oracle_win_shares
    assert expected.corr(truth) > late.lagged_win_shares.corr(truth) + .03
    # Changing who sat out in a season must not change that season's own rates.
    _, r = av.list_rosters(team, players)
    r = av.add_report_status(r, reports)
    r = r[r.filed]
    flipped = r.assign(oracle_out=r.oracle_out ^ (r.SEASON == "2023-24"))
    a, b = av.chance_of_sitting(r), av.chance_of_sitting(flipped)
    assert np.allclose(a[r.SEASON <= "2023-24"], b[r.SEASON <= "2023-24"])
    assert not np.allclose(a[r.SEASON == "2024-25"], b[r.SEASON == "2024-25"])
    assert a.between(0, 1).all()


def test_watch_mode_saves_only_real_changes(tmp_path, monkeypatch):
    import tonight
    monkeypatch.setattr(tonight, "LOG", tmp_path / "log.csv")
    def rows(margins, when, model="2024-25 v2"):
        return pd.DataFrame({"game_id": ["001", "002"], "margin_report": margins, "home_win_report": .5,
                             "trained_through": model, "predicted_at_utc": when})
    first = rows([3.123456, -2.0], "2026-01-01T20:00:00Z")
    assert len(tonight.changed(first, tonight.last_saved())) == 2  # nothing saved yet
    tonight.save(first)
    assert tonight.changed(first, tonight.last_saved()).empty  # rounding in the file is not news
    second = rows([3.123456, -4.5], "2026-01-01T20:15:00Z")
    assert tonight.changed(second, tonight.last_saved()).game_id.tolist() == ["002"]
    tonight.save(tonight.changed(second, tonight.last_saved()))
    assert tonight.last_saved().margin_report.to_dict() == {"001": 3.1235, "002": -4.5}
    assert len(tonight.changed(rows([3.123456, -4.5], "x", "2025-26 v3"), tonight.last_saved())) == 2


def test_started_games_are_locked():
    import tonight
    from datetime import datetime, timezone
    d = pd.DataFrame({"game_id": ["1", "2"], "tipoff_utc": ["2026-01-02T00:30:00Z", "2026-01-02T03:00:00Z"]})
    now = datetime(2026, 1, 2, 0, 30, tzinfo=timezone.utc)
    assert tonight.not_started(d, now).game_id.tolist() == ["2"]
