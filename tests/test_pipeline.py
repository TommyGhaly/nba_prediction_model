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


def test_scoring_uses_the_last_prediction_for_each_game(raw, tmp_path, monkeypatch):
    import score
    home = raw[0][(raw[0].GAME_DATE == CUTOFF) & raw[0].MATCHUP.str.contains("vs.", regex=False)]
    def log(margin, win, when):
        return pd.DataFrame({"game_id": home.GAME_ID, "date": "2024-01-15", "home_team": home.TEAM_ABBREVIATION,
                             "away_team": home.MATCHUP.str[-3:], "tipoff_utc": "2024-01-16T00:00:00Z", "predicted_at_utc": when,
                             **{f"margin_{n}": margin for n in ("report", "last_game")},
                             **{f"home_win_{n}": win for n in ("report", "last_game")}})
    wrong = log(-home.PLUS_MINUS, (home.PLUS_MINUS < 0) * .8 + .1, "2024-01-15T15:00:00Z")
    right = log(home.PLUS_MINUS, (home.PLUS_MINUS > 0) * .8 + .1, "2024-01-15T22:00:00Z")
    monkeypatch.setattr(score, "GAME_LOG", tmp_path / "log.csv")
    pd.concat([right, wrong]).to_csv(tmp_path / "log.csv", index=False)
    text = score.score_games(raw[0])
    assert f"{len(home)} scored, 0 waiting" in text
    assert text.count("  right") == min(len(home), 15) and "wrong" not in text
    monkeypatch.setattr(score, "PLAYER_LOG", tmp_path / "none.csv")
    r = score.summary(raw[2], raw[0])
    assert r["games"]["right"] == r["games"]["scored"] == len(home) and r["players"] is None
    assert len(r["games"]["latest"]) == len(home)  # a day is never cut short
    assert r["games"]["days"] == [{"date": "2024-01-15", "right": len(home), "scored": len(home)}]


def test_player_scoring(raw, tmp_path, monkeypatch):
    """Perfect projections score zero error, and a player who sat is counted apart."""
    import score
    day = raw[2][(raw[2].GAME_DATE == CUTOFF) & (raw[2].MIN > 0)].head(40)
    log = day[["GAME_ID", "PLAYER_ID", "PLAYER_NAME", "MIN", "PTS", "REB", "AST"]].assign(
        team="X", sit=.1, predicted_at_utc="2024-01-15T22:00:00Z")
    for c in score.STATS:
        log[f"{c}_low"], log[f"{c}_high"] = log[c] - 1, log[c] + 1
    log = pd.concat([log, log.head(1).assign(PLAYER_ID=-1, sit=.6)])
    monkeypatch.setattr(score, "PLAYER_LOG", tmp_path / "players.csv")
    log.to_csv(tmp_path / "players.csv", index=False)
    text = score.score_players(raw[2][raw[2].GAME_DATE <= CUTOFF], raw[0])
    assert "40 projections scored; 1 did not play (4.6 expected)" in text
    row = next(line.split() for line in text.splitlines() if line.startswith("PTS"))
    assert float(row[1]) == 0 and float(row[2]) > 2 and float(row[3]) == 1
    monkeypatch.setattr(score, "GAME_LOG", tmp_path / "none.csv")
    r = score.summary(raw[2][raw[2].GAME_DATE <= CUTOFF], raw[0])
    assert r["games"] is None and (r["players"]["scored"], r["players"]["sat"]) == (40, 1)
    assert [x["model"] for x in r["players"]["stats"]] == [0] * 4 and len(r["players"]["surprises"]) == 5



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


@pytest.fixture(scope="session")
def one_game(raw):
    """A cached game with its box score and each player's norms."""
    import live_features as lf
    import play_by_play as pbp
    games = pd.read_parquet(ft.DATA / "features/games.parquet", columns=["game_id", "season", "home_id", "away_id"])
    cached = {p.name[:10] for p in pbp.FOLDER.glob("*.json.gz")}
    games = games[games.game_id.isin(cached) & (games.season == "2023-24")]
    if games.empty:
        pytest.skip("no play-by-play downloaded")
    g = games.iloc[0]
    n = lf.norms_before_each_game(raw[2])
    norms = n[n.GAME_ID == g.game_id].set_index("PLAYER_ID")[["minutes", "ws", "form"]].to_dict("index")
    return g, pbp.actions(g.game_id), norms


def test_rebuilt_game_matches_the_box_score(raw, one_game):
    from game_state import GameState, in_order, starters
    g, events, _ = one_game
    first = starters(events)
    assert all(len(first[t]) == 5 for t in (g.home_id, g.away_id))
    state = GameState(g.home_id, g.away_id, first)
    for e in in_order(events):
        state.update(e)
    box = raw[2][raw[2].GAME_ID == g.game_id].set_index("PLAYER_ID")
    for player, row in box.iterrows():
        assert abs(state.seconds[player] / 60 - row.MIN) <= 1.2
        assert state.stats[player]["PTS"] == row.PTS and state.stats[player]["PF"] == row.PF


def test_live_features_ignore_later_events(one_game, monkeypatch):
    """Erase everything after halftime. Features up to halftime must not move."""
    import live_features as lf
    from game_state import elapsed_at, starters
    from play_by_play import clock_seconds
    g, events, norms = one_game
    full = lf.replay(g.game_id, g.home_id, g.away_id, norms)
    early = [e for e in events if elapsed_at(e["period"], clock_seconds(e["clock"])) < 1440]
    lineup = starters(events)
    monkeypatch.setattr(lf, "actions", lambda game_id: early)
    monkeypatch.setattr(lf, "starters", lambda e: lineup)  # starters are announced before tip-off
    cut = lf.replay(g.game_id, g.home_id, g.away_id, norms)
    pd.testing.assert_frame_equal(full[full.seconds_left >= 1440], cut[cut.seconds_left >= 1440])
    assert not np.allclose(full.form[full.seconds_left < 1000], cut.form[cut.seconds_left < 1000])


def test_live_corrections_treat_both_teams_alike(one_game):
    import live_model as lm
    import live_features as lf
    g, _, norms = one_game
    rng = np.random.default_rng(0)
    d = pd.concat([lf.replay(g.game_id, g.home_id, g.away_id, norms)] * 60, ignore_index=True)
    d[lf.FEATURES + ["lead"]] += rng.normal(size=(len(d), len(lf.FEATURES) + 1))
    d["pregame"], d["home_margin"] = rng.normal(2, 5, len(d)), rng.normal(2, 13, len(d))
    flipped = d.assign(**{c: -d[c] for c in lf.FEATURES + ["lead", "pregame", "home_margin"]})
    for model in (lm.LinearCorrection(), lm.TreeCorrection(trees=20)):
        model.fit(d)
        np.testing.assert_allclose(model.predict(flipped), -model.predict(d), atol=1e-6)


def test_player_features_ignore_tonight_and_later(raw):
    """Distort every box score from the cutoff on. Player features up to that day must not move."""
    import player_features as pf
    team, adv, players, reports = (d[d.SEASON >= "2020-21"] if "SEASON" in d else d for d in raw)
    rng = np.random.default_rng(0)
    late = (players.GAME_DATE >= CUTOFF).to_numpy()
    changed = players.copy()
    for c in ("MIN", "PTS", "REB", "AST", "FGA", "WS"):
        changed.loc[late, c] = changed.loc[late, c] * rng.uniform(.2, 3, late.sum())
    a, b = (pf.build_players(team, adv, p, reports) for p in (players, changed))
    key = ["GAME_ID", "PLAYER_ID"]
    day = a.GAME_DATE <= CUTOFF
    pd.testing.assert_frame_equal(a.loc[day, key + pf.FEATURES], b.loc[b.GAME_DATE <= CUTOFF, key + pf.FEATURES])
    after = a.GAME_DATE > CUTOFF + pd.Timedelta(days=10)
    for c in ("min_10", "pts_rate", "vs_team_pts", "allows_reb_similar", "star_out_min", "ws_share_change", "opp_best_big"):
        assert not np.allclose(a.loc[after, c], b.loc[after, c], equal_nan=True), c


def test_tonights_players_get_the_same_features_as_past_ones(raw):
    """Project a past day as if it had not happened. Features must equal the training ones."""
    import player_features as pf
    import tonight
    from player_tonight import blank_rows
    team, adv, players, reports = (d[d.SEASON >= "2020-21"] if "SEASON" in d else d for d in raw)
    real = pf.build_players(team, adv, players, reports)
    real = real[real.GAME_DATE == CUTOFF].reset_index(drop=True)
    past = [d[d.GAME_DATE < CUTOFF] for d in (team, adv, players)]
    games = team[team.GAME_DATE == CUTOFF]
    keys = ["GAME_ID", "GAME_DATE", "SEASON", "SEASON_TYPE", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "MATCHUP"]
    team2, adv2 = tonight.add_unplayed(past[0], past[1], games[keys])
    squad = players[players.GAME_DATE == CUTOFF]
    live = pf.build_players(team2, adv2, blank_rows(past[2], squad), reports[reports.GAME_DATE <= CUTOFF])
    live = live[live.GAME_DATE == CUTOFF].reset_index(drop=True)
    assert len(real) > 100
    pd.testing.assert_frame_equal(real[["PLAYER_ID"] + pf.FEATURES], live[["PLAYER_ID"] + pf.FEATURES], check_dtype=False)


def test_player_ranges_cover_most_results():
    from player_model import likely_range, range_table
    rng = np.random.default_rng(0)
    guess = pd.Series(rng.uniform(2, 30, 20000))
    actual = guess + rng.normal(size=20000) * np.sqrt(guess)
    low, high = likely_range(range_table(guess, actual), guess.to_numpy())
    assert ((actual >= low) & (actual <= high)).mean() == pytest.approx(.8, abs=.02)
    assert (low >= 0).all()


def test_live_games_get_the_same_features_as_training(one_game):
    """Cut a past game at several moments, as the live feed would. Features must match training."""
    import live_features as lf
    from game_state import elapsed_at, starters
    from play_by_play import clock_seconds
    g, events, norms = one_game
    trained = lf.replay(g.game_id, g.home_id, g.away_id, norms).set_index("seconds_left")
    for left in (2400, 1440, 900, 300, 60, 30):
        now = lf.GAME_SECONDS - left
        seen = [e for e in events if elapsed_at(e["period"], clock_seconds(e["clock"])) < now]
        last = max(seen, key=lambda e: (elapsed_at(e["period"], clock_seconds(e["clock"])), e["orderNumber"]))
        score = int(last["scoreHome"]), int(last["scoreAway"])
        row, _ = lf.current(seen, g.home_id, g.away_id, norms, starters(events), now, score)
        for c in lf.FEATURES + ["lead"]:
            assert row[c] == pytest.approx(trained.loc[left, c]), (left, c)


def test_dashboard_answers_only_its_own_page():
    import threading
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    import dashboard

    class Board:
        auto, stage, next_check, checks = True, None, 0, 0
        working = threading.Lock()
        def state(self):
            return dashboard.clean({"p": float("nan"), "n": np.float64(.5)})
        def check(self):
            Board.checks += 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
    port = server.server_address[1]
    dashboard.Handler.board, dashboard.Handler.hosts = Board(), (f"127.0.0.1:{port}",)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method, path, **headers):
        c = HTTPConnection("127.0.0.1", port, timeout=5)
        c.request(method, path, headers=headers)
        answer = c.getresponse()
        return answer.status, answer.read()
    try:
        assert ask("GET", "/api/state") == (200, b'{"p": null, "n": 0.5}')
        assert ask("GET", "/")[0] == 200
        assert ask("GET", "/api/state", Host="evil.test")[0] == 403
        assert ask("POST", "/api/check")[0] == 403 and Board.checks == 0
        assert ask("POST", "/api/check", **{"X-Dashboard": "1"})[0] == 202
        assert ask("POST", "/api/auto/off", **{"X-Dashboard": "1"})[0] == 200 and dashboard.Handler.board.auto is False
        assert ask("GET", "/../data/live_log.csv")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_chart_ticks_match_the_live_odds(one_game):
    """The chart's odds after each basket equal what the display would have shown at that moment."""
    import joblib
    import live
    from game_state import elapsed_at, in_order, starters
    from play_by_play import clock_seconds
    path = ft.DATA.parent / "models/live.joblib"
    if not path.exists():
        pytest.skip("live model not trained")
    g, events, norms = one_game

    class Context:
        model, spread, ticks, names = joblib.load(path), 14.0, {}, {}
    Context.norms = norms
    game = {"gameId": g.game_id, "homeTeam": {"teamId": g.home_id}, "awayTeam": {"teamId": g.away_id}}
    live.add_ticks(Context, game, 3.0, events, starters(events))
    ticks = Context.ticks[g.game_id]
    times = sorted(ticks)
    assert len(times) > 60 and all(0 <= ticks[t][0] <= 1 for t in times)
    for t in (times[5], times[len(times) // 2]):
        seen = [e for e in in_order(events) if elapsed_at(e["period"], clock_seconds(e["clock"])) <= t]
        game["awayTeam"]["score"], game["homeTeam"]["score"] = ticks[t][1:3]
        p, _ = live.trained_odds(Context, game, 3.0, 2880 - t, seen, starters(events))
        assert p == pytest.approx(ticks[t][0])
    before = {t: list(v) for t, v in ticks.items()}
    live.add_ticks(Context, game, 3.0, events, starters(events))
    assert ticks == before


def test_public_feed_is_read_only_and_leaves_out_private_parts(monkeypatch):
    import json as js
    import time
    from http.client import HTTPConnection
    import share

    class Board:
        stage, context, calls = None, object(), 0
        def state(self):
            Board.calls += 1
            return {"games": [{"id": "1"}], "day": "Monday", "error": "secret path", "record": "x", "auto": True,
                    "live_error": "y", "stage": None, "changes": []}

    monkeypatch.setattr(share, "PORT", 0)
    feed = share.Feed(Board())
    feed.start(tunnel=False)
    port = feed.server.server_address[1]

    def ask(method, path):
        c = HTTPConnection("127.0.0.1", port, timeout=5)
        c.request(method, path)
        a = c.getresponse()
        return a.status, a.read(), dict(a.getheaders())
    try:
        for _ in range(40):
            if feed.body:
                break
            time.sleep(.1)
        status, body, headers = ask("GET", "/state.json?t=1")
        assert status == 200 and js.loads(body) == {"games": [{"id": "1"}], "day": "Monday", "key": feed.key}
        assert headers["Access-Control-Allow-Origin"] == "https://tommyghaly.github.io"
        for path in ("/", "/api/state", "/api/check", "/../src/share.py", "/state.json/../x", "/live.json"):
            assert ask("GET", path)[0] == 404, path
        assert ask("POST", "/state.json")[0] == 501 and ask("POST", "/api/check")[0] == 501
        before = Board.calls
        for _ in range(50):
            assert ask("GET", "/state.json")[0] == 200
        assert Board.calls - before <= 1  # many visitors, one shared copy
    finally:
        feed.closed = True
        feed.server.shutdown()
        feed.server.server_close()


def test_possessions_match_the_nba(raw):
    """The count from play-by-play against the NBA's own, over games already on this computer."""
    import box_scores
    from play_by_play import FOLDER, actions
    games = sorted(p.name[:10] for p in FOLDER.glob("00225*.json.gz"))[::25]
    if len(games) < 20:
        pytest.skip("needs saved play-by-play")
    official = raw[1][raw[1].GAME_ID.isin(games)].set_index(["GAME_ID", "TEAM_ID"]).POSS
    off = pd.Series({(g, t): n - official[g, t] for g in games
                     for t, n in box_scores.possessions(actions(g), official[g].index.tolist()).items()})
    assert len(off) == 2 * len(games) and (off == 0).mean() > .8 and (off.abs() <= 1).mean() > .97


def test_box_scores_add_only_finished_games(raw, tmp_path, monkeypatch):
    """New rows keep the tables' layout, unfinished games stay out, and a second run adds nothing."""
    import box_scores
    for name, d in zip(box_scores.TABLES, (raw[0], raw[1], raw[2].drop(columns="WS"))):
        d[d.SEASON >= "2024-25"].to_parquet(tmp_path / f"{name}.parquet", index=False)
    before = {t: pd.read_parquet(tmp_path / f"{t}.parquet") for t in box_scores.TABLES}
    stats = {**dict.fromkeys(box_scores.BOX.values(), 5), "minutes": "PT240M00.00S", "turnoversTotal": 7, "plusMinusPoints": 3}

    def side(team, score):
        person = {"personId": team, "name": "A Player", "played": "1", "statistics": {**stats, "minutes": "PT30M31.00S"}}
        return {"teamId": team, "teamTricode": f"T{team}", "teamCity": "Test", "teamName": str(team), "score": score,
                "statistics": stats, "players": [person, {**person, "personId": team + 10, "played": "0"}]}

    box = {"gameId": "0022699999", "gameStatus": 3, "gameEt": "2099-01-01T19:30:00-05:00", "homeTeam": side(1, 101), "awayTeam": side(2, 99)}
    asked = []

    class Box:
        def __init__(self, game_id, **_):
            asked.append(game_id)

        def get_dict(self):
            return {"game": box}

    shot = {"actionType": "2pt", "shotResult": "Missed", "period": 1, "clock": "PT05M00.00S", "orderNumber": 1, "actionNumber": 1}
    monkeypatch.setattr(box_scores.boxscore, "BoxScore", Box)
    monkeypatch.setattr(box_scores.play_by_play, "pause", lambda: None)
    monkeypatch.setattr(box_scores, "actions", lambda g: [{**shot, "teamId": t, "possession": t, "orderNumber": t, "actionNumber": t} for t in (1, 2)])
    board = [{"gameId": "0022699999", "gameStatus": 3}, {"gameId": "0022699998", "gameStatus": 2}, {"gameId": "0032699997", "gameStatus": 3}]
    assert box_scores.update(tmp_path, board) == ["0022699999"] and asked == ["0022699999"]
    for t, old in before.items():
        new = pd.read_parquet(tmp_path / f"{t}.parquet")
        assert new.dtypes.equals(old.dtypes) and len(new) == len(old) + 2
        pd.testing.assert_frame_equal(new[new.GAME_ID != "0022699999"].reset_index(drop=True), old)
    team = pd.read_parquet(tmp_path / "team_games.parquet").tail(2)
    assert team.WL.tolist() == ["W", "L"] and team.MATCHUP.tolist() == ["T1 vs. T2", "T2 @ T1"] and team.TOV.eq(7).all()
    assert box_scores.update(tmp_path, board) == []


def test_cloud_page_keeps_results_until_the_next_ones(tmp_path):
    import cloud
    game = lambda i, phase, ticks=(): {"id": i, "phase": phase, "ticks": list(ticks), "tipoff": "2026-12-29T00:30:00Z"}
    page = {"games": [game("a", "final", [[1, .5, 2, 0, ""]]), game("b", "live")], "earlier": []}
    # Same evening: a finished chart is reused, not lost.
    games, earlier = cloud.combine([game("a", "final"), game("b", "final", [[1, .6, 0, 2, ""]])], page)
    assert [len(g["ticks"]) for g in games] == [1, 1] and games[0]["label"] == "Final, Dec 28" and earlier == []
    # Next day: yesterday's results stay until today's first game ends.
    games, earlier = cloud.combine([game("c", "before")], {"games": games, "earlier": []})
    assert [g["id"] for g in earlier] == ["a", "b"]
    games, earlier = cloud.combine([game("c", "live")], {"games": games, "earlier": earlier})
    assert [g["id"] for g in earlier] == ["a", "b"]
    assert cloud.combine([game("c", "final")], {"games": games, "earlier": earlier})[1] == []


def test_cloud_waits_only_while_games_are_left():
    import cloud
    now = pd.Timestamp("2026-12-31T01:00Z")
    game = lambda phase, tip="2026-12-31T00:00Z": {"phase": phase, "tipoff": tip}
    assert cloud.seconds_to_next([game("final"), game("live")], now) == 120
    assert cloud.seconds_to_next([game("final"), game("before", "2026-12-31T03:00Z")], now) == 1800
    assert cloud.seconds_to_next([game("before", "2026-12-31T01:30Z")], now) == 600  # late scratches
    assert cloud.seconds_to_next([game("before", "2026-12-31T01:15Z")], now) == 900  # tip-off
    assert cloud.seconds_to_next([game("before", "2026-12-31T00:58Z")], now) == 120  # starting late
    assert cloud.seconds_to_next([game("before", "2026-12-31T09:00Z")], now) == 1800
    assert cloud.seconds_to_next([game("final"), game("before", "2026-12-30T18:00Z")], now) == 0  # postponed
    assert cloud.seconds_to_next([], now) is None
