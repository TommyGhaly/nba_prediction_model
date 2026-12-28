"""Build the public demo page (docs/index.html) from the dashboard and saved data.

It shows a replay of Game 4 of the 2026 Finals, which no model trained on, and the picks the
dashboard has saved for today. GitHub Pages serves the docs folder.

Usage: python src/build_demo.py   (with the dashboard running, to include today's picks)
"""
import json
import urllib.request
from pathlib import Path

import joblib
import pandas as pd

import dashboard
import evaluation as ev
import live
from game_state import GameState, in_order, starters
from live_features import pregame_margins
from play_by_play import actions
from player_tonight import project

ROOT = Path(__file__).resolve().parents[1]
GAME, SEASON = "0042500404", "2025-26"
SITE, REPO = "https://tommyghaly.github.io/nba_prediction_model/", "https://github.com/TommyGhaly/nba_prediction_model"
TITLE = "NBA predictions: watch the win odds move"
ABOUT = ("Play the Knicks' comeback from a 1% chance in Game 4 of the 2026 Finals, as my live model saw it. "
         "Three NBA models, each tested once on a season they had never seen.")


def finals():
    """The replayed game, with predictions from models trained only on earlier seasons."""
    games = pd.read_parquet(ROOT / "data/features/games.parquet")
    g = games[games.game_id == GAME].iloc[0]
    before = pregame_margins(games[games.season <= SEASON], [SEASON]).set_index("game_id").loc[GAME]
    context, events = live.Context(), actions(GAME)
    if context.model["trained_through"] >= SEASON:
        raise SystemExit("the live model has now trained on this season; the replay would not be a fair one")
    live.add_ticks(context, {"gameId": GAME, "homeTeam": {"teamId": g.home_id}, "awayTeam": {"teamId": g.away_id}},
                   before.pregame, events, starters(events))
    state = GameState(g.home_id, g.away_id, starters(events))
    for e in in_order(events):
        state.update(e)
    names = pd.read_parquet(ROOT / "data/team_games.parquet", columns=["TEAM_ID", "TEAM_NAME"]).drop_duplicates(
        "TEAM_ID", keep="last").set_index("TEAM_ID").TEAM_NAME
    rows = pd.read_parquet(ROOT / "data/features/players.parquet")
    people = project(rows[rows.GAME_ID == GAME], joblib.load(ROOT / "models/players.joblib")).assign(sit=0.0)
    people["team"] = people.TEAM_ID.map({g.home_id: g.home_team, g.away_id: g.away_team})

    board = dashboard.Dashboard()
    board.context = context
    d = {"id": GAME, "phase": "final", "status": "Final", "home": g.home_team, "away": g.away_team, "tipoff": None,
         "home_name": names[g.home_id], "away_name": names[g.away_id], "home_score": state.score[g.home_id],
         "away_score": state.score[g.away_id], "home_win": None, "how": None, "notes": "", "box": live.box_score(context, state)}
    p = float(ev.win_probability([before.pregame], before.spread)[0])
    return {**{k: v for k, v in d.items() if k != "box"}, "ticks": board.ticks(d), "players": board.player_rows(d, people),
            "label": "Replay, 2026 Finals", "about": f"Game 4 of the 2026 Finals, {before.date:%B %-d, %Y}",
            "pregame": {"home_win": p, "margin": before.pregame, "filed": {"home": True, "away": True}}}


def todays_picks():
    with urllib.request.urlopen("http://127.0.0.1:8765/api/state", timeout=10) as r:
        s = json.load(r)
    out = []
    for g in s["games"]:
        if g["phase"] != "before" or not g.get("pregame"):
            continue
        day = pd.Timestamp(g["tipoff"]).tz_convert("America/New_York")
        out.append({**g, "ticks": [], "label": f"Pick for {day:%b %-d}",
                    "about": f"Saved before tip-off on {day:%B %-d, %Y}, from the {s['report']} ET injury report"})
    return out


def main():
    picks = todays_picks()
    data = dashboard.clean({"games": [finals(), *picks], "stage": None, "repo": REPO, "live": "https://raw.githubusercontent.com/TommyGhaly/nba_prediction_model/live/live.json",
                            "status": "Demo with saved data: one replayed game and picks made before tip-off"})
    text = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    head = f"""<title>{TITLE}</title>
<meta name="description" content="{ABOUT}">
<meta property="og:type" content="website"><meta property="og:url" content="{SITE}">
<meta property="og:title" content="{TITLE}"><meta property="og:description" content="{ABOUT}">
<meta property="og:image" content="{SITE}preview.png"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="627">
<meta name="twitter:card" content="summary_large_image">"""
    extra = f"""<template id="results-demo"><section class="panel"><h3>Tested once, on a season the models had never seen</h3>
<table><thead><tr><th scope="col">2025-26 season</th><th scope="col">Simple method</th><th scope="col">Model</th></tr></thead><tbody>
<tr><td>Games picked correctly</td><td>68.9%</td><td><b>69.4%</b></td></tr>
<tr><td>Game odds, log loss</td><td>0.601</td><td><b>0.588</b></td></tr>
<tr><td>Live odds, log loss</td><td>0.437</td><td><b>0.429</b></td></tr>
<tr><td>Minutes, average miss</td><td>5.15</td><td><b>4.59</b></td></tr>
<tr><td>Points, average miss</td><td>4.68</td><td><b>4.43</b></td></tr></tbody></table>
<p class="small soft">Lower is better, except for games picked correctly.</p></section></template>
<template id="about-demo"><section class="panel"><h3>About this page</h3>
<p>When my computer is running the dashboard, this page is live: the odds move after every basket and the injury report is checked every five minutes. Otherwise it shows a replay and saved picks.</p>
<p>The replay uses models trained only on earlier seasons. The odds are the model's own, not a sportsbook's.</p>
<p><a href="{REPO}">Code, method and full results on GitHub</a></p>
<p class="small soft">Not affiliated with the NBA.</p></section></template>
<script>window.DEMO = {text};</script>
"""
    page = (ROOT / "src/dashboard.html").read_text()
    page = page.replace("<title>NBA predictions</title>", head, 1).replace("<script>\n{", extra + "<script>\n{", 1)
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(page)
    (out / ".nojekyll").touch()
    print(f"docs/index.html: {len(page) / 1024:.0f} KB, 1 replay and {len(picks)} saved picks")


if __name__ == "__main__":
    main()
