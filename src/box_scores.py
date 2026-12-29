"""Add finished games to the data tables without stats.nba.com, which refuses cloud servers.

Each game needs two files from the live-data server: its box score and its play-by-play. The box
score has everything except possessions, which are counted from the play-by-play. Over 2024-25 and
2025-26 that count equals the NBA's own for 91% of teams and is within one for 99.7%.

Usage: python src/box_scores.py   (adds today's finished games, and any from days that were missed)
"""
import re
from pathlib import Path

import pandas as pd
from nba_api.live.nba.endpoints import boxscore, scoreboard

import play_by_play
from game_state import in_order
from play_by_play import actions, clock_seconds

DATA = Path(__file__).resolve().parents[1] / "data"
TABLES = ("team_games", "team_advanced", "player_games")
SEASON_TYPES = {"2": "Regular Season", "4": "Playoffs", "5": "PlayIn", "6": "IST"}
BOX = {"FGM": "fieldGoalsMade", "FGA": "fieldGoalsAttempted", "FG3M": "threePointersMade", "FG3A": "threePointersAttempted",
       "FTM": "freeThrowsMade", "FTA": "freeThrowsAttempted", "OREB": "reboundsOffensive", "DREB": "reboundsDefensive",
       "AST": "assists", "STL": "steals", "BLK": "blocks", "TOV": "turnovers", "PF": "foulsPersonal", "PTS": "points"}


def possessions(events, teams):
    """Times each team had the ball.

    A new possession starts when the ball changes hands. If a possession ends with time left and
    nothing else happens, the other team had the ball when the clock ran out.
    """
    count, holder, period, ended = dict.fromkeys(teams, 0), None, None, None

    def close():
        if ended and ended[1] > 0 and ended[0] == holder:
            count[next(t for t in teams if t != holder)] += 1

    for e in in_order(events):
        if e["period"] != period:
            close()
            period, holder, ended = e["period"], None, None
        kind, team = e["actionType"], e.get("teamId")
        if kind in ("period", "game", "timeout", "substitution"):
            continue
        if e.get("possession") in count and e["possession"] != holder:
            holder, ended = e["possession"], None
            count[holder] += 1
        made, left = e.get("shotResult") == "Made", clock_seconds(e["clock"])
        last_free_throw = re.fullmatch(r"(\d) of \1", e.get("subType") or "")
        if kind == "turnover" or made and (kind in ("2pt", "3pt", "heave") or kind == "freethrow" and last_free_throw):
            ended = team, left
        elif kind in ("2pt", "3pt", "heave", "freethrow", "rebound"):
            ended = None
    close()
    return count


def shooting(d):
    for c, made, tried in (("FG_PCT", "FGM", "FGA"), ("FG3_PCT", "FG3M", "FG3A"), ("FT_PCT", "FTM", "FTA")):
        d[c] = (d[made] / d[tried].where(d[tried] > 0)).fillna(0).round(3)
    d["REB"] = d.OREB + d.DREB
    return d


def tables(box, events, neutral=False):
    """One finished game as rows of team_games, team_advanced and player_games."""
    game_id, sides = box["gameId"], (box["homeTeam"], box["awayTeam"])
    start = int(game_id[3:5]) + 2000
    balls = possessions(events, [s["teamId"] for s in sides])
    team, advanced, players = [], [], []
    for us, them in (sides, sides[::-1]):
        sign = "vs." if us is sides[0] and not neutral else "@"
        shared = {"TEAM_ID": us["teamId"], "TEAM_ABBREVIATION": us["teamTricode"],
                  "TEAM_NAME": f"{us['teamCity']} {us['teamName']}", "GAME_ID": game_id,
                  "GAME_DATE": pd.Timestamp(box["gameEt"][:10]), "MATCHUP": f"{us['teamTricode']} {sign} {them['teamTricode']}",
                  "WL": "W" if us["score"] > them["score"] else "L",
                  "SEASON": f"{start}-{(start + 1) % 100:02d}", "SEASON_TYPE": SEASON_TYPES[game_id[2]]}
        # The official team total counts turnovers charged to nobody, such as a shot clock violation.
        stats = {**{c: float(us["statistics"][k]) for c, k in BOX.items()}, "TOV": float(us["statistics"]["turnoversTotal"])}
        minutes = clock_seconds(us["statistics"]["minutes"]) / 60
        team.append({**shared, "SEASON_ID": f"{game_id[2]}{start}", "MIN": round(minutes), **stats,
                     "PLUS_MINUS": us["score"] - them["score"]})
        own, other = balls[us["teamId"]], balls[them["teamId"]]
        pace = 48 * (own + other) / 2 / (minutes / 5)
        rates = {"OFF_RATING": 100 * us["score"] / own, "DEF_RATING": 100 * them["score"] / other}
        advanced.append({**shared, "MIN": minutes / 5, "POSS": own, **{k: round(v, 1) for k, v in rates.items()},
                         "PACE": round(pace, 2), "EFG_PCT": round((stats["FGM"] + .5 * stats["FG3M"]) / stats["FGA"], 3),
                         "TM_TOV_PCT": round(stats["TOV"] / own, 3)})
        for p in us["players"]:
            seconds = clock_seconds(p["statistics"]["minutes"])
            if p["played"] == "1" and seconds > 0:
                players.append({**shared, "SEASON_ID": f"{game_id[2]}{start}", "PLAYER_ID": p["personId"], "PLAYER_NAME": p["name"],
                                "MIN": round(seconds / 60), **{c: float(p["statistics"][k]) for c, k in BOX.items()},
                                "PLUS_MINUS": p["statistics"]["plusMinusPoints"]})
    return shooting(pd.DataFrame(team)), pd.DataFrame(advanced), shooting(pd.DataFrame(players))


def read_game(game_id, neutral=False):
    """The game's rows, or None if it has not been played."""
    play_by_play.pause()
    try:
        box = boxscore.BoxScore(game_id, timeout=20).get_dict()["game"]
    except ValueError:  # not JSON: the server has no such game yet
        return None
    if box["gameStatus"] != 3 or box["homeTeam"]["score"] == box["awayTeam"]["score"]:
        return None
    return tables(box, actions(game_id), neutral)


def finished_today(board):
    """{game ID: neutral site} for the scoreboard's finished games."""
    return {g["gameId"]: bool(g.get("isNeutral")) for g in board if g["gameStatus"] == 3 and g["gameId"][2] in SEASON_TYPES}


def next_numbers(team):
    """Where to look for games from a day the scoreboard was missed.

    Regular-season games are numbered roughly by date, apart from a few such as Christmas and NBA Cup
    games, so the search starts just before the middle of the newest three days.
    """
    season = team[(team.SEASON == team.SEASON.max()) & (team.SEASON_TYPE == "Regular Season")]
    days = sorted(season.GAME_DATE.unique())[-3:]
    start = int(season[season.GAME_DATE.isin(days)].GAME_ID.astype(int).median()) - 15
    return (f"{n:010d}" for n in range(start, start + 150))


def update(folder=DATA, board=None, search=False):
    """Add finished games to the tables in folder. Returns the IDs added.

    search: also look for games from missed days, stopping after 15 in a row that have not been played.
    """
    old = {t: pd.read_parquet(folder / f"{t}.parquet") for t in TABLES}
    if board is None:
        board = scoreboard.ScoreBoard(timeout=20).get_dict()["scoreboard"]["games"]
    have, new = set(old["team_games"].GAME_ID), {t: [] for t in TABLES}

    def add(game_id, neutral=False):
        rows = read_game(game_id, neutral)
        for t, d in zip(TABLES, rows or ()):
            new[t].append(d)
        return rows is not None

    today = {g["gameId"] for g in board}
    for game_id, neutral in finished_today(board).items():
        if game_id not in have:
            add(game_id, neutral)
    unplayed = 0
    for game_id in next_numbers(old["team_games"]) if search else ():
        if game_id not in have | today:
            unplayed = 0 if add(game_id) else unplayed + 1
            if unplayed == 15:
                break
    added = [d.GAME_ID.iloc[0] for d in new["team_games"]]
    if added:
        for t in TABLES:
            d = pd.concat([old[t], *new[t]], ignore_index=True)[list(old[t].columns)].astype(old[t].dtypes)
            keys = ["GAME_DATE", "GAME_ID", "TEAM_ID"] + (["PLAYER_ID"] if "PLAYER_ID" in d else [])
            tmp = folder / f"{t}.tmp"
            d.sort_values(keys, ignore_index=True).to_parquet(tmp, index=False)
            new[t] = tmp
        for t in TABLES:  # replace all three only once all three are written
            new[t].replace(folder / f"{t}.parquet")
    print(f"box scores: {len(added)} games added", flush=True)
    return added


if __name__ == "__main__":
    update(search=True)
