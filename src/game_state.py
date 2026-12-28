"""Rebuild a game moment by moment from play-by-play: score, lineups, fouls, ball and stats."""
from collections import defaultdict

from play_by_play import clock_seconds

COUNTS = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF", "PTS"]
SHOTS = {"2pt": 2, "3pt": 3, "heave": 3}


def elapsed_at(period, clock):
    """Seconds of play so far, overtime included."""
    before = (period - 1) * 720 if period <= 4 else 2880 + (period - 5) * 300
    return before + (720 if period <= 4 else 300) - clock


def in_order(events):
    return sorted(events, key=lambda a: a.get("orderNumber") or a["actionNumber"] * 10000)


def starters(events):
    """Players on the court before anyone is subbed in for them."""
    first, seen = defaultdict(set), set()
    for a in in_order(events):
        who, team = a.get("personId"), a.get("teamId")
        if not who or not team or who in seen:
            continue
        kind = a["actionType"]
        if kind == "substitution":
            seen.add(who)
            if a["subType"] == "out":
                first[team].add(who)
        elif kind in SHOTS or kind in ("rebound", "freethrow", "turnover", "steal", "block") or (
                kind == "foul" and a.get("subType") != "technical"):
            seen.add(who)
            first[team].add(who)
    return first


class GameState:
    """Feed events in order with update(); every attribute describes the game so far."""

    def __init__(self, home_id, away_id, lineup):
        self.teams = (home_id, away_id)
        self.other = {home_id: away_id, away_id: home_id}
        self.court = {t: set(lineup.get(t, ())) for t in self.teams}
        self.time, self.period = 0.0, 1
        self.score = {t: 0 for t in self.teams}
        self.ball = None
        self.team_fouls = {t: 0 for t in self.teams}  # in this period, counting toward the bonus
        self.timeouts = {t: 0 for t in self.teams}
        self.seconds = defaultdict(float)  # played, by player
        self.last_seen = {}                # last moment on the court, by player
        self.team_of = {p: t for t in self.teams for p in self.court[t]}
        self.stats = defaultdict(lambda: dict.fromkeys(COUNTS, 0))

    def advance(self, time):
        """Let the clock run to this moment with the current players on the court."""
        gone = max(0.0, time - self.time)
        for t in self.teams:
            for p in self.court[t]:
                self.seconds[p] += gone
                self.last_seen[p] = max(time, self.time)
        self.time = max(time, self.time)

    def update(self, a):
        self.advance(elapsed_at(a["period"], clock_seconds(a["clock"])))
        if a["period"] != self.period:
            self.period, self.team_fouls = a["period"], {t: 0 for t in self.teams}
        self.score = {self.teams[0]: int(a["scoreHome"]), self.teams[1]: int(a["scoreAway"])}
        kind, sub, team, who = a["actionType"], a.get("subType") or "", a.get("teamId"), a.get("personId")
        made = a.get("shotResult") == "Made"
        if a.get("possession") in self.teams:
            self.ball = a["possession"]
        if team not in self.teams:
            return
        s = self.stats[who] if who else dict.fromkeys(COUNTS, 0)
        if who and kind != "foul":
            self.team_of.setdefault(who, team)
        if kind == "substitution":
            if sub == "in":
                self.court[team].add(who)
                self.last_seen[who] = self.time
            else:
                self.court[team].discard(who)
        elif kind in SHOTS:
            three = SHOTS[kind] == 3
            s["FGA"] += 1
            s["FG3A"] += three
            if made:
                s["FGM"] += 1
                s["FG3M"] += three
                s["PTS"] += SHOTS[kind]
                self.ball = self.other[team]
                if a.get("assistPersonId"):
                    self.stats[a["assistPersonId"]]["AST"] += 1
        elif kind == "freethrow":
            s["FTA"] += 1
            s["FTM"] += made
            s["PTS"] += made
            if made and sub[:1] == sub[-1:]:
                self.ball = self.other[team]
        elif kind == "rebound":
            s["OREB" if sub == "offensive" else "DREB"] += 1
            self.ball = team
        elif kind == "turnover":
            s["TOV"] += 1
            self.ball = self.other[team]
        elif kind == "steal":
            s["STL"] += 1
        elif kind == "block":
            s["BLK"] += 1
        elif kind == "foul" and "technical" not in sub.lower():
            s["PF"] += 1
            if sub != "offensive":
                self.team_fouls[team] += 1
        elif kind == "timeout" and sub == "full":
            self.timeouts[team] += 1
