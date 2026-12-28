"""Download and read the official NBA injury report.

Usage: python src/injuries.py   (prints the latest report)
"""
import re
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pdfplumber
import requests

FOLDER = Path(__file__).resolve().parents[1] / "data/injury_reports"
URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}.pdf"
EASTERN = ZoneInfo("America/New_York")
STATUSES = {"Out", "Doubtful", "Questionable", "Probable", "Available"}
HEADERS = ["GameDate", "GameTime", "Matchup", "Team", "PlayerName", "CurrentStatus", "Reason"]


def download_latest(now=None, tries=12):
    """Save the newest report (they come out every 15 minutes) and return its path."""
    now = now or datetime.now(EASTERN)
    slot = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    for _ in range(tries):
        stamp = slot.strftime("%Y-%m-%d_%I_%M%p")
        path = FOLDER / f"{stamp}.pdf"
        if path.exists():
            return path
        r = requests.get(URL.format(stamp), timeout=20)
        if r.ok and r.content.startswith(b"%PDF"):
            FOLDER.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return path
        slot -= timedelta(minutes=15)
    raise RuntimeError("no injury report found in the last three hours")


def simple(name):
    """Letters and digits only, no accents, so names match across sources."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


def player_key(name):
    """'PierreJr.,Jaron' and 'Jaron Pierre Jr.' both become 'jaronpierre'."""
    if "," in name:
        last, first = name.split(",", 1)
        name = first + " " + last
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return simple(re.sub(r"(?<=[a-z\s])(Jr\.?|Sr\.?|II|III|IV)\s*$", "", text.strip()))


def parse_pages(pages):
    """pages: one list of pdfplumber words per page. Returns (players, teams not yet submitted)."""
    left = {w["text"]: w["x0"] - 3 for w in pages[0] if w["text"] in HEADERS}
    if set(left) != set(HEADERS):
        raise ValueError(f"unexpected injury report layout: found columns {sorted(left)}")
    starts = [left[h] for h in HEADERS]
    top = next(w["top"] for w in pages[0] if w["text"] == "PlayerName")
    rows, pending, state = [], [], dict.fromkeys(["GameDate", "Matchup", "Team"])
    for number, words in enumerate(pages):
        lines = {}
        for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
            if w["x0"] < starts[0] or (number == 0 and w["top"] <= top + 5):
                continue
            column = HEADERS[sum(w["x0"] >= s for s in starts) - 1]
            line = lines.setdefault(round(w["top"] / 3), {})
            line[column] = line.get(column, "") + w["text"]
        for line in lines.values():
            if re.search(r"InjuryReport:|^Page\d", "".join(line.values())):
                continue
            state.update({k: line[k] for k in state if k in line})
            if "NOTYETSUBMITTED" in "".join(line.values()):
                pending.append({"date": state["GameDate"], "matchup": state["Matchup"], "team": state["Team"]})
            elif line.get("CurrentStatus") in STATUSES:
                rows.append({"date": state["GameDate"], "matchup": state["Matchup"], "team": state["Team"],
                             "player": line["PlayerName"], "status": line["CurrentStatus"],
                             "reason": line.get("Reason", "")})
            elif "CurrentStatus" in line or "PlayerName" in line:
                raise ValueError(f"could not read injury report line: {line}")
    columns = ["date", "matchup", "team", "player", "status", "reason"]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(pending, columns=columns[:3])


def read_report(path):
    with pdfplumber.open(path) as pdf:
        players, pending = parse_pages([p.extract_words() for p in pdf.pages])
    for d in (players, pending):
        d["date"] = pd.to_datetime(d.date, format="%m/%d/%Y")
        d["team_key"] = d.team.map(simple)
    players["player_key"] = players.player.map(player_key)
    return players, pending


if __name__ == "__main__":
    report = download_latest()
    listed, waiting = read_report(report)
    print(report.name)
    print(listed.drop(columns=["team_key", "player_key"]).to_string(index=False))
    print("\nNot yet submitted:", ", ".join(waiting.team))
