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
# This name wraps onto two lines in old reports, so it can be read as two teams.
SPLIT_NAMES = {"minnesota": "minnesotatimberwolves", "timberwolves": "minnesotatimberwolves"}
# Injury report name on the left, box score name on the right.
ALIASES = {"nicolasclaxton": "nicclaxton", "nenehilario": "nene", "hansenyang": "yanghansen"}
STATUSES = {"Out", "Doubtful", "Questionable", "Probable", "Available"}
REQUIRED = {"GameDate", "GameTime", "Matchup", "Team", "PlayerName", "CurrentStatus", "Reason"}
HEADERS = REQUIRED | {"Category", "PreviousStatus", "PreviousReason"}  # extras in some old reports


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
    key = simple(re.sub(r"(?<=[a-z\s])(Jr\.?|Sr\.?|II|III|IV)\s*$", "", text.strip()))
    return ALIASES.get(key, key)


def group_lines(words, gap=3):
    """Words sharing a row, top to bottom, each row left to right."""
    lines = []
    for w in sorted(words, key=lambda w: w["top"]):
        if lines and w["top"] - lines[-1][0]["top"] <= gap:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def find_columns(line):
    """Left edge of each column if this row is the heading, else None. Titles may be split in words."""
    left, i = {}, 0
    while i < len(line):
        for n in (1, 2):
            title = "".join(w["text"] for w in line[i:i + n])
            if title in HEADERS:
                left[title] = line[i]["x0"] - 3
                i += n
                break
        else:
            return None
    return left if REQUIRED <= set(left) else None


def parse_pages(pages):
    """pages: one list of pdfplumber words per page.

    Returns (players, teams not yet submitted), both with the time printed on the report.
    """
    rows, pending, left, issued = [], [], None, None
    state = dict.fromkeys(["GameDate", "GameTime", "Matchup", "Team"])
    for words in pages:
        for line in group_lines(words):
            text = "".join(w["text"] for w in line)
            stamp = re.search(r"InjuryReport:(\d\d/\d\d/\d\d)(\d\d:\d\d[AP]M)", text)
            if stamp:
                issued = datetime.strptime("".join(stamp.groups()), "%m/%d/%y%I:%M%p")
                continue
            if re.match(r"Page\d+of\d+$", text):
                continue
            columns = find_columns(line)
            if columns:
                left = columns
                continue
            if left is None:
                raise ValueError(f"unexpected injury report layout: {text[:80]}")
            cells = {}
            for w in line:
                name = max((h for h in left if left[h] <= w["x0"]), key=left.get, default="GameDate")
                cells[name] = cells.get(name, "") + w["text"]
            state.update({k: cells[k] for k in state if k in cells})
            row = {"issued": issued, "date": state["GameDate"], "time": state["GameTime"],
                   "matchup": state["Matchup"], "team": state["Team"]}
            if "NOTYETSUBMITTED" in text:
                pending.append(row)
            elif cells.get("CurrentStatus") in STATUSES and "PlayerName" in cells:
                rows.append({**row, "player": cells["PlayerName"], "status": cells["CurrentStatus"],
                             "reason": cells.get("Category", "") + cells.get("Reason", "")})
            elif "CurrentStatus" in cells or "PlayerName" in cells:
                raise ValueError(f"could not read injury report line: {cells}")
    names = ["issued", "date", "time", "matchup", "team", "player", "status", "reason"]
    return pd.DataFrame(rows, columns=names), pd.DataFrame(pending, columns=names[:5])


def read_report(path):
    with pdfplumber.open(path) as pdf:
        players, pending = parse_pages([p.extract_words() for p in pdf.pages])
    for d in (players, pending):
        d["date"] = pd.to_datetime(d.date, format="%m/%d/%Y")
        d["team_key"] = d.team.map(simple).replace(SPLIT_NAMES)
    players["player_key"] = players.player.map(player_key)
    return players, pending


if __name__ == "__main__":
    report = download_latest()
    listed, waiting = read_report(report)
    print(report.name)
    print(listed.drop(columns=["team_key", "player_key"]).to_string(index=False))
    print("\nNot yet submitted:", ", ".join(waiting.team))
