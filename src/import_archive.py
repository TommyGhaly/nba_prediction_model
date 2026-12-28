"""Import bulk play-by-play from github.com/shufinskiy/nba_data (Apache-2.0), after checking it.

Put cdnnba_<season>.tar.xz files anywhere under data/archive/. Every game also downloaded from the
NBA is compared event by event, and nothing is imported if they disagree too often. Files that came
from the NBA are never replaced.

Usage: python src/import_archive.py [--check] [--final-test]
  --check       compare without importing
  --final-test  also import 2025-26, which is held back for the live model's final test
"""
import gzip
import json
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd

from play_by_play import FOLDER

ARCHIVE = FOLDER.parent / "archive"
NUMBERS = ["actionNumber", "orderNumber", "period", "personId", "teamId", "possession", "scoreHome", "scoreAway",
           "assistPersonId"]
TEXT = ["clock", "actionType", "subType", "shotResult"]
MIN_AGREEMENT = .995


def read(path):
    """{game_id: events} from one archive, keeping the fields the models use."""
    with tarfile.open(path) as tar:
        member = next(m for m in tar if m.isfile() and m.name.endswith(".csv"))
        d = pd.read_csv(tar.extractfile(member), usecols=NUMBERS + TEXT + ["gameId"], dtype={c: "string" for c in TEXT},
                        low_memory=False)
    d[NUMBERS] = d[NUMBERS].apply(pd.to_numeric, errors="coerce").astype("Int64")
    d["game_id"] = d.gameId.astype(int).astype(str).str.zfill(10)
    games = {}
    for game_id, rows in d.groupby("game_id"):
        if game_id[3:5] == "25" and "--final-test" not in sys.argv[1:]:  # 2025-26 is the live model's final test
            continue
        games[game_id] = [{k: (int(v) if k in NUMBERS else str(v)) for k, v in r.items() if not pd.isna(v)}
                          for r in rows[NUMBERS + TEXT].to_dict("records")]
    return games


def simplify(events):
    """The fields that matter, in order, with blanks treated alike."""
    out = []
    for a in sorted(events, key=lambda a: a.get("orderNumber") or a["actionNumber"] * 10000):
        out.append(tuple(int(a.get(k) or 0) for k in NUMBERS) + tuple(str(a.get(k) or "") for k in TEXT))
    return out


def process(path):
    games, same_events, all_events, exact, compared = read(path), 0, 0, 0, 0
    new = {}
    for game_id, events in games.items():
        saved = FOLDER / f"{game_id}.json.gz"
        if saved.exists():
            ours, theirs = simplify(json.loads(gzip.decompress(saved.read_bytes()))), simplify(events)
            compared += 1
            exact += ours == theirs
            same_events += len(set(ours) & set(theirs))
            all_events += max(len(set(ours)), len(set(theirs)))
        else:
            new[game_id] = gzip.compress(json.dumps(events).encode())
    return path.name, len(games), compared, exact, same_events, all_events, new


def main(check_only):
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as pool:  # workers must see the flags
        results = list(pool.map(process, sorted(ARCHIVE.rglob("cdnnba_*.tar.xz"))))
    same = total = 0
    for name, games, compared, exact, s, t, new in results:
        same, total = same + s, total + t
        print(f"{name:26s} {games:5d} games, {compared:4d} also from the NBA: {exact} identical, "
              f"{s / t if t else float('nan'):.3%} of events match; {len(new)} new")
    agreement = same / total
    print(f"overall {agreement:.3%} of {total:,} events match")
    if check_only:
        return
    if agreement < MIN_AGREEMENT:
        sys.exit("too many differences; nothing imported")
    count = 0
    for *_, new in results:
        for game_id, data in new.items():
            path = FOLDER / f"{game_id}.json.gz"
            if not path.exists():
                tmp = path.with_suffix(".import")
                tmp.write_bytes(data)
                tmp.replace(path)
                count += 1
    print(f"imported {count} games")


if __name__ == "__main__":
    main("--check" in sys.argv[1:])
