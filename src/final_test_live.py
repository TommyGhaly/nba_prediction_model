"""One-time test of the saved live model on 2025-26 play-by-play, never looked at before.

Rules fixed before running:
  - the model is models/live.joblib as saved, trained through 2024-25
  - pregame margins come from a pregame model trained through 2024-25
  - every game not at a neutral site counts, at every minute of regulation
  - success means a lower log loss than the simple formula, with the 95% range above zero
  - the 'rescaled only' row is context

Usage: python src/final_test_live.py   (writes results/final_test_live_2025-26.txt)
"""
from pathlib import Path

import joblib
import pandas as pd

import evaluation as ev
import game_model as gm
from live import live_win_probability
from live_features import build
from live_model import LinearCorrection, chance, gain, train
from play_by_play import actions

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "results/final_test_live_2025-26.txt"
    if path.exists():
        return print("Already run. The result stands:\n\n" + path.read_text())
    saved = joblib.load(ROOT / "models/live.joblib")
    assert saved["trained_through"] == "2024-25" and saved["kind"] == "linear"
    d = build([ev.TEST])
    games = d.drop_duplicates("game_id")
    if len(games) < 1290:
        raise SystemExit(f"only {len(games)} games have play-by-play; not running a partial test")
    for g in games.itertuples():
        last = max(actions(g.game_id), key=lambda a: a["orderNumber"])
        margin = int(last["scoreHome"]) - int(last["scoreAway"])
        # One game's official score was corrected by a point afterwards. The winner must always match.
        if (margin > 0) != (g.home_margin > 0) or abs(margin - g.home_margin) > 2:
            raise SystemExit(f"{g.game_id}: play-by-play and box score disagree; test not run")

    past = pd.read_parquet(ROOT / "data/features/live.parquet")
    odds = {"simple formula": live_win_probability(d.lead, d.seconds_left, d.pregame, d.spread),
            "rescaled only": chance(train(past, lambda: LinearCorrection([], alpha=1)), d),
            "THE MODEL": chance(saved, d)}
    rows = {}
    for label, s in (("tip-off", 2880), ("after Q1", 2160), ("halftime", 1440), ("after Q3", 720), ("6 min left", 360),
                     ("2 min left", 120), ("30 sec left", 30), ("every moment", None)):
        at = (d.seconds_left == s) if s else d.seconds_left > 0
        rows[label] = {n: round(gm.losses(d[at].assign(pred_win=p[at])).mean(), 4) for n, p in odds.items()}
        rows[label]["picks winner"] = f"{((odds['THE MODEL'][at] > .5) == (d.home_win[at] == 1)).mean():.1%}"
    over_simple, over_bare = (gain(d, odds[n], odds["THE MODEL"]) for n in ("simple formula", "rescaled only"))
    text = "\n".join([
        f"Live model final test, {ev.TEST}: {len(games)} games, {len(d):,} moments", "",
        "Log loss", pd.DataFrame(rows).T.to_string(float_format="{:.4f}".format), "",
        "gained over the simple formula: {:+.4f} (95% range {:+.4f} to {:+.4f})".format(*over_simple),
        "gained over rescaling alone:    {:+.4f} (95% range {:+.4f} to {:+.4f})".format(*over_bare), "",
        "Calibration", ev.calibration(d.assign(pred_win=odds["THE MODEL"])).round(3).to_string(), "",
        "PASSED" if over_simple[1] > 0 else "FAILED"]) + "\n"
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
