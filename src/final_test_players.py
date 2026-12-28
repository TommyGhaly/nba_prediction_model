"""One-time test of the saved player models on 2025-26, a season never used to build them.

Rules fixed before running:
  - the models are models/players.joblib as saved, trained through 2024-25
  - each stat faces the simple average that was best on 2023-24 and 2024-25
  - success means a smaller average error on all four stats, with the 95% range above zero

Usage: python src/final_test_players.py   (writes results/final_test_players_2025-26.txt)
"""
from pathlib import Path

import joblib
import pandas as pd

import evaluation as ev
from player_model import baselines, edge, errors
from player_tonight import project

ROOT = Path(__file__).resolve().parents[1]
RIVAL = {"MIN": "last 5", "PTS": "last 20", "REB": "last 20", "AST": "last 20"}


def main():
    path = ROOT / "results/final_test_players_2025-26.txt"
    if path.exists():
        return print("Already run. The result stands:\n\n" + path.read_text())
    saved = joblib.load(ROOT / "models/players.joblib")
    assert saved["trained_through"] == "2024-25"
    d = pd.read_parquet(ROOT / "data/features/players.parquet")
    d = d[d.min_last.notna()].reset_index(drop=True)
    simple = {t: baselines(d, t)[n] for t, n in RIVAL.items()}
    test = d[d.SEASON == ev.TEST]
    guess = project(test, saved)

    rows, passed = {}, True
    for t, name in RIVAL.items():
        old, new = simple[t][test.index], guess[t]
        gain, low, high = edge(test, test[t], old, new)
        inside = ((test[t] >= guess[f"{t}_low"].round()) & (test[t] <= guess[f"{t}_high"].round())).mean()
        rows[t] = {"simple average": f"{errors(test[t], old)[0]:.3f} ({name})", "model": f"{errors(test[t], new)[0]:.3f}",
                   "smaller by": f"{gain:.3f} ({low:.3f} to {high:.3f})", "80% range held": f"{inside:.1%}",
                   "average miss": f"{(new - test[t]).mean():+.2f}"}
        passed &= low > 0
    text = (f"Player final test, {ev.TEST}: {len(test):,} player-games, given that he played\n\n"
            f"Average error\n{pd.DataFrame(rows).T.to_string()}\n\n{'PASSED' if passed else 'FAILED'}\n")
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
