"""One-time test of the saved pregame model on 2025-26, a season never used to build it.

Rules fixed before running:
  - the model is models/game_ridge.joblib as saved, trained through 2024-25
  - success means a lower log loss than the '+ average margin' baseline
  - the other rows are context and cannot replace the model

Usage: python src/final_test.py   (writes results/final_test_2025-26.txt)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import evaluation as ev
import game_model as gm

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "results/final_test_2025-26.txt"
    if path.exists():
        return print("Already run. The result stands:\n\n" + path.read_text())
    saved = joblib.load(ROOT / "models/game_ridge.joblib")
    assert saved["trained_through"] == "2024-25" and saved["version"] == gm.VERSION
    games = pd.read_parquet(ROOT / "data/features/games.parquet")

    def saved_model(train, new):
        margin = saved["model"].predict(new[saved["columns"]])
        return pd.DataFrame({"pred_margin": margin, "pred_win": ev.win_probability(margin, saved["spread"])})

    lagged = [c for c in gm.RIDGE_COLUMNS if "news_" not in c]
    models = {**{n: ev.linear_margin(c) for n, c in ev.BASELINES.items()},
              "last-game rule": gm.predictor(gm.ridge, lagged, saved["params"]),
              "THE MODEL": saved_model}
    out = {n: ev.walk_forward(games, m, [ev.TEST], unlock_test=True) for n, m in models.items()}
    final, base = out["THE MODEL"], out["+ average margin"]

    right = pd.Series((final.pred_win > .5) == (final.home_win == 1)).groupby(final.date.to_numpy()).agg(["sum", "size"])
    pick = np.random.default_rng(0).integers(0, len(right), (4000, len(right)))
    low, high = np.percentile(right["sum"].to_numpy()[pick].sum(1) / right["size"].to_numpy()[pick].sum(1), [2.5, 97.5])
    lines = [f"Final test, {ev.TEST}: {len(final)} games, {final.date.min():%Y-%m-%d} to {final.date.max():%Y-%m-%d}", "",
             pd.DataFrame({n: ev.game_scores(d) for n, d in out.items()}).T.round(4).to_string(), "",
             f"accuracy 95% range: {low:.1%} to {high:.1%}"]
    for n in ("+ average margin", "last-game rule"):
        lines.append("log loss gained over {}: {:+.4f} (95% range {:+.4f} to {:+.4f})".format(n, *gm.improvement(out[n], final)))
    kinds = final.groupby("season_type").apply(lambda d: pd.Series(ev.game_scores(d)))[["games", "accuracy", "log_loss"]]
    lines += ["", "By game type", kinds.round(3).to_string(), "", "Calibration", ev.calibration(final).round(3).to_string(), "",
              "PASSED" if gm.losses(final).mean() < gm.losses(base).mean() else "FAILED"]
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
