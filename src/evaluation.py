"""Season-based testing shared by both models.

Models are always trained on seasons before the one they predict. 2025-26 is held back
for one final test and must be unlocked on purpose.

Usage: python src/evaluation.py   (scores the simple baselines)
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

VALIDATION = ["2023-24", "2024-25"]
TEST = "2025-26"
LIVE = "2026-27"


def walk_forward(df, fit_predict, seasons=VALIDATION, unlock_test=False):
    """Predict each season with a model trained only on earlier seasons.

    fit_predict(train, features) returns a DataFrame of predictions, one row per game.
    It is given the season to predict with every outcome column removed.
    """
    outcomes = [c for c in ("home_margin", "home_win", "total_points") if c in df]
    parts = []
    for season in seasons:
        if season >= TEST and not unlock_test:
            raise ValueError(f"{season} is held back; pass unlock_test=True for the final test")
        train, new = df[df.season < season], df[df.season == season]
        pred = fit_predict(train.copy(), new.drop(columns=outcomes))
        parts.append(new.join(pred.set_axis(new.index)))
    return pd.concat(parts)


def win_probability(margin, spread):
    """Chance of winning when results are normal around the predicted margin."""
    return np.array([0.5 * (1 + math.erf(m / (spread * math.sqrt(2)))) for m in margin])


def game_scores(d):
    p = d.pred_win.clip(1e-6, 1 - 1e-6)
    y = d.home_win
    err = d.pred_margin - d.home_margin
    return {"games": len(d),
            "accuracy": ((p > 0.5) == (y == 1)).mean(),
            "log_loss": -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(),
            "brier": ((p - y) ** 2).mean(),
            "margin_mae": err.abs().mean(),
            "margin_rmse": (err ** 2).mean() ** 0.5}


def calibration(d, bins=10):
    """Predicted against actual win rate in equal-width probability groups."""
    group = pd.cut(d.pred_win, np.linspace(0, 1, bins + 1), include_lowest=True)
    return d.groupby(group, observed=True).agg(
        games=("home_win", "size"), predicted=("pred_win", "mean"), actual=("home_win", "mean"))


def linear_margin(columns):
    """Least-squares margin model on a few columns; no intercept, so home_edge carries it."""
    def fit_predict(train, new):
        X = train[columns].to_numpy(float)
        coef, *_ = np.linalg.lstsq(X, train.home_margin.to_numpy(float), rcond=None)
        spread = (train.home_margin - X @ coef).std()
        margin = new[columns].to_numpy(float) @ coef
        return pd.DataFrame({"pred_margin": margin, "pred_win": win_probability(margin, spread)})
    return fit_predict


BASELINES = {"home edge only": ["home_edge"],
             "+ average margin": ["home_edge", "diff_avg_margin"],
             "+ Elo": ["home_edge", "diff_elo"]}

if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data/features/games.parquet"
    games = pd.read_parquet(path)
    results = {name: walk_forward(games, linear_margin(c)) for name, c in BASELINES.items()}
    print(f"Validation seasons {', '.join(VALIDATION)}, all game types")
    print(pd.DataFrame({n: game_scores(r) for n, r in results.items()}).T.round(4).to_string())
    print("\nElo calibration\n" + calibration(results["+ Elo"]).round(3).to_string())
