"""Train the game model: predict the home margin, then turn it into a win probability.

Settings are tuned on TUNING seasons and models are compared on the validation seasons.
2025-26 stays locked (see evaluation.py).

Usage: python src/game_model.py
"""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import evaluation as ev
from features import AVAILABILITY, FEATURES

ROOT = Path(__file__).resolve().parents[1]
TUNING = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23"]
VERSION = 2  # 1: missed the last game; 2: adds injury reports
SPREAD_SEASONS = 2  # newest training seasons used to measure out-of-sample error

DIFFS = [f"diff_{c}" for c in FEATURES]
RIDGE_COLUMNS = DIFFS + ["home_edge"]
TREE_COLUMNS = DIFFS + ["home_edge", "playoffs", "home_pace", "away_pace",
                        "home_games_played", "home_back_to_back", "away_back_to_back"]

RIDGE_GRID = [{"alpha": a, "window": w} for a, w in
              product([1, 100, 1000, 3000, 10000, 30000], [8, 15, None])]
TREE_GRID = [{"leaves": n, "trees": t, "window": w} for n, t, w in
             product([2, 3, 6], [200, 400, 700], [15, None])]


def ridge(alpha, **_):
    # No intercept: identical teams at a neutral site must come out at exactly 0.
    return make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=alpha, fit_intercept=False))


def trees(leaves, trees, **_):
    return HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=trees, max_leaf_nodes=leaves, min_samples_leaf=200,
        l2_regularization=10, early_stopping=False, random_state=0)


def recent_seasons(train, window):
    return train[train.season.isin(sorted(train.season.unique())[-window:])] if window else train


def fit(make, columns, params, train):
    """Return the fitted model and its spread, measured on seasons it had not seen."""
    train = recent_seasons(train, params.get("window"))
    held = sorted(train.season.unique())[-SPREAD_SEASONS:]
    old, new = train[~train.season.isin(held)], train[train.season.isin(held)]
    trial = make(**params).fit(old[columns], old.home_margin)
    spread = float(np.sqrt(((new.home_margin - trial.predict(new[columns])) ** 2).mean()))
    return make(**params).fit(train[columns], train.home_margin), spread


def predictor(make, columns, params):
    def fit_predict(train, new):
        model, spread = fit(make, columns, params, train)
        margin = model.predict(new[columns])
        return pd.DataFrame({"pred_margin": margin, "pred_win": ev.win_probability(margin, spread)})
    return fit_predict


def tune(games, make, columns, grid):
    def score(params):
        out = ev.walk_forward(games, predictor(make, columns, params), TUNING)
        return {**params, "log_loss": ev.game_scores(out)["log_loss"]}
    table = pd.DataFrame(joblib.Parallel(n_jobs=4)(joblib.delayed(score)(p) for p in grid))
    return grid[table.log_loss.idxmin()], table.sort_values("log_loss")


def losses(d):
    p = d.pred_win.clip(1e-6, 1 - 1e-6)
    return -np.where(d.home_win == 1, np.log(p), np.log(1 - p))


def improvement(base, new, draws=4000):
    """Log loss gained over base (positive is better), with a 95% bootstrap range by game day."""
    gain = pd.Series(losses(base) - losses(new)).groupby(base.date.to_numpy()).agg(["sum", "size"])
    pick = np.random.default_rng(0).integers(0, len(gain), (draws, len(gain)))
    means = gain["sum"].to_numpy()[pick].sum(1) / gain["size"].to_numpy()[pick].sum(1)
    return gain["sum"].sum() / gain["size"].sum(), *np.percentile(means, [2.5, 97.5])


def main():
    games = pd.read_parquet(ROOT / "data/features/games.parquet")
    chosen = {}
    for name, make, columns, grid in (("ridge", ridge, RIDGE_COLUMNS, RIDGE_GRID),
                                      ("trees", trees, TREE_COLUMNS, TREE_GRID)):
        params, table = tune(games, make, columns, grid)
        chosen[name] = (make, columns, params)
        print(f"\n{name} tuning ({TUNING[0]} to {TUNING[-1]}), best and worst\n"
              + pd.concat([table.head(4), table.tail(1)]).round(5).to_string(index=False))

    out = {n: ev.walk_forward(games, ev.linear_margin(c)) for n, c in ev.BASELINES.items()}
    for name, (make, columns, params) in chosen.items():
        out[name] = ev.walk_forward(games, predictor(make, columns, params))
    blend = out["ridge"].copy()
    for c in ("pred_margin", "pred_win"):
        blend[c] = (out["ridge"][c] + out["trees"][c]) / 2
    out["ridge + trees"] = blend

    print(f"\nValidation, {' and '.join(ev.VALIDATION)}")
    print(pd.DataFrame({n: ev.game_scores(d) for n, d in out.items()}).T.round(4).to_string())
    print("\nLog loss gained over '+ average margin' (95% range)")
    for n in ("ridge", "trees", "ridge + trees"):
        print("  {:14s} {:+.4f}  ({:+.4f} to {:+.4f})".format(n, *improvement(out["+ average margin"], out[n])))
    print("\nRidge calibration\n" + ev.calibration(out["ridge"]).round(3).to_string())

    make, columns, params = chosen["ridge"]
    groups = {
        "team strength": ["avg_margin", "elo", "win_pct", "margin_recent"],
        "offense and defense": ["off_rating", "def_rating", "efg", "opp_efg", "tov_pct",
                                "opp_tov_pct", "oreb_pct", "ft_rate", "pace"],
        "missing players": AVAILABILITY,
        "schedule": ["rest", "back_to_back", "games_last_7", "games_played"]}
    seasons = TUNING + ev.VALIDATION
    full = ev.walk_forward(games, predictor(make, columns, params), seasons)
    print(f"\nRidge ablation, {seasons[0]} to {seasons[-1]}: log loss lost without each group (95% range)")
    for g, names in {**groups, "home edge": []}.items():
        drop = {f"diff_{c}" for c in names} or {"home_edge"}
        less = ev.walk_forward(games, predictor(make, [c for c in columns if c not in drop], params), seasons)
        print("  {:20s} {:+.4f}  ({:+.4f} to {:+.4f})".format(g, *improvement(less, full)))

    history = games[games.season < ev.TEST]
    (ROOT / "models").mkdir(exist_ok=True)
    for name, (make, columns, params) in chosen.items():
        model, spread = fit(make, columns, params, history)
        joblib.dump({"model": model, "spread": spread, "columns": columns, "params": params, "version": VERSION,
                     "trained_through": history.season.max()}, ROOT / f"models/game_{name}.joblib")
        if name == "ridge":
            w = pd.Series(model[-1].coef_, columns).sort_values(key=abs, ascending=False)
            print(f"\nRidge weights: points of margin per standard deviation (spread {spread:.1f})\n"
                  + w.round(2).to_string())


if __name__ == "__main__":
    main()
